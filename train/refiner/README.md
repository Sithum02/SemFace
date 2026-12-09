# T2: distilled fast refiner

GAGAvatar's StyleUNet refiner (`model.upsampler`) turns the 32-channel splat into the final 512² RGB. It costs **78 ms of the 99 ms frame** on the RTX 2050. This job trains a small student, `semface/render/fast_refiner.py`, to copy it. The student drops in with `GAGAvatarConfig(refiner_ckpt=...)` or `bench_renderer.py --refiner-ckpt`.

## The teacher (measured 6 Dec 2026)

- **Input** (from `render_gaussian`): float32 `(1, 32, 512, 512)`. About 62 % of the pixels are non-zero; the background is 0.
  - Channels 0–2 are a coarse RGB in 0..1 (sigmoid colours, alpha-blended on black). The teacher's training loss treats them as an image.
  - Channels 3–31 are learned features, roughly −19..+18 (99 % of values within ±2.4).
  - The mouth interior (teeth) is **not** in the coarse RGB. The refiner draws it from the feature channels.
- **Architecture:**
  - a UNet body: 512→4, then 4→512, with 16–256 channels and ResBlocks with bilinear resampling;
  - a 4×4 bottleneck → linear layer → a 512-d style code;
  - SFT scale/shift convs at every level;
  - a StyleGAN2 decoder with modulated (grouped) convs: 512 channels at 4–32 px, down to 32 at 512 px;
  - sigmoid output.
- **Size:** 48.7 M parameters (24.9 M in the decoder) and **137 GFLOP per frame**. The decoder is 71 GFLOP; the UNet body and SFT convs cost 32 ms of the 78.
- The StyleGAN noise injection has no visible effect (random vs fixed noise: 82 dB PSNR). fp16 vs fp32 gives 78 dB.

## The student

- **PixelUnshuffle(2)** folds the input into 128 channels at 256² with no loss of detail.
- A **small UNet** runs at 256→128→64→32 px, with 32/64/96/128 channels and residual blocks.
- A 3×3 conv head outputs 12 channels → **PixelShuffle(2)** → 3×512².
- The head predicts a **correction to the splat's own RGB**: unshuffled channels 0–11 are exactly channels 0–2 in PixelShuffle order. The head starts at zero, so an untrained student outputs the coarse splat. That makes training stable from step 0.
- It uses only Conv / LeakyReLU / bilinear Resize / DepthToSpace. It exports to ONNX opset 17 (`export_onnx`, or `--onnx` in training) for a TensorRT fp16 engine built on the RTX 4060.

### Candidates

Timed with random weights by `bench/bench_refiner_candidates.py`: fp16, batch 1, 512² out. The RTX 2050 numbers were taken while another job shared the GPU, so they are inflated: the teacher read 131 ms there against 78 ms on a free GPU. Re-measure for final figures.

| preset | params | fp16 ms (eager) | fp16 ms (CUDA graph) | fp32 ms | notes |
|---|---|---|---|---|---|
| teacher | 48.7 M | 131 (78 on a free GPU) | – | 160 | GAGAvatar StyleUNet, autocast |
| tiny | 1.09 M | 13.1 | 12.5 | 20.8 | |
| **base** (chosen) | 1.52 M | 15.6 | 15.4 | 25.2 | default |
| base_deconv | 1.41 M | 19.3 | 20.4 | 31.8 | 2×2 transposed convs are slower than bilinear + 3×3 |
| base5 | 3.10 M | 17.3 | 15.4 | 32.9 | 5 levels (down to 16 px) |
| base_2blk | 1.78 M | 30.0 | 32.7 | 43.6 | |
| mid | 2.76 M | 41.0 | 42.0 | 67.7 | |
| wide | 4.10 M | 45.5 | 37.7 | 86.4 | |
| res256 | 0.31 M | 25.1 | 25.3 | 47.2 | no down-sampling: little context |
| thin_full | 1.87 M | 30.3 | 26.9 | 45.3 | the teacher's layout, thinned, full resolution first |

All 9 export to ONNX (opset 17). The `onnx.reference` output matches torch to 1e-5 relative.

**RTX 4060 Laptop GPU** (the friend's laptop, 8 Dec, `tools/bench_receiver.ps1`; files in `outputs/bench/rtx4060/2026-12-08_receiver/`). p50 ms, batch 1, 512² out:

| preset | params | fp16 eager | fp16 CUDA graph | fp32 |
|---|---|---|---|---|
| teacher | 48.7 M | 30.0 (autocast) | – | 27.5 |
| base | 1.52 M | 4.0 | 2.2 | 3.7 |
| base5 | 3.10 M | 5.1 | 2.5 | 4.3 |
| wide | 4.10 M | 4.9 | 4.5 | 7.2 |
| **wide5** | 8.01 M | 6.3 | **4.9** | 7.8 |

- The whole frame with the base student (FLAME → splat → refiner, fp16, no CUDA graph) takes 13.8 ms mean, 17.9 ms p95: **72.6 fps**. Without the refiner that is ~10 ms, so wide5 would make the frame about 15 ms (~65 fps), twice the camera rate. The teacher's whole frame is 41.2 ms in fp32 (24.3 fps) and 48.4 ms in fp16 (20.7 fps).
- **Decision: train wide5 as the quality tier for 4060-class receivers** (queued on the server after base5, see v5). base and base5 stay the tiers for the RTX 2050, where base5 costs about the same as base.

## Data (made on the fly, `data.py`)

- **Avatar:** a random reference.
- **Code:** a FLAME code from `weights/arkit_to_flame/gagavatar_synth_pairs.npz` (the codes our map produces), lightly scaled or blended with another, plus a random head pose (yaw ±30, pitch ±15, roll ±8).
- **Input:** the frozen splat.
- **Target:** the frozen teacher (fp16 autocast, fixed noise).
- **Held out:** a fixed 10 % of the codes (`split="val"`) for validation and `evaluate.py`.
- **Tracking cache:** each reference's tracking result goes to `outputs/refiner/tracked/<sha1>.pt` (uint8 crop + shape + camera, ~0.8 MB). Avatars already in the app's `outputs/cache/gagavatar_track.pt` are read from it, never written.
- `--refs-from-tracked DIR` builds avatars from those files alone, with no images and no tracker. That is the Kaggle route.
- `--buffer N --fresh K` keeps N teacher pairs (17.5 MB each, fp16) and renders K new ones per step. The teacher is the expensive part, so this trades sample freshness for speed.

## Loss and training

- **Loss:** L1 + 0.2·(1−SSIM) + 0.5·Sobel-gradient L1, plus 0.1·LPIPS when its backbone is cached offline (`--perceptual auto`). The code never downloads weights.
- **Optimiser:** AdamW, lr 5e-4, wd 1e-4, warm-up then cosine to 2 %, gradient clip 1.0.
- **Precision:** fp16 autocast + GradScaler (Turing has no bf16).
- **EMA:** decay 0.999; `--out` gets the EMA weights.
- **Checkpoints:** `<run-dir>/ckpt_last.pt` is written atomically every `--ckpt-every` steps, and also on Ctrl-C, SIGTERM or `--max-hours`. `--resume` continues from it. The data stream is seeded by (seed, step), so a resumed run sees the same samples.
- **Logs:** `<run-dir>/log.csv`, plus stdout.
  - `samples/step_*.png` every `--sample-every` steps: the columns are splat RGB | teacher | student | |diff|×4, on the fixed held-out validation set.
  - `summary.json` at the end.

## Commands

### Laptop smoke test (RTX 2050 4 GB)

```powershell
cd "D:\FYP\New folder"
.\.venv\Scripts\python.exe -m train.refiner.train --steps 600 --batch 4 --buffer 32 --fresh 2 --sample-every 200 --ckpt-every 200 --name smoke --out weights\refiner\student_smoke.pt
.\.venv\Scripts\python.exe -m train.refiner.evaluate --student weights\refiner\student_smoke.pt --refs D:\FYP\LivePortrait-encodec\assets\examples\source\s5.jpg D:\FYP\FOMM\img\s7.jpg --n 16 --out outputs\refiner\eval_smoke
.\.venv\Scripts\python.exe bench\bench_renderer.py --renderer gagavatar --ref D:\FYP\FOMM\img\s7.jpg --frames 200 --fp16 --refiner-ckpt weights\refiner\student_smoke.pt
```

### Server (Quadro RTX 6000 24 GB, sm_75)

What the server needs, besides the repo and the GAGAvatar setup (`setup/renderer.md`, server part):
- `weights/arkit_to_flame/gagavatar_synth_pairs.npz`. It is not in git, so copy it:
  ```
  scp "D:\FYP\New folder\weights\arkit_to_flame\gagavatar_synth_pairs.npz" fyp-gpu:~/semface/weights/arkit_to_flame/
  ```
- **Reference faces in a folder.** Use one frame per identity, e.g. one frame from each HDTF video, extracted with ffmpeg. Two or three hundred identities is a good target; more identities matter more than more frames per identity.
- **The user's own face does not go to the server** (shared account): the clip is local only.

Then pick a free GPU (`nvidia-smi`) and run:

```bash
cd ~/semface
CUDA_VISIBLE_DEVICES=0 nohup python -m train.refiner.train \
  --refs --ref-dir ~/data/refiner_refs --max-refs 300 --gs-device cpu \
  --steps 100000 --batch 8 --buffer 256 --buffer-device cuda --fresh 4 --teacher-chunk 4 \
  --ckpt-every 1000 --sample-every 2000 --name server_v1 \
  --out weights/refiner/student.pt --onnx --resume \
  > outputs/refiner/server_v1.log 2>&1 &
```

- The bare `--refs` drops the laptop defaults.
- The first run tracks each new reference once (tens of seconds each) into `outputs/refiner/tracked/`. Later runs reuse that.
- Re-running the same command resumes.
- Watch it with `tail -f outputs/refiner/server_v1.log` and the PNGs in `outputs/refiner/server_v1/samples/`.

### Kaggle (T4 16 GB, session-limited)

1. **On the server, after a first run has tracked the references,** upload as private Kaggle datasets:
   - `outputs/refiner/tracked/`. Never include the user's own face. List what is inside with:
     `python -c "import torch,glob;[print(f, torch.load(f,weights_only=False)['spec']) for f in glob.glob('outputs/refiner/tracked/*.pt')]"`
   - `gagavatar_synth_pairs.npz`;
   - `GAGAvatar.pt` and `FLAME_with_eye.pt`;
   - the code (a zip of the repo without `.venv`, `outputs` and `06.12.2026`).
2. **In the notebook** (GPU T4, internet on):
   - install the rasterizer: `TORCH_CUDA_ARCH_LIST=7.5 pip install --no-build-isolation <diff-gaussian-rasterization-32d>`;
   - place the GAGAvatar repo under `third_party/GAGAvatar` with its `assets/`;
   - torch.hub fetches the DINOv2 code once. No tracker and no pytorch3d are needed.
3. **Run:**
   ```bash
   python -m train.refiner.train --refs --refs-from-tracked /kaggle/input/semface-tracked \
     --pairs /kaggle/input/semface-pairs/gagavatar_synth_pairs.npz \
     --steps 100000 --batch 8 --buffer 128 --buffer-device cuda --fresh 4 --teacher-chunk 4 \
     --run-dir /kaggle/working/refiner --out /kaggle/working/student.pt \
     --max-hours 8.5 --resume --ckpt-every 500 --sample-every 2000
   ```
4. **Next session:** attach the previous output (`/kaggle/working/refiner/ckpt_last.pt`) as a dataset, copy it to `/kaggle/working/refiner/`, and run the same command. `--resume` continues from it.

### Perceptual loss (optional, any machine with internet)

`lpips` is installed, but its ImageNet backbone is not cached here, so the laptop trains with L1 + SSIM + gradient. To enable LPIPS (it fetches 528 MB of VGG16 weights into the torch hub cache once), run on the server:

```bash
python -c "import torchvision; torchvision.models.vgg16(weights='IMAGENET1K_V1')"
```

Or use `alexnet(weights='IMAGENET1K_V1')` for LPIPS-Alex (233 MB), which `evaluate.py` uses. After that, `--perceptual auto` picks it up.

## v2 (7 Dec 2026): more identities

v2 resumed v1's checkpoint (step 14,189) and trained another 3 h on the laptop RTX 2050, to step 58,054 (0.25 s/step, peak VRAM 2.9 GB). The exact command is in `outputs/train/refiner/base_v2/command.txt`.

- **Added identities:** 16 references of 13 new people, all public LivePortrait example assets (`assets/examples/` of a local LivePortrait checkout): stills `driving/d8.jpg`, `d9.jpg`, `d19.jpg`, and frames of `source/s29.mp4`, `s32.mp4` and `driving/d0`, `d3` (×2), `d6`, `d9`, `d10` (×2), `d12`, `d14`, `d18`, `d20` (`.mp4`). That makes 36 training avatars in all; v1 had 20.
- **Held out:** `s5.jpg` (v1's hold-out), `driving/d30.jpg`, `driving/d19.mp4#136` and `source/s20.mp4#135`. None of them was trained on, by v1 or v2.
- **Changed flags:**
  - `--gs-device cpu`: 36 avatars on the GPU would hit the 4 GB limit.
  - The network is blocked through `HTTPS_PROXY=http://127.0.0.1:9` and `HF_HUB_OFFLINE=1`, so `torch.hub` uses the cached DINOv2 code.

**Evaluation** with `evaluate.py`, 16 samples per reference, seed 123, PSNR / L1 against the teacher:

| | unseen (4 hold-outs) | s5 | d30 | d19 | s20 | seen (s7, s42) |
|---|---|---|---|---|---|---|
| v1 | 25.86 dB / 0.0204 | 25.11 | 24.17 | 23.64 | 30.53 | 28.39 dB / 0.0165 |
| **v2** | **26.39 dB / 0.0187** | 25.49 | 24.29 | 24.89 | 30.90 | **29.74 dB / 0.0137** |

- v2 is better on every reference: +0.5 dB on unseen faces and +1.35 dB on seen ones. SSIM is 0.916 unseen and 0.945 seen.
- **Decision:** v2 is now `weights/refiner/student_base.pt`. v1 is kept as `student_base_v1.pt`, and the raw export as `student_base_v2.pt`.
- The architecture is the same as v1, so the speed is unchanged.
- The in-training unseen validation (1 sample per hold-out, so noisy) peaked around 27.3 dB at steps 30–40k and ended at 26.6 dB.
- More identities (HDTF on the server or Kaggle) remain the main lever for unseen faces.
- Grids: `outputs/refiner/eval_v{1,2}_{seen,unseen}.png`.

## v3 (8 Dec 2026): HDTF identities on the server, now the default

The aim is unseen faces: v2 reaches 26.4 dB on new people against 29.7 dB on people it has seen. v3 continues from v2's checkpoint, with 224 HDTF people added to the 32 public avatars. Same architecture, so the speed is unchanged.

**Result: accepted.** v3 is now `weights/refiner/student_base.pt` (copied from `student_v3.pt`); v2 stays as `student_base_v2.pt`. It trained 02:27–10:52 on 8 Dec, from v2's step 58,054 to 200,000, at 0.21 s/step and 23.0 GB peak.

`evaluate.py`, PSNR / SSIM against the teacher, seed 123:

| | v2 | **v3** |
|---|---|---|
| server, unseen: 4 public hold-outs (16 each) | 26.16 dB | **26.82 dB**, LPIPS 0.057 |
| server, seen: s7, s42 (16 each) | 29.74 dB | **29.89 dB** |
| server, all 19 held-out people: 15 HDTF val + 4 public (4 each) | 27.34 dB / 0.917 / LPIPS 0.088 | **29.61 dB / 0.937 / LPIPS 0.039** |
| laptop, unseen (as in v2's table) | 26.39 dB / 0.916 | **27.12 dB / 0.922** |
| laptop, per hold-out: s5 / d30 / d19 / s20 | 25.49 / 24.29 / 24.89 / 30.90 | **25.52 / 25.35 / 25.76 / 31.87** |
| laptop, seen | 29.74 dB | **29.89 dB** |

- v3 beats v2 in PSNR on 18 of the 19 held-out people. On the HDTF val people (in v3's domain, never trained on), 14 of 15 gain 1.1 to 4.2 dB. The exception is WDA_BrianSchatz0: −0.26 dB, though SSIM (0.942 → 0.950) and LPIPS (0.078 → 0.038) still improve. All 4 public hold-outs improve, by 0.3 to 1.3 dB.
- LPIPS is partly trained on: v3 used LPIPS-Alex as a loss. PSNR and SSIM are not, and they improve too.
- Visual check (`outputs/refiner/eval_v3_unseen.png` vs `eval_v2_unseen.png`): the error maps are darker overall. The open-mouth smile shows teeth where v2 drew a flat white band, and there are no new artifacts.
- Server logs and summary: `outputs/refiner/v3_server/`.

**Identity check** (8 Dec, laptop):
- **`evaluate.py --identity`** (new): ArcFace similarity of the student's render to the teacher's, on the same 6 faces × 16 renders. v2 **0.859**, v3 **0.863**. v3 is higher on all 4 unseen faces (+0.001 to +0.016) and slightly lower on the 2 seen ones (−0.006, −0.008).
- **End to end against the camera** (`demo_video.py --refiner`, new option; ArcFace over 25 frames):

  | Clip | Teacher | v2 | v3 |
  |---|---|---|---|
  | d11 | 0.627 | 0.650 | 0.610 |
  | d13 | 0.791 | 0.778 | 0.760 |
  | s18 | 0.919 | 0.840 | 0.845 |
  | the user's clip (local) | 0.796 | 0.782 | 0.765 |

  v3 averages 0.018 below v2 (3 of 4 clips). With 4 clips that is not significant (p ≈ 0.16). Expression fidelity is the same: mean correlation 0.785 for v2, 0.777 for v3.
- **Decision:** v3 stays the default. The broad metrics (19 people) and the identity match to the teacher favour it. The end-to-end difference is small and within noise.
- **The bigger gap:** every student renders only ~0.86 ArcFace-similar to the teacher. That is the largest identity loss in the pipeline: on s18 the teacher scores 0.92 against the camera and the students 0.84. An identity loss in distillation is the next lever. It needs a differentiable ArcFace; the current one runs through `cv2.dnn`.

**Next: the base5 A/B** (`train/refiner/ab_chain.sh`, started 8 Dec 11:12 on GPU1, ~13 h). The 5-level student (3.1 M params; 8.4 ms on a free RTX 2050 against base's 7.9) trains from scratch on exactly v3's data. It runs at 0.23 s/step with a 22.6 GB peak (`expandable_segments`). It replaces v3 only if it wins on the same three server evaluations.

**Inputs.**
- From the laptop: the vetted public inputs (`setup/server_training.md` §8).
- On the server: HDTF prepared and tracked (`setup/server_training.md` §9–10). `export_tracked` turns `track_refs`' per-clip results into one file per avatar, by identity split:

```bash
source ~/semface/env-train.sh
P=~/semface_data/hdtf/prep; T=~/semface_data/refiner_tracked
python -m train.refiner.export_tracked hdtf --manifest $P/manifest.jsonl --split train --per-identity 1 --out $T/train
python -m train.refiner.export_tracked hdtf --manifest $P/manifest.jsonl --split val --per-identity 1 --out $T/holdout
cp outputs/refiner/tracked_public/*.pt $T/train/ && cp outputs/refiner/tracked_public_holdout/*.pt $T/holdout/
```

- **Splits are kept.** The HDTF test split (which includes the baseline test people) is never used in training. Validation uses the HDTF val people plus the 4 public hold-outs.
- **Memory:** one reference per person keeps host memory near 10 GB, at about 31 MB per avatar with `--gs-device cpu`.

**Measured on the server (7 Dec, Quadro RTX 6000, 32 public avatars, batch 8, fresh 4):**
- **Speed:** with LPIPS-VGG, 0.62 s/step (train 460 ms) and 22.5 GB peak VRAM. With `--perceptual lpips-alex`, **0.21 s/step** (train 88 ms, teacher data 122 ms), so v3 uses Alex. The 256-sample GPU buffer fits.
- **v2 evaluated on the server** (`evaluate.py`, 16 samples per reference, seed 123): unseen (the 4 public hold-outs) **26.16 dB**, seen (s7, s42) **29.74 dB**. The laptop gave 26.39 / 29.74. The unseen gap is probably the newer DINOv2 hub code the server downloaded, so v3 is compared with the server's v2 numbers.

**Unattended:** `train/refiner/v3_chain.sh` does all of it in one tmux window:
1. tracks references while `prepare` runs;
2. after `prepare`: the final manifest and the rest of the tracking;
3. exports the avatars;
4. waits for 20 GB free on the GPU;
5. trains to step 200,000 with LPIPS-Alex;
6. evaluates.

Re-running it resumes. The manual equivalent is below.

**Run** on a GPU that `nvidia-smi` shows free:

```bash
mkdir -p outputs/refiner/v3 && cp -n outputs/refiner/server_seed/ckpt_last.pt outputs/refiner/v3/
CUDA_VISIBLE_DEVICES=1 nohup python -u -m train.refiner.train --refs \
  --refs-from-tracked ~/semface_data/refiner_tracked/train --holdout-from-tracked ~/semface_data/refiner_tracked/holdout \
  --pairs outputs/refiner/server_seed/flame_codes.npz --codes "outputs/codes_public/*.npz" \
  --steps 200000 --batch 8 --buffer 256 --buffer-device cuda --fresh 4 --teacher-chunk 4 --gs-device cpu \
  --perceptual lpips-alex --ckpt-every 1000 --sample-every 2000 --export-minutes 30 --val 8 --val-holdout 8 \
  --run-dir outputs/refiner/v3 --out weights/refiner/student_v3.pt --onnx --resume \
  > outputs/refiner/v3.log 2>&1 &
```

- The bare `--resume` picks up `outputs/refiner/v3/ckpt_last.pt`. That is the v2 seed the first time and the latest checkpoint after any restart, so re-running the same command continues the run.
- **Acceptance rule (met, see the table above):** `evaluate.py` on the server beats v2's server numbers: above 26.16 dB on the 4 public hold-outs (16 samples each, seed 123) and no loss on seen faces (29.74 dB). Then confirm on the laptop and check it visually.

## v4 (8–9 Dec 2026): identity loss, now the default

**Why:** student renders are only ~0.86 ArcFace-similar to the teacher's (see v3, "Identity check"). L1, SSIM and LPIPS do not target identity.

**The loss** (`identity.py`, `--w-id`, `--id-model`): `1 - cos(ArcFace(student), ArcFace(teacher))`, where the teacher's embedding carries no gradient.
- **ArcFace:** insightface buffalo_l R50 (`w600k_r50.onnx`), run node by node with torch ops so gradients reach the student. Only Conv, BatchNorm, PRelu, Add, Flatten and Gemm are needed. It matches `cv2.dnn` to cosine ≥ 0.9998 on 8 teacher renders, and the tests check it against `onnx.reference`.
- **Alignment:** one fixed five-point crop (`FIVE_POINTS_512`), measured with MediaPipe on 96 teacher renders. GAGAvatar re-frames every head the same way; head yaw spreads the points by about 7–13 px at 112 px. The same warp is applied to the student and the teacher, and there is no MediaPipe in the training loop.
- **Cost:** about +70 ms/step on the RTX 2050 (batch 4) and +170 MB VRAM.

**Laptop trial** (`--init weights/refiner/student_v3.pt --lr 1e-4 --warmup 200 --steps 3000`, 32 public avatars, batch 4, no LPIPS). `evaluate.py --identity` on 6 faces × 16 renders:

| run | PSNR | SSIM | ArcFace vs teacher | unseen 4: ArcFace |
|---|---|---|---|---|
| v3 | 28.07 | 0.931 | 0.863 | 0.850 / 0.845 / 0.907 / 0.882 |
| control (`--w-id 0`) | 28.27 | 0.933 | 0.870 | 0.858 / 0.852 / 0.905 / 0.886 |
| **`--w-id 0.1`** | 28.18 | 0.932 | **0.889** | **0.869 / 0.870 / 0.919 / 0.895** |
| `--w-id 0.3` | 27.98 | 0.930 | 0.892 | 0.872 / 0.869 / 0.919 / 0.900 |

- At 0.1, identity rises over the control on all 6 faces, unseen ones included (+0.009 to +0.018), for −0.09 dB PSNR. Weight 0.3 adds little identity and costs another 0.2 dB, so v4 uses 0.1.
- The control shows that the short fine-tune alone accounts for +0.2 dB and +0.007 identity. That is why the server runs a control too.

**Server** (`v4_chain.sh`, tmux `sfv4`; started 8 Dec 16:15 on GPU2, the RTX 5000, because another user's job now shares GPU1; replay buffer in host RAM, teacher chunk 2; ~0.8 s/step, so v4_id ends ~01:00 and v4_ctrl ~10:00 on 9 Dec):
- v4_id and v4_ctrl each fine-tune from v3 (`--init outputs/refiner/v3/ckpt_last.pt`, EMA weights) for 40k steps at lr 1e-4, on v3's data with LPIPS-Alex.
- Then v3, base5, v4_id and v4_ctrl are each evaluated with `--identity` (unseen, seen, all 19 held-out people).
- The ArcFace model is in `~/semface_data/insightface` (`INSIGHTFACE_HOME`, set in the script).
- **Accept v4_id if** it beats v4_ctrl on identity on the unseen and held-out sets without losing more than ~0.2 dB PSNR. Then confirm end to end with `demo_video.py --refiner` on d11, d13, s18 and the user's clip.

**Result (9 Dec): accepted.** `student_v4_id.pt` is now `weights/refiner/student_base.pt`; v3 stays as `student_v3.pt`. ArcFace vs the teacher (buffalo_l R50, the network the loss trains against), PSNR in brackets:

| | v3 | v4_ctrl (w 0) | **v4_id (w 0.1)** |
|---|---|---|---|
| server, unseen: 4 public hold-outs | (26.82) | 0.865 (26.91) | **0.883** (26.84) |
| server, seen: s7, s42 | (29.89) | 0.847 (29.97) | **0.896** (29.88) |
| server, all 19 held-out people | (29.61) | 0.903 (29.66) | **0.923** (29.59) |
| laptop, unseen: 4 public hold-outs | 0.863 (26.82) | | **0.883** (26.84) |

- **Not the metric being gamed:** a second, independent face network (insightface antelopev2 `glintr100`, IResNet-100 trained on Glint360K; `~/semface_data/glint_check.sh` points `INSIGHTFACE_HOME` at it) gives the same gain: unseen v4_ctrl 0.870 → v4_id **0.888**, all held-out 0.907 → **0.926** (v3: 0.870 / 0.906).
- On the laptop every face gains, the unseen ones by +0.013 to +0.030 and the user's own face (local only) 0.911 → 0.931, at the same PSNR (28.08 → 28.09 dB over 7 faces).
- The grids (`outputs/refiner/eval_laptop_{v3,v4_id}_public_unseen.png`) look the same: no new artifacts, the same teeth and edges.
- The `demo_video.py --refiner` check was skipped. With n = 4 clips it could not separate v2 from v3 either, and two face networks on 23 people already agree.
- The PSNR cost against the control is 0.05–0.09 dB. v5 keeps w_id 0.1.

## v5 (planned): base5 or base + identity loss, map v2 codes, thousands of faces

**What changes, and why:**
- **Codes from map v2.** Map v2 is the live map from 8 Dec, so the receiver's refiner now sees its outputs. `code_pool.py` builds the pool:
  - map v2 applied to the 80,000 MediaPipe readings in map v2's pairs;
  - half of the pairs' own sampled FLAME codes, for wider coverage;
  - the old 2,400 rows.

  Result: `outputs/refiner/server_seed/flame_codes_v2.npz`, 122,491 codes, FLAME rows only, safe for the server. It replaces the 2,400-row pool of v1–v4: median jaw 0.086 vs 0.095 rad, expression L1 p95 74 vs 63. Copy the map (`weights/arkit_to_flame/gagavatar_synth.npz`) too, so `--codes` go through map v2.
- **Many more faces.** Unseen people are still ~3 dB behind seen ones.
  - FFHQ (`train/data/ffhq_refs.py`) gives thousands of one-photo identities.
  - `--refs-from-tracked` now takes several folders. `--bank-size N` holds N avatars at a time and swaps `--rotate-n` of them every `--rotate-every` steps, so the RAM stays bounded: ~15 MB per avatar after pruning, so 512 avatars ≈ 8 GB.
  - Rotation keeps DINOv2 on the GPU (+0.4 GB) to build new avatars. A swap of 8 costs ~1–2 s.
- **Gaussian pruning** (`prune_invisible`, exact) halves each avatar's memory and makes every sample's splat ~30 % faster (15.8 → 11.5 ms on the 2050).
- **Architecture:** base5 if it wins its A/B (it costs 0.5 ms more on the 2050). The identity loss if v4_id beats v4_ctrl.

**Command sketch** (`--init` must be a checkpoint of the same preset; server, after FFHQ is tracked and exported to `~/semface_data/refiner_tracked/ffhq_train`):
```bash
python -W ignore -u -m train.refiner.train --refs --preset base5 \
    --refs-from-tracked ~/semface_data/refiner_tracked/train ~/semface_data/refiner_tracked/ffhq_train \
    --holdout-from-tracked ~/semface_data/refiner_tracked/holdout --bank-size 512 --rotate-every 200 --rotate-n 8 \
    --pairs outputs/refiner/server_seed/flame_codes_v2.npz --codes "outputs/codes_public/*.npz" \
    --init outputs/refiner/v3_base5/ckpt_last.pt --steps 200000 --batch 8 --buffer 256 --buffer-device cpu --fresh 4 \
    --gs-device cpu --perceptual lpips-alex --w-id 0.1 --run-dir outputs/refiner/v5 --out weights/refiner/student_v5.pt --onnx --resume
```

**Started 8 Dec, 20:30** (`train/refiner/v5_chain.sh`, tmux `sfv5`, server GPU0; logs `~/semface_data/v5_chain.log` and `outputs/refiner/v5.log`).
- **No waiting for the A/Bs.** base5 already led v3 on unseen faces (29.37 vs 27.88 dB at step 103k of 200k), so v5 starts from a snapshot of base5's checkpoint (`outputs/refiner/v5_init_base5.pt`, step 103,000, EMA weights) instead of waiting ~14 h for base5 to finish. The identity loss (w_id 0.1) follows the laptop trial. If v4_id loses to v4_ctrl on the server, rerun with `NAME=v5b W_ID=0`.
- **Own code tree, `~/semface_v5`.** The v4 A/B in `~/semface` must keep the old code and map until it ends. The tree is a copy of the code (2.8 MB) with the v5 files, linked to `~/semface`'s third_party, checkpoints, outputs and `weights/{mediapipe,refiner}`. `weights/arkit_to_flame` (map v2) is its own copy.
- **FFHQ faces join while it trains.** It started with 4,347 FFHQ + 256 HDTF/public avatars (512 held, 16 swapped every 200 steps). `--rescan-every 1000` re-lists the tracked folders, and new files join the bank's rotation pool (`AvatarBank.add`).
  - `train/data/ffhq_export_loop.sh` (tmux `sfexport`) exports every 30 min while the FFHQ chains run.
  - Shards 4–11 (tmux `ffhqB`): 9,544 more people passed the filter. Tracking them takes ~2.5 s each, about 6.5 h (until ~03:30 on 9 Dec).
- At the end it evaluates v5 and every earlier student on the FFHQ val faces (230 people nobody trained on), and v5 on the v4 sets.
- **wide5, the quality tier** (`NAME=v5w PRESET=wide5 INIT=none LR=5e-4 WARMUP=1000`; `~/semface_data/launch_v5w.sh`, tmux `sfv5w`, server GPU1). It trains from scratch on the same data as soon as base5's chain ends (~11:00 on 9 Dec). It uses its own copy of the chain script, `v5w_chain.sh`, because the running `v5_chain.sh` must not be edited. The RTX 4060 runs it in 4.9 ms (see Candidates).

**A snapshot is the default student already (9 Dec, 12:15).** The EMA export at step ~119.5k (`student_v5_119k.pt`) was evaluated against v4_id (then the default) and base5 (finished, step 200k), with map v2's codes and ArcFace likeness vs the teacher. Sets as in v4; FFHQ val is 257 people nobody trained on.

| | v4_id | base5 (200k) | v5 (~119.5k) |
|---|---|---|---|
| 19 held-out people (HDTF val + public) | 29.11 dB, 0.913 | 30.82 dB, 0.910 | **30.82 dB, 0.926** |
| 4 unseen public faces | 26.52 dB, 0.878 | 27.60 dB, 0.881 | **28.74 dB, 0.917** |
| s7 + s42 (in every training set) | 29.11 dB, 0.884 | **31.36 dB**, 0.870 | 28.46 dB, **0.900** |
| 257 FFHQ val faces | 24.62 dB, 0.826 | 25.51 dB, 0.830 | **27.93 dB, 0.892** |

- v5 beats v4_id on every one of the 257 FFHQ faces, in PSNR and likeness. On the laptop's own check (default refs) it also gains on the user's face.
- It is the base5 size (3.1 M params), so the 2050 runs it in the same 15.4 ms.
- **Decision:** `student_v5_119k.pt` is now `weights/refiner/student_base.pt`. v4_id stays as `student_v4_id.pt`, and base5 as `student_v3_base5.pt`.
- The final v5 (step 200k) gets the same evaluation and replaces the snapshot if it wins.
- Personal refiners made earlier were fine-tuned from older students: remake them from v5.
- **The FFHQ val grid ran the server out of RAM** (~390 faces × 2 rows of 32-channel inputs). `evaluate.py --grid-refs` (default 24) now caps the grid; the scores never needed it.

## Personal refiner (8 Dec 2026): one student per face

**Idea.** The shared student must draw every face, and unseen faces stay ~3–5 dB behind the teacher. Fine-tuned on one face, it nearly matches the teacher on that face. Each person enrols once on their own GPU, and the call sends their personal refiner to the peer once, with the reference set.

**Trial** (s5, a public face no student had seen; v3 + 1,500 steps, batch 4, lr 1e-4, map v2 code pool; 8.4 min on the RTX 2050 at 0.34 s/step; 32 held-out expressions, `outputs/refiner/personal_trial/`):

| | PSNR vs teacher | SSIM | ArcFace vs teacher |
|---|---|---|---|
| shared student v3 | 26.09 dB | 0.931 | 0.849 |
| **personal (s5)** | **31.54 dB** | **0.967** | **0.916** |

In-training validation is already 31.9 dB at step 500 (~3 min), so the tool's default was 800 steps.

**A hard face** (the author's portrait photo, which the shared student draws at only 25.04 dB; s42 is 29.90) gains more from a longer run:

| | PSNR vs teacher | SSIM | ArcFace vs teacher |
|---|---|---|---|
| shared student v3 | 25.04 dB | 0.908 | 0.891 |
| 800 steps, lr 1e-4 (6 min) | 28.60 dB | 0.943 | 0.932 |
| **2,500 steps, lr 2e-4 (14 min)** | **29.42 dB** | **0.950** | **0.951** |

The default is now 2,500 steps at lr 2e-4.

End to end, the author's webcam clip (346 frames) drives the photo's avatar. Expression corr (`demo_video`, the render re-tracked against the camera) is 0.678 with the shared student, 0.701 at 800 steps, **0.724** at 2,500 steps and 0.733 with the teacher. Identity vs the camera is 0.692 → 0.703 (teacher 0.705).

A webcam frame as the reference scores higher on identity vs the camera (0.761, older map), because it copies that session's light and look. Visually, though, it is grey and soft, while the photo's avatar is sharp and well lit. For a demo, use a good photo.


**Use:**
```powershell
python -m train.refiner.personalize --reference me.jpg --name me        # or --avatar <tracked .pt>
python -m semface.app.client ... --avatar weights\personal\me\avatar.pt --my-refiner weights\personal\me\refiner.pt
```
- `personalize.py` tracks the photo and saves `avatar.pt` (use it as `--avatar`, so the call builds exactly the avatar the refiner was tuned on). It fine-tunes and writes `refiner.pt` and `report.json` (shared vs personal, on held-out expressions).
- On the wire: `fast_refiner.to_bytes`, `b"SFRF"` + version + an fp16 `.npz`, read with `allow_pickle=False`. The config is bounds-checked before anything is built. It is ~3 MB for "base", sent once as one more item of the reference set.
- Receivers attach it to that peer's avatar (`GAGAvatarRenderer.attach_student`). Your own preview uses it too. A receiver that cannot use it, or a bad item, falls back to the shared student.
- Changing your reference during a call turns it off, because it belongs to the old face.
- Privacy: `weights/` is git-ignored. Your face goes nowhere it did not go before (the peer already gets your reference).
- `--w-id 0.1` adds the ArcFace identity loss while fine-tuning (as in the shared v4_id); off by default. `--student` picks the starting student (base or base5; the preset follows the checkpoint).

**Recipe study on the friend's RTX 4060 (9 Dec).** `tools/make_4060_job.py --zip` builds `outputs/semface_4060_pack.zip` (~1 GB). The friend has only a plain git clone, so the pack is unzipped into the clone and adds only git-ignored paths: GAGAvatar and its weights, the prebuilt rasterizer, DINOv2's hub code, `weights/refiner/student_base.pt`, s42, and the job in `outputs/job_4060/`. Its first run makes the clone's `.venv` with `tools/setup_venv.ps1` (~3.5 GB of downloads), which also makes `tools/call_guest.ps1` work from that clone. It runs five recipes on five public faces (the four public hold-outs and s42), resumable, in about 3–4 h, and returns `results_4060.zip` with a summary table:

| setting | start | steps | identity loss |
|---|---|---|---|
| A (today's recipe) | base (v4_id) | 2,500 | – |
| B | base5 (v3_base5, step 183k) | 2,500 | – |
| C | base5 | 2,500 | 0.1 |
| E | base (v4_id) | 2,500 | 0.1 |
| D | base5 | 7,500 | 0.1 |

The winner becomes the recipe for the demo avatars (the user's, the friend's and s42).
