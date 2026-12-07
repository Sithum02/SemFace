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
