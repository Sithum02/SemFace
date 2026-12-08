# Setup: training data on the GPU server (`aberdeen`)

This turns HDTF into training records (`train/data/`, see `docs/PLAN.md` §3, jobs T1–T7). You run every command yourself, over `ssh fyp-gpu`, in **bash**. The laptop steps (copying the code) are in **PowerShell**.

- **Server:** Ubuntu 24.04, Python 3.12, no sudo, no conda. 40 cores, 93 GB RAM.
- **GPUs:** 2× Quadro RTX 6000 24 GB + 1× Quadro RTX 5000 16 GB, all Turing sm_75 (no bf16).
- **Shared account** `pasindu` (4 people). Check the GPUs, the CPU load and the disk before you start anything.
- **Storage: everything big goes on `/mnt/pasindu_drive`** (the team's request, 7 Dec). The `~/semface*` paths below are symlinks to it, so the commands stay the same. Do this once, together with `setup/server.md`:
  ```bash
  for d in semface semface_hf semface_data semface_libs; do mkdir -p /mnt/pasindu_drive/$d; [ -e ~/$d ] || ln -s /mnt/pasindu_drive/$d ~/$d; done
  mkdir -p /mnt/pasindu_drive/uv_cache && export UV_CACHE_DIR=/mnt/pasindu_drive/uv_cache   # export in every session, not in ~/.bashrc (shared)
  ```

## What runs where, and what it costs

| Step | Who | Runs | Time (est.) | Disk | GPU |
|---|---|---|---|---|---|
| 1–8 setup | you, interactive | – | ~1 h | venv ~7 GB, GAGAvatar assets ~1.9 GB | build only |
| 9 HDTF download | you start it, then unattended (tmux) | `train.data.hdtf_download --run` | a few hours (YouTube speed) | raw ~11–18 GB at 720p (estimate) | – |
| 10a `prepare` | unattended (tmux) | 38 CPU workers | ~0.5–1 h | **~12.6 GB** (below) | – |
| 10b `track_refs` | unattended (tmux) | 1 GPU | ~1–2 h for ~1,200 references | ~0.5 GB | RTX 5000, ~3–6 GB VRAM |
| 11 progress | you | – | – | – | – |
| 12 cleanup | you, after checking | – | – | frees the raw ~11–18 GB | – |

**Disk estimate for all of HDTF** (15.8 h, ~400 clips). This comes from `prepare --dry-run --hours 15.8` measured on the laptop's sample clips.

| Artifact | Per hour of video | HDTF total |
|---|---|---|
| `codes.npz` (codes, landmarks f16, matrices, boxes) | 0.24 GB | 3.8 GB |
| `crop512.mp4` (H.264 CRF 18, keyframe every 1 s) | 0.31 GB | 4.9 GB |
| `crop256.mp4` | 0.10 GB | 1.6 GB |
| `audio16k.wav` | 0.115 GB | 1.8 GB |
| `ref_*.png` (3 per clip) | 1.1 MB per clip | 0.4 GB |
| **total** | **~0.8 GB** | **~12.6 GB** |

- The peak is about 40 GB: venv + assets + raw + prepared. After step 12 it drops to about 23 GB.
- Re-run the dry run on the real HDTF files (step 10) before the full run.
- Time and VRAM figures marked "est." are estimates; measure them on the first run.

The time estimate comes from the laptop: 73 worker-seconds per video minute (MediaPipe ~9 ms/frame, two decodes, x264 `medium`). 38 workers give 15.8 h in about 0.5 h. Server cores and 1080p sources may be slower, so allow 1 h.

---

## 1. Check the GPUs, the load and the disk

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
uptime                                   # load average: how many of the 40 cores teammates are using
df -h ~                                  # free space (about 134 GB, shared)
du -sh ~/semface ~/semface_hf ~/semface_data 2>/dev/null    # what we already use
```

If the load average is above ~10, use fewer workers in step 10. For example, `--workers 24`.

## 2. A tmux session

```bash
tmux new -s data                         # Ctrl-b d detaches; tmux attach -t data comes back
```

Everything long runs inside it, so it survives a dropped ssh connection. `Ctrl-b c` opens a new window, and `Ctrl-b n` goes to the next one.

## 3. uv and a Python 3.11 venv for training

This is a separate venv from the relay's `~/semface/.venv`. The training stack (mediapipe, pytorch3d, the GAGAvatar tracker) must not disturb the speech stack. uv hard-links packages from its cache, so the two copies of torch share disk while the cache exists.

```bash
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
mkdir -p ~/semface ~/semface_data && cd ~/semface
export UV_CACHE_DIR=/mnt/pasindu_drive/uv_cache   # the relay venv's cache (env.sh), on the big drive
uv venv --managed-python --python 3.11 .venv-train   # uv's own Python: it has Python.h (the system 3.12 has no headers, and python3-dev needs sudo)
cat > ~/semface/env-train.sh <<'EOF'
cd ~/semface
source .venv-train/bin/activate
export UV_CACHE_DIR=/mnt/pasindu_drive/uv_cache HF_HOME=~/semface_hf TORCH_HOME=~/semface/checkpoints/torch_hub
export CUDA_DEVICE_ORDER=PCI_BUS_ID          # cuda:N = nvidia-smi GPU N
export PATH=$HOME/semface/bin:$HOME/.local/bin:$PATH   # uv; a static ffmpeg goes in ~/semface/bin if needed (step 9)
EOF
source ~/semface/env-train.sh
python -V                                    # expect 3.11.x
```

Run `source ~/semface/env-train.sh` in every new shell or tmux window.

## 4. PyTorch for CUDA 12 on Turing

Read `CUDA Version` in the `nvidia-smi` header:

- **12.8 or newer:** use `cu128`, as below.
- **12.2–12.7:** use the same command with `cu126` in place of `cu128` (and `pt2.8.0cu126` in the pytorch3d line of step 5).

```bash
uv pip install setuptools wheel ninja
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.get_arch_list()); [print(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"
```

The arch list must contain `sm_75`. Use fp16 AMP only, never bf16.

## 5. MediaPipe and the other packages (mind OpenCV)

```bash
uv pip install "mediapipe==0.10.35"                     # brings opencv-contrib-python (cv2)
uv pip install --extra-index-url https://miropsota.github.io/torch_packages_builder "pytorch3d==0.7.8+5043d15pt2.8.0cu128"
uv pip install numpy scipy av pillow tqdm rich lmdb pyyaml onnx onnx2torch "huggingface_hub[cli]" safetensors \
    pytest scikit-image numba "transformers==4.57.3" omegaconf torchmetrics fvcore colored ipdb faiss-cpu yt-dlp
uv pip install --no-deps face-alignment                 # --no-deps: it would pull opencv-python and break cv2
uv pip install lpips                                    # the refiner's perceptual loss (its weights: train/refiner/README.md)
```

**OpenCV rule.** Exactly one OpenCV package may be installed: `opencv-contrib-python`. Never install `opencv-python` or `opencv-python-headless` as well; two packages that both provide `cv2` break each other.

```bash
uv pip list | grep -i opencv                            # expect only opencv-contrib-python
python -c "import cv2, mediapipe, av, torch, pytorch3d; print(cv2.__version__, mediapipe.__version__, av.__version__, torch.cuda.is_available())"
```

- **MediaPipe needs `libGLESv2.so.2`** (it loads it even for CPU tracking; found 7 Dec: every clip failed with `OSError: libGLESv2.so.2`). The server has libglvnd and the NVIDIA driver's `libGLESv2_nvidia.so.2`, but not the plain name, and installing `libgles2` needs sudo. So link it in our own folder and put that on the library path in `env-train.sh` (never `~/.bashrc`):
  ```bash
  mkdir -p ~/semface_libs/gl && ln -sf /lib/x86_64-linux-gnu/libGLESv2_nvidia.so.2 ~/semface_libs/gl/libGLESv2.so.2
  echo 'export LD_LIBRARY_PATH=$HOME/semface_libs/gl${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}' >> ~/semface/env-train.sh
  ```
- **If `import cv2` fails with `libGL.so.1`:** the server has no GUI libraries, and installing them needs sudo. Replace the package with its headless twin of the same version, so there is still exactly one OpenCV:
  ```bash
  V=$(uv pip show opencv-contrib-python | awk '/^Version/{print $2}')
  uv pip uninstall opencv-contrib-python && uv pip install "opencv-contrib-python-headless==$V"
  ```
- **Why 3.11, uv-managed (7 Dec):** the server's system Python 3.12 has no `Python.h`, so the rasterizer build failed with `fatal error: Python.h: No such file or directory`. uv's managed 3.11 ships its headers, is the laptop's version, and its torch wheels are already in the relay's cache.

## 6. GAGAvatar and its rasterizer, built for sm_75

```bash
cd ~/semface && mkdir -p third_party
git -c url."https://github.com/".insteadOf="git@github.com:" clone --recurse-submodules https://github.com/xg-chu/GAGAvatar.git third_party/GAGAvatar
git -c url."https://github.com/".insteadOf="git@github.com:" clone --recurse-submodules https://github.com/xg-chu/diff-gaussian-rasterization.git third_party/diff-gaussian-rasterization-32d
sed -i '1i #include <cstdint>' third_party/diff-gaussian-rasterization-32d/cuda_rasterizer/rasterizer_impl.h   # gcc 13 fix
nvcc --version; gcc --version
CC=gcc-12 CXX=g++-12 TORCH_CUDA_ARCH_LIST=7.5 uv pip install --no-build-isolation ./third_party/diff-gaussian-rasterization-32d   # nvcc 12.0 supports gcc <= 12; torch passes CC to nvcc as -ccbin
python -c "import diff_gaussian_rasterization_32d; print('rasterizer ok')"
```

If the build fails:

- **nvcc 12.x complains about gcc 13:** the command above already builds with gcc 12 (`CC=gcc-12 CXX=g++-12`). Delete `third_party/diff-gaussian-rasterization-32d/build` before a rebuild, so no half-built objects are reused.
- **nvcc is 13.x or missing:** install the CUDA 12.8 toolkit into your home directory, as in `setup/renderer.md` §3 ("nvcc note"), then rebuild.

`track_refs` itself needs only the tracker (pytorch3d + the assets in step 7). The rasterizer is for the renderer jobs (T1–T4).

## 7. Weights

These are the same `hf` commands as `setup/README.md` §6, plus the MediaPipe model. Your FLAME registration covers `FLAME_with_eye.pt`.

```bash
cd ~/semface
hf download xg-chu/GAGAvatar assets/GAGAvatar.pt assets/FLAME_with_eye.pt --local-dir third_party/GAGAvatar
hf download xg-chu/GAGAvatar_track track_resources.tar --local-dir third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track
tar -xf third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track/track_resources.tar -C third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track/assets \
  && rm third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track/track_resources.tar
mkdir -p weights/mediapipe
curl -L -o weights/mediapipe/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
uv cache clean
```

## 8. Copy the code from the laptop (PowerShell, on the laptop)

This is `setup/README.md` §7, with two more exclusions:

- **`06.12.2026`:** your own recording must never land in the shared `~/semface`.
- **`data`:** keeps any local data out.

```powershell
# Copy an explicit list (never "."): 06.12.2026 holds the personal recording and outputs/ holds renders of it,
# and the account is shared. (Windows tar matches an --exclude pattern anywhere in the path, so
# --exclude=data would also drop train/data/.)
tar --exclude=__pycache__ --exclude=.pytest_cache -czf "$env:TEMP\semface.tgz" -C "D:\FYP\New folder" semface train tools bench baselines tests setup docs README.md STATUS.md weights/arkit_to_flame/gagavatar_synth.npz
scp "$env:TEMP\semface.tgz" fyp-gpu:~/
ssh fyp-gpu "mkdir -p ~/semface && tar -xzf ~/semface.tgz -C ~/semface && rm ~/semface.tgz"
```

Then, back on the server, check the code:

```bash
source ~/semface/env-train.sh
python -m pytest -q tests/test_train_data_*.py           # expect 28 passed
```

Repeat step 8 whenever the code changes. Extracting the tarball leaves the venvs, `third_party/` and `~/semface_data` alone.

**For the refiner (T2), also copy its public inputs** (7 Dec). They are vetted: public faces only, neutral names, no local paths. Rebuild them on the laptop with `python -m train.refiner.export_tracked public --out outputs/refiner/tracked_public --holdout-out outputs/refiner/tracked_public_holdout`:
- `outputs/refiner/tracked_public/` (32 avatars) and `tracked_public_holdout/` (the 4 evaluation hold-outs);
- `outputs/refiner/server_seed/ckpt_last.pt`: v2's training checkpoint with its stored arguments removed (they held local paths);
- `outputs/refiner/server_seed/flame_codes.npz`: only the FLAME rows of `gagavatar_synth_pairs.npz` (that file also names the user's clip);
- `outputs/codes_public/{d11,d13,s18}.npz` (public clips' codes; never `outputs/codes/`, which holds the user's).

Add them to the tar list: `outputs/refiner/server_seed outputs/refiner/tracked_public outputs/refiner/tracked_public_holdout outputs/codes_public/d11.npz outputs/codes_public/d13.npz outputs/codes_public/s18.npz`.

## 9. Download HDTF

1. **ffmpeg (yt-dlp needs it to cut and merge).** If `command -v ffmpeg ffprobe` prints nothing, get a static build. It needs no sudo, and `env-train.sh` already puts `~/semface/bin` on the `PATH`.
   ```bash
   command -v ffmpeg ffprobe || ( mkdir -p ~/semface/bin ~/semface/tmp && cd ~/semface/tmp \
     && curl -LO https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz \
     && tar -xf ffmpeg-release-amd64-static.tar.xz && cp ffmpeg-*-amd64-static/ffmpeg ffmpeg-*-amd64-static/ffprobe ~/semface/bin/ \
     && cd ~/semface && rm -rf ~/semface/tmp )
   ffmpeg -version | head -1
   ```

2. **The annotations, and the baseline test identities.** `get_hdtf.py` picks the 15 + 10 baseline clips. Its `selection.json` is passed to `prepare --force-test`, so those people are never trained on.
   ```bash
   cd ~/semface
   git clone --depth 1 https://github.com/MRzzm/HDTF third_party/HDTF
   python baselines/datasets/get_hdtf.py --hdtf-dir third_party/HDTF/HDTF_dataset --out ~/semface_data/hdtf/baseline_sel
   ```

3a. **If HDTF is already on the drive** (a teammate's download in `/mnt/pasindu_drive/hdtf_raw`, files named `<video>_<n>.mp4`; ask them first): skip 3 and link it instead. Nothing is copied or changed; the links get the `<RD|WDA|WRA>_` names `prepare` needs. The step-12 cleanup then deletes only the links.
   ```bash
   python -m train.data.link_hdtf --src /mnt/pasindu_drive/hdtf_raw --hdtf-dir third_party/HDTF/HDTF_dataset --out ~/semface_data/hdtf/raw
   ```

3. **Every annotated clip.** `get_hdtf.py` only picks 12-second test clips. `train.data.hdtf_download` reuses its parser and lists every interval, at 720p by default:
   ```bash
   python -m train.data.hdtf_download --hdtf-dir third_party/HDTF/HDTF_dataset --out ~/semface_data/hdtf/raw --limit 3 --run   # trial: 3 clips
   ls -la ~/semface_data/hdtf/raw
   python -m train.data.hdtf_download --hdtf-dir third_party/HDTF/HDTF_dataset --out ~/semface_data/hdtf/raw --run --jobs 3 \
       2>&1 | tee -a ~/semface_data/hdtf/download.log
   ```

Notes on the download:

- It is resumable. Files that already exist are skipped, so re-run the same command after a stop.
- Failures are listed in `raw/failed.txt`. Some HDTF videos are gone from YouTube; that is expected.
- **If yt-dlp says it needs a JavaScript runtime or "Sign in to confirm you're not a bot":**
  - First update it: `uv pip install -U yt-dlp`.
  - For the JavaScript runtime, install deno without sudo (`curl -fsSL https://deno.land/install.sh | sh`) and re-run.
  - If YouTube blocks the server's IP, download on the laptop with the same command and `scp` the `raw/` folder across.

## 10. Prepare (CPU), then track the references (GPU)

**a. Dry run on the real files.** It processes 30 s of 3 clips into a temp folder, prints GB per hour per artifact and a time estimate, and deletes the samples.

```bash
source ~/semface/env-train.sh
python -m train.data.prepare --src ~/semface_data/hdtf/raw --out ~/semface_data/hdtf/prep --dry-run --sample-clips 3 --workers 38
```

**b. The full run.** Run it in tmux. `nice` keeps teammates' interactive work responsive.

```bash
nice -n 10 python -m train.data.prepare --src ~/semface_data/hdtf/raw --out ~/semface_data/hdtf/prep \
    --workers 38 --force-test ~/semface_data/hdtf/baseline_sel/selection.json
```

- **Fewer workers** if `uptime` shows teammates' load (step 1). MediaPipe uses one core per worker.
- **To stop:** press Ctrl-C, then run the same command again. Finished clips are skipped, and half-written files (`.tmp-*`) are cleaned up.
- **Skipped clips** (a face in fewer than 80 % of frames) are not retried; add `--retry-skipped` to retry them. Failed clips are always retried.
- **Two runs on one `--out` are refused** (`prepare.lock`).
- **At the end** it writes `manifest.jsonl` (one row per clip: paths, frames, fps, identity, split, face %, neutral vector, stats) and `splits.json` (identity → train/val/test).
- **Splits** are a seeded hash per identity, about 90/5/5. The baseline identities are always in test.

**c. GAGAvatar_track on the reference PNGs.** Pick a GPU with at least ~6 GB free. The plan puts data work on the RTX 5000; check its index in `nvidia-smi` (assumed 2 here).

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
CUDA_VISIBLE_DEVICES=2 python -m train.data.track_refs --manifest ~/semface_data/hdtf/prep/manifest.jsonl --gpu 0 \
    --limit 3 --preview ~/semface_data/hdtf/prep/track_preview.jpg          # trial: 3 clips
CUDA_VISIBLE_DEVICES=2 python -m train.data.track_refs --manifest ~/semface_data/hdtf/prep/manifest.jsonl --gpu 0 --batch 16 \
    2>&1 | tee -a ~/semface_data/hdtf/prep/track_refs.log
```

- **Check the trial on the laptop:** `scp fyp-gpu:~/semface_data/hdtf/prep/track_preview.jpg .` should show matted 512 head crops.
- **Output:** each clip gets `refs_tracked.npz`, the exact input of `GAGAvatarRenderer.build_from_tracked()`; read it with `train.data.records.load_tracked_refs`.
- **Resumable:** re-run the same command after a stop.
- **Low VRAM:** it refuses to start with less than 4 GB free (`--min-free-gb`). If a teammate's job is on that GPU, pick another or wait.
- **CUDA out of memory:** use `--batch 8`.

## 11. Progress and disk

```bash
tail -f ~/semface_data/hdtf/prep/prepare.log         # one line per clip, with ETA (Ctrl-C stops tail only)
python -m train.data.prepare --src ~/semface_data/hdtf/raw --out ~/semface_data/hdtf/prep --status   # ok / skipped / failed / pending, GB
grep -c . ~/semface_data/hdtf/prep/manifest.jsonl     # rows (after a run)
grep '"failed"' ~/semface_data/hdtf/prep/manifest.jsonl | python -c "import sys, json; [print(r['id'], r['reason']) for r in map(json.loads, sys.stdin)]"
du -sh ~/semface_data/hdtf/*; df -h ~
nvidia-smi                                            # during track_refs
```

## 12. Clean up the raw videos

Do this only after `--status` shows `"pending": 0` and you have looked at a few clips. To check a clip, copy one `crop512.mp4` and one `ref_0.png` to the laptop.

`--print-done` lists only the raw files whose clip finished (ok or skipped). Delete those, plus yt-dlp leftovers:

```bash
python -m train.data.prepare --src ~/semface_data/hdtf/raw --out ~/semface_data/hdtf/prep --print-done | wc -l
python -m train.data.prepare --src ~/semface_data/hdtf/raw --out ~/semface_data/hdtf/prep --print-done | xargs -d '\n' rm -v --
find ~/semface_data/hdtf/raw -name '*.part' -o -name '*.ytdl' | xargs -r rm -v
uv cache clean
du -sh ~/semface_data/hdtf/*; df -h ~
```

Keep `hdtf_all.json`, `failed.txt` and `download_all.sh`. They are tiny and let you re-download any clip later.

---

## Later: SMIRK teacher labels (documented now, not implemented)

SMIRK (Retsinas et al., CVPR 2024, `github.com/georgeretsinas/SMIRK`) predicts FLAME expression, jaw and eyelids per frame. It is the extra lip teacher for T3 (`docs/PLAN.md` §3).

**What it needs:**

- the **official FLAME 2020** model (`generic_model.pkl`), downloaded with your FLAME account (flame.is.tue.mpg.de);
- the SMIRK checkpoint;
- MediaPipe landmarks for the face crop. We already store these in each clip's `codes.npz`.

**Steps, when we implement it:**

1. Clone `third_party/SMIRK` and install its few extra packages into `.venv-train`. Check its requirements against the OpenCV rule first.
2. Download FLAME 2020 with your credentials. SMIRK's `quick_install.sh` does this.
   - Type the password at its `read -s` prompt.
   - Never put it in a command line, a script or `env-train.sh`: the account is shared, and `~/.bash_history` is readable by teammates.
   - Then run the same script's download of the SMIRK checkpoint.
3. **Known snag:** `generic_model.pkl` contains `chumpy` objects, and chumpy does not import on numpy ≥ 1.24 / Python 3.12. Convert the file once into a plain-numpy file with a small stub, and load that instead.
4. Run on each clip's `crop512.mp4`, on the RTX 5000: a small encoder, ~1–2 GB VRAM (est.).

**Outputs:**

- **Per clip:** `clips/<id>/smirk.npz`, holding per frame at 25 fps the expression (50), jaw (3), eyelids (2) and head pose (3), plus the clip's mean shape (300), all float16 (~10 MB/h).
- **Manifest:** a `smirk` entry in each row.

**Licence:** FLAME is non-commercial; this is a university project, so that is fine. Do not upload FLAME files to Kaggle.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ImportError: mediapipe is not installed` in `failed` rows | `source ~/semface/env-train.sh` (wrong venv) |
| `face_landmarker.task not found` | step 7, last two commands |
| `libGL.so.1` / `cv2` import error | step 5, headless swap |
| `libEGL` / `libGLESv2` missing when importing mediapipe | get them without sudo, as `setup/server.md` §5 does for libopus: `apt-get download libegl1 libgles2 libglvnd0`, `dpkg -x` each into `~/semface_libs`, then add `export LD_LIBRARY_PATH=$HOME/semface_libs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH` to `env-train.sh` |
| `another prepare (pid …) is using …` | a run is still going (`tmux attach -t data`); if not, delete `prep/prepare.lock` |
| Many clips `skipped` | normal for clips with cut-aways. Check reasons with the `grep '"failed"'` line in step 11, using `"skipped"` instead |
| `track_refs`: "only X GB free" | someone is on that GPU; choose another index in `CUDA_VISIBLE_DEVICES` |
| `GAGAvatar_track could not be imported` / pytorch3d errors | step 5 pytorch3d line; step 7 assets |
| Disk full | stop, step 12 for finished clips, `uv cache clean`, `du -sh ~/* \| sort -h` |
