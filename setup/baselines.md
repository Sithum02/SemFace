# Setup: conventional-codec baselines (`baselines/`)

> **Laptop: use `setup/README.md` for the install order.** Do not install `opencv-python`. MediaPipe already provides `cv2` through `opencv-contrib-python`, and two OpenCV packages break each other. This file keeps the details and the server steps.

Run these yourself. Paths assume the repo root is the current folder
(`D:\FYP\New folder` on the laptop; quote it, the name has a space).

## What is needed

| Need | Used for | Notes |
|---|---|---|
| ffmpeg ≥ 7.1 with libx264, libx265, libsvtav1, libaom, **libvvenc** and the native **vvc decoder** | encoding + decoding | the laptop's gyan.dev build already has all of them (libvvenc 1.15, SVT-AV1 4.2) |
| numpy, scipy | everything, BD-rate | |
| torch + torchvision | SSIM on GPU, LPIPS, DISTS | lpips and DISTS import torchvision; DISTS downloads VGG16 weights (~530 MB) on first use, LPIPS downloads AlexNet (~230 MB) |
| matplotlib | RD plots | |
| opencv-python(-headless) | face detection in `prepare_clips.py` | without it the crop falls back to the image centre (or use `--box` / HDTF boxes) |
| lpips, dists-pytorch | LPIPS, DISTS | |
| cd-fvd | FVD | downloads the I3D (or VideoMAE) weights on first use |
| insightface + onnxruntime(-gpu) | ArcFace CSIM | downloads `buffalo_l` (~280 MB) to `~/.insightface` on first use; on Windows it needs the MSVC build tools to install, so run CSIM on the server if that fails |
| yt-dlp | HDTF download | |
| VVenC CLI / VTM (optional) | cross-checks `vvc_cli`, `vtm` | not needed: ffmpeg's libvvenc is the default VVC path |

## Laptop (Windows, PowerShell)

```powershell
cd "D:\FYP\New folder"
# 1. ffmpeg: point the scripts at the existing build (add this line to your PowerShell profile to keep it)
$env:FFMPEG = "C:\Users\Sithum\Downloads\ffmpeg-2026-08-06-git-95c43d7df7-full_build\ffmpeg-2026-08-06-git-95c43d7df7-full_build\bin\ffmpeg.exe"
& $env:FFMPEG -hide_banner -encoders | Select-String "libx264|libx265|libsvtav1|libaom-av1|libvvenc"

# 2. Python env (skip the venv lines if the project already has one; Python 3.11)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy scipy matplotlib pillow opencv-python lpips dists-pytorch cd-fvd yt-dlp
# optional (identity similarity); needs "Microsoft C++ Build Tools" if no wheel is found
python -m pip install onnxruntime-gpu insightface

# 3. check
python -m baselines.bdrate --selftest
python -m baselines.run_all --inputs "D:\FYP\Sithum\vendor\LivePortrait\assets\examples\driving\d13.mp4" --out outputs/baselines/smoke --quick
```

## Server (Ubuntu 24.04, Python 3.12, uv)

```bash
cd ~/semface            # the repo root on the server

# 1. ffmpeg: Ubuntu's apt ffmpeg (6.1) has no libvvenc and no VVC decoder -> use a static build
mkdir -p ~/tools && cd ~/tools
wget https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz
tar xf ffmpeg-master-latest-linux64-gpl.tar.xz
export FFMPEG=~/tools/ffmpeg-master-latest-linux64-gpl/bin/ffmpeg      # add to ~/.bashrc
$FFMPEG -hide_banner -encoders | grep -E "libx264|libx265|libsvtav1|libaom-av1|libvvenc"
$FFMPEG -hide_banner -decoders | grep -w vvc
cd ~/semface

# 2. Python env
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy scipy matplotlib pillow opencv-python-headless lpips dists-pytorch cd-fvd yt-dlp
uv pip install onnxruntime-gpu insightface      # needs build-essential and python3.12-dev for insightface
python -c "import onnxruntime as o; print(o.get_available_providers())"   # expect CUDAExecutionProvider

# 3. check
python -m baselines.bdrate --selftest
```

If the BtbN build ever lacks libvvenc, build VVenC (below) and use the `vvc_cli`
codec, or build ffmpeg with `--enable-libvvenc`.

### Optional: VVenC command-line encoder (for `--codecs vvc_cli`)

```bash
sudo apt install -y build-essential cmake git
git clone --depth 1 https://github.com/fraunhoferhhi/vvenc.git ~/src/vvenc
cd ~/src/vvenc
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVVENC_INSTALL_FULLFEATURE_APP=ON -DCMAKE_INSTALL_PREFIX=$HOME/.local
cmake --build build -j 32
cmake --install build
export VVENC_APP=$HOME/.local/bin/vvencFFapp                                  # add to ~/.bashrc
export VVENC_LOWDELAY_CFG=$HOME/src/vvenc/cfg/experimental/lowdelay_medium.cfg
$VVENC_APP --help | head -3
```

(If `vvencFFapp` is not in `~/.local/bin`, find it with `find ~/src/vvenc -name vvencFFapp -type f`.)

### Optional: VTM, the JVET reference anchor (for `--codecs vtm`; slow)

```bash
git clone https://vcgit.hhi.fraunhofer.de/jvet/VVCSoftware_VTM.git ~/src/VTM
cd ~/src/VTM && git checkout VTM-22.2
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 32
export VTM_ENCODER=$(find ~/src/VTM/bin -name "EncoderApp*" -type f | head -1)
export VTM_LOWDELAY_CFG=~/src/VTM/cfg/encoder_lowdelay_vtm.cfg
```

## HDTF test clips

See `baselines/datasets/README.md` (annotation clone, `get_hdtf.py`, yt-dlp script).

## Full run on the server

```bash
source .venv/bin/activate
python -m baselines.run_all --inputs data/hdtf/raw --boxes-json data/hdtf/boxes.json \
    --out outputs/baselines/hdtf_v1 --jobs 32 --fvd 2>&1 | tee outputs/baselines/hdtf_v1.log
# faster but ~8 % weaker VVC anchor: VVENC_PRESET=medium python -m baselines.run_all ...
```

Rough cost: 15 clips x 2 sizes x 5 codecs x 6 points = 900 encodes. VVenC
`slower` runs ~1–2.5 fps per single-thread job at 256² on the laptop (about 4x
slower at 512²): roughly 20 CPU-hours for the 180 VVC encodes, i.e. ~1 h on
32 parallel jobs; the other codecs are much faster. Metrics (LPIPS/DISTS/CSIM on
the GPU) take about 1–2 h more.

## Note for git

The repo's `.gitignore` has `datasets/`, which also hides `baselines/datasets/`
(our README and `get_hdtf.py`). Add this line **after** it so they are tracked:

```
!baselines/datasets/
```
