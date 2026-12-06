# Renderer setup (stage 1: pretrained GAGAvatar, LAM as backup)

> **Laptop: use `setup/README.md` for the install order.** Do not install `opencv-python`. MediaPipe already provides `cv2` through `opencv-contrib-python`, and two OpenCV packages break each other. This file keeps the details and the server steps.

You run every command here yourself. Paths assume the repo is at `D:\FYP\New folder` on the laptop and at `~/semface` on the server. Checked on 6 Dec 2026 against GAGAvatar `main` (last commit 11 Nov 2026) and LAM `master` (last commit 10 Jun 2026).

**Recommendation: start with GAGAvatar.** It is quicker to get running on Windows:
- it needs **one** CUDA extension (the 32-channel Gaussian rasterizer);
- pytorch3d comes as a **prebuilt wheel**, and the render path does not even need it (`semface/render/_p3d_shim.py`);
- it has a clean runtime API.

LAM needs four CUDA extensions, a Cython build, old pinned packages and a 2.4 GB checkpoint. Its upstream Windows guide wants Python 3.10, CUDA 11.8 and VS 2019, and its Windows one-click zip contains PyArmor-obfuscated code (LAM issue #104), so **do not use that zip**. Set LAM up on the server first, if at all.

Checked on this laptop: VS 2019 Build Tools 16.11 (MSVC 19.29), CUDA 12.8 and torch 2.8.0+cu128 compile a torch CUDA extension correctly (a test build took 34 s). torch 2.8 cu128 wheels include sm_75 and sm_86.

---

## 1. What each model needs (research notes)

| | **GAGAvatar** (NeurIPS'24) | **LAM** (SIGGRAPH'25) |
|---|---|---|
| Code licence | MIT. The tracker (GAGAvatar_track) is **CC BY-NC 4.0**. The rasterizer is under the Inria non-commercial licence | Apache-2.0 code. The weights are **CC BY-NC 4.0** (`LICENSE_WEIGHT`, Jun 2026) |
| Upstream env | Python 3.12, torch 2.4.1 cu121, pytorch3d 0.7.8 (conda). Requires Python ≥ 3.11. Works on 3.11 | Python 3.10, torch 2.3.0 cu121/cu118, xformers 0.0.26, numpy 1.23, tensorflow 2.12, jaxlib, gradio 3.44 |
| CUDA extensions | `diff_gaussian_rasterization_32d` (fork of the 3DGS rasterizer with 32-channel features). pytorch3d only for the tracker | pytorch3d, `diff-gaussian-rasterization` (ashawkey fork, returns depth and alpha), nvdiffrast (ShenhanQian `backface-culling` branch, for the tracker), simple-knn, FaceBoxesV2 Cython NMS |
| Windows | Rasterizer: standard 3DGS code, builds with MSVC. pytorch3d: prebuilt wheel | Possible (feat/windows branch) but painful. Upstream says use VS 2019, not 2022 |
| sm_75 (server) | Fine. fp32 or fp16 only; no bf16 or FlashAttention needed. Ubuntu 24.04 gcc 13 needs `#include <cstdint>` in the rasterizer (patch below) | Fine for inference. The config's `mixed_precision: bf16` is for training only |
| Weights (HF) | `xg-chu/GAGAvatar`: `assets/GAGAvatar.pt` 747 MB, `assets/FLAME_with_eye.pt` 27 MB. `xg-chu/GAGAvatar_track`: `track_resources.tar` 1.1 GB. DINOv2 code comes via torch.hub (our adapter skips the separate weight download, because the checkpoint already contains DINOv2) | `3DAIGC/LAM-20K`: `model.safetensors` 2.36 GB. `3DAIGC/LAM-assets`: `LAM_assets.tar` 297 MB + `thirdparty_models.tar` 969 MB (`LAM_human_model.tar` 123 MB if FLAME files are missing) |
| FLAME | `FLAME_with_eye.pt`, FLAME 2020-based (via EMICA). Academic licence; **register at flame.is.tue.mpg.de first** (the HF file is a redistribution gated on that) | `flame2023.pkl` (FLAME 2023, academic licence) + the LAM masks/landmark files, inside LAM_assets |
| Reference preprocessing | **GAGAvatar_track** on the source image: VGGHead box → crop to 512 → StyleMatte matting to black → EMICA (MICA + DECA) FLAME codes → 300 Adam steps fitting the camera and eyes to the landmarks. A few seconds per image once warm; the **first** call takes about 44 s on a V100 (JIT; GAGAvatar issue #17) | **FlameTrackingSingleImage** (VHAP): VGGHead crop, StyleMatte, FaceBoxes + STAR 68 landmarks, then multi-stage landmark fitting with nvdiffrast (300+300+… steps), then a NeRF-style export. Slower; seconds to tens of seconds (unverified). Then the encoder pass (paper: 1.4 s on A100) |
| Per-frame input | FLAME expression **100**, jaw **3** (axis-angle), eyes **6**. Head rotation **3** goes into the camera (`transform_emoca_to_p3d`); translation and focal come from the tracked reference (focal 12, 3×4 camera). No neck or eyelid input | FLAME 2023: expr **100**, rotation **3**, neck **3**, jaw **3**, eyes **6**, translation **3**, plus camera c2w 4×4 and intrinsics. No eyelid input |
| Output | 512×512 RGB after the StyleUNet refiner, black background, **no alpha** | 512×512 RGB plus **alpha** (`comp_mask`) and depth, white background by default. No neural refiner |
| Reported speed | 67 FPS A100, 58 FPS RTX 3090 (refiner included) | 281 FPS A100 (paper), 232 FPS RTX 3090 |
| Entry points | `gagavatar/runtime.py`: `GAGAvatarRuntime`, `build_points_planes`, `transform_emoca_to_p3d`. `gagavatar/models/GAGAvatar/models.py`: `GAGAvatar.forward_gaussians` / `.forward_expression` / `.upsampler`. `gagavatar/libs/flame_model`: `FLAMEModel`. `gagavatar/libs/utils_renderer.py`: `render_gaussian`. Tracker: `gagavatar/libs/GAGAvatar_track/engines`: `CoreEngine.track_image` | `lam/models/modeling_lam.py`: `ModelLAM.infer_single_view`. Its first half is `forward_latent_points` + `renderer.forward_gs` (once); the second is `renderer.forward_animate_gs` (per frame). `lam/runners/infer/head_utils.py`: `preprocess_image`, `prepare_motion_seqs`. Tracker: `tools/flame_tracking_single_image.py`: `FlameTrackingSingleImage.preprocess/optimize/export` |

**FLAME 2023 Open (CC-BY-4.0, Nov 2025)** is licence-compatible with anything we do. However, it is **not a drop-in** for either pretrained renderer:
- its expression parameters differ from FLAME 2023 (MPI publishes a converter, `Suraj-Bhor/flame_to_flame_open_converter`);
- GAGAvatar is built on FLAME 2020 codes.

For a non-commercial university project, the free academic FLAME licence (registration) is fine. Our own ArkitToFlame mapping could target FLAME 2023 Open later.

**How LAM is driven by ARKit (OpenAvatarChat):**
- `LAM_Audio2Expression` outputs **52 ARKit blendshapes at 30 fps**, in **alphabetical order** (`arkit_face_channels.txt`), not Apple order. Map them by name into `channels.py`.
- The avatar zip holds `skin.glb`: a FLAME-topology mesh with 52 ARKit morph targets.
- It also holds `offset.ply`: the canonical Gaussians.
- The browser (WebGL, LAM_WebRender) rasterizes these. **No FLAME expression mapping is involved.**
- That is a possible later path for us: deform LAM's Gaussians with the ARKit morph targets directly.

---

## 2. Laptop (Windows 11, RTX 2050, CUDA 12.8): GAGAvatar

Do this in **PowerShell**, in the repo folder. Keep the big caches off C:.

```powershell
cd "D:\FYP\New folder"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel ninja

# caches for this shell (or set them permanently with setx)
$env:HF_HOME = "D:\hf_cache"
$env:TORCH_HOME = "D:\FYP\New folder\checkpoints\torch_hub"

# PyTorch 2.8 with CUDA 12.8 (includes sm_75/sm_86/sm_89 kernels)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

# pytorch3d prebuilt for torch 2.8.0 + cu128 + Python 3.11 (Windows and Linux)
pip install --extra-index-url https://miropsota.github.io/torch_packages_builder pytorch3d==0.7.8+5043d15pt2.8.0cu128

# GAGAvatar render path + tracker dependencies + tools we use
pip install numpy pillow av scipy tqdm rich lmdb pyyaml opencv-python face-alignment onnx onnx2torch "huggingface_hub[cli]" safetensors pytest
```

Clone the code. The submodule URL is SSH, so rewrite it to HTTPS for this clone:

```powershell
git -c url."https://github.com/".insteadOf="git@github.com:" clone --recurse-submodules https://github.com/xg-chu/GAGAvatar.git third_party\GAGAvatar
git -c url."https://github.com/".insteadOf="git@github.com:" clone --recurse-submodules https://github.com/xg-chu/diff-gaussian-rasterization.git third_party\diff-gaussian-rasterization-32d
```

**Build the rasterizer.** It needs the MSVC environment. Open **Start → "x64 Native Tools Command Prompt for VS 2019"** (a `cmd` window). Alternatively, in plain `cmd` run `"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"` first. Then:

```bat
cd /d "D:\FYP\New folder"
.venv\Scripts\activate.bat
set DISTUTILS_USE_SDK=1
set TORCH_CUDA_ARCH_LIST=8.6
pip install --no-build-isolation third_party\diff-gaussian-rasterization-32d
```

Notes on the build:
- On the **RTX 4060 laptop** use `set TORCH_CUDA_ARCH_LIST=8.9`. To build one wheel for both laptops, use `8.6;8.9`.
- If it fails with `C2872 'std': ambiguous symbol` in `compiled_autograd.h`: that was a torch ≤ 2.7 header bug. torch 2.8 already uses `::std::`, so check that you really have torch 2.8.

**Assets.** First register (free) at https://flame.is.tue.mpg.de and accept the FLAME licence. Then, back in PowerShell with the venv active:

```powershell
hf download xg-chu/GAGAvatar assets/GAGAvatar.pt assets/FLAME_with_eye.pt --local-dir third_party\GAGAvatar
hf download xg-chu/GAGAvatar_track track_resources.tar --local-dir third_party\GAGAvatar\gagavatar\libs\GAGAvatar_track
tar -xf third_party\GAGAvatar\gagavatar\libs\GAGAvatar_track\track_resources.tar -C third_party\GAGAvatar\gagavatar\libs\GAGAvatar_track\assets
Remove-Item third_party\GAGAvatar\gagavatar\libs\GAGAvatar_track\track_resources.tar
```

The first run also downloads two small things:
- the DINOv2 hub code, into `TORCH_HOME`;
- the face-alignment FAN weights, into the torch cache.

Check, then benchmark:

```powershell
python -c "import torch, pytorch3d, diff_gaussian_rasterization_32d; print(torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
python -m pytest tests -k render -q
python bench\bench_renderer.py --renderer gagavatar --ref D:\FYP\FOMM\img\s7.jpg --frames 300 --mp4
python bench\bench_renderer.py --renderer gagavatar --ref D:\FYP\FOMM\img\s7.jpg --frames 300 --fp16 --mp4
python bench\bench_renderer.py --renderer gagavatar --ref D:\FYP\FOMM\img\s7.jpg --frames 300 --fp16 --drive code
```

Results go to `outputs\bench\*.json`, with an mp4 and a first-frame PNG. Tracking results are cached in `outputs\cache\gagavatar_track.pt`, so the second build of the same photo skips tracking.

**If the tracker will not run on Windows:** track once elsewhere and pass the result with `--tracked file.pt`. In code, use `GAGAvatarRenderer.build_from_tracked(dict)`. The render path alone needs only the rasterizer.

---

## 3. Server (aberdeen: Ubuntu 24.04, 3× Turing sm_75, ~134 GB free, shared)

The repo goes in `~/semface`, which holds a copy of `D:\FYP\New folder`, e.g. made with `scp -r` or `git clone` of your repo. Keep caches inside it so you can see and clean what you use.

```bash
df -h ~                                   # check free space first
nvidia-smi                                # pick a free GPU, e.g. export CUDA_VISIBLE_DEVICES=1
nvcc --version; gcc --version             # see the note below

curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env

cd ~/semface
export UV_CACHE_DIR=~/semface/.cache/uv HF_HOME=~/semface/.cache/hf TORCH_HOME=~/semface/checkpoints/torch_hub
uv python install 3.11
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install setuptools wheel ninja
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.get_arch_list(), torch.cuda.get_device_name(0))"   # must list sm_75
uv pip install --extra-index-url https://miropsota.github.io/torch_packages_builder "pytorch3d==0.7.8+5043d15pt2.8.0cu128"
uv pip install numpy pillow av scipy tqdm rich lmdb pyyaml opencv-python-headless face-alignment onnx onnx2torch "huggingface_hub[cli]" safetensors pytest

git -c url."https://github.com/".insteadOf="git@github.com:" clone --recurse-submodules https://github.com/xg-chu/GAGAvatar.git third_party/GAGAvatar
git -c url."https://github.com/".insteadOf="git@github.com:" clone --recurse-submodules https://github.com/xg-chu/diff-gaussian-rasterization.git third_party/diff-gaussian-rasterization-32d
sed -i '1i #include <cstdint>' third_party/diff-gaussian-rasterization-32d/cuda_rasterizer/rasterizer_impl.h   # gcc 13 fix
TORCH_CUDA_ARCH_LIST=7.5 uv pip install --no-build-isolation ./third_party/diff-gaussian-rasterization-32d
```

**nvcc note.** torch cu128 builds extensions with a CUDA **12.x** nvcc.
- If `nvcc --version` says 12.x and the build complains about gcc 13, set `export NVCC_APPEND_FLAGS=-allow-unsupported-compiler` and rerun. Or, if `gcc-12` exists, use `CC=gcc-12 CXX=g++-12`.
- If it says **13.x**, torch refuses it. In that case install the CUDA 12.8 toolkit into your home directory (no sudo; about 8 GB during install, which you can delete later):
  ```bash
  wget https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/cuda_12.8.1_570.124.06_linux.run
  sh cuda_12.8.1_570.124.06_linux.run --silent --toolkit --toolkitpath=$HOME/cuda-12.8 --override
  rm cuda_12.8.1_570.124.06_linux.run
  export CUDA_HOME=$HOME/cuda-12.8 PATH=$HOME/cuda-12.8/bin:$PATH
  ```
  If that URL has moved, the file is listed at developer.nvidia.com/cuda-12-8-1-download-archive.

**Checkpoints on the small disk.**
- Download each file **once** with `--local-dir` straight into `third_party/...` (recent `hf` does not keep a second copy in the HF cache).
- Delete the tars after extracting.
- Run `uv cache clean` after installing.
- Budget: GAGAvatar about 1.9 GB of assets. LAM, if you add it, about 3.6 GB. Each venv takes about 6 GB.

```bash
hf download xg-chu/GAGAvatar assets/GAGAvatar.pt assets/FLAME_with_eye.pt --local-dir third_party/GAGAvatar
hf download xg-chu/GAGAvatar_track track_resources.tar --local-dir third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track
tar -xf third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track/track_resources.tar -C third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track/assets && rm third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track/track_resources.tar
uv cache clean
python bench/bench_renderer.py --renderer gagavatar --ref <a face photo> --frames 300 --fp16 --mp4
```

---

## 4. Speed options to try later (also printed into every bench JSON)

- **`--fp16`:** autocast for the StyleUNet refiner (Turing and Ampere have fp16 tensor cores; there is no bf16 on sm_75).
- **channels_last** for the refiner: `channels_last=True` in `GAGAvatarConfig`.
- **torch.compile** on the refiner (`--compile`): needs Triton (Linux; on Windows `pip install triton-windows`).
- **CUDA graphs:** the per-frame path has static shapes.
- **TensorRT:** export the refiner to ONNX (input 1×32×512×512) and build an fp16 engine. The rasterizer stays a CUDA op.
- **Skip the host copy:** `render_flame_tensor()` returns the frame on the GPU.

My guess for the RTX 2050 (unverified): about 1/6 of an RTX 3090, so roughly 10 fps in fp32 and more with fp16. The RTX 4060 Laptop is the one that matters for the 20 fps go/no-go.

---

## 5. LAM (backup): server only, separate venv

LAM pins old packages, so keep it apart from the main venv. It also calls `split('/')` on paths, which breaks on Windows.

```bash
cd ~/semface && source ~/.local/bin/env
export UV_CACHE_DIR=~/semface/.cache/uv HF_HOME=~/semface/.cache/hf
uv venv --python 3.10 .venv-lam && source .venv-lam/bin/activate
uv pip install setuptools wheel ninja Cython
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --extra-index-url https://miropsota.github.io/torch_packages_builder "pytorch3d==0.7.8+5043d15pt2.8.0cu128" "simple_knn==0.0.1+86710c2pt2.8.0cu128"
uv pip install "numpy<2" omegaconf safetensors einops jaxtyping typeguard diffusers "transformers<4.46" trimesh plyfile opencv-python-headless scikit-image loguru tyro accelerate moviepy==1.0.3 rembg onnxruntime "huggingface_hub[cli]" pillow av
uv pip install pip && uv pip install --no-build-isolation chumpy     # its old setup.py imports pip
git clone https://github.com/aigc3d/LAM.git third_party/LAM
export TORCH_CUDA_ARCH_LIST=7.5
uv pip install --no-build-isolation git+https://github.com/ashawkey/diff-gaussian-rasterization/
uv pip install --no-build-isolation "nvdiffrast@git+https://github.com/ShenhanQian/nvdiffrast@backface-culling"
cd third_party/LAM/external/landmark_detection/FaceBoxesV2/utils && sh make.sh && cd ~/semface
cd third_party/LAM
hf download 3DAIGC/LAM-assets LAM_assets.tar thirdparty_models.tar --local-dir ./tmp
tar -xf ./tmp/LAM_assets.tar && tar -xf ./tmp/thirdparty_models.tar && rm -r ./tmp
hf download 3DAIGC/LAM-20K --local-dir ./model_zoo/lam_models/releases/lam/lam-20k/step_045500/
ls model_zoo/human_parametric_models/flame_assets/flame/flame2023.pkl   # if missing: also fetch LAM_human_model.tar
cd ~/semface
python bench/bench_renderer.py --renderer lam --ref <a face photo> --frames 300 --mp4
```

LAM risks:
- `chumpy` (needed to unpickle FLAME `.pkl` files) is unmaintained and may fail on new Python/numpy. Python 3.10 with `numpy<2` is the safest combination.
- The upstream tracker and app import tensorflow/`fdlite` only for iris detection, which our adapter turns off (`detect_iris_landmarks=False`).
- On the 4 GB RTX 2050, building the avatar runs DINOv2-L plus a 10-layer transformer from a 2.4 GB checkpoint. Use `fp16=True`. The adapter moves the encoder to the CPU after build.
