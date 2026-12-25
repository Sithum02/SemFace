# Setup: start here

One ordered list for the laptop, merged from the other files in this folder: `app.md`, `tracker.md`, `renderer.md` and `baselines.md`. Those files keep the details, the explanations and the server steps.

Run everything yourself in **PowerShell**. The folder name has a space, so keep the quotes.

## 0. SSH key for the GPU server (once)

The group key must be private to you, or Windows SSH refuses it.

```powershell
Move-Item "D:\FYP\pasidu_220424B" "$env:USERPROFILE\.ssh\fyp_group_key"
icacls "$env:USERPROFILE\.ssh\fyp_group_key" /inheritance:r
icacls "$env:USERPROFILE\.ssh\fyp_group_key" /grant:r "$($env:USERNAME):(R)"
@"
Host fyp-gpu
    HostName 192.248.10.120
    User pasindu
    IdentityFile ~/.ssh/fyp_group_key
    IdentitiesOnly yes
"@ | Add-Content "$env:USERPROFILE\.ssh\config"
ssh fyp-gpu nvidia-smi
```

## 1. Repo and venv

```powershell
cd "D:\FYP\New folder"
git init
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip setuptools wheel ninja
$env:HF_HOME = "D:\FYP\hf_cache"      # keep model caches off C: (setx HF_HOME D:\FYP\hf_cache to make it permanent)
```

## 2. Packages (one venv for everything on the laptop)

```powershell
# PyTorch 2.8 + CUDA 12.8
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# tracker (also installs opencv-contrib-python, which provides cv2)
pip install "mediapipe==0.10.35"

# conference app
pip install "aiortc==1.15.0" "cryptography<51" "aiohttp==3.14.3" "PySide6==6.12.0" "sounddevice==0.5.6" "soxr==1.2.0" "PyOgg==0.6.14a1" "Pillow>=10"

# renderer (GAGAvatar render path + its reference tracker)
pip install --extra-index-url https://miropsota.github.io/torch_packages_builder "pytorch3d==0.7.8+5043d15pt2.8.0cu128"
pip install numpy scipy av tqdm rich lmdb pyyaml onnx onnx2torch "huggingface_hub[cli]" safetensors pytest scikit-image numba
pip install --no-deps face-alignment     # --no-deps: it would pull opencv-python and break cv2
pip install "transformers==4.57.3" omegaconf torchmetrics fvcore colored ipdb faiss-cpu   # GAGAvatar + its tracker import these

# baselines and metrics
pip install matplotlib lpips dists-pytorch cd-fvd yt-dlp
```

## 3. OpenCV check (important)

MediaPipe needs `opencv-contrib-python`. If anything also installed `opencv-python` or `opencv-python-headless`, `cv2` breaks. Check the list, and repair it if needed:

```powershell
pip list | Select-String opencv
# If more than opencv-contrib-python is listed:
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
pip install opencv-contrib-python
python -c "import cv2, mediapipe, torch; print(cv2.__version__, mediapipe.__version__, torch.cuda.is_available())"
```

## 4. Tracker model (3.6 MB)

```powershell
New-Item -ItemType Directory -Force weights\mediapipe
curl.exe -L -o weights\mediapipe\face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## 5. First checks (no neural renderer yet)

```powershell
python -m pytest -q tests --ignore-glob="tests/test_speech_*" --ignore-glob="tests/test_server_*"   # laptop tests (102 pass); speech/server tests run on the server
python tools\extract_code.py 0 --seconds 20 --show         # webcam → code; do the sign check in tracker.md §4
python -m semface.app.selftest --skip audio
```

To run a two-person call on this one laptop, follow `semface/app/README.md`. Use the stub renderer, and `--video` for the second person.

## 6. GAGAvatar renderer (the go/no-go numbers)

1. Register (free) at https://flame.is.tue.mpg.de and accept the FLAME licence.
2. Clone the two repos:
   ```powershell
   git -c url."https://github.com/".insteadOf="git@github.com:" clone --recurse-submodules https://github.com/xg-chu/GAGAvatar.git third_party\GAGAvatar
   git -c url."https://github.com/".insteadOf="git@github.com:" clone --recurse-submodules https://github.com/xg-chu/diff-gaussian-rasterization.git third_party\diff-gaussian-rasterization-32d
   ```
3. Build the rasterizer. Open **Start → "x64 Native Tools Command Prompt for VS 2019"** (a cmd window, not PowerShell):
   ```bat
   cd /d "D:\FYP\New folder"
   .venv\Scripts\activate.bat
   set DISTUTILS_USE_SDK=1
   set TORCH_CUDA_ARCH_LIST=8.6;8.9
   pip install --no-build-isolation third_party\diff-gaussian-rasterization-32d
   ```
4. Download the weights. Back in PowerShell, with the venv active:
   ```powershell
   hf download xg-chu/GAGAvatar assets/GAGAvatar.pt assets/FLAME_with_eye.pt --local-dir third_party\GAGAvatar
   hf download xg-chu/GAGAvatar_track track_resources.tar --local-dir third_party\GAGAvatar\gagavatar\libs\GAGAvatar_track
   tar -xf third_party\GAGAvatar\gagavatar\libs\GAGAvatar_track\track_resources.tar -C third_party\GAGAvatar\gagavatar\libs\GAGAvatar_track\assets
   Remove-Item third_party\GAGAvatar\gagavatar\libs\GAGAvatar_track\track_resources.tar
   git clone https://github.com/PeizhiYan/mediapipe-blendshapes-to-flame third_party\mediapipe-blendshapes-to-flame
   ```
5. Benchmark. These results decide the go/no-go:
   ```powershell
   python bench\bench_renderer.py --renderer gagavatar --ref D:\FYP\FOMM\img\s7.jpg --frames 300 --mp4
   python bench\bench_renderer.py --renderer gagavatar --ref D:\FYP\FOMM\img\s7.jpg --frames 300 --fp16 --mp4
   ```

## 7. Server

Follow `server.md`: uv, the venv, the speech models, then running the relay on port 8770. To copy the code across before the repo is on GitHub:

```powershell
# Copy an explicit list (never "."): 06.12.2026 holds the personal recording and outputs/ holds renders of it,
# and the account is shared. (Windows tar matches an --exclude pattern anywhere in the path, so
# --exclude=data would also drop train/data/.)
tar --exclude=__pycache__ --exclude=.pytest_cache -czf "$env:TEMP\semface.tgz" -C "D:\FYP\New folder" semface train tools bench baselines tests setup docs README.md STATUS.md weights/arkit_to_flame/gagavatar_synth.npz
scp "$env:TEMP\semface.tgz" fyp-gpu:~/
ssh fyp-gpu "mkdir -p ~/semface && tar -xzf ~/semface.tgz -C ~/semface && rm ~/semface.tgz"
```

Note: all teammates use the same `pasindu` account, so anything in `~/semface` is readable by them. Before using a GPU, check `nvidia-smi` and pick one that is free.
