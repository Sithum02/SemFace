# One-time Python setup for a plain SemFace checkout (git clone) on a Windows laptop with an NVIDIA GPU:
# the guest laptop of a call, or a job such as outputs\job_4060. It makes <checkout>\.venv with Python 3.11,
# PyTorch 2.8 (CUDA 12.8) and the pinned packages: about 3.5 GB of downloads the first time; rerunning is
# quick and safe. Unzip the add-on pack into the checkout first: GAGAvatar, its weights and the prebuilt
# Gaussian rasterizer are not in git (third_party\GAGAvatar, third_party\rasterizer).
#   powershell -ExecutionPolicy Bypass -File tools\setup_venv.ps1          (from the checkout folder)
#   ... -NoCall      skip the call packages (WebRTC, Qt, audio; about 400 MB)
param([string]$Repo = "", [switch]$NoCall)
# pip and nvidia-smi write warnings to stderr; failures are checked by exit code instead
$ErrorActionPreference = "Continue"
if (-not $Repo) {        # the checkout: the first folder above this script that holds semface\ (tools\ or outputs\job_4060\)
  $Repo = $PSScriptRoot
  while ($Repo -and -not (Test-Path (Join-Path $Repo "semface\__init__.py"))) { $Repo = Split-Path $Repo -Parent }
  if (-not $Repo) { throw "No SemFace checkout above ${PSScriptRoot}: pass -Repo <checkout folder>" }
}
$Repo = (Resolve-Path $Repo).Path
function Assert-Ok($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" } }

# the versions the 4060 kit was tested with (7 Dec); keep in step with the laptop's .venv
$core = @("numpy==2.4.6", "pillow==13.0.0", "av==17.1.0", "tqdm==4.70.1", "opencv-contrib-python==5.1.0.95",
          "mediapipe==0.10.35", "onnx==1.23.2", "onnx2torch==1.5.15")
$call = @("aiortc==1.15.0", "aioice==0.15.1", "aiohttp==3.14.3", "cryptography==51.0.1", "pyOpenSSL==26.5.1",
          "pylibsrtp==1.1.0", "PySide6==6.12.0", "sounddevice==0.5.6", "PyOgg==0.6.14a1", "soxr==1.2.0")

Write-Host "== GPU and driver (570 or newer is safest for CUDA 12.8) =="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if ($LASTEXITCODE -ne 0) { throw "nvidia-smi failed: is the NVIDIA driver installed?" }

$py = "$Repo\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
  Write-Host "== making $Repo\.venv with Python 3.11 =="
  if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw "The 'py' launcher is missing: install Python 3.11 with  winget install -e --id Python.Python.3.11  then open a new PowerShell and rerun"
  }
  py -3.11 -m venv "$Repo\.venv"
  Assert-Ok "Python 3.11 venv (install Python 3.11 with  winget install -e --id Python.Python.3.11)"
}
& $py -c "import sys; assert sys.version_info[:2] == (3, 11)" *> $null
if ($LASTEXITCODE -ne 0) { throw "$Repo\.venv is not Python 3.11 (the prebuilt rasterizer needs 3.11): rename or delete that .venv folder and rerun" }
# the pip of older Python 3.11 installers (22.x) cannot resolve PyTorch's CUDA index: update it first
& $py -m pip install --disable-pip-version-check --upgrade pip
Assert-Ok "pip update (is there internet?)"

& $py -c "import torch; assert torch.__version__.startswith('2.8.0') and torch.cuda.is_available()" *> $null
if ($LASTEXITCODE -ne 0) {
  Write-Host "== PyTorch 2.8 with CUDA 12.8 (about 3 GB) =="
  & $py -m pip install --disable-pip-version-check torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
  Assert-Ok "PyTorch install"
}
Write-Host "== packages =="
# torch is pinned again so that nothing (onnx2torch asks for torch) swaps the CUDA build for a newer CPU one
$keep = @("torch==2.8.0", "torchvision==0.23.0")
& $py -m pip install --disable-pip-version-check @keep @core
Assert-Ok "package install"
if (-not $NoCall) {
  & $py -m pip install --disable-pip-version-check @keep @call
  if ($LASTEXITCODE -ne 0) { Write-Warning "The call packages did not install: jobs still work, calls will not" }
}

$ras = "$Repo\third_party\rasterizer\diff_gaussian_rasterization_32d"
if (Test-Path $ras) {
  $site = & $py -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
  Copy-Item -Recurse -Force $ras $site -ErrorAction Stop
} else {
  Write-Warning "No prebuilt rasterizer at $ras (unzip the add-on pack into $Repo first)"
}
& $py -c "import torch, cv2, mediapipe, onnx2torch, diff_gaussian_rasterization_32d; print('torch', torch.__version__, '| CUDA ok:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
Assert-Ok "import check (if it says 'DLL load failed', run  winget install -e --id Microsoft.VCRedist.2015+.x64  and retry)"
Write-Host "Setup done: $py"
