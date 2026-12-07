"""Build a portable benchmark kit for another Windows laptop (the RTX 4060).

    python tools/make_4060_kit.py                 # -> outputs/kit_4060/  (+ --zip for one .zip)

The other laptop then needs only Python 3.11 and an internet connection for
pip (about 3 GB of torch). Nothing is compiled there:
* our compiled Gaussian rasterizer is copied (built for sm_86 + sm_89);
* GAGAvatar's tracker (1 GB, many extra packages) is not needed, because each
  reference ships with its tracking result (refs/*_tracked.pt);
* the DINOv2 hub code is bundled (torch_home/), so torch.hub works offline.

Only the public test faces (s7, s42) go in the kit, never the user's own face.
Re-run it after the fast-refiner work changes bench/ or weights/refiner/.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REFS = {"s7": Path(r"D:\FYP\FOMM\img\s7.jpg"), "s42": Path(r"D:\FYP\FOMM\img\s42.jpg")}
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".pytest_cache")

# pinned to the versions the laptop runs (torch from the cu128 index)
REQUIREMENTS = """\
numpy==2.4.6
pillow==13.0.0
av==17.1.0
tqdm==4.70.1
"""

SETUP_PS1 = r"""# SemFace 4060 kit: one-time setup. Run in PowerShell from the kit folder:
#   powershell -ExecutionPolicy Bypass -File .\setup_4060.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Assert-Ok($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" } }

Write-Host "== GPU and driver (a recent driver, 570 or newer, is safest for CUDA 12.8) =="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
Assert-Ok "nvidia-smi (is the NVIDIA driver installed?)"

Write-Host "== Python 3.11 =="
if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
  throw "The 'py' launcher is missing: install Python 3.11 with  winget install -e --id Python.Python.3.11  then open a new PowerShell and rerun"
}
py -3.11 --version
Assert-Ok "Python 3.11 (install it with  winget install -e --id Python.Python.3.11)"

if (-not (Test-Path .venv)) { py -3.11 -m venv .venv; Assert-Ok "venv" }
$py = ".\.venv\Scripts\python.exe"
if (Test-Path wheelhouse) {
  Write-Host "== installing from the kit's wheelhouse folder (offline) =="
  & $py -m pip install --no-index --find-links wheelhouse torch==2.8.0 torchvision==0.23.0 -r requirements_4060.txt
  Assert-Ok "offline install"
} else {
  Write-Host "== downloading packages (about 3 GB) =="
  & $py -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
  Assert-Ok "torch install"
  & $py -m pip install -r requirements_4060.txt;                       Assert-Ok "package install"
}

Write-Host "== copy the prebuilt Gaussian rasterizer into the venv =="
Copy-Item -Recurse -Force site_extras\diff_gaussian_rasterization_32d .venv\Lib\site-packages\

& $py -c "import torch, diff_gaussian_rasterization_32d; print('torch', torch.__version__, '| CUDA ok:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
Assert-Ok "import check (if it says 'DLL load failed', run  winget install -e --id Microsoft.VCRedist.2015+.x64  and retry)"
Write-Host "Setup done. Now run:  powershell -ExecutionPolicy Bypass -File .\run_4060.ps1"
"""

RUN_PS1 = r"""# SemFace 4060 kit: benchmarks. Plug the laptop in and set Windows power mode to "Best performance" first.
#   powershell -ExecutionPolicy Bypass -File .\run_4060.ps1
# (-Python <python.exe> -Results <folder> -Frames 20: a quick rehearsal with another environment)
param([string]$Python = "", [string]$Results = "", [int]$Frames = 300)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$env:TORCH_HOME = "$PSScriptRoot\torch_home"      # bundled DINOv2 hub code, no download
$env:PYTHONWARNINGS = "ignore"
$py = if ($Python) { $Python } else { "$PSScriptRoot\.venv\Scripts\python.exe" }
$res = if ($Results) { $Results } else { "$PSScriptRoot\results" }
New-Item -ItemType Directory -Force $res | Out-Null

nvidia-smi -q -d POWER,CLOCK,PERFORMANCE > "$res\nvidia_smi.txt"
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.graphics --format=csv > "$res\gpu.csv"
Get-CimInstance Win32_Processor | Select-Object Name | Out-File "$res\cpu.txt"

Set-Location repo
foreach ($ref in "s7", "s42") {
  foreach ($prec in "fp32", "fp16") {
    $flag = @(); if ($prec -eq "fp16") { $flag = @("--fp16") }
    Write-Host "== GAGAvatar teacher, $ref, $prec =="
    & $py bench\bench_renderer.py --renderer gagavatar --ref "..\refs\$ref.jpg" --tracked "..\refs\${ref}_tracked.pt" --frames $Frames @flag --out "$res\teacher_${ref}_$prec.json" 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append "$res\log.txt"
  }
}
# the fast refiner (student) architecture, if this kit includes it
if (Test-Path weights\refiner\student_random.pt) {
  Write-Host "== GAGAvatar + student refiner (untrained weights: speed only) =="
  & $py bench\bench_renderer.py --renderer gagavatar --ref ..\refs\s7.jpg --tracked ..\refs\s7_tracked.pt --frames $Frames --fp16 --refiner-ckpt weights\refiner\student_random.pt --out "$res\student_s7_fp16.json" 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append "$res\log.txt"
  Write-Host "== same, refiner as a CUDA graph =="
  & $py bench\bench_renderer.py --renderer gagavatar --ref ..\refs\s7.jpg --tracked ..\refs\s7_tracked.pt --frames $Frames --fp16 --refiner-ckpt weights\refiner\student_random.pt --refiner-cuda-graph --out "$res\student_s7_fp16_graph.json" 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append "$res\log.txt"
}
if (Test-Path weights\refiner\student_base.pt) {
  Write-Host "== TRAINED fast refiner, s42, fp16 (+ an mp4 to judge quality) =="
  & $py bench\bench_renderer.py --renderer gagavatar --ref ..\refs\s42.jpg --tracked ..\refs\s42_tracked.pt --frames $Frames --fp16 --refiner-ckpt weights\refiner\student_base.pt --mp4 --out "$res\trained_s42_fp16.json" 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append "$res\log.txt"
}
if (Test-Path bench\bench_refiner_candidates.py) {
  Write-Host "== refiner candidates (random weights) =="
  & $py bench\bench_refiner_candidates.py --with-teacher --cuda-graph --out "$res\refiner_candidates.json" 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append "$res\log.txt"
}
Set-Location $PSScriptRoot
Write-Host "== summary =="
& $py summary_4060.py $res
Write-Host "Done. Bring back the whole 'results' folder (copy it to a USB stick or send it to yourself)."
"""

SUMMARY_PY = r'''"""Print the kit's results as one table (run by run_4060.ps1; also writes results/summary.txt)."""
import json, sys
from pathlib import Path

res = Path(sys.argv[1])
lines = []
for p in sorted(res.glob("*.json")):
    d = json.loads(p.read_text())
    if "render_ms" in d:
        rm = d["render_ms"]
        lines.append(f"{p.stem:<26} {rm['mean']:7.1f} ms mean  {rm['p95']:7.1f} ms p95  "
                     f"{d['fps_mean']:6.1f} fps  peak VRAM {d['vram_mb'].get('peak_render', 0)} MB")
    elif "results" in d:
        lines.append(f"{p.stem}: refiner alone, {d['gpu']['name']}")
        for r in d["results"]:
            ms = "  ".join(f"{k} {v['mean']:.1f} ms" for k, v in r["ms"].items())
            lines.append(f"    {r['name']:<12} {r['params_M']:7.2f} M  {ms}")
text = "\n".join(lines) or "no results yet"
print(text)
(res / "summary.txt").write_text(text + "\n")
'''

README = """# SemFace benchmark kit for the RTX 4060 laptop

1. Copy this whole folder to the laptop (for example to `C:\\semface_kit`).
2. Plug the laptop in and set the Windows power mode to **Best performance**.
3. In PowerShell, inside the folder:
   ```
   powershell -ExecutionPolicy Bypass -File .\\setup_4060.ps1
   powershell -ExecutionPolicy Bypass -File .\\run_4060.ps1
   ```
   - Setup downloads about 3 GB (PyTorch) and takes about 5–15 minutes.
   - The run takes about 5 minutes.
4. Bring back the `results` folder.
5. Afterwards, delete the folder from your friend's laptop. It holds about 4 GB with the venv.

If setup says Python 3.11 is missing: `winget install -e --id Python.Python.3.11`, then rerun setup.
If the kit has a `wheelhouse` folder, setup installs from it with no internet; otherwise it downloads.
If the import check says "DLL load failed": `winget install -e --id Microsoft.VCRedist.2015+.x64`, then rerun setup.
If CUDA is not available or the driver is old (below 570), update the driver from the NVIDIA app first.
Results are in `results\\summary.txt` (one line per run) plus a JSON file per run.
"""


# ── optional: two-laptop call (this laptop hosts; the 4060 joins as a pre-tracked face) ──

# pinned to the host laptop's venv; all prebuilt Windows wheels (no build tools).
# Never also install opencv-python: mediapipe needs the contrib build.
REQUIREMENTS_CALL = """\
aiortc==1.15.0
aioice==0.15.1
aiohttp==3.14.3
cryptography==51.0.1
pyOpenSSL==26.5.1
pylibsrtp==1.1.0
PySide6==6.12.0
mediapipe==0.10.35
opencv-contrib-python==5.1.0.95
sounddevice==0.5.6
PyOgg==0.6.14a1
soxr==1.2.0
"""

SETUP_CALL_PS1 = r"""# SemFace kit: extra packages for the two-laptop call (after setup_4060.ps1). About 400 MB.
#   powershell -ExecutionPolicy Bypass -File .\setup_call.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Run setup_4060.ps1 first" }
$extra = @(); if (Test-Path wheelhouse) { $extra = @("--find-links", "wheelhouse") }
& $py -m pip install @extra -r requirements_call.txt
if ($LASTEXITCODE -ne 0) { throw "package install failed" }
& $py -c "import aiortc, mediapipe, cv2, PySide6; print('call packages ok: aiortc', aiortc.__version__, '| mediapipe', mediapipe.__version__, '| cv2', cv2.__version__)"
if ($LASTEXITCODE -ne 0) { throw "import check failed" }
Write-Host "Next (admin PowerShell, once):  powershell -ExecutionPolicy Bypass -File .\repo\tools\call_firewall.ps1"
"""

CALL_PS1 = r"""# SemFace kit: join the call from this (4060) laptop as a pre-tracked face (s42 by default),
# driven by this laptop's webcam. The host laptop prints the exact command with its IP.
#   powershell -ExecutionPolicy Bypass -File .\call_4060.ps1 -Server 192.168.43.20 [-Audio] [-Avatar s7]
param([Parameter(Mandatory = $true)][string]$Server, [switch]$Audio, [string]$Avatar = "s42",
      [string]$Name = "Guest", [string]$Room = "fyp", [switch]$Teacher,
      [string]$Hear = "original", [string]$Speaks = "en")
$ErrorActionPreference = "Stop"
$env:TORCH_HOME = "$PSScriptRoot\torch_home"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"
Set-Location "$PSScriptRoot\repo"
if (-not (Test-NetConnection $Server -Port 8765 -InformationLevel Quiet -WarningAction SilentlyContinue)) {
  Write-Warning "Cannot reach the host's signaling server at ${Server}:8765. Same hotspot? Host started? Host firewall (-Ports)?"
}
$prefix = (($Server -split '\.')[0..2] -join '.') + '.'
$a = @("-m", "semface.app.client", "--room", $Room, "--name", $Name, "--renderer", "gagavatar",
       "--avatar", "..\refs\${Avatar}_tracked.pt", "--signaling", "ws://${Server}:8765/ws", "--stun", "--ice-ip", $prefix)
if ($Audio) { $a += @("--relay", "ws://${Server}:8770/v1/conf", "--voice-transport", "ws", "--speaks", $Speaks, "--hear", $Hear) }
else { $a += "--no-audio" }
# the trained fast refiner when the kit has one (-Teacher forces GAGAvatar's own: sharper, ~24 fps here)
if ((-not $Teacher) -and (Test-Path "weights\refiner\student_base.pt")) { $a += @("--refiner-ckpt", "weights\refiner\student_base.pt") }
# measured 7 Dec on the RTX 4060: GAGAvatar's own refiner runs 24 fps in fp32 but 19.6 in fp16
if ($Teacher) { $a += "--no-fp16" }
Write-Host "Look at the screen with a relaxed face for the first second (neutral calibration)."
& $py @a
"""

README_CALL = """# Optional: a two-laptop SemFace call

The host laptop (yours) shows the guest as the s42 face, driven by the guest's webcam.
The guest laptop (this one) shows your own face, rebuilt from about 6 kbps of motion code.
Both laptops must be on the same Wi-Fi or phone hotspot. Video only by default; add `-Audio` on BOTH for audio (use headphones).
Keep both laptops **plugged in**: on battery, Wi-Fi power saving delays packets by 100-200 ms now and then, and the face skips frames.
If the direct link between the laptops fails (a firewall or antivirus), the call switches by itself after about 10 s to going through the host laptop; the window says so in its log. Nothing to do.

**Guest laptop (this kit), once:**
1. `powershell -ExecutionPolicy Bypass -File .\\setup_call.ps1` (about 400 MB of packages).
2. In an ADMIN PowerShell, from this folder: `powershell -ExecutionPolicy Bypass -File .\\repo\\tools\\call_firewall.ps1`

**Host laptop, once (admin PowerShell, in the repo folder):**
`powershell -ExecutionPolicy Bypass -File tools\\call_firewall.ps1 -Ports`

**Each call:**
1. Host: `powershell -ExecutionPolicy Bypass -File tools\\call_host.ps1`. It prints its IP and the guest's exact command.
   On the first run, enrol with a neutral face; tracking it takes about 40 s once.
2. Guest: `powershell -ExecutionPolicy Bypass -File .\\call_4060.ps1 -Server <host IP>`

**Translated call (optional):** first start the relay on the GPU server (`setup/server.md` §8, with `--delay 7`). Then:
- host: `tools\\call_host.ps1 -Relay -Hear es` (the host hears the guest in Spanish);
- guest: `.\\call_4060.ps1 -Server <host IP> -Audio -Hear en` (the guest hears the host in English).
The host's SSH tunnel carries both laptops' audio to the server. Use headphones.

**Afterwards, on BOTH laptops (admin):** `call_firewall.ps1 -Remove`. Then delete this whole kit folder from the guest laptop.
It also holds what the call received (your face's reference crop).
"""


def tracked_entry(cache: dict, img_path: Path) -> dict:
    """The renderer's tracking-cache entry for this image (same key as GAGAvatarRenderer.track)."""
    import numpy as np
    from PIL import Image
    from semface.render.gagavatar import track_cache_key
    key = track_cache_key(np.asarray(Image.open(img_path).convert("RGB")))
    if key not in cache:
        raise SystemExit(f"{img_path.name} is not in the tracking cache: run the demo or bench on it once first")
    return cache[key]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "kit_4060"))
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip")
    args = ap.parse_args(argv)

    import torch
    import diff_gaussian_rasterization_32d as dgr

    out = Path(args.out)
    if out.exists():        # rebuild, but keep a downloaded wheelhouse/ (offline install, ~3 GB)
        for child in out.iterdir():
            if child.name != "wheelhouse":
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    repo = out / "repo"
    repo.mkdir(parents=True)

    # code
    for d in ("semface", "bench", "tools"):
        shutil.copytree(ROOT / d, repo / d, ignore=IGNORE)
    for f in ("weights/arkit_to_flame/gagavatar_synth.npz",):
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, repo / f)
    if (ROOT / "weights" / "refiner").is_dir():
        shutil.copytree(ROOT / "weights" / "refiner", repo / "weights" / "refiner", ignore=IGNORE)
    student = repo / "weights" / "refiner" / "student_random.pt"
    if not student.is_file():      # speed does not depend on the weights: an untrained "base" student
        from semface.render.fast_refiner import PRESETS, FastRefiner, save_student
        torch.manual_seed(0)
        save_student(student, FastRefiner(PRESETS["base"]), meta={"preset": "base", "trained": False})

    # GAGAvatar without its tracker (1 GB; not needed with pre-tracked references)
    gag_src = ROOT / "third_party" / "GAGAvatar"
    shutil.copytree(gag_src, repo / "third_party" / "GAGAvatar",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "GAGAvatar_track"))

    # prebuilt rasterizer, DINOv2 hub code
    shutil.copytree(Path(dgr.__file__).parent, out / "site_extras" / "diff_gaussian_rasterization_32d", ignore=IGNORE)
    hub = Path(torch.hub.get_dir())
    (out / "torch_home" / "hub").mkdir(parents=True)
    shutil.copytree(hub / "facebookresearch_dinov2_main", out / "torch_home" / "hub" / "facebookresearch_dinov2_main",
                    ignore=IGNORE)
    if (hub / "trusted_list").is_file():
        shutil.copy2(hub / "trusted_list", out / "torch_home" / "hub" / "trusted_list")

    # public test references + their tracking results (never the user's own face)
    cache = torch.load(ROOT / "outputs" / "cache" / "gagavatar_track.pt", map_location="cpu", weights_only=False)
    (out / "refs").mkdir()
    for name, path in REFS.items():
        shutil.copy2(path, out / "refs" / f"{name}.jpg")
        torch.save(tracked_entry(cache, path), out / "refs" / f"{name}_tracked.pt")

    # optional two-laptop call: MediaPipe's model, extra packages, client script
    (repo / "weights" / "mediapipe").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "weights" / "mediapipe" / "face_landmarker.task", repo / "weights" / "mediapipe")
    (out / "requirements_call.txt").write_text(REQUIREMENTS_CALL)
    (out / "setup_call.ps1").write_text(SETUP_CALL_PS1, encoding="utf-8")
    (out / "call_4060.ps1").write_text(CALL_PS1, encoding="utf-8")
    (out / "README_CALL.md").write_text(README_CALL, encoding="utf-8")

    (out / "requirements_4060.txt").write_text(REQUIREMENTS)
    (out / "setup_4060.ps1").write_text(SETUP_PS1, encoding="utf-8")
    (out / "run_4060.ps1").write_text(RUN_PS1, encoding="utf-8")
    (out / "README_4060.md").write_text(README, encoding="utf-8")
    (out / "summary_4060.py").write_text(SUMMARY_PY, encoding="utf-8")

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 2**20
    print(f"kit -> {out} ({size:.0f} MB)")
    if args.zip:
        z = shutil.make_archive(str(out), "zip", root_dir=out)
        print(f"zip -> {z}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
