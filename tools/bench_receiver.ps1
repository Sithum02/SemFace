# Receiver speed on THIS laptop: how long each refiner size and the whole avatar render take.
# It decides which refiner size a peer's GPU can afford at 30 fps (a quality tier per receiver).
# Run once, plugged in, with nothing heavy open (games, video calls, browser videos):
#   powershell -ExecutionPolicy Bypass -File tools\bench_receiver.ps1
# Takes ~5 min. Writes JSON files to outputs\bench\receiver\; send those back (not the PNGs:
# they are renders of the avatar's face).
#   -Avatar <tracked .pt>   which face to render (default: the first weights\personal\*\avatar.pt)
#   -Python <python.exe>    if the venv is not repo\.venv or the kit's .venv
param([string]$Avatar = "", [string]$Python = "")
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
$kit = Split-Path $repo -Parent
Set-Location $repo

$py = $Python
# a checkout outside the kit, on a laptop that has the kit at its usual place: borrow its .venv and torch_home
if (-not ((Test-Path "$kit\.venv") -or (Test-Path "$repo\.venv")) -and (Test-Path "C:\semface_kit\.venv")) { $kit = "C:\semface_kit" }
if (-not $py) {
  foreach ($cand in @((Join-Path $repo ".venv\Scripts\python.exe"), (Join-Path $kit ".venv\Scripts\python.exe"))) {
    if (Test-Path $cand) { $py = $cand; break }
  }
}
if (-not $py) { throw "No Python venv in $repo\.venv or $kit\.venv: pass -Python <path to python.exe>" }
$torchHome = Join-Path $kit "torch_home"
if (Test-Path $torchHome) { $env:TORCH_HOME = $torchHome }
$env:HF_HUB_OFFLINE = "1"

# laptop GPUs run far slower on battery
$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
if ($battery -and ($battery.BatteryStatus -ne 2)) {
  Write-Warning "The laptop seems to be on battery. Plug the charger in, or the numbers will be too low."
}
if (-not $Avatar) {
  $found = Get-ChildItem (Join-Path $repo "weights\personal\*\avatar.pt") -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($found) { $Avatar = $found.FullName }
}
if (-not $Avatar) { throw "No avatar found in weights\personal\*\avatar.pt: pass -Avatar <tracked .pt>" }
$student = Join-Path $repo "weights\refiner\student_base.pt"
$out = Join-Path $repo "outputs\bench\receiver"
New-Item -ItemType Directory -Force $out | Out-Null
Write-Host "avatar: $Avatar"

Write-Host "1/4 refiner sizes (students and the teacher, fp16 and fp32)..."
& $py -W ignore bench\bench_refiner_candidates.py --cuda-graph --out "$out\refiner_candidates.json"
Write-Host "2/4 whole render with the fast refiner..."
if (Test-Path $student) {
  & $py -W ignore bench\bench_renderer.py --renderer gagavatar --tracked $Avatar --fp16 --frames 300 `
      --refiner-ckpt $student --out "$out\renderer_student_base_fp16.json"
} else { Write-Warning "no ${student}: skipped" }
Write-Host "3/4 whole render with GAGAvatar's own refiner, fp16..."
& $py -W ignore bench\bench_renderer.py --renderer gagavatar --tracked $Avatar --fp16 --frames 300 `
    --out "$out\renderer_teacher_fp16.json"
Write-Host "4/4 whole render with GAGAvatar's own refiner, fp32..."
& $py -W ignore bench\bench_renderer.py --renderer gagavatar --tracked $Avatar --frames 300 `
    --out "$out\renderer_teacher_fp32.json"
Write-Host ""
Write-Host "Done. Send back the .json files in $out (not the .png files)." -ForegroundColor Green
