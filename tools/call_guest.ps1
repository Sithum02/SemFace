# SemFace two-laptop call: the GUEST laptop (the RTX 4060 kit, no face tracker).
# It appears as a pre-tracked face (s42 by default), driven by its own webcam.
# The host laptop runs tools\call_host.ps1, which prints this command with its IP.
#   powershell -ExecutionPolicy Bypass -File C:\semface_kit\repo\tools\call_guest.ps1 -Server 192.168.43.20
#   ... -Audio                       plain audio through the host's relay (use headphones)
#   ... -Audio -Hear en              translated audio (the host started with -Relay)
#   ... -Teacher                     GAGAvatar's own refiner: sharper, ~24 fps on the RTX 4060 (fp32 there)
#   ... -Transport relay             skip the direct link (a network that drops UDP between the laptops)
#   ... -DryRun                      print the command and stop
#   ... -NoPersonal                  don't send refs\<Avatar>_refiner.pt (that face's personal refiner) even if present
# Layout: the kit folder holds .venv, refs\, torch_home\ and repo\ (a git checkout: `git pull` updates it).
param([Parameter(Mandatory = $true)][string]$Server, [switch]$Audio, [string]$Avatar = "s42",
      [string]$Name = "Guest", [string]$Room = "fyp", [switch]$Teacher,
      [string]$Hear = "original", [string]$Speaks = "en",
      [ValidateSet("auto", "direct", "relay")][string]$Transport = "auto",
      [string]$Python = "", [switch]$DryRun, [switch]$NoPersonal)
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
$kit = Split-Path $repo -Parent

$py = $Python
if (-not $py) {
  foreach ($cand in @((Join-Path $kit ".venv\Scripts\python.exe"), (Join-Path $repo ".venv\Scripts\python.exe"))) {
    if (Test-Path $cand) { $py = $cand; break }
  }
}
if (-not $py) { throw "No Python venv found in $kit\.venv or $repo\.venv: run the kit's setup_4060.ps1 and setup_call.ps1 first" }
$torchHome = Join-Path $kit "torch_home"
if (Test-Path $torchHome) { $env:TORCH_HOME = $torchHome }
$avatarPt = Join-Path $kit "refs\${Avatar}_tracked.pt"
if (-not (Test-Path $avatarPt)) { throw "No pre-tracked face at $avatarPt (the kit's refs folder)" }
Set-Location $repo

if ((-not $DryRun) -and (-not (Test-NetConnection $Server -Port 8765 -InformationLevel Quiet -WarningAction SilentlyContinue))) {
  Write-Warning "Cannot reach the host's signaling server at ${Server}:8765. Same hotspot? Host started? Host firewall (-Ports)?"
}
$prefix = (($Server -split '\.')[0..2] -join '.') + '.'
$a = @("-m", "semface.app.client", "--room", $Room, "--name", $Name, "--renderer", "gagavatar",
       "--avatar", $avatarPt, "--signaling", "ws://${Server}:8765/ws", "--stun", "--ice-ip", $prefix,
       "--transport", $Transport)
if ($Audio) { $a += @("--relay", "ws://${Server}:8770/v1/conf", "--voice-transport", "ws", "--speaks", $Speaks, "--hear", $Hear) }
else { $a += "--no-audio" }
$student = Join-Path $repo "weights\refiner\student_base.pt"
if ((-not $Teacher) -and (Test-Path $student)) { $a += @("--refiner-ckpt", $student) }
# that face's personal refiner (train/refiner/personalize.py --avatar refs\<Avatar>_tracked.pt), sent once to the host
$personal = Join-Path $kit "refs\${Avatar}_refiner.pt"
if ((-not $NoPersonal) -and (Test-Path $personal)) { $a += @("--my-refiner", $personal); Write-Host "personal refiner: $personal" }
# measured 7 Dec on the RTX 4060: GAGAvatar's own refiner runs 24 fps in fp32 but 19.6 in fp16
if ($Teacher) { $a += "--no-fp16" }
if ($DryRun) { Write-Host "$py $($a -join ' ')"; Write-Host "TORCH_HOME=$env:TORCH_HOME"; return }
Write-Host "Look at the screen with a relaxed face for the first second (neutral calibration)."
& $py @a
