# SemFace two-laptop call: the GUEST laptop (the RTX 4060 kit, no face tracker).
# It appears as a pre-tracked face (s42 by default), driven by its own webcam.
# The host laptop runs tools\call_host.ps1, which prints this command with its IP.
#   powershell -ExecutionPolicy Bypass -File C:\semface_kit\repo\tools\call_guest.ps1 -Server 192.168.43.20
#   powershell -ExecutionPolicy Bypass -File tools\call_guest.ps1 -Server 192.168.43.20   (in a plain repo checkout)
#   ... -Audio                       real voices, peer to peer with the face (no server; use headphones)
#   ... -Audio -RelayVoice           real voices the old way, through the host's relay (host: -Audio -RelayVoice)
#   ... -Audio -Hear en              translated audio (the host started with -Relay)
#   ... -Teacher                     GAGAvatar's own refiner: sharper, ~24 fps on the RTX 4060 (fp32 there)
#   ... -Transport relay             skip the direct link (a network that drops UDP between the laptops)
#   ... -DryRun                      print the command and stop
#   ... -NoPersonal                  don't send that face's personal refiner even if present
#   ... -Lobby                       open the lobby first (name, room, avatar: pick a pre-tracked one such as s42)
# The face (-Avatar NAME) is looked up in this order:
#   1. repo\weights\personal\NAME\avatar.pt (+ refiner.pt)   a plain git checkout: copy the folder there,
#      or make your own with  .\.venv\Scripts\python.exe -m train.refiner.personalize --reference <photo> --name NAME
#   2. kit\refs\NAME_tracked.pt (+ NAME_refiner.pt)          the kit: .venv, refs\, torch_home\ and repo\ side by side
#   -Avatar can also be a path to a tracked .pt file.
param([Parameter(Mandatory = $true)][string]$Server, [switch]$Audio, [switch]$RelayVoice, [string]$Avatar = "s42",
      [string]$Name = "Guest", [string]$Room = "fyp", [switch]$Teacher,
      [string]$Hear = "original", [string]$Speaks = "en",
      [ValidateSet("auto", "direct", "relay")][string]$Transport = "auto",
      [string]$Python = "", [switch]$DryRun, [switch]$NoPersonal, [switch]$Lobby, [int]$Measure = 0)
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
$kit = Split-Path $repo -Parent

$py = $Python
if (-not $py) {
  foreach ($cand in @((Join-Path $kit ".venv\Scripts\python.exe"), (Join-Path $repo ".venv\Scripts\python.exe"))) {
    if (Test-Path $cand) { $py = $cand; break }
  }
}
if (-not $py) { throw "No Python venv found in $kit\.venv or $repo\.venv: in a plain checkout run tools\setup_venv.ps1 (after unzipping the add-on pack); in the kit run setup_4060.ps1 and setup_call.ps1" }
# DINOv2's hub code, so torch.hub needs no download: the kit's torch_home, or the add-on pack's in a checkout
foreach ($torchHome in @((Join-Path $kit "torch_home"), (Join-Path $repo "third_party\torch_home"))) {
  if (Test-Path $torchHome) { $env:TORCH_HOME = $torchHome; break }
}
$inRepo = Join-Path $repo "weights\personal\$Avatar"
$inKit = Join-Path $kit "refs"
if (($Avatar -match '[\\/]|\.pt$') -and (Test-Path $Avatar -PathType Leaf)) {
  $avatarPt = (Resolve-Path $Avatar).Path
  $base = [IO.Path]::GetFileNameWithoutExtension($avatarPt)
  $personal = if ($base -eq "avatar") { "refiner.pt" } else { ($base -replace '_tracked$', '') + "_refiner.pt" }
  $personal = Join-Path (Split-Path $avatarPt -Parent) $personal
} elseif (Test-Path "$inRepo\avatar.pt") {
  $avatarPt = "$inRepo\avatar.pt"; $personal = "$inRepo\refiner.pt"
} elseif (Test-Path "$inKit\${Avatar}_tracked.pt") {
  $avatarPt = "$inKit\${Avatar}_tracked.pt"; $personal = "$inKit\${Avatar}_refiner.pt"
} else {
  throw "No pre-tracked face '$Avatar': looked for $inRepo\avatar.pt and $inKit\${Avatar}_tracked.pt"
}
Write-Host "face: $avatarPt"
Set-Location $repo

if ((-not $DryRun) -and (-not (Test-NetConnection $Server -Port 8765 -InformationLevel Quiet -WarningAction SilentlyContinue))) {
  Write-Warning "Cannot reach the host's signaling server at ${Server}:8765. Same hotspot? Host started? Host firewall (-Ports)?"
}
$prefix = (($Server -split '\.')[0..2] -join '.') + '.'
$a = @("-m", "semface.app.client", "--room", $Room, "--name", $Name, "--renderer", "gagavatar",
       "--avatar", $avatarPt, "--signaling", "ws://${Server}:8765/ws", "--stun", "--ice-ip", $prefix,
       "--transport", $Transport)
if ($Lobby) { $a += "--lobby" }
if ($Audio -and ($RelayVoice -or ($Hear -ne "original"))) {
  $a += @("--relay", "ws://${Server}:8770/v1/conf", "--voice-transport", "ws", "--speaks", $Speaks, "--hear", $Hear)
} elseif ($Audio) {
  $a += @("--voice-path", "p2p", "--speaks", $Speaks)      # straight to the host with the face, no relay
} else { $a += "--no-audio" }
$student = Join-Path $repo "weights\refiner\student_base.pt"
if ((-not $Teacher) -and (Test-Path $student)) { $a += @("--refiner-ckpt", $student) }
elseif (-not $Teacher) {
  Write-Warning "No fast refiner at $student (copy it from the host laptop): using GAGAvatar's own, ~24 fps"
  $Teacher = $true
}
# that face's personal refiner (made by train/refiner/personalize.py), sent once to the host
if ((-not $NoPersonal) -and (Test-Path $personal)) { $a += @("--my-refiner", $personal); Write-Host "personal refiner: $personal" }
# measured 7 Dec on the RTX 4060: GAGAvatar's own refiner runs 24 fps in fp32 but 19.6 in fp16
if ($Teacher) { $a += "--no-fp16" }
# fps, capture-to-drawn latency (clock offset from pings) and kbps, written when the call ends
$stats = Join-Path $repo ("outputs\call_stats\" + $Name + "_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".json")
$a += @("--stats-json", $stats)
if ($Measure -gt 0) {
  $a += @("--headless", "--duration", "$Measure")
  Write-Host "measuring for $Measure s without a window; summary -> $stats"
}
if ($DryRun) { Write-Host "$py $($a -join ' ')"; Write-Host "TORCH_HOME=$env:TORCH_HOME"; return }
Write-Host "Look at the screen with a relaxed face for the first second (neutral calibration)."
& $py @a
