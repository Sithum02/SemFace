# SemFace two-laptop call: the HOST laptop (runs signaling; audio via a relay).
#   powershell -ExecutionPolicy Bypass -File tools\call_host.ps1                     # video only
#   powershell -ExecutionPolicy Bypass -File tools\call_host.ps1 -Audio              # + real voices, peer to peer with the face
#                                                                                   #   (no server, no translation; since 15 Dec 2026)
#   powershell -ExecutionPolicy Bypass -File tools\call_host.ps1 -Audio -RelayVoice  # + real voices the old way, via a local relay
#   powershell -ExecutionPolicy Bypass -File tools\call_host.ps1 -Relay -Hear es     # + TRANSLATED audio via the GPU server
#   ... -Lobby      open the lobby first (name, room, avatar), then the green room ('Join now')
#   ... -Measure 120   run 120 s without a window
# Every call writes its fps, latency and kbps to outputs\call_stats\ when you leave it.
# -Relay opens an SSH tunnel (ssh fyp-gpu) on 0.0.0.0:8770, so the guest reaches the server relay through
# this laptop and the key never leaves it. It also starts the relay on the server (tools/relay_call.sh, about a minute)
# and stops it when you leave the call; our training jobs there pause meanwhile.
# Both laptops must be on the same Wi-Fi or phone hotspot. Run tools\call_firewall.ps1 -Ports once first (admin).
# Uses the trained fast refiner (weights\refiner\student_base.pt) when present; -Teacher forces GAGAvatar's own.
# Your personal refiner, when weights\personal\me\ holds one (made once with
#   .\.venv\Scripts\python.exe -m train.refiner.personalize --reference <your photo> --name me),
# is used automatically: you appear as that photo's avatar and the guest draws you with it. -NoPersonal turns it off.
param([switch]$Audio, [switch]$Relay, [switch]$RelayVoice, [string]$Hear = "original", [string]$Speaks = "en",
      [string]$Name = "Host", [string]$Prefix = "", [string]$Room = "fyp", [switch]$NoPreviewSelf,
      [switch]$Teacher, [string]$Me = "me", [switch]$NoPersonal, [switch]$Lobby, [int]$Measure = 0)
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
$py = Join-Path $repo ".venv\Scripts\python.exe"

# this laptop's Wi-Fi address (skip VPN / Hyper-V / Tailscale adapters)
$ip = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
       Where-Object { $_.InterfaceAlias -like "Wi-Fi*" -and $_.IPAddress -notlike "169.254*" } |
       Select-Object -First 1).IPAddress
if (-not $ip) { throw "No Wi-Fi IPv4 address: connect to the hotspot first (or pass -Prefix 192.168.x.)" }
if (-not $Prefix) { $Prefix = (($ip -split '\.')[0..2] -join '.') + '.' }
# run in the guest's SemFace folder (a git clone plus the add-on pack; the old kit used .\repo\tools\...)
$guest = "powershell -ExecutionPolicy Bypass -File .\tools\call_guest.ps1 -Server $ip"
if ($Audio -or $Relay) { $guest += " -Audio" }
if ($Audio -and $RelayVoice -and -not $Relay) { $guest += " -RelayVoice" }
if ($Lobby) { $guest += " -Lobby" }
Write-Host ""
Write-Host "This laptop's Wi-Fi IP: $ip" -ForegroundColor Green
Write-Host "On the 4060 laptop, in its SemFace folder, run:  $guest" -ForegroundColor Green
if ($Relay) { Write-Host "  (add -Hear <lang> there for the language the guest wants to hear, e.g. -Hear en)" -ForegroundColor Green }
Write-Host ""

$signaling = Start-Process powershell -PassThru -WorkingDirectory $repo -ArgumentList "-NoExit", "-Command", "& '$py' -m semface.app.signaling"
if ($Relay) {
  Write-Host "Starting the translation relay on the GPU server (about a minute) ..." -ForegroundColor Green
  ssh fyp-gpu "bash ~/semface/tools/relay_call.sh start"
  if ($LASTEXITCODE -ne 0) { throw "The relay did not start. Try again, or call without -Relay." }
  # tunnel to the GPU server's relay, open to the hotspot so the guest can use it too
  # (a Wi-Fi blink ends ssh, so it is started again: without that, nobody is heard for the rest of the call)
  $tunnel = Start-Process powershell -PassThru -ArgumentList "-NoExit", "-Command", "Write-Host 'SSH tunnel to the relay (keep open)'; while (1) { ssh -N -o ServerAliveInterval=5 -o ServerAliveCountMax=3 -o ConnectTimeout=10 -o ExitOnForwardFailure=yes -L 0.0.0.0:8770:localhost:8770 fyp-gpu; Write-Host 'tunnel closed, starting it again'; Start-Sleep 2 }"
} elseif ($Audio -and $RelayVoice) {
  # the local relay's audio path needs librosa (not in the app's requirements)
  & $py -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('librosa') else 1)"
  if ($LASTEXITCODE -ne 0) {
    throw "The local relay needs librosa. Run once:  .\.venv\Scripts\python.exe -m pip install `"librosa==0.11.0`""
  }
  Start-Process powershell -WorkingDirectory $repo -ArgumentList "-NoExit", "-Command", "& '$py' -m semface.server --fake-models"
}
Start-Sleep -Seconds 3

# this laptop's own signaling server, never a saved lobby choice
$a = @("-m", "semface.app.client", "--room", $Room, "--name", $Name, "--renderer", "gagavatar", "--stun", "--ice-ip", $Prefix,
       "--signaling", "ws://127.0.0.1:8765/ws")
if ($Lobby) { $a += "--lobby" }
if ($Relay -or ($Audio -and $RelayVoice)) {
  $a += @("--relay", "ws://127.0.0.1:8770/v1/conf", "--voice-transport", "ws", "--speaks", $Speaks, "--hear", $Hear)
} elseif ($Audio) {
  # voices straight to the other laptop on the face's own WebRTC channel: no relay, voice and face arrive together
  $a += @("--voice-path", "p2p", "--speaks", $Speaks)
} else { $a += "--no-audio" }
if ($NoPreviewSelf) { $a += "--no-preview-self" }
$student = Join-Path $repo "weights\refiner\student_base.pt"
if ((-not $Teacher) -and (Test-Path $student)) { $a += @("--refiner-ckpt", $student); Write-Host "fast refiner: $student" }
$personal = Join-Path $repo "weights\personal\$Me"
if ((-not $NoPersonal) -and (Test-Path "$personal\avatar.pt") -and (Test-Path "$personal\refiner.pt")) {
  $a += @("--avatar", "$personal\avatar.pt", "--my-refiner", "$personal\refiner.pt")
  Write-Host "personal refiner: $personal (you appear as its photo; -NoPersonal to turn off)"
}
# fps, capture-to-drawn latency (clock offset from pings) and kbps, written when the call ends
$stats = Join-Path $repo ("outputs\call_stats\" + $Name + "_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".json")
$a += @("--stats-json", $stats)
if ($Measure -gt 0) {
  $a += @("--headless", "--duration", "$Measure")
  Write-Host "measuring for $Measure s without a window; summary -> $stats"
}
try { & $py @a } finally {
  if (Test-Path $stats) { Write-Host "call statistics: $stats" }
  if ($Relay) { ssh fyp-gpu "bash ~/semface/tools/relay_call.sh stop" }
  foreach ($w in @($tunnel, $signaling)) {              # the windows this script opened, and what runs in them
    if ($w -and -not $w.HasExited) { taskkill /PID $w.Id /T /F | Out-Null }
  }
}
