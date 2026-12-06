# SemFace two-laptop call: the HOST laptop (runs signaling, and the relay with -Audio).
#   powershell -ExecutionPolicy Bypass -File tools\call_host.ps1                # video only
#   powershell -ExecutionPolicy Bypass -File tools\call_host.ps1 -Audio         # + audio through a local relay (no translation)
# Both laptops must be on the same Wi-Fi or phone hotspot. Run tools\call_firewall.ps1 -Ports once first (admin).
param([switch]$Audio, [string]$Name = "Host", [string]$Prefix = "", [string]$Room = "fyp", [switch]$NoPreviewSelf)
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
Write-Host ""
Write-Host "This laptop's Wi-Fi IP: $ip" -ForegroundColor Green
Write-Host "On the 4060 laptop run:  powershell -ExecutionPolicy Bypass -File .\call_4060.ps1 -Server $ip$(if ($Audio) { ' -Audio' })" -ForegroundColor Green
Write-Host ""

Start-Process powershell -WorkingDirectory $repo -ArgumentList "-NoExit", "-Command", "& '$py' -m semface.app.signaling"
if ($Audio) {
  Start-Process powershell -WorkingDirectory $repo -ArgumentList "-NoExit", "-Command", "& '$py' -m semface.server --fake-models"
}
Start-Sleep -Seconds 3

$a = @("-m", "semface.app.client", "--room", $Room, "--name", $Name, "--renderer", "gagavatar", "--stun", "--ice-ip", $Prefix)
if ($Audio) { $a += @("--relay", "ws://127.0.0.1:8770/v1/conf", "--voice-transport", "ws", "--hear", "original") }
else { $a += "--no-audio" }
if ($NoPreviewSelf) { $a += "--no-preview-self" }
& $py @a
