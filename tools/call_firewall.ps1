# Allow the SemFace call through Windows Firewall. Run in an ADMIN PowerShell, on BOTH laptops:
#   powershell -ExecutionPolicy Bypass -File <path>\call_firewall.ps1            # the 4060 (guest) laptop
#   powershell -ExecutionPolicy Bypass -File <path>\call_firewall.ps1 -Ports     # the host laptop (signaling 8765, relay 8770)
#   powershell -ExecutionPolicy Bypass -File <path>\call_firewall.ps1 -Remove    # afterwards: remove every SemFace rule
# Hotspot networks come up as "Public", hence -Profile Any. A 3.11 venv's python.exe re-launches the
# base interpreter, so both executables are allowed.
param([string]$Python = "", [switch]$Ports, [switch]$Remove)
$ErrorActionPreference = "Stop"
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
           [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { throw "Run this in an administrator PowerShell (right-click PowerShell > Run as administrator)" }

if ($Remove) {
  Remove-NetFirewallRule -DisplayName "SemFace*" -ErrorAction SilentlyContinue
  Write-Host "SemFace firewall rules removed."
  return
}
if (-not $Python) {
  # repo layout: <repo>\tools\ and <repo>\.venv ; kit layout: <kit>\repo\tools\ and <kit>\.venv
  foreach ($c in "$PSScriptRoot\..\.venv\Scripts\python.exe", "$PSScriptRoot\..\..\.venv\Scripts\python.exe") {
    if (Test-Path $c) { $Python = $c; break }
  }
}
if (-not $Python -or -not (Test-Path $Python)) { throw "venv python.exe not found: pass -Python <path to .venv\Scripts\python.exe>" }
$Python = (Resolve-Path $Python).Path
$base = & $Python -c "import sys; print(sys._base_executable)"

Remove-NetFirewallRule -DisplayName "SemFace*" -ErrorAction SilentlyContinue
New-NetFirewallRule -DisplayName "SemFace venv python" -Direction Inbound -Action Allow -Profile Any -Program $Python | Out-Null
New-NetFirewallRule -DisplayName "SemFace base python" -Direction Inbound -Action Allow -Profile Any -Program $base | Out-Null
if ($Ports) {
  New-NetFirewallRule -DisplayName "SemFace ports" -Direction Inbound -Action Allow -Profile Any -Protocol TCP -LocalPort 8765, 8770 | Out-Null
}
Write-Host "Allowed: $Python"
Write-Host "         $base"
if ($Ports) { Write-Host "         TCP 8765 (signaling), 8770 (relay)" }
Write-Host "Remove later with:  -Remove"
