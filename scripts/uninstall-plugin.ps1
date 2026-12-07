# Removes the plugin from an OBS install, with that OBS closed. Asks for
# administrator rights through UAC when the install directory needs them.

param(
    [string]$ObsDir = "C:\Program Files\obs-studio",
    [switch]$Elevated
)

$ErrorActionPreference = "Stop"

$Identity = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $Identity.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    $Shell = (Get-Process -Id $PID).Path
    $Child = Start-Process $Shell -Verb RunAs -Wait -PassThru -ArgumentList @(
        "-NoProfile", "-File", "`"$PSCommandPath`"", "-ObsDir", "`"$ObsDir`"", "-Elevated")
    if ($Child.ExitCode -ne 0) { throw "Uninstall failed, exit code $($Child.ExitCode)" }
    Write-Host "Removed from $ObsDir"
    exit 0
}

try {
    foreach ($Path in @(
            "$ObsDir\obs-plugins\64bit\obs-face-deface.dll",
            "$ObsDir\obs-plugins\64bit\libmediapipe.dll",
            "$ObsDir\obs-plugins\64bit\onnxruntime.dll",
            "$ObsDir\obs-plugins\64bit\DirectML.dll",
            "$ObsDir\data\obs-plugins\obs-face-deface")) {
        if (Test-Path $Path) { Remove-Item $Path -Recurse -Force }
    }
    Write-Host "Removed from $ObsDir"
} catch {
    Write-Host "Uninstall failed: $_" -ForegroundColor Red
    # The UAC window closes on exit, which would hide this message.
    if ($Elevated) { Read-Host "Press Enter to close" | Out-Null }
    exit 1
}
