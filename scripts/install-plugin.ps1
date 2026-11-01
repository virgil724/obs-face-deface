# Copies the built plugin into an OBS install, with that OBS closed. Asks for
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
    if ($Child.ExitCode -ne 0) { throw "Install failed, exit code $($Child.ExitCode)" }
    Write-Host "Installed to $ObsDir. Restart OBS, then add the filter under Effect Filters."
    exit 0
}

try {
    $Stage = Join-Path (Split-Path $PSScriptRoot -Parent) "build-plugin\stage"
    if (-not (Test-Path "$Stage\obs-plugins\64bit\obs-face-deface.dll")) {
        throw "Build first: cmake --preset windows-x64; cmake --build --preset windows-x64"
    }
    if (-not (Test-Path "$ObsDir\bin\64bit\obs64.exe")) {
        throw "No OBS found at $ObsDir"
    }
    $Running = Get-Process obs64 -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -eq (Join-Path $ObsDir "bin\64bit\obs64.exe") }
    if ($Running) {
        throw "Close OBS first: it locks the plugin DLLs"
    }

    Copy-Item "$Stage\obs-plugins\*" "$ObsDir\obs-plugins" -Recurse -Force
    Copy-Item "$Stage\data\*" "$ObsDir\data" -Recurse -Force
    Write-Host "Installed to $ObsDir. Restart OBS, then add the filter under Effect Filters."
} catch {
    Write-Host "Install failed: $_" -ForegroundColor Red
    # The UAC window closes on exit, which would hide this message.
    if ($Elevated) { Read-Host "Press Enter to close" | Out-Null }
    exit 1
}
