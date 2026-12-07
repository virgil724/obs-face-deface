# Downloads ONNX Runtime DirectML (Win-x64), DirectML redistributable DLL, and
# official InsightFace v0.7 SCRFD face detection models (scrfd_2.5g.onnx and
# scrfd_10g.onnx), all pinned by SHA-256. Pure PowerShell, no Python required.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$OrtVersion = "1.21.1"
$OrtUrl = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/$OrtVersion/microsoft.ml.onnxruntime.directml.$OrtVersion.nupkg"
$OrtNupkgSha256 = "1F50312F3A56662889A1ACC037CAF8AA494054AE189BC5276AFDF56AA49B70C7"
$OrtDllSha256 = "7AC9EAE3C94DB86E6B1EEC2576C47B0480EC07A75ED1BA5E8A27BF2C9DFF52A7"

$DmlVersion = "1.15.4"
$DmlUrl = "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/$DmlVersion/microsoft.ai.directml.$DmlVersion.nupkg"
$DmlNupkgSha256 = "4E7CB7DDCE8CF837A7A75DC029209B520CA0101470FCDF275C1F49736A3615B9"
$DmlDllSha256 = "9C9E6D822561C6C41B90E6994B3E8857CF1D66DBFB1E0C4C799C7C89B4E92DA1"

$ModelBundles = @(
    @{
        Name          = "scrfd_2.5g.onnx"
        BundleName    = "buffalo_m.zip"
        Url           = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip"
        BundleSha256  = "D98264BD8F2DC75CBC2DDCE2A14E636E02BB857B3051C234B737BF3B614EDCA9"
        ZipEntry      = "buffalo_m/det_2.5g.onnx"
        ModelSha256   = "041F73F47371333D1D17A6FEE6C8AB4E6AECABEFE398FF32CCA4E2D5EAEE0AF9"
    },
    @{
        Name          = "scrfd_10g.onnx"
        BundleName    = "buffalo_l.zip"
        Url           = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
        BundleSha256  = "80FFE37D8A5940D59A7384C201A2A38D4741F2F3C51EEF46EBB28218A7B0CA2F"
        ZipEntry      = "det_10g.onnx"
        ModelSha256   = "5838F7FE053675B1C7A08B633DF49E7AF5495CEE0493C7DCF6697200B85B5B91"
    }
)

$Root = Split-Path $PSScriptRoot -Parent
$OrtDir = Join-Path $Root "external\onnxruntime-dml"
$IncludeDir = Join-Path $OrtDir "include"
$ModelDir = Join-Path $Root "data\models"
New-Item -ItemType Directory -Force $OrtDir, $IncludeDir, $ModelDir | Out-Null

Add-Type -AssemblyName System.IO.Compression.FileSystem

function Test-Sha256($Path, $Expected) {
    return (Test-Path $Path) -and ((Get-FileHash $Path -Algorithm SHA256).Hash -eq $Expected)
}

function Get-Verified($Url, $Path, $Sha256) {
    if (Test-Sha256 $Path $Sha256) {
        Write-Host "OK      $(Split-Path $Path -Leaf)"
        return
    }
    Write-Host "Fetch   $Url"
    Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $Path
    $actual = (Get-FileHash $Path -Algorithm SHA256).Hash
    if ($actual -ne $Sha256) {
        Remove-Item $Path -ErrorAction SilentlyContinue
        throw "SHA-256 mismatch for ${Url}: got $actual (expected $Sha256)"
    }
}

function Extract-Entries($ZipPath, $EntryMap, $DestRoot) {
    $Zip = [IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        foreach ($entry in $EntryMap.GetEnumerator()) {
            $item = $Zip.GetEntry($entry.Key)
            if (-not $item) {
                throw "$($entry.Key) is missing from $(Split-Path $ZipPath -Leaf)"
            }
            $dest = Join-Path $DestRoot $entry.Value
            New-Item -ItemType Directory -Force (Split-Path $dest -Parent) | Out-Null
            [IO.Compression.ZipFileExtensions]::ExtractToFile($item, $dest, $true)
        }
    } finally {
        $Zip.Dispose()
    }
}

# 1. ONNX Runtime DirectML (DLL + C headers + licenses)
$OrtDll = Join-Path $OrtDir "onnxruntime.dll"
$OrtHeader = Join-Path $IncludeDir "onnxruntime_c_api.h"
$DmlHeader = Join-Path $IncludeDir "dml_provider_factory.h"
$OrtStamp = Join-Path $OrtDir "VERSION"

if ((Test-Sha256 $OrtDll $OrtDllSha256) -and (Test-Path $OrtHeader) -and (Test-Path $DmlHeader) -and
    (Test-Path $OrtStamp) -and ((Get-Content $OrtStamp) -eq $OrtVersion)) {
    Write-Host "OK      onnxruntime.dll $OrtVersion"
} else {
    $OrtPkg = Join-Path $env:TEMP "microsoft.ml.onnxruntime.directml.$OrtVersion.nupkg"
    Get-Verified $OrtUrl $OrtPkg $OrtNupkgSha256
    Extract-Entries $OrtPkg @{
        "runtimes/win-x64/native/onnxruntime.dll"        = "onnxruntime.dll"
        "build/native/include/onnxruntime_c_api.h"       = "include\onnxruntime_c_api.h"
        "build/native/include/dml_provider_factory.h"    = "include\dml_provider_factory.h"
        "LICENSE"                                        = "LICENSE"
        "ThirdPartyNotices.txt"                          = "ThirdPartyNotices.txt"
    } $OrtDir
    Remove-Item $OrtPkg -ErrorAction SilentlyContinue
    if (-not (Test-Sha256 $OrtDll $OrtDllSha256)) {
        throw "Extracted onnxruntime.dll failed SHA-256 verification"
    }
    Set-Content $OrtStamp $OrtVersion
    Write-Host "Done    external\onnxruntime-dml\onnxruntime.dll $OrtVersion"
}

# 2. DirectML redistributable DLL + DirectML.h (required by dml_provider_factory.h and Win10 compatibility)
$DmlDll = Join-Path $OrtDir "DirectML.dll"
$DmlApiHeader = Join-Path $IncludeDir "DirectML.h"
$DmlStamp = Join-Path $OrtDir "DIRECTML_VERSION"

if ((Test-Sha256 $DmlDll $DmlDllSha256) -and (Test-Path $DmlApiHeader) -and
    (Test-Path $DmlStamp) -and ((Get-Content $DmlStamp) -eq $DmlVersion)) {
    Write-Host "OK      DirectML.dll $DmlVersion"
} else {
    $DmlPkg = Join-Path $env:TEMP "microsoft.ai.directml.$DmlVersion.nupkg"
    Get-Verified $DmlUrl $DmlPkg $DmlNupkgSha256
    Extract-Entries $DmlPkg @{
        "bin/x64-win/DirectML.dll"    = "DirectML.dll"
        "include/DirectML.h"          = "include\DirectML.h"
        "include/DirectMLConfig.h"    = "include\DirectMLConfig.h"
        "LICENSE.txt"                 = "DirectML-LICENSE.txt"
        "ThirdPartyNotices.txt"       = "DirectML-ThirdPartyNotices.txt"
    } $OrtDir
    Remove-Item $DmlPkg -ErrorAction SilentlyContinue
    if (-not (Test-Sha256 $DmlDll $DmlDllSha256)) {
        throw "Extracted DirectML.dll failed SHA-256 verification"
    }
    Set-Content $DmlStamp $DmlVersion
    Write-Host "Done    external\onnxruntime-dml\DirectML.dll $DmlVersion"
}

# 3. InsightFace v0.7 SCRFD models (scrfd_2.5g.onnx, scrfd_10g.onnx)
foreach ($m in $ModelBundles) {
    $dest = Join-Path $ModelDir $m.Name
    if (Test-Sha256 $dest $m.ModelSha256) {
        Write-Host "OK      $($m.Name)"
        continue
    }
    $bundle = Join-Path $env:TEMP $m.BundleName
    Get-Verified $m.Url $bundle $m.BundleSha256
    Extract-Entries $bundle @{ $m.ZipEntry = $m.Name } $ModelDir
    Remove-Item $bundle -ErrorAction SilentlyContinue
    if (-not (Test-Sha256 $dest $m.ModelSha256)) {
        Remove-Item $dest -ErrorAction SilentlyContinue
        throw "Extracted $($m.Name) failed SHA-256 verification"
    }
    Write-Host "Done    data\models\$($m.Name)"
}
