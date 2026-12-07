# Downloads the P2 MediaPipe vision task models into data\models, pinned by SHA-256.
# Designed to be run standalone or merged into scripts\setup-deps.ps1 for v0.4.0.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$ModelBase = "https://storage.googleapis.com/mediapipe-models"
$P2Models = @(
    @{
        Name   = "selfie_multiclass_256x256.tflite"
        Url    = "$ModelBase/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite"
        Sha256 = "C6748B1253A99067EF71F7E26CA71096CD449BAEFA8F101900EA23016507E0E0"
    },
    @{
        Name   = "selfie_segmenter_landscape.tflite"
        Url    = "$ModelBase/image_segmenter/selfie_segmenter_landscape/float16/1/selfie_segmenter_landscape.tflite"
        Sha256 = "490E9EA734313E0DE10FA0CD9E3C6133E36EA4DB2B7A49BDE9EF019F72796B8E"
    },
    @{
        Name   = "hand_landmarker.task"
        Url    = "$ModelBase/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        Sha256 = "FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1"
    },
    @{
        Name   = "pose_landmarker_lite.task"
        Url    = "$ModelBase/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
        Sha256 = "59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A"
    }
)

$Root = Split-Path $PSScriptRoot -Parent
$ModelDir = Join-Path $Root "data\models"
New-Item -ItemType Directory -Force $ModelDir | Out-Null

function Get-Verified($Url, $Path, $Sha256) {
    if ((Test-Path $Path) -and (Get-FileHash $Path -Algorithm SHA256).Hash -eq $Sha256) {
        Write-Host "OK      $(Split-Path $Path -Leaf)"
        return
    }
    Write-Host "Fetch   $Url"
    Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $Path
    $actual = (Get-FileHash $Path -Algorithm SHA256).Hash
    if ($actual -ne $Sha256) {
        Remove-Item $Path
        throw "SHA-256 mismatch for ${Url}: got $actual"
    }
    Write-Host "Done    $(Split-Path $Path -Leaf)"
}

foreach ($model in $P2Models) {
    Get-Verified $model.Url (Join-Path $ModelDir $model.Name) $model.Sha256
}
