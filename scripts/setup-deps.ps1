# Downloads libmediapipe.dll and all 6 official MediaPipe models (BlazeFace,
# Selfie Segmentation, Hand Landmarker, Pose Landmarker), pinned by SHA-256.
# MediaPipe publishes no standalone Windows C library, so the DLL comes from the
# official PyPI wheel, which is a zip file. Python is not required.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$MediaPipeVersion = "1.2.0"
$WheelUrl = "https://files.pythonhosted.org/packages/cf/6c/732afe8609600ef23c9ef0d4772b560841268a6c5f3386769c503da7b492/mediapipe-$MediaPipeVersion-py3-none-win_amd64.whl"
$WheelSha256 = "D03D01E1DEE45C358D3C41F2A02ACA840E469659EAD5B2A4222B431069F19D64"

$ModelBase = "https://storage.googleapis.com/mediapipe-models"
$Models = @(
    @{ Name = "blaze_face_short_range.tflite"; Url = "$ModelBase/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"; Sha256 = "B4578F35940BF5A1A655214A1CCE5CAB13EBA73C1297CD78E1A04C2380B0152F" },
    @{ Name = "blaze_face_full_range.tflite"; Url = "$ModelBase/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite"; Sha256 = "3698B18F063835BC609069EF052228FBE86D9C9A6DC8DCB7C7C2D69AED2B181B" },
    @{ Name = "selfie_multiclass_256x256.tflite"; Url = "$ModelBase/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite"; Sha256 = "C6748B1253A99067EF71F7E26CA71096CD449BAEFA8F101900EA23016507E0E0" },
    @{ Name = "selfie_segmenter_landscape.tflite"; Url = "$ModelBase/image_segmenter/selfie_segmenter_landscape/float16/1/selfie_segmenter_landscape.tflite"; Sha256 = "490E9EA734313E0DE10FA0CD9E3C6133E36EA4DB2B7A49BDE9EF019F72796B8E" },
    @{ Name = "hand_landmarker.task"; Url = "$ModelBase/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"; Sha256 = "FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1" },
    @{ Name = "pose_landmarker_lite.task"; Url = "$ModelBase/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"; Sha256 = "59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A" }
)

$Root = Split-Path $PSScriptRoot -Parent
$MediaPipeDir = Join-Path $Root "external\mediapipe"
$ModelDir = Join-Path $Root "data\models"
New-Item -ItemType Directory -Force $MediaPipeDir, $ModelDir | Out-Null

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
}

foreach ($model in $Models) {
    Get-Verified $model.Url (Join-Path $ModelDir $model.Name) $model.Sha256
}

$Dll = Join-Path $MediaPipeDir "libmediapipe.dll"
$Stamp = Join-Path $MediaPipeDir "VERSION"
if ((Test-Path $Dll) -and (Test-Path $Stamp) -and (Get-Content $Stamp) -eq $MediaPipeVersion) {
    Write-Host "OK      libmediapipe.dll $MediaPipeVersion"
    exit 0
}

$Wheel = Join-Path $env:TEMP "mediapipe-$MediaPipeVersion-win_amd64.whl"
Get-Verified $WheelUrl $Wheel $WheelSha256

Add-Type -AssemblyName System.IO.Compression.FileSystem
$Zip = [IO.Compression.ZipFile]::OpenRead($Wheel)
try {
    $Wanted = @{
        "mediapipe/tasks/c/libmediapipe.dll"                       = "libmediapipe.dll"
        "mediapipe-$MediaPipeVersion.dist-info/licenses/LICENSE"   = "LICENSE"
        "mediapipe-$MediaPipeVersion.dist-info/licenses/NOTICE"    = "NOTICE"
    }
    foreach ($entry in $Wanted.GetEnumerator()) {
        $item = $Zip.GetEntry($entry.Key)
        if (-not $item) { throw "$($entry.Key) is missing from the wheel" }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($item, (Join-Path $MediaPipeDir $entry.Value), $true)
    }
} finally {
    $Zip.Dispose()
}
Remove-Item $Wheel
Set-Content $Stamp $MediaPipeVersion
Write-Host "Done    external\mediapipe\libmediapipe.dll $MediaPipeVersion"
