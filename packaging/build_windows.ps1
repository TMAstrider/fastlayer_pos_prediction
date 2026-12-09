param(
    [string]$Python = "py",
    [string]$OutputDir = "artifacts\fastpose_windows",
    [switch]$ForceExport
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$OutputRoot = if ([IO.Path]::IsPathRooted($OutputDir)) {
    $OutputDir
} else {
    Join-Path $RepoRoot $OutputDir
}
$ModelPath = Join-Path $OutputRoot "Models\FastPose_Type1.onnx"
$ExeDir = Join-Path $OutputRoot "EXE"
$BuildDir = Join-Path $OutputRoot "build"

if (-not (Test-Path ".venv-fastpose")) {
    & $Python -3.11 -m venv .venv-fastpose
}

$VenvPython = Join-Path $RepoRoot ".venv-fastpose\Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip

if ($ForceExport -or -not (Test-Path $ModelPath)) {
    & $VenvPython -m pip install -r requirements-export.txt
    & $VenvPython scripts/export_onnx_model.py `
        --bundle inference_bundle `
        --output $ModelPath `
        --force
    & $VenvPython scripts/verify_onnx_model.py `
        --model $ModelPath
}

& $VenvPython -m pip install -r requirements-windows-build.txt

& $VenvPython -m PyInstaller `
    --clean `
    --noconfirm `
    --distpath $ExeDir `
    --workpath $BuildDir `
    packaging\FastPose_Type1.spec

$Exe = Join-Path $ExeDir "FastPose_Type1.exe"
if (-not (Test-Path $Exe)) {
    throw "PyInstaller did not create $Exe"
}

Write-Host "Built:"
Write-Host "  $Exe"
Write-Host "  $ModelPath"
