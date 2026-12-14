param(
    [string]$Dist = "",
    [string]$Onnx = "",
    [string]$SampleStl = "C:\Temp\fp_test\sample.stl",
    [string]$QueryEmpty = "C:\Temp\fp_test\query_empty.json",
    [string]$QueryMarked = "C:\Temp\fp_test\query_marked.json",
    [string]$OutRoot = ""
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Split-Path -Parent $here
if (-not $Dist) { $Dist = Join-Path $here "dist" }
if (-not $Onnx) { $Onnx = Join-Path $repo "artifacts\fastpose_windows\Models\FastPose_Type1.onnx" }
if (-not $OutRoot) { $OutRoot = Join-Path $repo "artifacts" }

foreach ($path in @($Dist, $Onnx, $SampleStl, $QueryEmpty, $QueryMarked)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "missing input: $path" }
}

$update = Join-Path $OutRoot "FastPose_Type1_CPP_update"
$standalone = Join-Path $OutRoot "FastPose_Type1_CPP_standalone"
foreach ($dir in @($update, $standalone)) {
    if (Test-Path -LiteralPath $dir) { Remove-Item -LiteralPath $dir -Recurse -Force }
}

function Copy-Payload([string]$target) {
    $exeDir = Join-Path $target "EXE"
    $modelDir = Join-Path $target "Models"
    New-Item -ItemType Directory -Force -Path $exeDir, $modelDir | Out-Null
    Copy-Item -LiteralPath (Join-Path $Dist "FastPose_Type1.exe") $exeDir -Force
    Copy-Item -LiteralPath (Join-Path $Dist "onnxruntime.dll") $exeDir -Force
    Copy-Item -LiteralPath (Join-Path $Dist "onnxruntime_providers_shared.dll") $exeDir -Force
    Copy-Item -LiteralPath $Onnx $modelDir -Force
    Copy-Item -LiteralPath (Join-Path $here "README_CPP.md") (Join-Path $target "README_FastPose_CPP.md") -Force
}

function Write-Sums([string]$target) {
    $lines = Get-ChildItem -LiteralPath $target -Recurse -File |
        Where-Object { $_.Name -ne "SHA256SUMS.txt" } |
        Sort-Object FullName |
        ForEach-Object {
            $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            $rel = $_.FullName.Substring($target.Length + 1).Replace('\', '/')
            "$hash  $rel"
        }
    Set-Content -LiteralPath (Join-Path $target "SHA256SUMS.txt") -Value $lines -Encoding ASCII
}

# --- update package: drop-in replacement for tools\pose_AI ---
Copy-Payload $update
Write-Sums $update

# --- standalone test package ---
Copy-Payload $standalone
$testDir = Join-Path $standalone "test"
New-Item -ItemType Directory -Force -Path $testDir | Out-Null
Copy-Item -LiteralPath $SampleStl (Join-Path $testDir "sample.stl") -Force
Copy-Item -LiteralPath $QueryEmpty (Join-Path $testDir "query_empty.json") -Force
Copy-Item -LiteralPath $QueryMarked (Join-Path $testDir "query_marked.json") -Force
Copy-Item -LiteralPath (Join-Path $here "verify_cpp.ps1") $standalone -Force
Copy-Item -LiteralPath (Join-Path $here "run_test_cpp.bat") (Join-Path $standalone "run_test.bat") -Force
Copy-Item -LiteralPath (Join-Path $here "run_test_cpp.bat") (Join-Path $standalone ([string]([char]0x4E00) + [char]0x952E + [char]0x6D4B + [char]0x8BD5 + ".bat")) -Force
Write-Sums $standalone

$zipUpdate = Join-Path $OutRoot "FastPose_Type1_CPP_update.zip"
$zipStandalone = Join-Path $OutRoot "FastPose_Type1_CPP_standalone.zip"
foreach ($zip in @($zipUpdate, $zipStandalone)) {
    if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Force }
}

Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
function New-Zip([string]$source, [string]$zipPath) {
    $archive = [System.IO.Compression.ZipFile]::Open($zipPath, "Create")
    try {
        Get-ChildItem -LiteralPath $source -Recurse -File | Sort-Object FullName | ForEach-Object {
            $relative = $_.FullName.Substring($source.Length + 1).Replace("\", "/")
            $entry = $archive.CreateEntry($relative, [System.IO.Compression.CompressionLevel]::Optimal)
            $stream = $entry.Open()
            try {
                $bytes = [System.IO.File]::ReadAllBytes($_.FullName)
                $stream.Write($bytes, 0, $bytes.Length)
            } finally {
                $stream.Dispose()
            }
        }
    } finally {
        $archive.Dispose()
    }
}

New-Zip $update $zipUpdate
New-Zip $standalone $zipStandalone

foreach ($zip in @($zipUpdate, $zipStandalone)) {
    $hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
    $size = (Get-Item -LiteralPath $zip).Length
    Write-Host ("{0}`n  size = {1:N0} bytes`n  sha256 = {2}" -f $zip, $size, $hash)
}
