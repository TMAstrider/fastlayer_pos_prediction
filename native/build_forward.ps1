param(
    [string]$OrtRoot = "C:\Temp\ort\extracted\onnxruntime-win-x64-1.32.0",
    [string]$Configuration = "Release"
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

if (-not (Test-Path -LiteralPath (Join-Path $OrtRoot "include\onnxruntime_cxx_api.h"))) {
    throw "ONNX Runtime headers not found under $OrtRoot"
}

$jsonHeader = Join-Path $here "third_party\nlohmann\json.hpp"
if (-not (Test-Path -LiteralPath $jsonHeader)) {
    Write-Host "nlohmann/json header missing, downloading v3.11.2..."
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $jsonHeader) | Out-Null
    try {
        Invoke-WebRequest -UseBasicParsing `
            -Uri "https://raw.githubusercontent.com/nlohmann/json/v3.11.2/single_include/nlohmann/json.hpp" `
            -OutFile $jsonHeader
    } catch {
        throw "Failed to download nlohmann/json: $($_.Exception.Message). Place json.hpp (v3.11.2) at $jsonHeader and retry."
    }
}

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$install = & $vswhere -latest -products * `
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
    -property installationPath
if (-not $install) {
    throw "No Visual Studio installation with the x64 C++ toolchain"
}
$vcvars = Join-Path $install "VC\Auxiliary\Build\vcvars64.bat"

$flags = if ($Configuration -eq "Debug") { "/Od /Zi" } else { "/O2" }
$batch = Join-Path $here "build_forward.bat"
@"
@echo off
call "$vcvars" >nul
cl /nologo $flags /MT /EHsc /std:c++17 fastpose_forward.cpp /I"$OrtRoot\include" /I"$here\third_party" /link /LIBPATH:"$OrtRoot\lib" onnxruntime.lib bcrypt.lib /OUT:dist\FastPose_Type1.exe
"@ | Set-Content -LiteralPath $batch -Encoding ASCII
cmd /c "`"$batch`""
if ($LASTEXITCODE -ne 0) {
    throw "cl.exe failed with exit code $LASTEXITCODE"
}

$dist = Join-Path $here "dist"
Copy-Item (Join-Path $OrtRoot "lib\onnxruntime.dll") $dist -Force
Copy-Item (Join-Path $OrtRoot "lib\onnxruntime_providers_shared.dll") $dist -Force
Write-Host "Built: $(Join-Path $dist 'FastPose_Type1.exe')"
