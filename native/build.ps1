param(
    [string]$Configuration = "Release"
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $vswhere)) {
    throw "vswhere.exe not found; install Visual Studio Build Tools with the C++ workload"
}
$install = & $vswhere -latest -products * `
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
    -property installationPath
if (-not $install) {
    throw "No Visual Studio installation with the x64 C++ toolchain"
}
$vcvars = Join-Path $install "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path -LiteralPath $vcvars)) {
    throw "vcvars64.bat not found under $install"
}

$flags = if ($Configuration -eq "Debug") { "/Od /Zi" } else { "/O2" }
$command = "`"$vcvars`" >nul && cl /nologo $flags /LD /EHsc /std:c++17 raster_union.cpp /link /OUT:raster_union.dll"
cmd /c $command
if ($LASTEXITCODE -ne 0) {
    throw "cl.exe failed with exit code $LASTEXITCODE"
}

$dll = Join-Path $here "raster_union.dll"
if (-not (Test-Path -LiteralPath $dll)) {
    throw "Build finished without producing raster_union.dll"
}
Write-Host "Built: $dll"
