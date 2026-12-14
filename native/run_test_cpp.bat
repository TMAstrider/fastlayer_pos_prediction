@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "EXE=%~dp0EXE\FastPose_Type1.exe"
set "MODEL=%~dp0Models\FastPose_Type1.onnx"
set "MESH=%~dp0test\sample.stl"

if not exist "%EXE%" (
  echo [FAIL] missing %EXE%
  exit /b 1
)
if not exist "%MODEL%" (
  echo [FAIL] missing %MODEL%
  exit /b 1
)
if not exist "%MESH%" (
  echo [FAIL] missing %MESH%
  exit /b 1
)

echo [1/3] empty query
"%EXE%" --mesh "%MESH%" --query "%~dp0test\query_empty.json" --output-dir "%~dp0out\empty" --model "%MODEL%"
if errorlevel 1 exit /b 1

echo [2/3] marked query
"%EXE%" --mesh "%MESH%" --query "%~dp0test\query_marked.json" --output-dir "%~dp0out\marked" --model "%MODEL%"
if errorlevel 1 exit /b 1

echo [3/3] verify
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0verify_cpp.ps1"
if errorlevel 1 exit /b 1

echo.
echo [PASS] FastPose standalone test completed.
echo results: %~dp0out\empty\result.json
echo          %~dp0out\marked\result.json
endlocal
exit /b 0
