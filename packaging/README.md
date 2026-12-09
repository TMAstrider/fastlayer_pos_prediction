# FastPose Windows integration package

The software integration needs exactly two runtime files:

```text
tools\pose_AI\EXE\FastPose_Type1.exe
tools\pose_AI\Models\FastPose_Type1.onnx
```

The ONNX graph contains the neural network, input normalization, and the fixed
256 candidate directions. The EXE contains point sampling, STL/OBJ parsing,
deterministic protected-face verification, and JSON output. PyTorch and the
`.pt` checkpoint are build-time or Linux-only files and are not shipped to the
Windows client.

The Chinese delivery contract is also available in
[`FastPose_Type1_交付说明.md`](FastPose_Type1_交付说明.md). It includes the
required empty-query behavior, result schema, exit codes, and Windows offline
validation checklist.

## 1. Export ONNX on Linux

```bash
python -m pip install -r requirements-export.txt
python scripts/export_onnx_model.py \
  --bundle inference_bundle \
  --output artifacts/fastpose_windows/Models/FastPose_Type1.onnx \
  --force
python scripts/verify_onnx_model.py \
  --model artifacts/fastpose_windows/Models/FastPose_Type1.onnx
```

## 2. Build the EXE on Windows

PyInstaller does not produce normal Windows executables when run directly on
Linux. Build the EXE on a Windows x64 machine, Windows VM, or Windows CI:

```powershell
.\packaging\build_windows.ps1
```

The script creates `.venv-fastpose`. When the ONNX file is absent after a clean
clone, it exports the model from the tracked inference bundle, verifies the
ONNX and PyTorch rankings, and then builds the EXE. Pass `-ForceExport` to
rebuild the ONNX even when the file already exists.

The result is:

```text
artifacts\fastpose_windows\
  EXE\FastPose_Type1.exe
  Models\FastPose_Type1.onnx
```

The repository also contains
`.github/workflows/build-fastpose-windows.yml`. Pushing the repository and
running that workflow produces the same two files as downloadable artifacts.

## 3. Integration command

```powershell
.\FastPose_Type1.exe `
  --mesh "E:\FastLayer\tools\pose_AI\EXE\test.stl" `
  --query "E:\FastLayer\tools\pose_AI\EXE\query.json" `
  --output-dir "E:\FastLayer\tools\pose_AI\EXE\out" `
  --model "E:\FastLayer\tools\pose_AI\Models\FastPose_Type1.onnx"
```

On success, exit code is `0` and the application writes
`out\result.json`. FastLayer reads candidates from
`panels.conditioned.directions`; by default the EXE returns all 256 directions
in recommendation order. The first deterministic feasible pose is also
available in:

```json
{
  "recommended": {
    "direction_index": 107,
    "build_up": [0.677, -0.718, 0.160],
    "actual_feasible": true
  }
}
```

If no candidate passes deterministic query verification, exit code remains
`0`, `status` is `no_solution`, and `recommended` is `null`. Invalid input,
missing model files, or incompatible model metadata produce exit code `1` and
an error `result.json`.

The EXE uses CPU ONNX Runtime and does not require CUDA. FastLayer must still
perform its full support, collision, slicing, and process verification before
accepting the recommendation.

`face_indices: []` is valid and produces an all-zero query mask. The current
acceptance test runs in a few seconds on CPU, below the required 120-second
limit.
