# FastLayer 接入 FastPose_Type1

## 1. 先分清两种更新

### A. FastLayer 已经有 `pose_AI` 入口

只需要替换两个文件，不改 FastLayer 代码：

```text
tools\pose_AI\EXE\FastPose_Type1.exe
tools\pose_AI\Models\FastPose_Type1.onnx
```

这是给已经集成好的 FastLayer 版本用的。

### B. FastLayer 还没有 `pose_AI` 入口

这时只放 exe/onnx 不会出现按钮，FastLayer 必须更新调用代码和 UI。
AI 部分已经封装在 exe 里，FastLayer 不需要链接 ONNX Runtime，也不需要 Python。

## 2. 调用链

```text
FastLayer UI
  -> 导出当前零件为二进制 STL（必须保持三角面顺序）
  -> 生成 query.json（禁支撑面索引，空数组合法）
  -> CreateProcessW 启动 FastPose_Type1.exe
  -> 等待进程结束（上限 120 秒）
  -> 读取 output-dir\result.json
  -> 取 panels.conditioned.directions（256 个单位向量，按方向表顺序）
  -> FastLayer 自己按权重/几何规则评估这些方向并选一个应用
```

FastLayer 只做“导出、调用、读 JSON、评估并应用旋转”，模型推理全部在 exe 内完成。

> 实测 FastLayer 7.26.12.09：二进制里只有 `panels` / `conditioned` / `directions`
> 这几个字段名，**不读** `recommended`、`build_up`、`direction_indices`、`top_k`。
> 所以 `directions` 必须是 256 个单位向量，顺序与方向表一致；推荐结果由 FastLayer 自己重算。

## 2.1 实测调用记录（2026-12-10）

FastLayer 真实下发的命令（工作目录就是 `...\tools\pose_AI\EXE`）：

```text
cwd  = <FastLayer>\tools\pose_AI\EXE
argv = --mesh       C:/Users/<user>/AppData/Local/Temp/FastLayer7-XXXXXX/part.stl
       --query      C:/Users/<user>/AppData/Local/Temp/FastLayer7-XXXXXX/query.json
       --output-dir C:/Users/<user>/AppData/Local/Temp/FastLayer7-XXXXXX
       --model      <FastLayer>/tools/pose_AI/Models/FastPose_Type1.onnx
```

- `query.json` 在“常规”模式下是空约束：`{"no_support":{"face_indices":[]}}`
- `part.stl` 是 FastLayer 从当前零件导出的二进制 STL
- 用同一份输入离线复跑新版包：`exit=0`，`recommended_direction_index=250`，`directions=256`
- 同一台机器上，旧包（2026-12-03）和新包都是 `exit=0`，FastLayer 都提示“未找到可用姿态”

结论：exe/onnx 这一侧调用是通的；如果 FastLayer 仍提示“未找到可用姿态”，
要查的是 FastLayer 自己的候选评估（参数权重、离地高度、支撑角度、平台范围），
不是 PyInstaller 打包或 ONNX 推理。

## 3. 文件位置

```text
<FastLayer>\tools\pose_AI\EXE\FastPose_Type1.exe
<FastLayer>\tools\pose_AI\Models\FastPose_Type1.onnx
```

## 4. 命令行契约

```powershell
FastPose_Type1.exe `
  --mesh "临时目录\part.stl" `
  --query "临时目录\query.json" `
  --output-dir "临时目录\out" `
  --model "<FastLayer>\tools\pose_AI\Models\FastPose_Type1.onnx"
```

| 参数 | 必填 | 说明 |
|---|---|---|
| `--mesh` | 是 | 二进制 STL 路径，路径可含空格和中文 |
| `--query` | 是 | 禁支撑面 JSON |
| `--output-dir` | 是 | 输出目录，程序会写 `result.json` |
| `--model` | 是 | `FastPose_Type1.onnx` 路径 |
| `--top-k` | 否 | 默认 256 |
| `--threshold` | 否 | 覆盖 ONNX 内阈值 |
| `--seed` | 否 | 默认 20261202，固定采样 |
| `--material` | 否 | 默认 `AlSi10Mg` |
| `--process-mode` | 否 | `standard` / `am_build` |
| `--rules` | 否 | 工艺规则 JSON 覆盖 |

## 5. 输入 query.json

面号是 STL 三角面顺序，从 0 开始：

```json
{"no_support":{"face_indices":[0,12,35]}}
```

没有禁支撑面时传空数组：

```json
{"no_support":{"face_indices":[]}}
```

注意：`face_indices` 必须和传给 exe 的 STL 三角面顺序一致。FastLayer 如果重新三角化或导出时改变面顺序，query mask 会错位。最稳妥的流程是先把零件导出成 STL，再在这个 STL 的面上做选择，或维护“选中面 -> 导出 STL 面号”的映射。

## 6. 输出 result.json

顶层字段：

```text
schema_version
status              ok | no_solution | error
input               mesh/query/triangle_count/selected_face_count/...
conditioned         Top-1、候选排序、top_k
recommended         最终可行方向（可能为 null）
panels.conditioned  directions + direction_indices + top_k
```

FastLayer 最常用的是：

```json
{
  "status": "ok",
  "recommended": {
    "direction_index": 107,
    "build_up": [0.677, -0.718, 0.160],
    "actual_feasible": true,
    "support_area_mm2": 905.0,
    "query_violation_count": 0,
    "rotation_input_to_build": [[...],[...],[...]]
  },
  "panels": {
    "conditioned": {
      "directions": [[0.677, -0.718, 0.160], ...],
      "direction_indices": [178, 165, 107, ...]
    }
  }
}
```

- `panels.conditioned.directions`：按推荐顺序返回的 1..256 个单位向量。
- `recommended.build_up`：最终推荐方向，输入网格坐标系。
- `recommended.rotation_input_to_build`：可直接用于预览/应用的 3x3 旋转矩阵。
- `conditioned.top1_direction_index`：模型 Top-1；可能被几何复核淘汰。
- `conditioned.top1_actual_feasible`：Top-1 是否实际可行。
- `status == "no_solution"`：没有候选通过几何复核，退出码仍为 0。
- `status == "error"`：输入/模型/运行错误，退出码为 1，`error.message` 有原因。

## 7. FastLayer 侧需要实现的步骤

1. 在位姿/摆放模块加一个“AI 位姿推荐”按钮或菜单。
2. 把当前零件导出为二进制 STL，放在临时目录。
3. 收集用户选中的禁支撑面，生成 `query.json`；没选就传空数组。
4. 用 `CreateProcessW` 启动 exe，工作目录设为 exe 所在目录，隐藏控制台，等待最多 120 秒。
5. 读取 `out\result.json`；`status=ok` 时取 `panels.conditioned.directions`，优先用 `recommended`。
6. 用 `rotation_input_to_build` 或 `build_up` 旋转零件到平台 `+Z`，显示预览，由用户确认。

调用应放在工作线程里，避免 3–5 秒推理阻塞 UI。

## 8. C++ 调用示例

```cpp
std::wstring cmd =
    L"\"" + exePath + L"\""
    L" --mesh \"" + meshPath + L"\""
    L" --query \"" + queryPath + L"\""
    L" --output-dir \"" + outDir + L"\""
    L" --model \"" + modelPath + L"\"";

STARTUPINFOW si{};
si.cb = sizeof(si);
si.dwFlags = STARTF_USESHOWWINDOW;
si.wShowWindow = SW_HIDE;
PROCESS_INFORMATION pi{};

std::wstring workDir = exeDir;
if (!CreateProcessW(
        nullptr,
        cmd.data(),
        nullptr,
        nullptr,
        FALSE,
        CREATE_NO_WINDOW,
        nullptr,
        workDir.c_str(),
        &si,
        &pi)) {
    // GetLastError() -> 显示错误
    return;
}

DWORD wait = WaitForSingleObject(pi.hProcess, 120000);
if (wait == WAIT_TIMEOUT) {
    TerminateProcess(pi.hProcess, 1);
    // 显示“推理超时”
}

DWORD exitCode = 1;
GetExitCodeProcess(pi.hProcess, &exitCode);
CloseHandle(pi.hThread);
CloseHandle(pi.hProcess);

// 读取 outDir\result.json
// exitCode == 0 且 status == "ok"/"no_solution" 为正常
// exitCode != 0 或 status == "error" 显示 error.message
```

JSON 解析可以用 FastLayer 现有的 JSON 库；如果没有，使用单头文件 `nlohmann/json` 即可。

## 9. 坐标和旋转

- 输入 STL、`build_up`、`directions` 使用同一个输入网格坐标系。
- `build_up` 是“打印向上方向”，FastLayer 需要把该方向转到平台 `+Z`。
- `rotation_input_to_build` 已经是输入坐标系到构建坐标系的旋转矩阵，可直接用于预览。
- 只确定构建方向；绕 Z 的 yaw 和最终平移仍由 FastLayer/工艺员决定。

## 10. 错误、超时和日志

- 退出码 0：成功，包括 `no_solution`。
- 退出码 1：输入/模型/运行错误；`result.json` 中 `status=error`。
- 超时：FastLayer 终止子进程并提示；正常单件在本机约 3–5 秒。
- 路径含空格/中文时必须加引号。
- 建议 FastLayer 把 exe 的 stdout/stderr 和 `result.json` 一起写入日志目录，便于现场排查。

## 11. 最小验证

```powershell
& "<FastLayer>\tools\pose_AI\EXE\FastPose_Type1.exe" `
  --mesh "D:\proj\pos_set_latest\examples\shape_0223_minimal\part.stl" `
  --query "D:\proj\pos_set_latest\examples\shape_0223_minimal\query.json" `
  --output-dir "$env:TEMP\fastpose_test\out" `
  --model "<FastLayer>\tools\pose_AI\Models\FastPose_Type1.onnx"
```

预期：退出码 0，`status=ok`，Top-1 `178` 被几何复核淘汰，最终推荐 `107`，返回 256 个方向。

## 12. 版本约束

- `schema_version` 当前为 `fastpose_cli_v1`。
- EXE 和 ONNX 必须成对替换，不要新旧混用。
- 不要使用 Wine 编译的 EXE；真实 Windows 上会报 `onnxruntime_pybind11_state` DLL 初始化失败。
- 纯 CPU 运行，不需要安装 Python 或 ONNX Runtime。

## 13. 纯 C++ 前向版（绕开绿盾 / PyInstaller）

PyInstaller 的 EXE 会自解压到 `%TEMP%\_MEIxxxx`，容易被终端管控软件（绿盾）按
"未签名 + 自解压 + 高熵"拦下或静默杀掉。纯 C++ 版没有这个问题：

| 项目 | PyInstaller onefile | PyInstaller onedir | 纯 C++ |
|---|---:|---:|---:|
| 交付体积 | 75 MB | 76 MB | **8 MB（zip）** |
| 启动到出结果（sample 19k 面） | 2.9 s | 1.1 s | **0.88 s** |
| 启动到出结果（turbine 316k 面） | 4.1 s | 2.5 s | **0.87 s** |
| `--help` 冷启动 | 1.70 s | 0.20 s | **0.03 s** |
| 是否解压到 `%TEMP%` | 是 | 否 | **否** |
| 是否依赖 Python 运行时 | 是（内嵌） | 是（内嵌） | **否** |

### 部署结构

```text
tools\pose_AI\EXE\FastPose_Type1.exe
tools\pose_AI\EXE\onnxruntime.dll
tools\pose_AI\EXE\onnxruntime_providers_shared.dll
tools\pose_AI\Models\FastPose_Type1.onnx
```

多出来的两个 DLL 必须和 EXE 同目录，FastLayer 的调用代码不用改，命令行参数和
`result.json` 结构完全一致。

### 与 Python 版的差别

- 只做权重前向：`recommended` 恒为 `null`，`process.verification` 为 `none_forward_only`，
  不做几何复核，也不输出 `support_area_mm2` / `query_violation_count`。
- 采样随机数与 NumPy PCG64 不同（改用 SplitMix64），所以 Top-1 数值可能与 Python 版不同
  （sample 空 query：C++ 55 / Python 246；turbine：223 / 224）。方向集合与排序规则一致。
- 输入支持 `.stl`（binary/ascii）和 `.ply`（ascii / binary_little_endian，float32 或 float64，
  可带法线/颜色属性，支持多边形面 fan 三角化）。

### 交付物

- `artifacts\FastPose_Type1_CPP_update.zip`：直接铺到 `tools\pose_AI\` 的更新包。
- `artifacts\FastPose_Type1_CPP_standalone.zip`：带 `test\sample.stl` 和 `一键测试.bat` 的独立测试包。

重新构建：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File native\build_forward.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File native\package_delivery.ps1
```
