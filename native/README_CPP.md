# FastPose_Type1 纯 C++ 前向版（无 Python）

本包不包含 Python、不包含 PyInstaller、不会解压到 `%TEMP%`。
单个 500 KB 的 EXE + 官方 `onnxruntime.dll`，启动约 0.02 s，冷启动到出结果 0.8–3 s。

## 目录结构（与 FastLayer 现有约定一致）

```
tools\pose_AI\EXE\FastPose_Type1.exe
tools\pose_AI\EXE\onnxruntime.dll
tools\pose_AI\EXE\onnxruntime_providers_shared.dll
tools\pose_AI\Models\FastPose_Type1.onnx
```

三个 `EXE` 目录下的文件必须放在一起（DLL 与 EXE 同目录才会被加载）。
ROS 之外的机器若缺少 VC 运行库也没关系：EXE 用 `/MT` 静态链接 CRT。

## 命令行

与原来的调用格式完全一致：

```
FastPose_Type1.exe --mesh "E:\...\test.stl" --query "E:\...\query.json" --output-dir "E:\...\out" --model "E:\...\Models\FastPose_Type1.onnx"
```

可选参数：`--seed <int>`（默认 20260601）、`--threshold <float>`（覆盖 onnx metadata 里的 0.5）、
`--top-k <int>`、`--material <AlSi10Mg|316L|TC4>`、`--process-mode <am_build|post_process>`。

## 输入格式

- 网格：`.stl`（binary / ascii）、`.ply`（ascii / binary_little_endian，`float` 或 `double` 坐标，
  允许附加法线、颜色等属性，面片支持三角/多边形，多边形按 fan 三角化）。
- query：`{"no_support": {"face_indices": [...]}}`，也接受外面再套一层 `{"query": {...}}`。

## 输出

`--output-dir` 下生成 `result.json` 和回显的 `query.json`。
`result.json` 的字段与 Python 版一致，`panels.conditioned` 内含 256 条：
`directions` / `direction_indices` / `score` / `predicted_violation_probability`，
以及 `threshold`、`top1_direction_index`、`top1_build_up`、
`predicted_feasible_direction_count`、`has_predicted_feasible`。

FastLayer 只读 `panels.conditioned.directions`，本包完全满足。

## 与 Python 版的差别（重要）

1. **只做权重前向**，不做几何复核：
   - `recommended` 固定为 `null`
   - `process.verification` 为 `"none_forward_only"`
   - 不输出 `support_area_mm2`、`query_violation_count` 等复核字段
2. **Top-1 数值可能与 Python 版不同**（例如 sample.stl 空 query：C++ 得 55，Python 得 246）。
   原因是采样器的随机数发生器不同：Python 用 NumPy PCG64，本实现用 SplitMix64。
   两者都是"按面积加权 + 单位三角形内均匀"，统计上等价，但逐点不同，
   而该模型对 4096 点的具体取值敏感——Python 版自己换 seed 也会漂移
   （seed=1 得 4，seed=2 得 254）。要求逐元素对拍时才需要关心这一点。
3. 递进的 256 方向集合、排序规则（可行组按 score 降序、不可行组按 prob 升序 + score 降序）
   与 Python 版一致。

## 已验证

在同一台机器上对 `sample.stl`（19,218 面）和 `turbine.stl`（316,516 面）各跑了
STL、PLY-ascii、PLY-binary(float32)、PLY-binary(float64)，四者
`direction_indices` 全文一致、`directions` 最大绝对差 0。

## 自检

```
一键测试.bat
```

期望输出（C++ 版，seed 默认值）：

```
empty  : PASS, 256 directions, top1 = 55
marked : PASS, 256 directions, top1 = 178
```

注意 C++ 版的 top1 与 Python 版不同（见上），所以自检只校验结构与 256 方向完整性。
