# FastPose Type1 交付说明

本交付用于 FastLayer 的 `FastPose_Type1` 位姿推荐命令。客户端为 Windows
x64、离线、CPU 运行，只替换以下两个文件，不需要 Python、PyTorch 或额外的
DLL 目录：

```text
tools\pose_AI\EXE\FastPose_Type1.exe
tools\pose_AI\Models\FastPose_Type1.onnx
```

## 命令行

```powershell
.\FastPose_Type1.exe `
  --mesh "E:\FastLayer\tools\pose_AI\EXE\test.stl" `
  --query "E:\FastLayer\tools\pose_AI\EXE\query.json" `
  --output-dir "E:\FastLayer\tools\pose_AI\EXE\out" `
  --model "E:\FastLayer\tools\pose_AI\Models\FastPose_Type1.onnx"
```

输入 STL 必须是二进制 STL。query 中的面号按 STL 三角面顺序从 0 开始。
路径可以包含空格和中文。

有禁支撑面时：

```json
{
  "no_support": {
    "face_indices": [0, 12, 35]
  }
}
```

没有标记禁支撑面时使用空数组，程序会生成全零 query mask，并继续正常推理：

```json
{
  "no_support": {
    "face_indices": []
  }
}
```

## 输出

成功时先写完 `result.json`，再返回退出码 `0`。失败时返回非零退出码，并把
错误原因写到 `stderr`，同时尽可能写入 `result.json`。

FastLayer 使用的候选方向在：

```text
result.json
  panels.conditioned.directions
```

默认按模型推荐顺序返回 256 个单位向量，每一项格式为 `[x, y, z]`，坐标定义
和正负方向沿用原版。FastLayer 负责把该方向转到平台 `+Z`。

结果还提供：

```text
panels.conditioned.direction_indices
conditioned.top1_direction_index
recommended
recommended.build_up
recommended.rotation_input_to_build
recommended.actual_feasible
recommended.query_violation_count
recommended.support_area_mm2
```

模型 Top-K 只是预筛选。EXE 会用当前 4096 点采样输入对应的 STL 面索引做
保护面确定性复核，并从完整排序中选择第一个实际可行方向。若 256 个候选都
不满足 query，`status` 为 `no_solution`，`recommended` 为 `null`，退出码仍
为 `0`，FastLayer 应显示无解。

## 模型内容

ONNX 内包含：

- 查询条件模型的面积评分网络和 query violation 网络；
- 4096 点输入的归一化；
- 固定的 256 个候选方向。

EXE 内包含：

- 二进制 STL 读取和确定性表面采样；
- ONNX Runtime CPU 执行环境；
- query mask 构造；
- 保护面支撑源复核；
- 候选排序、JSON 输出和错误处理。

## 验证要求

交付前应分别验证：

1. `face_indices: []` 的未标记零件；
2. 至少一个有禁支撑面的零件；
3. 路径带空格和中文；
4. FastLayer 能读取 `panels.conditioned.directions` 并显示候选姿态；
5. 单次命令在 120 秒内结束。

当前验收案例 `shape_0223` 的新采样 Top-1 是方向 `178`，但该方向违反 62 个
保护面；确定性复核后推荐方向 `107`，代理支撑面积 `905 mm²`，保护面违规
`0`。
