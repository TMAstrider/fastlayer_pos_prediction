# FastPose / FastLayer 数据采集字段说明

经过确认，本次不需要 FastPose 猜测或记录用户的人工操作。数据按当前系统
职责拆分：

- FastPose 返回模型推理能够提供的信息；
- FastLayer 记录自身已经能够获得的信息；
- FastLayer 获取不到的信息不设成阻塞交付的必填项，可以留空并标记状态。

## 1. FastPose 的 `result.json`

保持现有 `panels.conditioned.directions` 和
`panels.conditioned.direction_indices` 的路径、类型、坐标系和推荐顺序不变，
只增加以下字段，保证旧版 FastLayer 仍能读取。

```json
{
  "schema_version": 1,
  "model": {
    "version": "weights-v1",
    "checkpoint_config_name": "训练配置名",
    "checkpoint_sha256": "权重文件 SHA-256"
  },
  "direction_set": {
    "version": "directions-v1",
    "count": 256,
    "sha256": "方向表文件 SHA-256"
  },
  "input": {
    "mesh": "...",
    "mesh_sha256": "...",
    "selected_face_count": 218,
    "query_mask_point_count": 1024
  },
  "query": {
    "used": true,
    "face_indices": [0, 12, 35]
  },
  "panels": {
    "conditioned": {
      "directions": [
        [-0.610257, -0.243334, -0.753906],
        [0.289466, 0.599628, -0.746094]
      ],
      "direction_indices": [224, 223],
      "score": [0.85, 0.75],
      "predicted_violation_probability": [0.10, 0.20],
      "threshold": 0.5
    }
  }
}
```

其中：

- `directions`、`direction_indices`、`score` 和
  `predicted_violation_probability` 长度相同且下标对应；
- `direction_indices` 中的位置表示本次推荐名次，数组值表示原方向表编号；
- `score` 是原模型给出的面积评分，数值越高表示预计支撑面积越小；
- `predicted_violation_probability` 是该方向违反禁支撑 query 的预测概率；
- `query.used` 明确是否使用了禁支撑区域；
- `query.face_indices` 为本次实际传给推理过程的面编号；
- 未使用 query 时使用：

```json
{
  "query": {
    "used": false,
    "face_indices": []
  }
}
```

正式输出继续提供 256 个候选；上述示例只展示前两项。

## 2. FastLayer 需要记录的信息

以下字段属于 FastLayer 已经掌握的信息，请在调用 FastPose 和展示推荐结果时
一并记录，并通过 `request_id` 与 FastPose 的 `result.json` 关联。

### 基础信息

| 字段 | 说明 |
| --- | --- |
| `request_id` | 每次调用 FastPose 生成的唯一 ID |
| `timestamp` | 调用或最终确认时间，带时区和 ISO 8601 格式 |
| `software_version` | FastLayer 的软件版本 |
| `part.path` | 输入零件文件路径 |
| `part.id` | FastLayer 内部零件 ID；没有时可以为 `null` |
| `part.sha256` | 输入 STL 文件原始字节的 SHA-256 |

### 零件输入初始位姿

需要明确位姿所相对的坐标系，并记录旋转和位移：

```json
{
  "input_pose": {
    "frame": "零件输入坐标系到 FastLayer 工作坐标系",
    "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
    "translation_mm": [0.0, 0.0, 0.0]
  }
}
```

四元数顺序固定为 `[x, y, z, w]`。如果 FastLayer 更容易提供齐次变换矩阵，
也可以记录：

```json
{
  "input_pose": {
    "frame": "零件输入坐标系到 FastLayer 工作坐标系",
    "transform_object_to_workspace": [
      [1.0, 0.0, 0.0, 0.0],
      [0.0, 1.0, 0.0, 0.0],
      [0.0, 0.0, 1.0, 0.0],
      [0.0, 0.0, 0.0, 1.0]
    ]
  }
}
```

`quaternion_xyzw + translation_mm` 和
`transform_object_to_workspace` 至少提供一种即可。

### FastPose 推荐快照

FastLayer 将从本次 `result.json` 中读取并记录：

- 权重版本、权重 SHA-256；
- 方向表版本、数量和 SHA-256；
- 是否使用 query；
- 实际使用的 query face IDs；
- 返回并展示的 Top-K 候选；
- 每个候选的方向、方向编号、模型分数和违规概率；
- FastPose 最终推荐项；
- 如果 FastPose 没有可行推荐，记录 `status = no_solution`。

推荐快照的推荐顺序以 `panels.conditioned.direction_indices` 为准。若 FastLayer
在展示前进行了筛选或重新排序，应额外记录实际展示顺序
`displayed_direction_indices`；没有改变顺序时为 `null`。

### 最终操作信息

FastLayer 在用户结束本次操作后，记录自身当前能够获得的结果：

| 字段 | 说明 |
| --- | --- |
| `outcome.type` | `selected`、`adjusted`、`manual`、`no_satisfactory_pose` 或 `no_recommendation` |
| `outcome.selected_rank` | 选择 FastPose 推荐项时记录 1～5；其他情况为 `null` |
| `outcome.selected_direction_index` | 选择推荐项时填写对应方向编号；其他情况为 `null` |
| `outcome.user_adjusted` | 用户是否在推荐基础上人工调整 |
| `outcome.final_pose` | FastLayer 能取得最终位姿时填写，无法取得时为 `null` |
| `outcome.reason_codes` | 无满意位姿时填写原因代码；无法取得时为空数组 |
| `outcome.reason_note` | 可选的补充说明 |

最终位姿使用与输入位姿相同的坐标系和四元数约定：

```json
{
  "outcome": {
    "type": "adjusted",
    "selected_rank": 2,
    "selected_direction_index": 107,
    "user_adjusted": true,
    "final_pose": {
      "frame": "零件最终坐标系到 FastLayer 工作坐标系",
      "quaternion_xyzw": [0.1, 0.2, 0.3, 0.9],
      "translation_mm": [10.0, 20.0, 0.0]
    },
    "reason_codes": [],
    "reason_note": null
  }
}
```

无满意位姿的原因代码可以先使用：

- `query_infeasible`
- `too_much_support`
- `collision`
- `support_hard_to_remove`
- `other`
- `unknown`

## 3. 获取不到的信息

为了避免虚报，FastLayer 当前无法获取的字段填 `null` 或空数组，并在
`collection_status` 中说明：

```json
{
  "collection_status": {
    "input_pose": "ok",
    "displayed_direction_indices": "not_available",
    "final_pose": "not_available",
    "reason_codes": "not_recorded"
  }
}
```

`collection_status` 的值使用 `ok`、`not_available`、`not_recorded` 或
`not_applicable`。这些字段只是描述采集状态，不阻塞 FastPose 调用，也不影响
旧版 FastLayer 读取推荐候选。

## 4. 兼容性要求

- FastPose 的命令行参数和 `query.json` 格式保持不变；
- 禁支撑面继续允许为空数组；
- 保留 `panels.conditioned.directions` 和
  `panels.conditioned.direction_indices`；
- 新增字段只做追加，不改变原有坐标系、方向正负和推荐顺序；
- 成功时在 `--output-dir` 下写完 `result.json` 后再返回退出码 `0`；
- 失败时返回非零退出码，并将原因写入 `stderr`；
- 单独记录和展示的信息不能造成 FastPose 调用失败。

交付验证时请提供一份新版 EXE 实际生成的 `result.json`，确认旧版 FastLayer
仍能读取和显示推荐候选。
