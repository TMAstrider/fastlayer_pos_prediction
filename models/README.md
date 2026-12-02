# Models

`models/` 只保存正式网络的 Python 实现和 checkpoint 加载接口：

| 文件 | 作用 |
|---|---|
| `query_conditioned.py` | `PointDirectionInteractionScorer` 网络定义 |
| `runtime.py` | checkpoint 加载、输入归一化和单零件候选排序 |
| `query_support_scoring.py` | query 标签、硬优先级排序等模型侧规则 |

权重不复制到该目录。当前 query checkpoint 继续保存在原实验目录：

```text
runs/query_head_fast_source_only_932_all_100_test_v2_2026-11-25/query_head_model.pt
```

对应配置：

```text
runs/query_head_fast_source_only_932_all_100_test_v2_2026-11-25/config.json
```

固定的 256 个候选方向由推理 bundle 或导出脚本生成，不能随意改成另一组方向。
