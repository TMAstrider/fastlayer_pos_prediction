# Models

`models/` 只保存正式网络的 Python 实现和 checkpoint 加载接口：

| 文件 | 作用 |
|---|---|
| `query_conditioned.py` | `PointDirectionInteractionScorer` 网络定义 |
| `query_transformer.py` | 局部 Point Transformer、方向 cross-attention 和 query-aware 分支 |
| `runtime.py` | checkpoint 加载、输入归一化和单零件候选排序 |
| `onnx_runtime.py` | ONNX Runtime 输入采样、候选排序和 Windows 运行时接口 |
| `query_support_scoring.py` | query 标签、硬优先级排序等模型侧规则 |

`runtime.py` 根据 checkpoint 的 `architecture` 字段加载
`point_direction` 或 `point_transformer`。旧 checkpoint 没有该字段时按
`point_direction` 兼容加载。

Point Transformer 输入仍是 4096 点 XYZ＋法向。网络先用 KNN 邻域上的 3 层局部
self-attention 编码点 token，再把 256 个候选方向作为 query token 对 512 个
superpoint token 做 cross-attention。query head 单独读取保护区域 token 和
方向相关的保护面统计量；query mask 不进入面积评分路径。

权重不复制到该目录。当前 query checkpoint 继续保存在原实验目录：

```text
runs/query_head_fast_source_only_932_all_100_test_v2_2026-11-25/query_head_model.pt
```

对应配置：

```text
runs/query_head_fast_source_only_932_all_100_test_v2_2026-11-25/config.json
```

固定的 256 个候选方向由推理 bundle 或导出脚本生成，不能随意改成另一组方向。
