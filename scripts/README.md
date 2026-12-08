# Scripts

只放正式的 query 条件位姿流水线入口：

| 脚本 | 作用 |
|---|---|
| `build_query_dataset.py` | 构建 query 条件标签 |
| `train_query_transformer_area.py` | 用固定面积标签训练局部 Point Transformer backbone |
| `evaluate_area_backbone.py` | 在相同 test 标签上评估旧 PointNet 或 Transformer backbone |
| `train_query_conditioned.py` | 冻结面积 backbone，训练 query head |
| `evaluate_query_conditioned.py` | 评估完整条件推荐器 |
| `evaluate_query_mask_ablation.py` | 对比 query mask 和 zero mask |
| `benchmark_query_inference.py` | 测量单零件完整 query 推理延迟和峰值显存 |
| `run_query_preview.py` | 单零件推理和三联图 |
| `export_model_bundle.py` | 从实验 checkpoint 导出推理 bundle |

权重仍写入或读取原实验目录 `runs/<experiment>/`。辅助数据检查、支撑代理和渲染
脚本继续放在 `tools/`。
