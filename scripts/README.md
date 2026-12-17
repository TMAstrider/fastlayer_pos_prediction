# Scripts

只放正式的面积排序与 query 条件位姿流水线入口：

| 脚本 | 作用 |
|---|---|
| `build_query_dataset.py` | 构建 query 条件标签 |
| `build_layered_query_dataset.py` | 构建多层投影面积和连续违规面积的 query 标签 |
| `finalize_layered_query_split.py` | 将重建后的 query 数据按原 6348/500 零件划分移动到 fit/test |
| `resample_query_dataset.py` | 重采样点云和 query mask，核对原方向、面积和可行性标签 |
| `smoke_query_ptv3.py` | 用真实 8192 点零件检查 PTv3 CUDA 前向、反向和 query 输出 |
| `train_query_transformer_area.py` | 用固定面积标签训练局部 Transformer 或官方 PTv3 |
| `evaluate_area_backbone.py` | 在相同 test 标签上评估旧 PointNet 或 Transformer backbone |
| `train_query_conditioned.py` | 冻结面积 backbone，训练 query head |
| `train_multistage_query_scorer.py` | 从方向交互 MLP 初始化，多阶段注入方向并联合训练面积排序与 query 可行性 |
| `evaluate_query_conditioned.py` | 评估完整条件推荐器 |
| `evaluate_query_ensemble.py` | 评估多个 query head 的概率集成 |
| `train_query_area_head.py` | 在冻结几何和 query head 上训练 query-conditioned 面积 head |
| `train_query_violation_area.py` | 冻结面积 backbone；支持连续违规面积头，或 BCE + 纯排序的违规优先级头，并支持冻结特征缓存和三卡 DDP |
| `evaluate_query_violation_area.py` | 在 train/test 上评估连续违规面积或 BCE + 违规排序分的字典序推荐 |
| `evaluate_query_mask_ablation.py` | 对比 query mask 和 zero mask |
| `benchmark_query_inference.py` | 测量单零件完整 query 推理延迟和峰值显存 |
| `run_query_preview.py` | 单零件推理和三联图 |
| `export_model_bundle.py` | 从实验 checkpoint 导出推理 bundle |
| `export_onnx_model.py` | 从推理 bundle 导出软件集成用 ONNX |
| `verify_onnx_model.py` | 对比 ONNX 与 PyTorch 的方向评分和排序 |
| `run_fastpose_exe.py` | Windows EXE 的单零件命令行入口 |
| `run_B_capacity_ablation_6848.sh` | B loss 下 724,738 参数、10,000 step 的面积容量消融 |
| `run_B_capacity_4x_10epoch_6848.sh` | 2,986,370 参数、完整 10 epoch 的面积容量实验 |
| `run_B_capacity_4x_20epoch_6848.sh` | 同容量、完整 20 epoch 的面积容量实验 |
| `queue_B_capacity_4x_20epoch_6848.sh` | 等 10 epoch 训练完整结束后自动启动 20 epoch 实验的队列入口 |
| `run_query_pairwise_4x20e_6848.sh` | 冻结 4x/20 epoch 最佳面积 backbone，按 weighted-global pairwise 训练 query BCE 和违规排序 head |
| `run_query_end_to_end_ranking_6848.sh` | 从 4x/20 epoch 面积模型初始化，联合微调点云、mask 和单 head，直接拟合合成的最终推荐排序 |

权重仍写入或读取原实验目录 `runs/<experiment>/`。辅助数据检查、支撑代理和渲染
脚本继续放在 `tools/`。
