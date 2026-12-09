# Point Transformer V3 / 8192 点

目标：在同一批零件、256 个候选方向和合成标签上测量官方 PTv3 的面积排序及 query 推荐效果。默认部署模型保持为现有 PointNet。PTv3 源码及依赖安装见 [models/README.md](../models/README.md)。

- 主干：官方 `PT-v3m1`，编码深度 `(2,2,2,6,2)`，解码深度 `(2,2,2,2)`；稀疏卷积、serialized attention 和解码器跳接。首轮 patch size 为 64，关闭 FlashAttention。
- 输入：8192 个 XYZ＋法向点、256 个方向。共享主干跑一次，按候选分块读取逐点特征并加入 `n·u`、`p·u`、投影径向距离；不生成 30° 或 45° 面积作为输入。
- Query：冻结面积模型，训练保护区域读取模块和违规评分头。当前 GT 只检查保护面是否是支撑源，未覆盖落点或支撑穿越；实际推荐仍需几何复核。
- 数据：932 个开发零件（922 拟合、10 选模型）、100 个独立测试零件，6177 条 query。重采样后对所有零件逐一核对方向、面积、query ID、可行性与接触计数；全部一致。没有精确采样点的 query 从 429 降为 192，仍沿用旧几何近邻补点规则。

```bash
DATA=labels/query_support_fast_source_only_932_100_ptv3_8192
python scripts/resample_query_dataset.py \
  --source labels/query_support_fast_source_only_932_100_v2 --output "$DATA" --jobs 40
python scripts/smoke_query_ptv3.py "$(find "$DATA/fit" -name '*.npz' -print -quit)" --amp

AREA=query_ptv3_area_8192
QUERY=query_ptv3_head_8192
python scripts/train_query_transformer_area.py --architecture ptv3 --point-count 8192 \
  --fit-dir "$DATA/fit" --dev-dir "$DATA/dev" --test-dir "$DATA/test" \
  --name "$AREA" --batch-shapes 4
python scripts/train_query_conditioned.py --point-count 8192 --train-dir "$DATA/fit" \
  --validation-dir "$DATA/dev" --init-model "runs/$AREA/best_model.pt" --name "$QUERY"
python scripts/evaluate_query_conditioned.py --point-count 8192 --label-dir "$DATA/test" \
  --checkpoint "runs/$QUERY/query_head_model.pt" --output "reports/$AREA/query_metrics.json"
```

面积结果、训练曲线和逐零件指标写入 `reports/<area-run>/`；权重、日志与配置保留在 `runs/<experiment>/`。
对照读取 [4096 点实验表](point_transformer_local_4096_922_10_100_2026-12-08/comparison.json)：比较面积 Top-1/5/10、面积比、Spearman 与 NDCG，以及 query 的 Top-K 可行率和条件面积比。首轮一起改变 backbone 和采样点数；如有提升，可用 PTv3/4096 或 PointNet/8192 拆分两种影响。

## 首次运行

- RTX 4090，PyTorch 2.8/CUDA 12.8；单件 8192 点、256 方向的 BF16 模式 GPU 前向/反向已通过（稀疏卷积为 FP32）。完整模型含 query head 共 46,221,386 个参数。更换 query mask 会改变违规分数，面积分数与独立面积前向一致。
- 完整训练先运行面积阶段（最多 30 轮，batch size 4），随后训练冻结主干的 query head，再评估 100 个测试零件。实时日志在 `/tmp/fastlayer-ptv3-area.log`、`/tmp/fastlayer-ptv3-query.log`、`/tmp/fastlayer-ptv3-eval.log`。实验目录为 `runs/query_ptv3_area_8192/` 和 `runs/query_ptv3_head_8192/`。

## 面积阶段结果（2026-12-10）

面积模型已在 epoch 21 选出最佳 checkpoint，独立 100 件测试完成。面积 head 推理时间约 26.9 ms/零件。

| 指标 | PointNet，4096 点 | 轻量 Transformer，4096 点 | 官方 PTv3，8192 点 |
|---|---:|---:|---:|
| Spearman 中位数 | 0.912 | 0.828 | 0.736 |
| NDCG@5 中位数 | 0.983 | 0.933 | 0.844 |
| Top-1 面积比中位数 | 1.20× | 2.12× | 2.80× |
| Top-5 面积比中位数 | 1.00× | 1.46× | 2.40× |
| Top-5 在 oracle 10% 内的零件比例 | 88% | 29% | 10% |

因此当前 PTv3 实验还没有达到旧模型的面积排序质量，尤其推荐候选离 oracle 较远。此结果同时改变了 backbone 和点数，不能单独归因于 PTv3 架构；该模型从随机初始化训练，没有用外部预训练权重。

Query head 仍在训练。截至当日晚间已完成 7 个 epoch：验证集方向准确率约 73.5%，可行方向召回率约 52.1%，验证 Top-1 几何复核可行率最高曾到约 67.7%。这些是 10 个开发零件上的中间结果，不是 100 件测试结果；query 训练和最终测试尚未完成。
