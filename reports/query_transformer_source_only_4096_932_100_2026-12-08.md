# 局部 Point Transformer 受控实验

更新日期：2026-12-08

## 目的

保持数据划分、4096 点输入、256 个候选方向、45° 投影面积标签、query 标签和
排序损失不变，只把面积 backbone 从 PointNet-style 点方向网络换成局部
Point Transformer，验证点间局部关系是否改善孔边缘、窄槽和复杂曲面的评分。

```text
点云 XYZ + 法向
→ KNN 邻域局部 self-attention
→ 512 个 superpoint tokens
→ 256 个方向 token 做 cross-attention
→ 面积评分

query point mask
→ 保护点 token cross-attention + 方向相关保护面统计
→ query 违规评分
→ query 可行优先、面积次优
```

面积路径完全不读取 query mask。query head 只训练新增的 query projection、
attention 和分类器，面积 backbone 保持冻结。

## 设定

| 项目 | PointNet A | Point Transformer B |
|---|---|---|
| 面积训练 / 开发 / 测试 | 922 / 10 / 100 | 922 / 10 / 100 |
| query 训练 / 测试 | 932 / 100 | 932 / 100 |
| 点数 | 4096 XYZ＋法向 | 4096 XYZ＋法向 |
| 候选方向 | 256 | 256 |
| 面积目标 | 45° 代理支撑投影面积 | 同左 |
| query 数 | 598 test | 598 test |
| query head | 固定 7 epoch | 固定 7 epoch |
| B 网络 | 全局 max pooling，方向逐点交互 | 3 层 KNN self-attention＋方向 cross-attention |

B 组面积训练使用 BF16 autocast，权重和最终评估仍为 FP32。两组均只跑了一个
随机种子，B 的种子是 20261208。

## 面积 backbone 结果

100 个 held-out 零件、每个 256 方向：

| 指标 | PointNet A | Transformer B |
|---|---:|---:|
| Spearman 中位数 | 0.912 | 0.828 |
| Kendall 中位数 | 0.758 | 0.630 |
| NDCG@5 中位数 | 0.983 | 0.933 |
| Top-1 面积/oracle 中位数 | 1.198 | 2.122 |
| Top-1 面积/oracle P90 | 3.142 | 7.296 |
| Top-5 面积/oracle 中位数 | 1.000 | 1.456 |
| Top-10 面积/oracle 中位数 | 1.000 | 1.232 |
| Top-1 误差 ≤10% | 42% | 8% |
| Top-5 误差 ≤10% | 88% | 29% |
| Top-10 误差 ≤10% | 98% | 40% |
| Top-1 精确方向命中 | 29% | 4% |
| Top-5 精确方向命中 | 77% | 20% |

逐零件比较中，Transformer 的 Spearman 只在 6/100 个零件上更高；Top-5
面积/oracle 只在 8/100 个零件上更接近 oracle。这不是少数难例造成的整体差异。

## 完整 query 推荐结果

`source_only` 面级违规标签；括号内为相对 PointNet 的变化。

| 阈值 | 模型 | Top-1 可行 | Top-5 oracle 覆盖 | 无解识别 | 方向准确率 | 面积/oracle 中位数 |
|---:|---|---:|---:|---:|---:|---:|
| 0.3 | PointNet | 80.2% | 92.5% | 97.1% | 75.5% | 2.240 |
| 0.3 | Transformer | 75.0% (-5.3pp) | 92.9% (+0.4pp) | 100% (+2.9pp) | 77.6% (+2.1pp) | 2.506 (+0.266) |
| 0.4 | PointNet | 77.4% | 93.5% | 96.1% | 77.3% | 1.822 |
| 0.4 | Transformer | 68.3% (-9.1pp) | 90.1% (-3.4pp) | 99.0% (+2.9pp) | 79.1% (+1.8pp) | 2.184 (+0.362) |
| 0.5 | PointNet | 74.5% | 91.3% | 95.1% | 78.2% | 1.487 |
| 0.5 | Transformer | 65.5% (-9.1pp) | 88.1% (-3.2pp) | 98.1% (+2.9pp) | 79.9% (+1.7pp) | 1.932 (+0.445) |

Transformer 的 query 可行性分类略有优势，特别是无解 query 和 false-feasible
控制；但面积 backbone 的误差传导到最终推荐，使 Top-1 可行率和条件 oracle
覆盖下降，推荐方向的实际面积也更大。阈值 0.3 时 Top-5 覆盖基本追平，但 Top-1
仍有明显差距。

## 推理速度

同一台 RTX 4090、4096 点、256 方向、每件一个 query，包含输入准备：

| 模型 | P50 | P90 | 峰值已分配显存 |
|---|---:|---:|---:|
| PointNet A | 29.2 ms | 40.7 ms | 99.6 MB |
| Transformer B | 18.9 ms | 21.9 ms | 128.1 MB |

当前 Transformer 实现推理更快，但这不能抵消面积排序质量的下降。这里的峰值显存
是单零件 inference，训练峰值见 `metrics.json`。

## 判断与下一步

这版实验不支持“局部 Point Transformer 自动优于现有 PointNet”的假设。更可能
的原因是：

- 10 个 development 零件的 checkpoint 选择噪声较大，训练 loss 继续下降时，
  held-out 面积排序没有同步改善；
- 均匀选取 512 个 superpoint 会压低小孔、窄槽等小面积区域的权重；
- 当前注意力没有输入三角面面积，而面积目标是按面面积加权得到的；
- 255 个面积全零或候选近似并列的零件需要更直接的 Top-K/listwise 校准。

下一轮应先做结构消融，而不是继续增加层数：

1. 用面积加权 FPS 或最远点采样保留小特征，不再按数组顺序均匀取样；
2. 比较 1、2、3 层和 256、512 superpoint，确认当前容量是否过度；
3. 固定 A 与 B 相同随机种子，并至少跑 3 个种子；
4. 若 8192 点版本要验证，应先解决面积加权采样和 development 选择噪声；
5. 保留当前 PointNet A 作为默认模型，Transformer B 只作为实验分支。

## 复现

```bash
python scripts/train_query_transformer_area.py \
  --name point_transformer_local_4096_922_10_100_2026-12-08 \
  --epochs 30 --batch-shapes 4 --patience 10 --device cuda:0

python scripts/train_query_conditioned.py \
  --train-dir labels/query_support_fast_source_only_932_100_v2/train_all \
  --init-model runs/point_transformer_local_4096_922_10_100_2026-12-08/best_model.pt \
  --name query_transformer_head_source_only_932_100_2026-12-08 \
  --epochs 7 --fixed-epochs --positive-class-weight 1.0 --device cuda:0

python scripts/evaluate_query_conditioned.py \
  --label-dir labels/query_support_fast_source_only_932_100_v2/test \
  --checkpoint runs/query_transformer_head_source_only_932_100_2026-12-08/query_head_model.pt \
  --thresholds 0.3,0.4,0.5,0.6 --include-details \
  --output reports/point_transformer_local_4096_922_10_100_2026-12-08/query_eval.json
```

实验机器可读结果位于
`reports/point_transformer_local_4096_922_10_100_2026-12-08/`。checkpoint
保留在 `runs/`，不进入 Git。
