# 多次方向条件注入实验

这轮实验验证在现有 PointNet-style 点云网络中增加第二次方向条件注入，是否能改善 query 优先的位姿排序。点云、256 个候选方向、source-only 合成 query 标签、面积 backbone 和训练划分保持不变；新增层只在 query head 训练时更新。旧模型默认 `conditioning_stages=1`，因此接口和 checkpoint 保持兼容。

## 实现

`PointDirectionInteractionScorer` 已支持 `conditioning_stages`。第一阶段使用原来的方向 FiLM 调制；后续阶段再次用方向 embedding 生成 scale/bias，并通过零初始化残差 refinement 注入。`scripts/train_query_conditioned.py --conditioning-stages 2` 可复现实验，checkpoint 的 `model_config` 会记录该值，runtime 可自动加载。

训练命令使用 922 个 fit 零件、10 个 dev 零件、8192 点、256 个方向、pairwise weight 2、最多 16 轮。实际在第 10 轮停止，按 dev 综合推荐指标保存第 2 轮。训练耗时约 4495 秒，主要成本仍是逐 query 的 8192 点前向。

## 结果

dev 最佳轮（第 2 轮，31 个有解 query）:

| 指标 | 两阶段 query head |
|---|---:|
| Top-1 几何可行率 | 83.9% |
| Top-5 可行覆盖 | 100.0% |
| Top-5 可行且面积 ≤条件 oracle 10% | 38.7% |
| 可行方向误判为违规 | 1.46% |
| 有解却预测无解 | 3 / 31 |

独立 test 使用保存的第 2 轮 checkpoint。面积排序先固定为原来的 8192 点面积 backbone，避免把 query head 变化误当成面积模型变化：

| 阈值 | Top-1 可行 | Top-5 可行覆盖 | Top-5 近 oracle 10% | 有解误报无解 |
|---:|---:|---:|---:|---:|
| 0.30 | 83.6% | 91.5% | 28.3% | 122 |
| 0.40 | 79.6% | 90.3% | 32.1% | 64 |
| 0.50 | 77.6% | 89.3% | 36.8% | 23 |

作为参照，现有单阶段 8192 点 query head 在 test 阈值 0.5 为 Top-5 可行覆盖 88.9%、近 oracle 10% 为 48.1%；四模型概率均值在阈值 0.3 为 98.2% / 29.9%。因此第二次注入没有超过当前默认方案。

另外，用两阶段模型自己的面积输出进行完整排序时，test 阈值 0.5 的 Top-5 近 oracle 10% 进一步降到 24.4%，说明新增 refinement 不应直接改写已验证的面积 backbone。当前结论是保留该结构作为可复现实验，默认仍使用单阶段面积模型和现有四模型 query 集成。

## 限制

标签仍是 45° 角度过滤和 source-only 几何代理，不是 Magics 或实际打印支撑。query 只检查保护面支撑源接触，不包含支撑落点路径和真实工艺参数。最终推荐仍需确定性几何复核。

实验产物：

- checkpoint: `runs/query_head_pairwise_8192_stage2_932_10_dev_2026-12-10/query_head_model.pt`
- 训练曲线: `runs/query_head_pairwise_8192_stage2_932_10_dev_2026-12-10/history.json`
- test 对照: `reports/query_head_stage2_test_2026-12-10.json`
