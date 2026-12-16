# Query 条件位姿推荐：实验说明

更新日期：2026-12-16

## 2026-12-16：面积评分阶段收口

本阶段完成了 6848 零件数据上的 loss 消融。固定条件为：6348 train / 500 test，
32768 点 XYZ + 法向，256 个候选方向，`point_direction` 网络，三卡 DDP、每卡
batch 1，dropout 0.05，相同随机种子；所有实验从 step 0 随机初始化，前 500 step
学习率保持 `3e-4`，随后 cosine decay 到 `6e-6`，每 500 step 独立保存
checkpoint、计算测试指标并写 TensorBoard。主比较点是 step 10,000。

### Loss 消融结果

| 实验 | Loss 组合 | Top-1 ≤5% | Top-5 ≤5% | Top-10 ≤5% | Spearman |
|---|---|---:|---:|---:|---:|
| A | 普通 Pairwise | 57.6% | 84.0% | 90.2% | **0.9935** |
| B | Pairwise + Top-K Pairwise | 60.0% | 88.0% | 94.8% | 0.9934 |
| C | Top-1 Hit + Global Listwise + Top-K Pairwise + Pairwise | **60.4%** | 88.0% | **95.0%** | 0.9892 |
| D | Top-1 Hit + Global Listwise + Top-K Pairwise | 50.2% | **88.6%** | 94.4% | 0.9366 |
| E | Top-1 Hit + Global Listwise | 55.2% | 89.2% | 93.8% | 0.8600 |

各组 Top-1、Top-5、Top-10 ≤5% 平均值最高的 checkpoint：

| 实验 | Step | Top-1 ≤5% | Top-5 ≤5% | Top-10 ≤5% |
|---|---:|---:|---:|---:|
| A | 6000 | 62.2% | 91.4% | 96.0% |
| B | 8500 | 57.8% | 93.0% | 97.0% |
| C | 5000 | 58.4% | 95.0% | 98.4% |
| D | 7500 | 57.6% | 89.6% | 94.4% |
| E | 10000 | 55.2% | 89.2% | 93.8% |

中途最佳 checkpoint 是在反复使用过的同一批 500 个测试零件上选出的峰值，
存在选择偏差；固定 step 10,000 是主要公平比较口径。

这些 ranking loss 使用相同面积标签与同一预测分数，存在明显同质性：普通
Pairwise 覆盖全局排名，Top-K Pairwise 通过正样本选择和面积差权重强调头部，
Top-1 Hit 聚焦可接受集合与 hard negative，Global Listwise 强调可接受集合的
softmax 概率质量。当前结果支持保留 B 作为稳定基线；C 可作为追求 Top-K 峰值的
候选方案。去掉普通 Pairwise 的 D 全局排序显著下降，说明全覆盖 pairwise 不能被
头部 loss 完全替代。

### 绝对排序分数与 MSE 对照

当前模型输出 256 个无固定范围的原始排序分数，只用于同一零件内排序；它不是
mm²，也不是概率。既有合成标签是在每个零件 256 个候选中归一化到 `[0,1]` 的
相对面积分数。

`B + MSE(0.05)` 将归一化目标 MAE 从普通 B 的 `16.69` 降到 `0.94`，但固定
step 10,000 的 Top-1/Top-5/Top-10 从 `60.0/88.0/94.8%` 降至
`37.8/82.0/91.8%`，Spearman 从 `0.9934` 降至 `0.9706`。MSE 同时要求排对顺序
和拟合分数差，和排序目标冲突，因此本阶段不保留 MSE 支线。界面若要显示 `[0,1]`
值，可在推理后对单个零件的 256 个分数做 min-max；该数值仍然只是相对分数。

完整产物：

- 权重与逐次评估：`runs/ablation_{A,B,C,E}_*/`、
  `runs/topk_hit_6848_do005_v10_scratch_topk/`、
  `runs/ablation_B_mse005_6848_do005/`
- A–E 报告和曲线：`reports/loss_ablation_6848_2026-12-16/`
- D 完整第五 epoch 最终权重：`reports/ablation_D_final_step10580/metrics.json`
- B+MSE 报告：`reports/ablation_B_mse005_6848_do005/`

### 下一阶段

面积排序阶段到此收口，后续转入 query 条件推荐。主基线使用 B，Top-K 峰值
对照使用 C。第一版 query 任务继续复用现有合成支撑规则：用户保护区域作为点级
query mask 与零件几何一起输入，模型分别学习总支撑面积和 query 违规面积；
违规面积连续监督，不再依赖违规二分类 head。排序规则为 query 违规面积达到保护
面面积阈值的方向排后，其余方向按支撑面积排序；严格禁令最终仍由确定性几何复核。

## 实验目标

验证用户在零件上指定禁支撑面后，模型能否提前排除违反 query 的构建方向，并在
可行方向中继续按代理支撑投影面积排序。

```text
零件 + 保护面 query
→ 256 个候选构建方向
→ 支撑面积标签 + query 违规标签
→ 面积 backbone + query violation head
→ query 可行优先、面积次之
→ 几何复核
```

实验中的“无 query”不是产品输入，而是 same-model、zero-mask 配对基线，用于判断
query mask 是否真正影响推荐。

## 当前实验设定

| 项目 | 设定 |
|---|---|
| 数据来源 | 去重后的历史零件和项目 |
| 形状数 | 1032 |
| 划分 | 932 fit / 100 held-out test |
| 隔离方式 | 按原项目隔离，几何哈希无交集 |
| Query 数 | 6177 |
| 每件候选方向 | 256 |
| Query × 方向标签 | 1,581,312 |
| 点云 | 4096 点 XYZ + 法向 |
| Query 表述 | 保护面对应的采样点 mask |
| 训练目标 | 投影支撑面积排序 + query 面级违规 |
| 当前标签口径 | `source_only` |
| 当前阈值 | 0.5 |

面积 backbone 保持冻结，只训练 query head。面积 head 只学习 `A(P, u)`；
query head 读取零件、保护点 mask 和候选方向，学习 `V(P, Q, u)`。

## 数据划分

| 划分 | 零件 | Query | 用途 |
|---|---:|---:|---|
| fit | 922 | 5538 | 参数更新和 epoch 选择 |
| development | 10 | 41 | 选择固定 epoch 和阈值 |
| test | 100 | 598 | 最终 held-out 评估 |

最终交付 checkpoint 使用全部 932 个训练形状，固定 epoch 7 重新训练。test 中的
495 组 query 至少有一个真实可行方向，103 组 query 没有任何可行方向。

## 标签定义

对候选构建方向 `u`：

1. 将候选方向对齐到构建 `+Z`；
2. 计算代理支撑投影面积 `A_proj(u)`；
3. 检查保护面是否被选为支撑源面；
4. `source_only` 模式下，只要保护面成为支撑源面，该方向就违反 query；
5. `feasible=true` 的方向才进入面积排序。

当前 `source_only` 不执行支撑落点射线，也不检查支撑柱是否穿过保护空间。

## 最新结果

100 件未见零件、598 组 query 的 held-out 结果：

| 阈值 | Top-1 真实可行 | Top-5 oracle 覆盖 | Top-10 oracle 覆盖 | 无解识别 | 面积/oracle 中位数 | 面积/oracle P90 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.4 | 77.4% | 93.5% | 95.2% | 96.1% | 1.822 | 9.924 |
| 0.5 | 74.5% | 91.3% | 95.2% | 95.1% | 1.487 | 6.504 |
| 0.6 | 65.1% | 83.2% | 88.7% | 94.2% | 1.317 | 5.108 |

阈值 0.5 的核心计数：

- 495 个有解 query 中，369 个第一名真实可行；
- 452 个 query 的前五名包含条件 oracle；
- 471 个 query 的前十名包含条件 oracle；
- 103 个无解 query 中，98 个被正确识别；
- 2 个有解 query 被提前判为无解；
- 153088 个 query-direction 预测中，12586 个 false-feasible 由几何复核过滤。

同一 test 上的“面积排序 + 确定性 query 几何过滤”基线：

| 指标 | Query head | 面积过滤基线 |
|---|---:|---:|
| Top-1 真实可行 | 74.5% | 15.0% |
| Top-5 条件 oracle 覆盖 | 91.3% | 51.1% |
| 无解识别 | 95.1% | 0% |
| 面积/oracle 中位数 | 1.487 | 1.097 |
| 面积/oracle P90 | 6.504 | 2.155 |

query head 的主要收益是显著提高首位可行率和 Top-5 可行覆盖，并能识别大多数无解
query。代价是几何复核可能需要跳过更多误报可行方向。

## Query mask 消融

配对实验使用同一个 checkpoint、同一组候选方向和同一份采样输入：

- **conditioned**：传入真实 query point mask；
- **zero-mask**：将 query point mask 全部置零；
- 最终可行性仍由 `source_only` 几何规则复核。

当前具体零件三联图显示 query 可以改变推荐结果。例如
`shape_0044__468446cf9855` 的全内孔 query：

- conditioned Top-1 可行，保护面违规数为 0；
- zero-mask Top-1 不可行，保护面违规数为 108。

`shape_0185__532dad4caf6e` 被保留为失败案例，用来避免实验结果只展示成功样本。

## 复现入口

```bash
# 批量生成 query 条件标签
python scripts/build_query_dataset.py \
  --output-dir labels/query_support_labels_v1 \
  --selection-strategy triangle_stratified \
  --label-mode source_only \
  --include-all-support-source-query \
  --max-train-parts 64 \
  --max-validation-parts 16 \
  --dev-parts 8 \
  --test-parts 8 \
  --jobs 88

# 冻结面积 backbone，训练 query head
python scripts/train_query_conditioned.py \
  --train-dir labels/query_support_labels_v1/train \
  --validation-dir labels/query_support_labels_v1/validation \
  --init-model runs/pointnet_point_direction_topk_controlled_4096_922_10_100_2026-11-20/best_model.pt \
  --positive-class-weight auto

# held-out 评估和阈值扫描
python scripts/evaluate_query_conditioned.py \
  --label-dir labels/query_support_labels_v1/validation \
  --checkpoint runs/query_head_fast_source_only_64_8_8_v2_2026-11-25/query_head_model.pt \
  --thresholds 0.3,0.4,0.5,0.6 \
  --include-details
```

全量实验的数据、checkpoint 和报告：

- 数据：`labels/query_support_fast_source_only_932_100_v2/`
- 交接 checkpoint：
  `runs/query_head_fast_source_only_932_all_100_test_v2_2026-11-25/query_head_model.pt`
- 完整 test 报告：
  `reports/query_head_fast_source_only_932_all_100_test_v2_2026-11-25.json`
- 实验总结：
  `reports/query_conditioned_scoring_full_932_100_2026-11-25.md`
- Query mask 消融：
  `reports/query_mask_ablation_2026-11-27.json`
- 具体零件三元对比：
  `reports/query_mask_comparison_scenes_2026-11-27/`

## 结论与限制

- 当前实验支持“query 条件排序优于纯面积排序”的阶段性结论。
- 指标使用代理支撑和快速面级标签，不能解释为实际打印成功率。
- 当前只验证了保护面作为支撑源面的违规。
- 支撑落点、路径穿越、clearance volume 和 FastLayer 实际支撑仍需后续实验。
- 当前只有单次主种子结果，扩大数据后的多随机种子稳定性仍待补充。
