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

## 2026-12-16：连续违规面积 query 条件推荐

### 数据与可接受规则

在 6848 零件的多层投影标签上增加多类型 query：每个零件最多 8 个识别特征孔/
通道 query、2 个最小面积支撑区域 query、1 个全支撑源面 query；同一零件同时
保留全内孔 query。query 的禁支撑面直接记为网格面集合。

每个 query 另存：

- `query_surface_area_mm2`：被保护三角面的几何表面积 \(A_Q\)；
- `query_tolerance_mm2`：\(\tau(Q)=\max(1,\ 0.01A_Q)\)；
- `protected_area_mm2`：每个候选方向下，保护面产生的分层投影违规面积 \(V\)。

方向可行的目标定义改为 \(V\le\tau(Q)\)，不再使用固定分类概率阈值。

### 模型与排序

面积 backbone 固定为 B/C 的 step 10,000 checkpoint，继续对 256 个方向输出
无 query 条件的支撑面积排序分。新增独立连续违规面积 head，主干的参数与
BatchNorm 状态冻结。

违规面积在归一化坐标中预测为 `softplus(raw)`，推理时乘以当前输入点云的已知
半径平方得到 mm²。该尺度只由输入几何确定，不读取 GT 支撑面积。新模型没有违规
分类 head；可行性由连续预测直接判断：

```text
predicted_violation_area_mm2 <= query_tolerance_mm2
```

推荐排序为字典序：

1. 预测可行的方向，按支撑面积排序分从高到低；
2. 预测不可行的方向，按预测违规面积从小到大。

训练使用两项连续面积损失：

- 物理面积 `log1p(mm² / 0.25)` 的 Smooth-L1 回归，对接近容差和零/非零边界
  的方向加权；
- 违规面积 pairwise 排序，增加可行/不可行跨边界的配对，使训练目标与最终字典序
  一致，并学习不同违规量之间的相对顺序。

配置为 32,768 点、逐点方向几何关系、query point pooling、三卡 DDP、每卡一个零件、
dropout 0.05、学习率 `1e-3` 经 500 step warmup 后 cosine decay 到 `1e-5`，
训练 10,000 step。每 500 step 独立保存 checkpoint，每 1,000 step 在 train 和
test 上评估并写入 TensorBoard。

为加快迭代，冻结 backbone 的特征按零件缓存到实验目录。缓存只包含模型输入特征、
冻结面积评分和输入几何半径，不包含任何 GT。正式配置将候选方向分成 128 个一批
计算；在 36 个 32,768 点零件上，与原来的 16 方向分块相比，输出排序完全一致。
预热后单个零件的主干特征提取约 122 ms。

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

## 2026-12-16：BCE + 纯违规排序分 query 推荐

### 目标与接口

这一阶段不再要求网络输出违规面积 mm²。真实违规面积只作为排序监督；网络输出：

1. BCE 可行性分数：判断方向是否满足 query；
2. 冻结面积 backbone 的支撑面积排序分；
3. 独立违规面积排序分：真实违规越轻，分数越高。

推荐使用字典序组合：

1. BCE 预测可行的方向全部排在预测不可行方向之前；
2. 可行组按支撑面积排序分从高到低；
3. 预测不可行组按违规排序分从高到低，分数相同时再按支撑面积排序分；
4. 若全部方向均不可行，仍按违规排序分给出候选。

BCE 阈值固定为 0.5。严格禁支撑仍由最终确定性几何复核保证。

### 训练设置

- 数据：`labels/layered_query_support_6848_rich_v2_32768`
- 划分：6,348 train / 500 test；test 共 1,834 个 query
- Backbone：面积排序 B、C 的 step 10,000 checkpoint，保持冻结并复用 32,768 点特征缓存
- 输入：点云 XYZ、法向、query 点级 mask、256 个候选方向
- 训练目标：BCE + violation ranking pairwise；违规面积数值回归关闭
- 违规排序对：全体方向随机配对，并额外增加真实违规方向内部的配对
- 训练：三卡 DDP、每卡 batch 1、dropout 0.05、10,000 step
- 学习率：500 step warmup，随后 cosine decay `1e-3 -> 1e-5`
- 产物：`runs/query_violation_ranking_{B,C}_6848_v1/`

### 完整 test 结果

| 指标 | B backbone | C backbone |
|---|---:|---:|
| 条件违规面积 Spearman | **0.912** | 0.911 |
| BCE 可行性 F1 | 0.899 | **0.903** |
| 可行性 balanced accuracy | 0.911 | **0.915** |
| Top-1 实际可行 | **82.94%** | 80.70% |
| Top-5 中存在实际可行 | **97.50%** | 96.90% |
| Top-1 可行且面积 ≤ oracle×1.05 | **52.17%** | 46.64% |
| Top-5 可行且面积 ≤ oracle×1.05 | 73.58% | **74.18%** |
| Top-1 面积 / feasible oracle | 1.875 | **1.689** |
| 首个实际可行方向面积 / oracle | 2.447 | **1.896** |
| 无解 query 误判 Top-1 可行 | 4.11% | **3.80%** |

512 个固定训练零件的监测结果与 test 接近：B/C 的条件违规排序
Spearman 分别为 0.919/0.917，BCE F1 分别为 0.900/0.903。

按 query 类型，C backbone 的条件违规排序 Spearman 为：

- 大块保护面 `support_region`：0.985；
- 全部支撑源面 `all_support`：0.987；
- 识别特征 `feature`：0.840；
- 全部内部圆柱 `all_cylinders`：0.711。

这组结果支持把违规面积从“数值回归变量”改成“纯相对排序变量”：独立排序头的
条件 Spearman 从旧连续面积头的约 0.49–0.50 提升到约 0.91，同时不增加面积
数值误差约束。小 query 仍有明显差距，但纯排序头已从小特征近零相关提升到 0.84。

### 后续 checkpoint 与违规排序 loss 对照

B 面积模型按原综合选择分数的最佳 checkpoint 为 step 8,500，Top-1/Top-5/Top-10
≤5% 分别为 `57.8% / 93.0% / 97.0%`。后续 query 实验从该 checkpoint 初始化并冻结
面积 backbone，query 分类与违规排序 head 从头训练。

违规排序只在真实违规方向内部监督，因为可行/违规边界已由 BCE 负责。新配置对齐
面积 B 的有效组合：

```text
L = L_BCE
  + 0.5 * L_violation_pairwise
  + 2.0 * L_violation_topk
```

Top-K 把每个 query 中违规面积最小的 10 个违规方向作为正样本；没有违规或只有一个
违规方向时，排序项不产生比较监督。`--violation-ranking-loss-mode weighted_global`
保留 B/C 阶段的旧口径，`masked_violation` 使用上述新口径，便于直接对照。

该实验的产物位置为
`runs/query_violation_ranking_B8500_pairwise_topk_6848_v1/`。训练每 100 step 独立
保存并完整测试 500 个 test 零件；TensorBoard 将七项监控指标放在
`eval/test/overall/` 下，并记录 BCE、pairwise、Top-K 和总排序 loss。

## 2026-12-16：B loss 的容量消融

### 固定条件

- 数据：`labels/layered_query_support_6848_v1_32768`
- 划分：6,348 train / 500 test，沿用与 B 相同的固定 split
- 输入：32,768 点 XYZ + normal，256 个候选方向
- Loss：B 的普通 pairwise `0.5` + Top-K pairwise `2.0`
- Top-K：10 个近优正样本，每侧采样 256
- 训练：三卡 DDP、每卡 batch 1、dropout 0.05、seed `20261120`
- 学习率：3e-4；前 500 step 保持，随后 cosine decay 到 6e-6
- 评估：每 500 step 独立保存 checkpoint，并在 500 个 test 零件上运行完整评估
- 主停止口径：10,000 optimizer step

### 唯一变量：面积 backbone 容量

旧 B 使用 114,050 个参数。新实验使用 724,738 个参数，约 6.36 倍：

- 点编码从 3 层加深到 5 层，通道为
  `6→64→128→256→256→256`；
- 方向编码从 2 层 128 维加深加宽到 3 层 256 维；
- 逐点表示从 128 维增大到 256 维，方向表示从 128 维增大到 256 维；
- 两者融合后的方向表示从 256 维增大到 384 维；
- 面积评分头从 `256→128→64→1` 加深加宽为
  `384→512→256→128→1`；
- 逐点方向条件的宽度仍为 64，细化仍为 1 层。试跑发现扩大这部分会令
  32,768 点、16 方向分块的前向/反向峰值超过 24 GB；最终配置的合成前后向
  峰值约为 17.7 GB。

### 产物

- 权重与逐 step 评估：`runs/ablation_B_deep_wide_6848_do005/`
- TensorBoard：`runs/ablation_B_deep_wide_6848_do005/tensorboard/`
- 最终配置与完整指标：`reports/ablation_B_deep_wide_6848_do005/`
- 启动脚本：`scripts/run_B_capacity_ablation_6848.sh`

### 完整 test 对比

两个模型使用相同的 500 个 test 零件。step 10,000 最终 checkpoint：

| 指标 | 旧 B | 扩容模型 | 变化 |
|---|---:|---:|---:|
| Top-1 ≤5% | 60.0% | **66.8%** | +6.8 pp |
| Top-5 ≤5% | 88.0% | **91.2%** | +3.2 pp |
| Top-10 ≤5% | 94.8% | **95.6%** | +0.8 pp |
| Top-1 面积比 | 1.000 | 1.000 | 持平 |
| Spearman | 0.99337 | **0.99400** | +0.00062 |
| NDCG@5 | 0.99676 | **0.99744** | +0.00068 |

各独立 checkpoint 的最好成绩：

| 指标 | 旧 B | 扩容模型 |
|---|---:|---:|
| 最好 Top-1 ≤5% | 63.8%（step 9,000） | **68.8%（step 8,500）** |
| 最好 Top-5 ≤5% | 93.0%（step 8,500） | **94.8%（step 6,000）** |
| 最好 Top-10 ≤5% | 97.0%（step 8,500） | **97.8%（step 6,000）** |
| 最好 Spearman | 0.99377（step 8,000） | **0.99428（step 8,000）** |
| 最好 NDCG@5 | 0.99725（step 9,000） | **0.99779（step 7,500）** |

训练脚本按综合选择分数保存的 `best_model.pt`：旧 B 是 step 8,500，
Top-1/Top-5/Top-10 为 `57.8% / 93.0% / 97.0%`；扩容模型是 step 6,000，
为 `66.2% / 94.8% / 97.8%`。如果当前部署目标是优先保证 Top-1，
扩容模型的 step 8,500 checkpoint 有最高 Top-1 `68.8%`；如果希望
Top-5/Top-10 覆盖更多近优解，step 6,000 更合适。

扩容模型训练耗时 4,115 秒，旧 B 为 4,575 秒。结论是增加点编码、
方向编码和评分头容量在相同 loss 下同时改善了头部命中和全局排序，
且没有牺牲训练吞吐。当前结果仍来自已用于历史调参的同一批 500 个 test
零件，最终独立泛化成绩仍需新留出的零件验证。

## 2026-12-17：B loss 的约 4 倍容量、10 epoch 实验

### 固定条件

- 数据：`labels/layered_query_support_6848_v1_32768`
- 划分：6,348 train / 500 test，沿用 B 的固定 split
- 输入：32,768 点 XYZ + normal，256 个候选方向
- Loss：普通 pairwise `0.5` + Top-K pairwise `2.0`
- Top-K：10 个近优正样本，每侧采样 256
- 训练：从随机初始化开始；三卡 DDP、每卡 batch 1、dropout 0.05、
  seed `20261120`
- 学习率：3e-4；前 500 step 保持，随后 cosine decay 到 6e-6
- 停止口径：完整 10 epoch。每 epoch 为 `6348 / 3 = 2116` 个 optimizer
  step，因此终点是 21,160 step
- 评估：每 500 step 独立保存 checkpoint，并在 500 个 test 零件上运行完整评估

### 网络容量

- 参数量：2,986,370，为上一轮 724,738 参数的 4.12 倍，为旧 B 114,050
  参数的 26.18 倍
- 点编码：7 层，通道为 `6→64→128→256→384→384→384→384`
- 方向编码：5 层 384 维
- 点编码与方向编码融合后的表示：512 维
- 面积评分头：`512→1280→640→384→1`
- 逐点方向交互：保持 64 维、1 层细化；合成前后向显存峰值约 18.1 GiB，
  三卡实际训练显存约 20.5–20.8 GiB/卡

### 产物

- 权重与评估：`runs/ablation_B_4x_10epoch_6848_do005/`
- TensorBoard：`runs/ablation_B_4x_10epoch_6848_do005/tensorboard/`
- 最终配置与指标：`reports/ablation_B_4x_10epoch_6848_do005/`
- 启动脚本：`scripts/run_B_capacity_4x_10epoch_6848.sh`

### 10 epoch 完整结果

最后独立评估为 step 21,000：

| 指标 | 72.5 万模型最终 | 4x 10 epoch 最终 |
|---|---:|---:|
| Top-1 ≤5% | 66.8% | **68.2%** |
| Top-5 ≤5% | 91.2% | **92.0%** |
| Top-10 ≤5% | 95.6% | **95.8%** |
| Top-1 面积比 | 1.000 | 1.000 |
| Spearman | 0.99400 | **0.99526** |
| NDCG@5 | 0.99744 | **0.99814** |

各 checkpoint 的最高结果为 Top-1 68.6%（step 16,000）、Top-5 95.0%
和 Top-10 98.2%（均为 step 4,500）。训练脚本按综合分数保存的
`best_model.pt` 是 step 4,500。完整 10 epoch 训练耗时约 8,800 秒。

### 后续 20 epoch 实验

`ablation_B_4x_10epoch_6848_do005` 完整结束后，队列自动启动
`ablation_B_4x_20epoch_6848_do005`。新任务从随机初始化开始，数据、网络
2,986,370 参数、B 的 loss、三卡 DDP、每卡 batch 1、seed 和每 500 step
保存评估均保持不变，只把训练长度和 cosine decay 终点同步改为完整 20 epoch：

- 每 epoch：2,116 optimizer step
- 20 epoch 终点：42,320 step
- 前 500 step 保持 3e-4，随后 cosine decay，到 step 42,320 为 6e-6
- 入队脚本：`scripts/queue_B_capacity_4x_20epoch_6848.sh`
- 启动脚本：`scripts/run_B_capacity_4x_20epoch_6848.sh`
- 目标产物：`runs/ablation_B_4x_20epoch_6848_do005/`、
  `reports/ablation_B_4x_20epoch_6848_do005/`

队列只有在上一轮完整写出最终 `config.json`、`last_model.pt` 和
`metrics.json` 后才启动；若上一轮异常退出，队列会停止并报错。

### 完整结果

20 epoch 队列已自动启动并完成全部 42,320 step。最终独立评估为 step
42,000：

| 指标 | 72.5 万模型 | 4x 10 epoch | 4x 20 epoch |
|---|---:|---:|---:|
| Top-1 ≤5% | 66.8% | 68.2% | **72.6%** |
| Top-5 ≤5% | 91.2% | 92.0% | **94.0%** |
| Top-10 ≤5% | 95.6% | 95.8% | **98.0%** |
| Top-1 面积比 | 1.000 | 1.000 | 1.000 |
| Spearman | 0.99400 | 0.99526 | **0.99606** |
| NDCG@5 | 0.99744 | 0.99814 | **0.99851** |

20 epoch 各 checkpoint 最高为 Top-1 75.0%（step 39,500）、Top-5 97.0%
（step 28,500）、Top-10 98.6%（step 24,000）、Spearman 0.99634
（step 41,000）和 NDCG@5 0.99869（step 39,500）。综合选择分数保存的
`best_model.pt` 是 step 39,500，Top-1/Top-5/Top-10 为
`75.0% / 96.8% / 98.6%`。

## 2026-12-17：4x/20 epoch 面积 backbone 上的 query pairwise

### 方法确认

此前的 6848 query 消融中，综合最终推荐效果最好的是旧 B 的
`weighted_global pairwise only`：

- BCE 监督每个方向是否违反 query；
- 违规排序 head 使用全局候选 pair，并对真实违规方向内部的 pair 额外加权；
- 训练全部 256 个方向，保留可行/违规边界附近的排序信息；
- 不使用 masked Top-K 或 listwise。

该口径最终达到 Top-1 实际可行 82.94%、Top-1 可行且 ≤5% 52.17%、
Top-5 可行且 ≤5% 73.58%。相对地，`masked_violation` 的
pairwise+Top-K 为 80.43% / 43.08% / 69.70%；B8500 上只跑到约
1,900 step 的 masked pairwise-only 也不足以形成完整对照。

### 新实验设置

- 冻结面积 backbone：
  `runs/ablation_B_4x_20epoch_6848_do005/best_model.pt`（step 39,500，
  2,986,370 参数）
- 数据：`labels/layered_query_support_6848_rich_v2_32768`
- Query 数据：6,348 train / 500 test 零件
- 输入：32,768 点 XYZ + normal、query 点级 mask、256 个候选方向
- 输出：面积排序分、BCE 违规可行性分、违规严重度排序分
- 查询排序：预测可行优先，再按面积排序；需要补位时按违规严重度排序
- Loss：BCE `1.0` + weighted-global pairwise 违规排序 `1.0`；
  Top-K 和 listwise 权重均为 0
- 曝光：每 query 256 个 pair，其中全局方向和真实违规方向 pair 均有监督
- 训练：冻结面积 backbone，仅训练 BCE 和违规排序 head；三卡 DDP、
  每卡 batch 1、dropout 0.05、10,000 step
- 学习率：前 500 step warmup，随后 cosine decay `1e-3 -> 1e-5`
- 保存评估：每 500 step 独立保存；每 1,000 step 在完整 test 和 512 个
  固定 train 零件上评估
- 产物：
  `runs/query_violation_ranking_B4x20e39500_weighted_pairwise_6848_v1/`
- 启动脚本：`scripts/run_query_pairwise_4x20e_6848.sh`

### 结果

训练已完成到 step 10,000，约 4.73 个 epoch，query head 训练耗时
714 秒。每 500 step 的 checkpoint 均已独立保存，最终模型为
`step_00010000.pt`。

500 个 test 零件共 1,834 个 query；固定抽取的 512 个 train 零件共
1,911 个 query：

| 指标 | 旧 B query 结果 | 新 4x/20e test | 新 4x/20e train |
| --- | ---: | ---: | ---: |
| BCE 可行性 F1 | 89.87% | 90.18% | 90.37% |
| 违规排序 Spearman | 0.9123 | 0.9146 | 0.9216 |
| Top-1 实际可行 | 82.94% | 83.20% | 82.36% |
| Top-5 中存在可行方向 | 97.50% | 97.36% | 96.71% |
| Top-1 可行且 <=5% | 52.17% | 57.64% | 56.70% |
| Top-5 可行且 <=5% | 73.58% | 77.47% | 76.11% |
| 首个实际可行方向面积 / oracle | 2.447 | 1.919 | 1.840 |

4x/20 epoch backbone 的主要收益体现在最终推荐：test 上 Top-1 可行且
<=5% 提高 5.47 个百分点，Top-5 可行且 <=5% 提高 3.89 个百分点，
首个实际可行方向的面积/oracle 从 2.447 降至 1.919。Top-5 是否存在
可行方向基本持平，下降 0.14 个百分点。

## 2026-12-17：单 head 端到端 query 最终排序

### 目标和方法

此前 query 训练分别预测面积排序、BCE 可行性和违规排序，再由规则组合。
本轮改为先在标签侧直接合成唯一最终顺序，再让一个 score head 学习这个
总顺序：

1. 真实满足 query 的方向排在所有违规方向之前；
2. 可行方向内部按总支撑面积从小到大排；
3. 违规方向内部先按违规面积从小到大排；
4. 违规面积相同时，再按总支撑面积排；
5. 完全相同的候选只用稳定索引顺序 break tie。

训练时把上述顺序转换为 0...255 的 `target_rank`，直接在这个最终顺序上
计算 pairwise、Top-K pairwise 和 listwise loss。推理时只有一个 score
head，输出每个 query 对应的 256 个最终排序分数，不再分别输出面积分、
可行性概率和违规排序分。

### 网络和数据流

- 输入：32,768 点 XYZ + normal、query 点级 mask、256 个候选方向；
- 共享点云 backbone 在汇总方向相关特征时接收 query mask；
- 输出：`query_count x 256` 的最终推荐分数；
- 不保留面积 head、BCE head 或违规排序 head，只保留一个最终评分 head；
- 从 4x/20 epoch 面积模型 step 39,500 初始化；原面积 score head 的前 512
  个输入权重完整复制，新增 query 特征的权重初始化为 0，因此 step 0 时
  模型先复现原面积排序；
- 共享几何编码器和唯一 score head 全部解冻，联合反向传播。

损失都作用于同一个最终分数：

- 普通 pairwise 权重 1.0，每 query 采样 512 对；
- Top-K pairwise 权重 2.0，正样本数 10，每侧采样 256；
- listwise 权重 1.0，目标是最终名次得到的 `1 / (rank + 1)` relevance；
- 可行/违规跨组 pair 权重乘 8，Top-10 相关 pair 权重乘 2；
- 不含 MSE，也不含独立分类或中间头监督。

### 实验设置

- 数据：`layered_query_support_6848_rich_v2_32768`
- 划分：6,348 train / 500 test 零件
- 网络：4x/20 epoch `point_direction`，3,087,625 参数
- 训练：全部参数端到端微调；三卡 DDP、每卡 1 个零件
- 步数：三卡下 2,116 step/epoch；本轮固定 10,000 optimizer step，约
  4.73 个 epoch
- 优化：dropout 0.05，weight decay `1e-4`；前 500 step warmup，随后
  cosine decay `1e-4 -> 2e-6`
- 分块：32,768 点下使用 `candidate_chunk_size=16`，这是正式显存检查通过
  的配置
- 设备：GPU 0、2、3；GPU 1 当前运行其他任务，因此不占用
- 产物：每 500 step 独立保存；每 2,000 step 在完整 500 个 test 零件和
  固定 512 个 train 零件上评估；train/test 评估按三张卡分片并汇总 query
  记录，避免两张卡在评估阶段空等
- 输出目录：
  `runs/query_end_to_end_lexicographic_B4x20e39500_6848_v1/`
- 启动脚本：`scripts/run_query_end_to_end_ranking_6848.sh`

### 最终结果

状态：已完成 10,000 step，总耗时约 4760 秒（79 分钟）。以下为 500 个
test 零件、1,834 个 query；train 列为固定 512 个零件、1,911 个 query：

| 指标 | 旧冻结 query 最终 test | 单 head 端到端 test | 单 head 端到端 train |
| --- | ---: | ---: | ---: |
| Top-1 实际可行 | 83.20% | 85.90% | 85.34% |
| Top-5 实际可行 | 97.36% | 98.62% | 96.97% |
| Top-10 实际可行 | 98.81% | 99.08% | 98.61% |
| Top-1 可行且 <=5% | 57.64% | 38.67% | 40.08% |
| Top-5 可行且 <=5% | 77.47% | 72.27% | 69.09% |
| Top-10 可行且 <=5% | 79.58% | 82.67% | 80.34% |

端到端单 head 的最终 `final_order_spearman` 在 test/train 上分别为
`0.571 / 0.552`；可行方向内部面积 Spearman 仅
`0.461 / 0.478`；可行/违规跨组优先准确率为
`0.784 / 0.769`。

### 结论

本次端到端实验为负结果，不替换现有冻结 query 方案：

- 单 head 更积极地把真实可行方向放进 Top-1/Top-5/Top-10，均略微超过
  旧方案；
- 但可行方向内部的面积排序明显退化：Top-1 可行且 <=5% 比旧方案低
  18.97 个百分点，Top-5 低 5.20 个百分点；
- 只有 Top-10 可行且 <=5% 比旧方案高 3.09 个百分点，无法抵消头部质量
  的损失；
- 联合训练同一个最终分数时，query 可行/违规区分目标压过了可行集合内部
  寻找最小面积的目标。旧方案冻结面积 backbone、单独学习 query 输出再按
  规则组合，能更好保留原来的面积排序能力。

当前最佳仍采用上一节“冻结 4x/20 epoch 面积 backbone + BCE 可行性 +
weighted-global pairwise 违规排序”的方案。后续若继续端到端路线，应先
显著降低跨可行/违规 pair 权重，并增加对可行集合内部面积排序的直接约束。
