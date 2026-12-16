# Query 违规面积排序实验（6848）

日期：2026-12-16

## 目标

用户保护区域作为 query mask 输入。模型不再预测违规面积 mm²，而是学习：

- 方向是否违反 query（BCE）；
- 两个方向都违反 query 时，哪个方向的违规更轻（独立排序分）；
- 支撑面积仍由冻结面积 backbone 排序。

最终推荐按字典序组合。预测可行方向优先，可行组内按支撑面积；预测不可行方向
只在需要补位或全组不可行时使用，按违规排序分，平手时再按支撑面积。

## 数据与配置

- 数据：`labels/layered_query_support_6848_rich_v2_32768`
- 划分：6,348 train / 500 test
- 完整 test：500 个零件、1,834 个 query、469,504 个 query-direction 样本
- 点输入：32,768 点，XYZ + 法向
- 输出：支撑面积分数、BCE 可行性分数、违规排序分；无 mm² 输出
- Backbone：B 和 C 面积排序 step 10,000 checkpoint，保持冻结
- 训练：三卡 DDP、每卡 batch 1、dropout 0.05、10,000 step
- 优化：500 step warmup，cosine decay `1e-3 -> 1e-5`
- 每 500 step 独立保存 checkpoint；每 1,000 step 完整 test + 512 train 零件监测

## 结果

| 指标 | B | C |
|---|---:|---:|
| 条件违规面积 Spearman | 0.912 | 0.911 |
| BCE 可行性 F1 | 0.899 | 0.903 |
| Top-1 实际可行 | 82.94% | 80.70% |
| Top-5 中存在实际可行 | 97.50% | 96.90% |
| Top-1 可行且面积 <= oracle×1.05 | 52.17% | 46.64% |
| Top-5 可行且面积 <= oracle×1.05 | 73.58% | 74.18% |
| Top-1 面积 / feasible oracle | 1.875 | 1.689 |
| 首个实际可行方向面积 / oracle | 2.447 | 1.896 |
| 无解 query 误判 Top-1 可行 | 4.11% | 3.80% |

C backbone 的违规排序 Spearman：

| Query 类型 | Query 数 | 违规排序 Spearman | BCE F1 |
|---|---:|---:|---:|
| `support_region` | 499 | 0.985 | 0.985 |
| `all_support` | 500 | 0.987 | 0.883 |
| `feature` | 700 | 0.840 | 0.823 |
| `all_cylinders` | 135 | 0.711 | 0.816 |

512 个固定训练零件上的监测结果：B/C 条件违规排序 Spearman 为
0.919/0.917，BCE F1 为 0.900/0.903，与 test 接近。

## 产物

- B：`runs/query_violation_ranking_B_6848_v1/`
- C：`runs/query_violation_ranking_C_6848_v1/`
- 每个目录包含 `step_*.pt`、`metrics.jsonl`、`eval_metrics.jsonl`、
  `train_eval_metrics.jsonl`、`config.json` 和 `tensorboard/`

## 结论

违规面积作为纯排序目标可行。大块 query 的条件排序接近正常支撑面积排序；
小特征和内部圆柱仍较弱，但相比数值回归版本已明显提升。速度、长度和字典序
组合不再依赖违规面积数值，因此这是更合适的长期接口。
