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
- 完整流程先运行面积阶段（30 轮，batch size 4），随后尝试训练冻结主干的 query head。面积阶段和 100 件测试已完成；旧架构 query head 在第 18 轮中途停止，未产生最终模型或独立测试结果。实时日志为 `/tmp/fastlayer-ptv3-area.log` 和 `/tmp/fastlayer-ptv3-query.log`。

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

旧架构 Query head 曾在训练中。截至停止前完成 17 个完整 epoch：最后一轮开发集方向准确率约 74.8%，可行方向召回率约 43.9%，Top-1 几何复核可行率约 67.7%。这些是 10 个开发零件上的中间结果，不是 100 件测试结果。

## 阶段复盘：方向交互位置与计算成本（2026-12-10）

### 已确认结果

- 面积 head 虽然在主干之后做方向读取，但独立测试已经完成。指标见上表；该版本不能代表“方向进入 PTv3 主干”的方案。
- 旧版 query head 冻结面积主干训练至第 17 个完整 epoch，开发集方向准确率为 74.8%、可行方向召回率为 43.9%，当轮 Top-1 几何复核可行率为 67.7%。这些指标在 10 个开发零件上测得。训练在第 18 轮中被停止；没有完成最终 checkpoint，也没有 100 件 query 测试结果。
- 旧 query head 每轮需要约数分钟，方向/点条件推理重复计算，迭代成本偏高；为避免继续消耗资源，已停止这条旧架构训练。

### 当前瓶颈判断

首版面积结果较差（Spearman 中位数 0.736、Top-5 面积比中位数 2.40×），与“方向只在 PTv3 输出后参与读取”的数据流一致，但不能单凭这次实验断定评分 head 是唯一原因。此次同时更换主干、把点数从 4096 加到 8192，并且从随机初始化训练；旧模型与 PTv3 的整体对照不是单变量实验。

方向与点云提前交互是合理且值得验证的。候选方向应通过可学习的条件编码与点特征融合，再进入 PTv3；也可以在多级特征处理中持续注入条件。不要预先提供法向夹角、投影高度、投影半径等手工几何量，让网络从 XYZ、法向和方向学习交互。

主要工程成本是每个“零件＋方向”都形成不同条件输入，若 256 个方向全部经过 PTv3，稀疏 U-Net 主干就要按方向重复计算。RTX 4090 上测得单件 8192 点、8 方向的原型训练前向和反向约 2.6 秒、峰值显存约 3.4 GiB。这是小样本 smoke timing，不能当作稳定吞吐；若简单线性外推到 256 个方向约 83 秒/件/训练步，真实批处理会有非线性，但足以说明直接全方向全量训练风险很高。方向 chunk 只能限制显存，不能消除总 FLOPs。

### 下一轮建议

1. 先固定一个零件，测试 1、2、4、8 个方向的训练步延迟和峰值显存，估算 GPU 利用率和实际批处理效率。
2. 验证方向先与逐点特征做可学习融合，再进入 PTv3 编码与解码；训练/评估输入不附加手工几何关系量。
3. 若每轮覆盖 256 个方向太慢，训练时按零件采样方向子集、跨轮覆盖全部方向；验证和最终测试仍评估完整 256 个方向。
4. 新版使用联合目标训练：query 可行性优先，只有可行方向之间再优化支撑面积排序。保持 922/10/100 划分，和 PointNet 4096 baseline 对照，并先报告耗时再跑完整训练。

本阶段提交只保留可复现的数据、旧版 PTv3 实验、脚本、GPU smoke 检查和报告。方向进入 PTv3 主干的代码目前仍是设计方向，未纳入这次提交，也没有宣称实验验证成功。

训练曲线图保留在本地 `reports/query_ptv3_area_8192/training_curves.png`；曲线原始数据保留在同目录 `training_curves.json`，均不纳入 Git。
