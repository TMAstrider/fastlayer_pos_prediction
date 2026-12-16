# FastLayer 零件打印位姿推荐

## 快速使用

安装推理依赖，然后运行仓库内固定的最小复现：

```bash
python -m pip install -r requirements.txt
python examples/shape_0223_minimal/reproduce.py
```

该示例自带 STL、固定 4096 点输入、query 和根目录 `inference_bundle/`，
不依赖完整数据集或 Blender。正常结果会输出 conditioned 方向 `107` 和无 query
方向 `254`。

## 当前目标

输入一个位置和朝向任意的单零件，以及用户在零件表面选择的“禁止支撑”区域，
推荐满足 query 且代理支撑面积尽量小的候选打印方向。

排序原则：

1. 用户 query 可行；
2. 可行方向中支撑投影面积尽量小；
3. 最终由 FastLayer 复核支撑、碰撞、切层和工艺约束。

```text
零件网格 + 禁止支撑面 query
              ↓
4096 点采样（XYZ + 法向）+ query mask
              ↓
query 条件模型评分 256 个候选构建方向
              ↓
query 可行优先，支撑面积次之
              ↓
确定性几何检查 / FastLayer 复核
              ↓
Top-K 推荐位姿或无解
```

当前版本是 query-conditioned candidate ranking。

## 预期结果

单零件 preview 会生成 query 输入、带 query 推荐和无 query 推荐的三联图：

![Query 条件位姿推荐三联图](examples/query_preview_shape0044/query_three_way.png)

图中：

- 橙色面是用户保护的禁支撑面；
- 青色面是预测支撑源面；
- 洋红色面是支撑源面与保护面重叠的实际违规区域；
- 中间图传入真实 query mask；
- 右图使用同一模型和同一批方向，但 query mask 全为零；
- 平台和零件初始方向箭头保留。


## 环境依赖

基础推理、评估和 preview：

```bash
python -m pip install -r requirements.txt
```

GPU 训练环境额外安装：

```bash
python -m pip install -r requirements-training.txt
```

BlenderToolbox 渲染还需要本机 Blender。当前验证环境为：

```text
Blender 4.3.2
/mnt/panxin/.local/bin/blender
/mnt/panxin/.local/opt/BlenderToolbox
```

如果只运行模型推理、不生成三联图，可以不安装 Blender。

## 当前权重

最小推理所需的完整 bundle 随仓库提供在根目录：

```text
inference_bundle/
  query_head_model.pt
  directions.npy
  manifest.json
  README.txt
```

训练实验的完整产物仍保留在本地实验目录：

```text
runs/query_head_fast_source_only_932_all_100_test_v2_2026-11-25/
```

主要文件：

```text
query_head_model.pt                         # 完整 checkpoint
config.json                                 # 训练配置
history.json                                # 训练记录
inference_bundle/
  query_head_model.pt
  directions.npy                            # 固定 256 个候选方向
  manifest.json                             # 输入和推理协议
  README.txt
```

checkpoint 已同时包含面积评分 backbone 和 query violation head。模型网络代码在
`models/query_conditioned.py`，运行时加载和排序在 `models/runtime.py`。

如果实验目录被清理，可以从别的 checkpoint 重新生成推理 bundle：

```bash
python scripts/export_model_bundle.py \
  --checkpoint /path/to/query_head_model.pt \
  --output-dir /path/to/experiment/inference_bundle
```

## 单零件推理

query 使用三角面索引：

```json
{
  "query_id": "user_selected_faces",
  "query_text": "Protect the selected faces from support.",
  "no_support": {
    "face_indices": [12, 18, 19]
  }
}
```

`face_indices` 必须对应输入网格的三角面编号。`query_text` 目前只用于显示和记录，
模型读取的是面对应的采样点 mask。

运行推理和三联图渲染：

```bash
python scripts/run_query_preview.py \
  --mesh /path/to/part.stl \
  --query /path/to/query.json \
  --output-dir artifacts/query_preview_part01 \
  --render
```

默认使用：

```text
inference_bundle/
```

输出：

```text
artifacts/query_preview_part01/
  query_three_way.png
  result.json
  input.npz
  scene/query.glb
  scene/conditioned.glb
  scene/no_condition.glb
  blends/*.blend
```

只计算方向和结果、不渲染：

```bash
python scripts/run_query_preview.py \
  --mesh /path/to/part.stl \
  --query /path/to/query.json \
  --output-dir artifacts/query_preview_part01
```

## Windows EXE 和 ONNX

给 FastLayer 软件集成时只需要两个文件：

```text
tools\pose_AI\EXE\FastPose_Type1.exe
tools\pose_AI\Models\FastPose_Type1.onnx
```

ONNX 可以在这台 Linux 服务器上导出；Windows EXE 必须在 Windows 环境或
Windows CI 中打包：

```bash
python scripts/export_onnx_model.py \
  --bundle inference_bundle \
  --output artifacts/fastpose_windows/Models/FastPose_Type1.onnx \
  --force
python scripts/verify_onnx_model.py \
  --model artifacts/fastpose_windows/Models/FastPose_Type1.onnx
```

Windows 上运行：

```powershell
.\packaging\build_windows.ps1
```

干净 clone 中还没有 ONNX 时，脚本会先自动导出并验证
`FastPose_Type1.onnx`，再安装 PyInstaller 并生成 EXE；已存在 ONNX 时可以加
`-ForceExport` 强制重新导出。

集成命令行：

```powershell
.\FastPose_Type1.exe `
  --mesh "E:\FastLayer\tools\pose_AI\EXE\test.stl" `
  --query "E:\FastLayer\tools\pose_AI\EXE\query.json" `
  --output-dir "E:\FastLayer\tools\pose_AI\EXE\out" `
  --model "E:\FastLayer\tools\pose_AI\Models\FastPose_Type1.onnx"
```

结果写入 `out\result.json`。模型 Top-K 只作为预筛选，EXE 会继续做保护面
确定性复核，并从候选中选择第一个实际可行的方向。完整构建说明见
[`packaging/README.md`](packaging/README.md)。

FastLayer 从 `result.json` 的 `panels.conditioned.directions` 读取候选方向，
默认返回 256 个单位向量。`no_support.face_indices` 可以为空数组，此时使用
全零 query mask 正常推理。面向对接方的完整约定见
[`packaging/FastPose_Type1_交付说明.md`](packaging/FastPose_Type1_交付说明.md)。

## 训练与评估

生成 query 条件标签：

```bash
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
```

冻结面积 backbone，训练 query head：

```bash
python scripts/train_query_conditioned.py \
  --train-dir labels/query_support_labels_v1/train \
  --validation-dir labels/query_support_labels_v1/dev \
  --init-model runs/pointnet_point_direction_topk_controlled_4096_922_10_100_2026-11-20/best_model.pt \
  --positive-class-weight auto
```

从已验证的方向交互 MLP 初始化，多次注入方向条件，并联合训练面积排序与 query 可行性：

```bash
for stages in 1 3; do
  python scripts/train_multistage_query_scorer.py \
    --conditioning-stages "$stages" \
    --name "pointnet_joint_pool_${stages}stage_4096_2026-12-10" \
    --epochs 30 --patience 8 --batch-examples 4 --device cuda --amp
done
```

单次和三次方向注入的留出测试结果及权重位置见[实验报告](reports/pointnet_multistage_query_2026-12-10.md)。

评估 held-out 数据和阈值：

```bash
python scripts/evaluate_query_conditioned.py \
  --label-dir labels/query_support_labels_v1/test \
  --checkpoint runs/<query-run>/query_head_model.pt \
  --thresholds 0.3,0.4,0.5,0.6 \
  --include-details
```

训练直接优化 query 可行方向的相对排序：

```bash
python scripts/train_query_conditioned.py \
  --train-dir labels/query_support_fast_source_only_932_100_v2/fit \
  --validation-dir labels/query_support_fast_source_only_932_100_v2/dev \
  --init-model runs/pointnet_point_direction_topk_controlled_4096_922_10_100_2026-11-20/best_model.pt \
  --name query_head_pairwise_922_10_100 \
  --pairwise-weight 2.0 --pairwise-margin 0.5
```

多个 checkpoint 的 query 概率可以用均值、最大值或最小值集成，并额外输出首次几何复核通过的候选排名：

```bash
python scripts/evaluate_query_ensemble.py \
  --label-dir labels/query_support_fast_source_only_932_100_ptv3_8192/test \
  --checkpoint area4096=runs/query_head_fast_source_only_922_10_100_v2_2026-11-25/query_head_model.pt \
  --checkpoint pairwise4096=runs/query_head_pairwise_feasible_w2_922_10_100_v1_2026-12-10/query_head_model.pt \
  --checkpoint pairwise8192=runs/query_head_pairwise_8192_922_10_100_v1_2026-12-10/query_head_model.pt \
  --thresholds 0.3,0.4,0.5 \
  --output reports/query_head_ensemble_8192_test_2026-12-10.json
```

如果同一个零件的不同保护区域需要不同的面积排序，可以在冻结原几何编码和 query head 的情况下训练条件面积 head：

```bash
python scripts/train_query_area_head.py \
  --fit-dir labels/query_support_fast_source_only_932_100_ptv3_8192/fit \
  --dev-dir labels/query_support_fast_source_only_932_100_ptv3_8192/dev \
  --init-checkpoint runs/query_head_pairwise_8192_922_10_100_v1_2026-12-10/query_head_model.pt \
  --name query_area_head_8192_922_10_100_v1_2026-12-10
```

该 head 是实验性选项；默认推荐仍使用 query 可行性优先的冻结面积 head。实验对比见 `reports/query_area_head_2026-12-10.md`。

运行 query mask 消融：

```bash
python scripts/evaluate_query_mask_ablation.py \
  --label-dir labels/query_support_fast_source_only_932_100_v2/test \
  --checkpoint runs/query_head_fast_source_only_932_all_100_test_v2_2026-11-25/query_head_model.pt \
  --output reports/query_mask_ablation_latest.json \
  --threshold 0.5
```

当前主结果：

| 项目 | 当前值 |
|---|---|
| 训练 / 测试形状 | 932 / 100，按项目隔离 |
| Query 数 | 6177 |
| 候选方向 | 256 |
| 输入 | 4096 点 XYZ + 法向 |
| 默认阈值 | 0.5 |
| Held-out Top-1 几何可行 | 74.5% |
| Held-out Top-5 oracle 覆盖 | 91.3% |
| Held-out 无解识别 | 95.1% |

完整实验设定和基线见 [EXPERIMENTS.md](EXPERIMENTS.md)。

### 6848 零件的 BCE + 违规排序推荐

当前 query 接口使用三个分数：冻结面积 backbone 的支撑面积分、BCE 可行性分和
独立违规排序分。违规面积不再输出 mm²；真实违规面积只作为训练排序标签。
推荐采用字典序：BCE 预测可行的方向优先，组内按支撑面积；补位时按违规排序分，
平手再按支撑面积。

```bash
python scripts/train_query_violation_area.py \
  --checkpoint runs/ablation_B_pairwise_topk_6848_do005/step_00010000.pt \
  --train-dir labels/layered_query_support_6848_rich_v2_32768/fit \
  --test-dir labels/layered_query_support_6848_rich_v2_32768/test \
  --output-dir runs/query_violation_ranking_B_6848_v1 \
  --feature-cache-dir runs/query_violation_area_B_6848_v2/backbone_features \
  --violation-classification-weight 1.0 \
  --violation-ranking-head-weight 1.0 \
  --violation-ranking-only
```

完整 test 上，条件违规排序 Spearman 为 B/C `0.912/0.911`，BCE 可行性 F1 为
`0.899/0.903`。权重位于
`runs/query_violation_ranking_{B,C}_6848_v1/step_00010000.pt`，完整结果见
[违规排序实验报告](reports/query_violation_ranking_6848_2026-12-16.md)。

后续 checkpoint 对照从 B 的 step 8,500 开始，并只在真实违规方向内部使用面积
B 成功的 `pairwise + Top-K pairwise` 组合：

```bash
python scripts/train_query_violation_area.py \
  --checkpoint runs/ablation_B_pairwise_topk_6848_do005/step_00008500.pt \
  --train-dir labels/layered_query_support_6848_rich_v2_32768/fit \
  --test-dir labels/layered_query_support_6848_rich_v2_32768/test \
  --output-dir runs/query_violation_ranking_B8500_pairwise_topk_6848_v1 \
  --feature-cache-dir runs/query_violation_ranking_B8500_pairwise_only_6848_v1/backbone_features \
  --violation-classification-weight 1.0 \
  --violation-ranking-head-weight 1.0 \
  --violation-ranking-only \
  --violation-ranking-loss-mode masked_violation \
  --violation-ranking-pairwise-weight 0.5 \
  --violation-ranking-topk-weight 2.0 \
  --checkpoint-every 100 \
  --eval-every 100
```

`weighted_global` 保留原先包含全部方向加权的 pairwise 口径，用于复现 B/C 阶段；
`masked_violation` 的 BCE 继续监督全部方向，违规排序只监督真实违规定义。

### 局部 Point Transformer 对照

仓库同时提供局部点 self-attention＋方向 cross-attention 的实验实现：

```bash
python scripts/train_query_transformer_area.py \
  --name point_transformer_local_4096_922_10_100_2026-12-08 \
  --epochs 30 --batch-shapes 4 --patience 10
```

它复用相同 4096 点、256 方向、45° 面积标签和 query 标签。当前受控实验没有超过
默认 PointNet：held-out Spearman 中位数为 `0.828 vs 0.912`，query 阈值 0.5
下的 Top-1 可行率为 `65.5% vs 74.5%`。Transformer 单零件推理 P50 为
`18.9 ms`，PointNet 为 `29.2 ms`。因此默认推荐模型仍是
`query_head_fast_source_only_932_all_100_test_v2_2026-11-25`，新网络保留为
后续采样和层数消融的实验分支。

完整结果见
[Point Transformer 实验报告](reports/query_transformer_source_only_4096_932_100_2026-12-08.md)。

### Point Transformer V3（8192 点实验）

使用官方 PTv3 的五级编码器和四级解码器。方向评分读取解码后的逐点信息；query
另外读取保护区点，保持「先满足禁区，再按面积排序」的目标。训练环境、命令以及
产物位置见 [PTv3 实验记录](reports/query_ptv3_8192.md)。

## 仓库结构

```text
models/                   正式模型网络、运行时和确定性评分
scripts/                  正式数据、训练、评估、推理和导出入口
tools/                    日常数据检查、标签辅助、支撑代理和渲染工具
configs/                  工艺规则和 query 示例
datasets/                 原始或初始数据集
labels/                   自动生成的训练标签
runs/                     本地 checkpoint、训练配置和实验指标
reports/                  实验总结和可视化报告
artifacts/                本地交接包、preview 和其他忽略产物
outputs/                  导出的网格、点云和中间结果
docs/                     交接、历史和其他说明
```

## 当前边界

- `source_only` 只检查保护面是否成为支撑源面。
- 尚未覆盖支撑落点、支撑柱穿过保护空间、孔内 clearance 和完整 volume。
- 支撑量仍使用代理支撑投影面积，最终应替换为 FastLayer 真实支撑结果。
- 模型只在 256 个离散方向中排序，只确定构建方向。
- yaw 和最终平移仍需由软件结合工艺目标与平台位置确定。
- `query_text` 尚不进入模型，自然语言到面选择的解析不在第一版范围。
- `.pt` 是 PyTorch checkpoint；纯 C++/C# 集成还需确定 LibTorch、Python 服务或
  TorchScript/ONNX 方案。

## 相关文档

- [实验说明](EXPERIMENTS.md)
- [checkpoint 与软件交接](docs/QUERY_CHECKPOINT_HANDOFF.md)
- [完整设计蓝图](design.md)
- [模型目录说明](models/README.md)
