# Models

`models/` 只保存正式网络的 Python 实现和 checkpoint 加载接口：

| 文件 | 作用 |
|---|---|
| `query_conditioned.py` | `PointDirectionInteractionScorer` 网络定义 |
| `query_transformer.py` | 局部 Point Transformer、方向 cross-attention 和 query-aware 分支 |
| `query_ptv3.py` | 官方 Point Transformer V3 U-Net 和方向、保护区评分头 |
| `runtime.py` | checkpoint 加载、输入归一化和单零件候选排序 |
| `onnx_runtime.py` | ONNX Runtime 输入采样、候选排序和 Windows 运行时接口 |
| `query_support_scoring.py` | query 标签、硬优先级排序等模型侧规则 |

`runtime.py` 根据 checkpoint 的 `architecture` 字段加载
`point_direction`、`point_transformer` 或 `ptv3`。旧 checkpoint 没有该字段时按
`point_direction` 兼容加载。

Point Transformer 输入仍是 4096 点 XYZ＋法向。网络先用 KNN 邻域上的 3 层局部
self-attention 编码点 token，再把 256 个候选方向作为 query token 对 512 个
superpoint token 做 cross-attention。query head 单独读取保护区域 token 和
方向相关的保护面统计量；query mask 不进入面积评分路径。

权重不复制到该目录。当前 query checkpoint 继续保存在原实验目录：

```text
runs/query_head_fast_source_only_932_all_100_test_v2_2026-11-25/query_head_model.pt
```

对应配置：

```text
runs/query_head_fast_source_only_932_all_100_test_v2_2026-11-25/config.json
```

固定的 256 个候选方向由推理 bundle 或导出脚本生成，不能随意改成另一组方向。

`ptv3` 实验需要 CUDA 和 Pointcept 官方独立版，固定在 MIT 许可的提交：

```bash
git clone https://github.com/Pointcept/PointTransformerV3.git external/PointTransformerV3
git -C external/PointTransformerV3 checkout 13dfa65c2603e4f238ee7ca844dbf1dfa2003504
export FASTLAYER_PTV3_ROOT="$PWD/external/PointTransformerV3"
```

在独立训练环境中安装与 CUDA 兼容的 `spconv`，以及与 PyTorch ABI 对应的
`torch-scatter` wheel，并安装 `addict`、`timm`。FlashAttention 可选，当前配置默认关闭。
PTv3 的 PyTorch GPU 实验与现有 Windows/ONNX 推理包相互独立。

本次在已有 PyTorch `2.8.0+cu128` 的环境中，用独立 venv 安装如下依赖：

```bash
python -m venv --system-site-packages .venv-ptv3
source .venv-ptv3/bin/activate
python -m pip install 'spconv-cu124==2.3.8' 'cumm-cu124==0.7.11' addict 'timm==1.0.32'
python -m pip install torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-index 'torch-scatter==2.1.2' \
  -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
```
