"""Official PTv3 U-Net with support-area and protected-region scoring heads."""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

UPSTREAM_REVISION = '13dfa65c2603e4f238ee7ca844dbf1dfa2003504'


@lru_cache(maxsize=1)
def load_ptv3():
    """Import the pinned, standalone upstream model (without full Pointcept)."""
    root = Path(os.environ.get('FASTLAYER_PTV3_ROOT', 'external/PointTransformerV3')).resolve()
    path = root / 'model.py'
    if not path.is_file():
        raise ImportError(f'Official PTv3 not found at {path}; see models/README.md')
    package = '_fastlayer_ptv3_upstream'
    spec = importlib.util.spec_from_loader(package, loader=None, is_package=True)
    module = importlib.util.module_from_spec(spec)
    module.__path__ = [str(root)]
    sys.modules[package] = module
    return importlib.import_module(f'{package}.model').PointTransformerV3


def voxel_inputs(points, grid_size):
    """Pool duplicate sparse coordinates, retaining the inverse to recover all points."""
    batch, count, _ = points.shape
    coords = points[..., :3].contiguous()
    grid = ((coords - coords.amin(dim=1, keepdim=True)) / grid_size).floor().int()
    ids = torch.arange(batch, device=points.device).view(-1, 1, 1).expand(-1, count, 1)
    cells, inverse, sizes = torch.unique(
        torch.cat((ids, grid), dim=-1).reshape(-1, 4), dim=0,
        return_inverse=True, return_counts=True,
    )
    pooled = points.new_zeros((len(cells), 6)).index_add_(0, inverse, points.reshape(-1, 6))
    pooled = pooled / sizes[:, None]
    return dict(feat=pooled, coord=pooled[:, :3].contiguous(),
                grid_coord=cells[:, 1:].int().contiguous(), batch=cells[:, 0].contiguous()), inverse


class DirectionReadout(nn.Module):
    """Direction-conditioned point attention with explicit point/direction relations."""

    def __init__(self, width, heads=4):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.geometry_bias = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, heads))

    def forward(self, tokens, points, dirs, dir_tokens):
        b, n, width = tokens.shape
        d = dirs.shape[1]
        k, v = self.kv(tokens).reshape(b, n, 2, self.heads, self.dim).permute(2, 0, 3, 1, 4)
        q = self.q(dir_tokens).reshape(b, d, self.heads, self.dim).transpose(1, 2)
        normal_dot = torch.bmm(dirs, points[..., 3:].transpose(1, 2))
        height = torch.bmm(dirs, points[..., :3].transpose(1, 2))
        radius2 = (points[..., :3].square().sum(-1)[:, None] - height.square()).clamp_min(0)
        bias = self.geometry_bias(torch.stack((normal_dot, height, radius2), -1)).permute(0, 3, 1, 2)
        pooled = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.contiguous())
        return pooled.transpose(1, 2).reshape(b, d, width)


class PTv3QueryScorer(nn.Module):
    def __init__(self, grid_size=0.018, patch_size=64, width=64, candidate_chunk_size=32,
                 enable_flash=False, enable_query_head=False, query_hidden_dim=64):
        super().__init__()
        if grid_size <= 0 or min(patch_size, width, candidate_chunk_size, query_hidden_dim) < 1 or width % 4:
            raise ValueError('invalid PTv3 scorer dimensions')
        self.grid_size = grid_size
        self.candidate_chunk_size = candidate_chunk_size
        self.backbone = load_ptv3()(
            in_channels=6, cls_mode=False, shuffle_orders=False,
            enc_patch_size=(patch_size,) * 5, dec_patch_size=(patch_size,) * 4,
            enable_flash=enable_flash,
        )
        # This upstream revision does not pass shuffle_orders to its pooling stages.
        for stage in self.backbone.enc.children():
            if hasattr(stage, 'down'):
                stage.down.shuffle_orders = False
        self.point_projection = nn.Sequential(nn.Linear(64 + 6, width), nn.LayerNorm(width), nn.GELU())
        self.direction_projection = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        self.area_readout = DirectionReadout(width)
        self.score_head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))
        if enable_query_head:
            self.query_readout = DirectionReadout(width)
            self.query_head = nn.Sequential(nn.Linear(3 * width + 1, query_hidden_dim), nn.GELU(),
                                            nn.Linear(query_hidden_dim, 1))
        else:
            self.query_head = None

    def encode(self, points):
        inputs, inverse = voxel_inputs(points, self.grid_size)
        # The standalone sparse convolution kernels expect FP32 or FP16.
        with torch.autocast(device_type=points.device.type, enabled=False):
            feat = self.backbone(inputs).feat
        point_features = feat[inverse].reshape(*points.shape[:2], -1)
        return self.point_projection(torch.cat((points, point_features), dim=-1))

    def _area_chunks(self, tokens, points, directions):
        directions = F.normalize(directions, dim=-1)
        for dirs in directions.split(self.candidate_chunk_size, dim=1):
            dt = self.direction_projection(dirs)
            yield dirs, dt, self.area_readout(tokens, points, dirs, dt)

    def forward(self, points, directions):
        tokens = self.encode(points)
        return torch.cat([self.score_head(torch.cat((dt, area), -1)).squeeze(-1)
                          for _, dt, area in self._area_chunks(tokens, points, directions)], dim=1)

    def forward_conditioned(self, points, directions, query_masks):
        if len(points) == 1:
            return self.forward_conditioned_queries(points, directions, query_masks)
        outputs = [self.forward_conditioned_queries(p[None], u[None], m[None])
                   for p, u, m in zip(points, directions, query_masks, strict=True)]
        return tuple(torch.cat(values, dim=0) for values in zip(*outputs))

    def forward_conditioned_queries(self, points, directions, query_masks):
        """Score many queries against the same part and candidate directions."""
        if self.query_head is None or len(points) != 1:
            raise ValueError('query inference requires an enabled head and one part')
        tokens = self.encode(points)
        masks = query_masks.reshape(len(query_masks), points.shape[1]).bool()
        selections = [torch.where(mask)[0] for mask in masks]
        qcount = len(masks)
        area_scores, logits = [], []
        for dirs, dt, area in self._area_chunks(tokens, points, directions):
            area_scores.append(self.score_head(torch.cat((dt, area), -1)).squeeze(-1))
            # Process queries one at a time: tiny masks use only their selected tokens.
            chunk = []
            for selected in selections:
                if len(selected):
                    protected = self.query_readout(tokens[:, selected], points[:, selected], dirs, dt)
                else:
                    protected = torch.zeros_like(area)
                fraction = area.new_full((1, len(dirs[0]), 1), len(selected) / points.shape[1])
                chunk.append(self.query_head(torch.cat((dt, area, protected, fraction), -1)).squeeze(-1))
            logits.append(torch.cat(chunk, dim=0))
        return torch.cat(area_scores, dim=1).expand(qcount, -1), torch.cat(logits, dim=1)
