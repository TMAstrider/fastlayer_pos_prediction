#!/usr/bin/env python3
"""Exercise CUDA area backpropagation and query inference on a real label file."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.query_ptv3 import PTv3QueryScorer, UPSTREAM_REVISION, voxel_inputs
from scripts.train_query_conditioned import load_conditional_part, make_query_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label', type=Path)
    parser.add_argument('--patch-size', type=int, default=64)
    parser.add_argument('--amp', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(20261209)
    torch.set_float32_matmul_precision('high')
    part = load_conditional_part(args.label)
    device = torch.device('cuda')
    examples = [(0, i) for i in range(min(len(part['query_ids']), 2))]
    points, directions, masks, _, _ = make_query_inputs(
        [part], examples, 8192, device, augment=False, generator=None,
    )
    model = PTv3QueryScorer(patch_size=args.patch_size, enable_query_head=True).to(device)
    if voxel_inputs(points[:1], model.grid_size)[1].numel() != 8192:
        raise RuntimeError('voxel inverse does not cover all input points')
    start = time.perf_counter()
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp):
        scores = model(points[:1], directions[:1])
    scores.float().square().mean().backward()
    if scores.shape != (1, 256) or not torch.isfinite(scores).all():
        raise RuntimeError('invalid area training output')
    gradients = [p.grad for p in model.backbone.parameters() if p.grad is not None]
    if not gradients or not torch.stack([torch.isfinite(g).all() for g in gradients]).all():
        raise RuntimeError('PTv3 backward did not produce finite gradients')
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - start) * 1000
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        area, logits = model.forward_conditioned_queries(points[:1], directions[:1], masks)
        direct = model(points[:1], directions[:1])
    torch.testing.assert_close(area, direct.expand_as(area))
    if logits.shape != area.shape or not torch.isfinite(logits).all():
        raise RuntimeError('invalid query output')
    if len(masks) > 1 and not np.array_equal(masks[0].cpu(), masks[1].cpu()):
        if torch.equal(logits[0], logits[1]):
            raise RuntimeError('query logits did not respond to a changed mask')
    print(json.dumps(dict(
        revision=UPSTREAM_REVISION, torch=torch.__version__, amp=args.amp,
        parameters=sum(p.numel() for p in model.parameters()),
        points=points.shape[1], directions=directions.shape[1], queries=len(examples),
        training_step_ms_cold=round(step_ms, 1),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
    ), indent=2))


if __name__ == '__main__':
    main()
