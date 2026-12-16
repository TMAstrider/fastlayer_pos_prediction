#!/usr/bin/env python3
"""Measure single-part query-model latency on the fixed label dataset."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.runtime import load_query_model
from scripts.train_query_conditioned import (
    discover_label_paths,
    load_dataset,
    make_query_inputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--label-dir",
        type=Path,
        default=Path("labels/query_support_fast_source_only_932_100_v2/test"),
    )
    parser.add_argument("--point-count", type=int, default=4096)
    parser.add_argument("--warmup-parts", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.point_count < 16 or args.warmup_parts < 0:
        parser.error("point-count and warmup-parts are invalid")
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    checkpoint_path = (ROOT / args.checkpoint).resolve()
    label_dir = (ROOT / args.label_dir).resolve()
    parts = load_dataset(discover_label_paths(label_dir))
    if len(parts[0]["points"]) != args.point_count:
        raise ValueError("--point-count differs from labels")
    model, config = load_query_model(checkpoint_path, device)
    examples = [(index, 0) for index in range(len(parts))]
    latencies = []
    continuous_violation = (
        getattr(model, "violation_area_head", None) is not None
        and getattr(model, "query_head", None) is None
    )

    @torch.no_grad()
    def run_once(example: tuple[int, int]) -> None:
        points, directions, masks, _, _ = make_query_inputs(
            parts,
            [example],
            args.point_count,
            device,
            augment=False,
            generator=None,
        )
        if continuous_violation:
            model.forward_query_violation_batch(points, directions, masks)
        else:
            model.forward_conditioned(points, directions, masks)

    for example in examples[:args.warmup_parts]:
        run_once(example)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    for example in examples:
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            run_once(example)
            stop.record()
            torch.cuda.synchronize(device)
            latencies.append(start.elapsed_time(stop))
        else:
            started = time.perf_counter()
            run_once(example)
            latencies.append((time.perf_counter() - started) * 1000.0)
    values = np.asarray(latencies, dtype=np.float64)
    report = {
        "checkpoint": str(checkpoint_path),
        "architecture": config.get("architecture", "point_direction"),
        "label_dir": str(label_dir),
        "part_count": len(examples),
        "point_count": args.point_count,
        "direction_count": len(parts[0]["directions"]),
        "query_count_per_part": 1,
        "latency_ms": {
            "mean": float(values.mean()),
            "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)),
        },
        "peak_cuda_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else None
        ),
        "peak_cuda_reserved_bytes": (
            int(torch.cuda.max_memory_reserved(device))
            if device.type == "cuda"
            else None
        ),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = (ROOT / args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
