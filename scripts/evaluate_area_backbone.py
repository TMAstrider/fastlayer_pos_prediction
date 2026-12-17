#!/usr/bin/env python3
"""Evaluate an area backbone on one deterministic label directory."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.query_conditioned import PointDirectionInteractionScorer
from models.query_ptv3 import PTv3QueryScorer
from models.query_transformer import LocalPointTransformerQueryScorer
from scripts.train_query_transformer_area import (
    discover_parts,
    predict_parts,
)
from tools.train_pointnet_projection_scorer import evaluate_parts


def load_area_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    config = checkpoint["config"]
    architecture = str(config.get("architecture", "point_direction"))
    model_config = config.get("model_config", config)
    if architecture == "ptv3":
        model = PTv3QueryScorer(**model_config).to(device)
    elif architecture == "point_transformer":
        model = LocalPointTransformerQueryScorer(
            point_channels=int(model_config["point_channels"]),
            hidden_dim=int(model_config["hidden_dim"]),
            num_layers=int(model_config["num_layers"]),
            num_heads=int(model_config["num_heads"]),
            neighbor_count=int(model_config["neighbor_count"]),
            superpoint_count=int(model_config["superpoint_count"]),
            candidate_chunk_size=int(model_config["candidate_chunk_size"]),
            direction_hidden_dim=int(model_config["direction_hidden_dim"]),
            dropout=float(model_config["dropout"]),
            enable_query_head=False,
        ).to(device)
    elif architecture in {"point_direction", "point_direction_multistage"}:
        model = PointDirectionInteractionScorer(
            point_channels=int(model_config["point_channels"]),
            point_embedding_dim=int(model_config["interaction_point_dim"]),
            interaction_hidden_dim=int(
                model_config["interaction_hidden_dim"]
            ),
            direction_hidden_dim=int(model_config["direction_hidden_dim"]),
            candidate_chunk_size=int(model_config["candidate_chunk_size"]),
            dropout=float(model_config["dropout"]),
            enable_query_head=False,
            conditioning_stages=int(model_config.get("conditioning_stages", 1)),
            point_encoder_hidden_dims=tuple(
                model_config.get("point_encoder_hidden_dims", (64, 128))
            ),
            direction_mlp_layers=int(
                model_config.get("direction_mlp_layers", 2)
            ),
            condition_refine_layers=int(
                model_config.get("condition_refine_layers", 1)
            ),
            score_head_hidden_dims=tuple(
                model_config.get("score_head_hidden_dims", (128, 64))
            ),
            score_head_style=(
                "mlp"
                if any(
                    key.startswith("score_head.0.")
                    for key in checkpoint["model_state_dict"]
                )
                else "linear"
            ),
        ).to(device)
    else:
        raise ValueError(f"unsupported area architecture: {architecture}")
    state = checkpoint["model_state_dict"]
    if architecture == "point_direction_multistage":
        state = {key: value for key, value in state.items() if not key.startswith("query_head.")}
    model.load_state_dict(state)
    model.eval()
    return model, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--label-dir",
        type=Path,
        default=Path("labels/query_support_fast_source_only_932_100_v2/test"),
    )
    parser.add_argument("--point-count", type=int, default=4096)
    parser.add_argument("--batch-shapes", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.point_count < 16 or args.batch_shapes < 1:
        parser.error("point-count and batch-shapes must be positive")
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    checkpoint_path = (ROOT / args.checkpoint).resolve()
    label_dir = (ROOT / args.label_dir).resolve()
    parts = discover_parts(label_dir, args.point_count)
    model, config = load_area_model(checkpoint_path, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.monotonic()
    predictions = predict_parts(
        model,
        parts,
        args.point_count,
        args.batch_shapes,
        device,
        use_bfloat16=False,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.monotonic() - started
    metrics, _ = evaluate_parts(parts, predictions)
    report = {
        "checkpoint": str(checkpoint_path),
        "architecture": config.get("architecture", "point_direction"),
        "label_dir": str(label_dir),
        "part_count": len(parts),
        "point_count": args.point_count,
        "direction_count": len(parts[0]["directions"]),
        "model_config": config.get("model_config", config),
        "timing": {
            "total_seconds": elapsed,
            "milliseconds_per_part": 1000.0 * elapsed / len(parts),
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
        "metrics": metrics,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = (ROOT / args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
