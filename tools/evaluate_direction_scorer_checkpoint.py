"""Evaluate a saved direction-scorer checkpoint on the dataset's test split.

Loads a checkpoint written by tools/train_pointnet_direction_scorer.py
(either best_model.pt or the rolling last_model.pt), rebuilds the model
from the run's config.json, and reports the ranking metrics on the held-out
test parts. Useful when a run is stopped early and the final report was
never produced.
"""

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

from tools.train_pointnet_direction_scorer import (
    PointDirectionInteractionScorer,
    PointNetDirectionScorer,
    load_part_rows,
    predict_parts,
)
from tools.train_pointnet_projection_scorer import (
    enriched_rows,
    summarise_rows,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--point-count", type=int, default=32768)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    dataset_dir = (root / args.dataset).resolve()
    checkpoint_path = (root / args.checkpoint).resolve()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else args.device
    )

    split = json.loads((dataset_dir / "split.json").read_text(encoding="utf-8"))
    test_records = split["validation_records"]
    test_parts = load_part_rows(test_records, point_count=args.point_count)
    prior_mean = np.zeros(0, dtype=np.float32)
    prior_std = np.ones(0, dtype=np.float32)
    global_mean = np.zeros(0, dtype=np.float32)
    global_features_std = np.ones(0, dtype=np.float32)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_state = checkpoint["model_state_dict"]
    config = checkpoint.get("config") or {}
    if not config:
        # Training checkpoints intentionally store weights only. The run
        # directory keeps the exact command-line configuration needed to
        # rebuild the architecture.
        run_config_path = checkpoint_path.parent / "config.json"
        if run_config_path.is_file():
            config = json.loads(run_config_path.read_text(encoding="utf-8"))
    architecture = config.get("architecture", "point_direction")
    if architecture == "point_direction":
        model = PointDirectionInteractionScorer(
            point_channels=6,
            point_embedding_dim=config.get("interaction_point_dim", 128),
            interaction_hidden_dim=config.get("interaction_hidden_dim", 64),
            direction_hidden_dim=config.get("direction_hidden_dim", 128),
            candidate_chunk_size=config.get("candidate_chunk_size", 32),
            dropout=0.0,
        )
    else:
        model = PointNetDirectionScorer(
            point_channels=6,
            point_embedding_dim=config.get("point_embedding_dim", 128),
            shape_hidden_dim=config.get("shape_hidden_dim", 256),
            direction_hidden_dim=config.get("direction_hidden_dim", 128),
            candidate_feature_dim=len(prior_mean),
            global_feature_dim=len(global_mean),
            dropout=0.0,
        )
    model.load_state_dict(model_state)
    model.to(device).eval()

    checkpoint_epoch = checkpoint.get("epoch", checkpoint.get("best_epoch"))
    print(f"checkpoint epoch: {checkpoint_epoch}")
    print(f"architecture: {architecture}")
    print(f"test parts: {len(test_parts)}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    inference_started = time.monotonic()
    predictions = predict_parts(
        model,
        test_parts,
        args.point_count,
        prior_mean,
        prior_std,
        global_mean,
        global_features_std,
        device,
        anchor_weight=0.0,
        residual_scale=1.0,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.monotonic() - inference_started
    rows = enriched_rows(predictions, test_parts)
    metrics = summarise_rows(rows)
    report_dir = root / "reports" / args.name
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "checkpoint_epoch": checkpoint_epoch,
                "dataset": str(dataset_dir),
                "part_count": len(test_parts),
                "timing": {
                    "test_model_forward_seconds": inference_seconds,
                    "test_model_forward_milliseconds_per_part": (
                        1000.0 * inference_seconds / len(test_parts)
                    ),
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
                },
                "test": metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
