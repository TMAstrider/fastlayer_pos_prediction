#!/usr/bin/env python3
"""Evaluate a trained continuous query-violation area model."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.query_conditioned import PointDirectionInteractionScorer
from scripts.train_query_violation_area import (
    discover_label_paths,
    evaluate_model,
)


def load_trained_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[PointDirectionInteractionScorer, dict, int]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    config = checkpoint["config"]
    state_dict = checkpoint["model_state_dict"]
    score_head_style = (
        "mlp"
        if any(key.startswith("score_head.0.") for key in state_dict)
        else "linear"
    )
    model = PointDirectionInteractionScorer(
        point_channels=6,
        point_embedding_dim=128,
        interaction_hidden_dim=64,
        direction_hidden_dim=128,
        candidate_chunk_size=int(config.get("candidate_chunk_size", 128)),
        dropout=float(config.get("dropout", 0.05)),
        enable_query_head=bool(
            config.get("violation_classifier_enabled", False)
        ),
        query_point_pool=bool(config.get("query_point_pool", True)),
        enable_violation_area_head=not bool(
            config.get("violation_ranking_only", False)
        ),
        violation_area_hidden_dim=int(
            config.get("violation_area_hidden_dim", 128)
        ),
        enable_violation_ranking_head=(
            float(config.get("violation_ranking_head_weight", 0.0)) > 0.0
        ),
        violation_ranking_hidden_dim=int(
            config.get("violation_ranking_hidden_dim", 128)
        ),
        score_head_style=score_head_style,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, config, int(checkpoint.get("step", -1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-cache-dir", type=Path)
    parser.add_argument("--point-count", type=int, default=32768)
    parser.add_argument(
        "--train-max-parts",
        type=int,
        default=512,
        help="0 evaluates the full training split.",
    )
    parser.add_argument("--device", default="auto")
    arguments = parser.parse_args()

    device = (
        torch.device(arguments.device)
        if arguments.device != "auto"
        else (
            torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
    )
    model, config, step = load_trained_model(arguments.checkpoint, device)
    backbone_checkpoint = Path(config["backbone_checkpoint"]).resolve()

    test_paths = discover_label_paths(arguments.test_dir)
    report = {
        "checkpoint": str(arguments.checkpoint.resolve()),
        "step": step,
        "test": evaluate_model(
            model,
            test_paths,
            arguments.point_count,
            device,
            arguments.feature_cache_dir,
            backbone_checkpoint,
        ),
    }
    if arguments.train_dir is not None:
        train_paths = discover_label_paths(arguments.train_dir)
        if arguments.train_max_parts > 0:
            train_paths = train_paths[:arguments.train_max_parts]
        report["train"] = evaluate_model(
            model,
            train_paths,
            arguments.point_count,
            device,
            arguments.feature_cache_dir,
            backbone_checkpoint,
        )

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for split in ("train", "test"):
        if split not in report:
            continue
        metrics = report[split]
        if config.get("violation_ranking_only"):
            extra_name = "violation_ranking_spearman"
            extra_value = metrics.get(extra_name)
        else:
            extra_name = "violation_conditional_mae_mm2"
            extra_value = metrics.get(extra_name)
        print(
            split,
            "queries", metrics["query_count"],
            "feasibility_f1", metrics["feasibility_f1"],
            "top1_feasible", metrics["top1_feasible_rate"],
            "top5_near5", metrics["top5_near5"],
            extra_name,
            extra_value,
            flush=True,
        )


if __name__ == "__main__":
    main()
