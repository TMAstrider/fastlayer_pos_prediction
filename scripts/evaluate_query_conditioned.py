#!/usr/bin/env python3
"""Evaluate a trained query head and the complete conditional recommender."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from models.query_support_scoring import hard_priority_ranking
    from models.runtime import load_query_model
    from scripts.train_query_conditioned import (
        discover_label_paths,
        load_dataset,
        predict_query_example_outputs,
        query_metrics,
    )
except ModuleNotFoundError:
    from models.query_support_scoring import hard_priority_ranking
    from models.runtime import load_query_model
    from scripts.train_query_conditioned import (
        discover_label_paths,
        load_dataset,
        predict_query_example_outputs,
        query_metrics,
    )


def recommendation_details(
    parts: list[dict[str, Any]],
    examples: list[tuple[int, int]],
    probabilities: list[np.ndarray],
    area_costs: list[np.ndarray],
    threshold: float,
    evaluation_areas: list[np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Return per-query top candidates for inspection and visualization."""
    if evaluation_areas is None:
        evaluation_areas = [
            parts[part_index]["areas"]
            for part_index, _ in examples
        ]
    details = []
    for (
        (part_index, query_index),
        probability,
        raw_costs,
        raw_areas,
    ) in zip(
        examples,
        probabilities,
        area_costs,
        evaluation_areas,
    ):
        part = parts[part_index]
        costs = np.asarray(raw_costs, dtype=np.float64).reshape(-1)
        geometry_areas = np.asarray(
            raw_areas,
            dtype=np.float64,
        ).reshape(-1)
        actual_feasible = part["feasible"][query_index]
        ranking = hard_priority_ranking(
            costs,
            probability,
            violation_threshold=threshold,
        )
        ranked = ranking["ranked_indices"]
        verified_positions = np.flatnonzero(actual_feasible[ranked])
        first_verified = (
            int(ranked[verified_positions[0]])
            if len(verified_positions) else -1
        )
        oracle_area = (
            float(geometry_areas[actual_feasible].min())
            if actual_feasible.any() else None
        )
        directions = part["directions"]
        job_id = (
            Path(part["path"]).stem
            if part.get("path")
            else part.get("metadata", {}).get("job_id")
        )
        details.append({
            "job_id": job_id,
            "query_id": str(
                part.get("query_ids", [])[query_index]
                if query_index < len(part.get("query_ids", []))
                else f"query_{query_index:03d}"
            ),
            "has_actual_feasible": bool(actual_feasible.any()),
            "predicted_has_feasible": bool(ranking["has_feasible"]),
            "predicted_top1_direction_index": int(ranked[0]),
            "predicted_top1_build_up": directions[ranked[0]].tolist(),
            "predicted_top1_actual_feasible": bool(
                actual_feasible[ranked[0]]
            ),
            "first_geometrically_verified_direction_index": first_verified,
            "first_geometrically_verified_build_up": (
                directions[first_verified].tolist()
                if first_verified >= 0 else None
            ),
            "first_geometrically_verified_rank": (
                int(verified_positions[0] + 1)
                if len(verified_positions) else None
            ),
            "condition_oracle_area": oracle_area,
            "first_verified_area": (
                float(geometry_areas[first_verified])
                if first_verified >= 0 else None
            ),
            "first_verified_area_ratio": (
                float(geometry_areas[first_verified]) / oracle_area
                if first_verified >= 0
                and oracle_area is not None
                and oracle_area > 1e-9
                else None
            ),
            "top5": [
                {
                    "direction_index": int(index),
                    "predicted_violation_probability": float(
                        probability[index]
                    ),
                    "cost": float(costs[index]),
                    "actual_area_mm2": float(geometry_areas[index]),
                    "actual_feasible": bool(actual_feasible[index]),
                }
                for index in ranked[:5]
            ],
        })
    return details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--point-count", type=int, default=4096)
    parser.add_argument("--batch-examples", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--thresholds",
        help="optional comma-separated threshold sweep, e.g. 0.3,0.5,0.7",
    )
    parser.add_argument(
        "--include-details",
        action="store_true",
        help="include per-query top-five diagnostics",
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if (
        args.point_count < 16
        or args.batch_examples < 1
        or args.threshold < 0
        or args.threshold > 1
    ):
        parser.error("point count, batch size, and threshold are invalid")
    threshold_values = [args.threshold]
    if args.thresholds:
        try:
            threshold_values = [
                float(value)
                for value in args.thresholds.split(",")
                if value.strip()
            ]
        except ValueError as error:
            parser.error(f"invalid thresholds: {error}")
        if (
            not threshold_values
            or any(value < 0 or value > 1 for value in threshold_values)
        ):
            parser.error("threshold sweep values must be between zero and one")

    root = Path(__file__).resolve().parents[1]
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    label_dir = (root / args.label_dir).resolve()
    checkpoint_path = (root / args.checkpoint).resolve()
    parts = load_dataset(discover_label_paths(label_dir))
    if len(parts[0]["points"]) != args.point_count:
        raise ValueError("--point-count differs from conditional labels")
    model, config = load_query_model(checkpoint_path, device)
    examples = [
        (part_index, query_index)
        for part_index, part in enumerate(parts)
        for query_index in range(len(part["feasible"]))
    ]
    predicted_area_scores, probabilities = predict_query_example_outputs(
        model,
        parts,
        examples,
        args.point_count,
        device,
        args.batch_examples,
    )
    predicted_costs = [
        -np.asarray(scores, dtype=np.float64)
        for scores in predicted_area_scores
    ]
    report = {
        "checkpoint": str(checkpoint_path),
        "label_dir": str(label_dir),
        "part_count": len(parts),
        "query_count": len(examples),
        "threshold": args.threshold,
        "training_config": config,
        "query_head_with_geometry_area": query_metrics(
            parts,
            examples,
            probabilities,
            args.threshold,
        ),
        "complete_recommender_with_predicted_area": query_metrics(
            parts,
            examples,
            probabilities,
            args.threshold,
            area_costs=predicted_costs,
        ),
        "geometry_filtered_predicted_area_baseline": query_metrics(
            parts,
            examples,
            [np.zeros_like(probability) for probability in probabilities],
            args.threshold,
            area_costs=predicted_costs,
        ),
    }
    if len(threshold_values) > 1 or threshold_values[0] != args.threshold:
        sweep = {}
        for threshold in threshold_values:
            sweep[f"{threshold:.4f}"] = {
                "query_head_with_geometry_area": query_metrics(
                    parts,
                    examples,
                    probabilities,
                    threshold,
                ),
                "complete_recommender_with_predicted_area": query_metrics(
                    parts,
                    examples,
                    probabilities,
                    threshold,
                    area_costs=predicted_costs,
                ),
                "geometry_filtered_predicted_area_baseline": query_metrics(
                    parts,
                    examples,
                    [
                        np.zeros_like(probability)
                        for probability in probabilities
                    ],
                    threshold,
                    area_costs=predicted_costs,
                ),
            }
        report["threshold_sweep"] = sweep
    if args.include_details:
        report["details"] = recommendation_details(
            parts,
            examples,
            probabilities,
            predicted_costs,
            args.threshold,
            evaluation_areas=[part["areas"] for part in parts],
        )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = (root / args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
