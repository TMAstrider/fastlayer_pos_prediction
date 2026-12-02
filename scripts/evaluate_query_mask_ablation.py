#!/usr/bin/env python3
"""Compare the query-conditioned model with the same model using a zero mask."""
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


def mode_details(
    parts: list[dict[str, Any]],
    examples: list[tuple[int, int]],
    probabilities: list[np.ndarray],
    area_costs: list[np.ndarray],
    threshold: float,
    top_k: int,
) -> list[dict[str, Any]]:
    details = []
    for (part_index, query_index), probability, costs in zip(
        examples,
        probabilities,
        area_costs,
    ):
        part = parts[part_index]
        actual_feasible = part["feasible"][query_index]
        violation_counts = part["violation_counts"][query_index]
        areas = part["areas"]
        directions = part["directions"]
        ranking = hard_priority_ranking(
            costs,
            probability,
            violation_threshold=threshold,
        )
        ranked = ranking["ranked_indices"]
        verified_positions = np.flatnonzero(actual_feasible[ranked])
        first_verified = (
            int(ranked[verified_positions[0]])
            if len(verified_positions)
            else -1
        )
        oracle_area = (
            float(areas[actual_feasible].min())
            if actual_feasible.any()
            else None
        )
        top1 = int(ranked[0])
        top5 = [int(index) for index in ranked[:5]]
        metadata = part.get("metadata", {})
        query_metadata = metadata.get("queries", [])
        query_id = (
            str(part["query_ids"][query_index])
            if query_index < len(part.get("query_ids", []))
            else f"query_{query_index:03d}"
        )
        details.append({
            "job_id": (
                Path(part["path"]).stem
                if part.get("path")
                else str(metadata.get("job_id", ""))
            ),
            "part_index": int(part_index),
            "query_index": int(query_index),
            "query_id": query_id,
            "query_text": (
                str(query_metadata[query_index].get("query_text", ""))
                if query_index < len(query_metadata)
                else ""
            ),
            "has_actual_feasible": bool(actual_feasible.any()),
            "actual_feasible_direction_count": int(actual_feasible.sum()),
            "predicted_feasible_direction_count": int(
                ranking["predicted_feasible_indices"].size
            ),
            "predicted_has_feasible": bool(ranking["has_feasible"]),
            "top1_direction_index": top1,
            "top1_build_up": directions[top1].astype(float).tolist(),
            "top1_violation_probability": float(probability[top1]),
            "top1_actual_feasible": bool(actual_feasible[top1]),
            "top1_violation_count": int(violation_counts[top1]),
            "top1_area_mm2": float(areas[top1]),
            "first_verified_direction_index": first_verified,
            "first_verified_rank": (
                int(verified_positions[0] + 1)
                if len(verified_positions)
                else None
            ),
            "first_verified_area_mm2": (
                float(areas[first_verified])
                if first_verified >= 0
                else None
            ),
            "first_verified_area_ratio": (
                float(areas[first_verified]) / oracle_area
                if first_verified >= 0
                and oracle_area is not None
                and oracle_area > 1e-9
                else None
            ),
            "condition_oracle_area_mm2": oracle_area,
            "topk_has_verified_direction": bool(
                actual_feasible[ranked[:top_k]].any()
            ),
            "topk": [
                {
                    "rank": rank,
                    "direction_index": int(index),
                    "build_up": directions[index].astype(float).tolist(),
                    "violation_probability": float(probability[index]),
                    "actual_feasible": bool(actual_feasible[index]),
                    "violation_count": int(violation_counts[index]),
                    "area_mm2": float(areas[index]),
                    "area_ratio": (
                        float(areas[index]) / oracle_area
                        if oracle_area is not None and oracle_area > 1e-9
                        else None
                    ),
                }
                for rank, index in enumerate(top5, start=1)
            ],
        })
    return details


def comparison_summary(
    conditioned: list[dict[str, Any]],
    zero_mask: list[dict[str, Any]],
) -> dict[str, float | int]:
    feasible_queries = [
        (left, right)
        for left, right in zip(conditioned, zero_mask)
        if left["has_actual_feasible"]
    ]
    top1_conditioned_only = 0
    top1_zero_only = 0
    top1_both = 0
    top1_neither = 0
    top5_conditioned_only = 0
    top5_zero_only = 0
    top5_both = 0
    top5_neither = 0
    different_top1 = 0
    for left, right in feasible_queries:
        left_top1 = bool(left["top1_actual_feasible"])
        right_top1 = bool(right["top1_actual_feasible"])
        if left_top1 and not right_top1:
            top1_conditioned_only += 1
        elif right_top1 and not left_top1:
            top1_zero_only += 1
        elif left_top1 and right_top1:
            top1_both += 1
        else:
            top1_neither += 1

        left_top5 = bool(left["topk_has_verified_direction"])
        right_top5 = bool(right["topk_has_verified_direction"])
        if left_top5 and not right_top5:
            top5_conditioned_only += 1
        elif right_top5 and not left_top5:
            top5_zero_only += 1
        elif left_top5 and right_top5:
            top5_both += 1
        else:
            top5_neither += 1
        different_top1 += int(
            left["top1_direction_index"] != right["top1_direction_index"]
        )
    count = max(len(feasible_queries), 1)
    return {
        "feasible_query_count": len(feasible_queries),
        "top1_conditioned_only": top1_conditioned_only,
        "top1_zero_only": top1_zero_only,
        "top1_both": top1_both,
        "top1_neither": top1_neither,
        "top1_conditioned_only_rate": top1_conditioned_only / count,
        "top5_conditioned_only": top5_conditioned_only,
        "top5_zero_only": top5_zero_only,
        "top5_both": top5_both,
        "top5_neither": top5_neither,
        "top5_conditioned_only_rate": top5_conditioned_only / count,
        "different_top1_count": different_top1,
        "different_top1_rate": different_top1 / count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--point-count", type=int, default=4096)
    parser.add_argument("--batch-examples", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    label_dir = (root / args.label_dir).resolve()
    checkpoint_path = (root / args.checkpoint).resolve()
    output_path = (root / args.output).resolve()
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    parts = load_dataset(discover_label_paths(label_dir))
    if len(parts[0]["points"]) != args.point_count:
        raise ValueError("--point-count differs from conditional labels")
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    model, config = load_query_model(checkpoint_path, device)
    examples = [
        (part_index, query_index)
        for part_index, part in enumerate(parts)
        for query_index in range(len(part["feasible"]))
    ]

    area_scores, conditioned_probabilities = (
        predict_query_example_outputs(
            model,
            parts,
            examples,
            args.point_count,
            device,
            args.batch_examples,
            zero_query_masks=False,
        )
    )
    _, zero_mask_probabilities = predict_query_example_outputs(
        model,
        parts,
        examples,
        args.point_count,
        device,
        args.batch_examples,
        zero_query_masks=True,
    )
    predicted_costs = [
        -np.asarray(scores, dtype=np.float64)
        for scores in area_scores
    ]
    conditioned_details = mode_details(
        parts,
        examples,
        conditioned_probabilities,
        predicted_costs,
        args.threshold,
        args.top_k,
    )
    zero_mask_details = mode_details(
        parts,
        examples,
        zero_mask_probabilities,
        predicted_costs,
        args.threshold,
        args.top_k,
    )

    report = {
        "definition": {
            "conditioned": "Actual query point mask is passed to the model.",
            "no_condition": (
                "The same checkpoint and candidate directions are used, but "
                "the query point mask is set to zero."
            ),
            "shared": (
                "The frozen area backbone and candidate areas are identical; "
                "only query-head violation scores change."
            ),
            "semantics": (
                "source_only: a query is violated when a protected face itself "
                "becomes a support-source face."
            ),
        },
        "checkpoint": str(checkpoint_path),
        "label_dir": str(label_dir),
        "part_count": len(parts),
        "query_count": len(examples),
        "threshold": args.threshold,
        "training_config": config,
        "conditioned_metrics": query_metrics(
            parts,
            examples,
            conditioned_probabilities,
            args.threshold,
            area_costs=predicted_costs,
        ),
        "no_condition_metrics": query_metrics(
            parts,
            examples,
            zero_mask_probabilities,
            args.threshold,
            area_costs=predicted_costs,
        ),
        "paired_summary": comparison_summary(
            conditioned_details,
            zero_mask_details,
        ),
        "details": [
            {
                "job_id": conditioned["job_id"],
                "query_index": conditioned["query_index"],
                "query_id": conditioned["query_id"],
                "query_text": conditioned["query_text"],
                "has_actual_feasible": conditioned["has_actual_feasible"],
                "actual_feasible_direction_count": conditioned[
                    "actual_feasible_direction_count"
                ],
                "condition_oracle_area_mm2": conditioned[
                    "condition_oracle_area_mm2"
                ],
                "conditioned": conditioned,
                "no_condition": no_condition,
            }
            for conditioned, no_condition in zip(
                conditioned_details,
                zero_mask_details,
            )
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output_path),
        "part_count": report["part_count"],
        "query_count": report["query_count"],
        "conditioned": report["conditioned_metrics"],
        "no_condition": report["no_condition_metrics"],
        "paired_summary": report["paired_summary"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
