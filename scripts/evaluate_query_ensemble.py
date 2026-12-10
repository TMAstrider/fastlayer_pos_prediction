#!/usr/bin/env python3
"""Evaluate several query heads and simple probability ensembles."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.runtime import load_query_model
from models.query_support_scoring import (
    hard_priority_ranking,
    rank_fusion_candidate_order,
)
from scripts.train_query_conditioned import (
    discover_label_paths,
    load_dataset,
    make_query_inputs,
    query_metrics,
)


def parse_checkpoint(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("checkpoint must use NAME=PATH")
    name, raw_path = value.split("=", 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("checkpoint must use NAME=PATH")
    return name, Path(raw_path)


def probability_aggregates(
    probability_predictions: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Add simple probability ensembles while preserving individual models."""
    if not probability_predictions:
        raise ValueError("at least one probability prediction is required")
    arrays = list(probability_predictions.values())
    reference_shape = arrays[0].shape
    if any(array.shape != reference_shape for array in arrays):
        raise ValueError("all probability predictions must have equal shape")
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("probability predictions must be finite")
    result = dict(probability_predictions)
    stacked = np.stack(arrays, axis=0)
    result.update({
        "mean": np.mean(stacked, axis=0),
        "max": np.max(stacked, axis=0),
        "min": np.min(stacked, axis=0),
    })
    if len(probability_predictions) >= 2:
        for excluded_name in probability_predictions:
            selected = [
                values for name, values in probability_predictions.items()
                if name != excluded_name
            ]
            result[f"mean_without_{excluded_name}"] = np.mean(
                selected, axis=0
            )
    return result


def query_point_count_bin(point_count: int) -> str:
    if point_count < 16:
        raise ValueError("query masks must contain at least 16 points")
    if point_count < 32:
        return "16_31"
    if point_count < 128:
        return "32_127"
    return "128_plus"


def candidate_pool_metrics(
    parts: list[dict],
    examples: list[tuple[int, int]],
    probabilities: list[np.ndarray] | np.ndarray,
    area_costs: list[np.ndarray] | np.ndarray,
    threshold: float,
    pool_sizes: list[int],
    ranking_mode: str = "hard_threshold",
    area_rank_weight: float = 1.5,
) -> dict[str, dict[str, float | int | None]]:
    """Evaluate exact query filtering and area re-ranking within candidate pools."""
    if not pool_sizes or any(size < 1 for size in pool_sizes):
        raise ValueError("candidate pool sizes must be positive")
    probability_values = np.asarray(probabilities, dtype=np.float64)
    if probability_values.ndim == 2:
        if len(probability_values) != len(examples):
            raise ValueError("candidate-pool inputs must match the example count")
        model_probability_values = None
    elif probability_values.ndim == 3:
        if probability_values.shape[1] != len(examples):
            raise ValueError("candidate-pool inputs must match the example count")
        model_probability_values = probability_values
    else:
        raise ValueError("probabilities must have shape [examples, directions] or [models, examples, directions]")
    if len(area_costs) != len(examples):
        raise ValueError("candidate-pool area costs must match the example count")
    results = {}
    for pool_size in sorted(set(pool_sizes)):
        rows = []
        for row_index, (part_index, query_index) in enumerate(examples):
            part = parts[part_index]
            feasible = np.asarray(part["feasible"][query_index], dtype=bool)
            if not feasible.any():
                continue
            geometry_area = np.asarray(part["areas"], dtype=np.float64)
            costs = np.asarray(area_costs[row_index], dtype=np.float64)
            probability = (
                model_probability_values[:, row_index, :]
                if model_probability_values is not None
                else probability_values[row_index]
            )
            if ranking_mode == "rank_fusion":
                ranking_indices = rank_fusion_candidate_order(
                    costs,
                    probability,
                    area_rank_weight=area_rank_weight,
                )["ranked_indices"]
            elif ranking_mode == "hard_threshold":
                if model_probability_values is not None:
                    probability = probability.mean(axis=0)
                ranking_indices = hard_priority_ranking(
                    costs,
                    probability,
                    threshold,
                )["ranked_indices"]
            else:
                raise ValueError(f"unknown candidate ranking mode: {ranking_mode}")
            pool = ranking_indices[:pool_size]
            oracle_area = float(geometry_area[feasible].min())
            near_optimal = feasible & (
                geometry_area <= 1.10 * oracle_area + 1e-9
            )
            verified = pool[feasible[pool]]
            predicted_order = verified[
                np.argsort(costs[verified], kind="stable")
            ]
            exact_order = verified[
                np.argsort(geometry_area[verified], kind="stable")
            ]
            rows.append({
                "verified": bool(len(verified)),
                "pool_near": bool(near_optimal[pool].any()),
                "pred_top1_near": bool(
                    len(predicted_order) and near_optimal[predicted_order[0]]
                ),
                "pred_top5_near": bool(near_optimal[predicted_order[:5]].any()),
                "exact_top1_near": bool(
                    len(exact_order) and near_optimal[exact_order[0]]
                ),
                "exact_top5_near": bool(near_optimal[exact_order[:5]].any()),
                "verified_count": int(len(verified)),
            })
        count = len(rows)
        results[str(pool_size)] = {
            "query_count_with_feasible_direction": count,
            "pool_feasible_found_rate": float(np.mean([r["verified"] for r in rows])) if count else None,
            "pool_near_optimal_found_rate": float(np.mean([r["pool_near"] for r in rows])) if count else None,
            "predicted_area_top1_near_optimal_rate": float(np.mean([r["pred_top1_near"] for r in rows])) if count else None,
            "predicted_area_top5_near_optimal_rate": float(np.mean([r["pred_top5_near"] for r in rows])) if count else None,
            "exact_area_top1_near_optimal_ceiling": float(np.mean([r["exact_top1_near"] for r in rows])) if count else None,
            "exact_area_top5_near_optimal_ceiling": float(np.mean([r["exact_top5_near"] for r in rows])) if count else None,
            "verified_candidate_count_mean": float(np.mean([r["verified_count"] for r in rows])) if count else None,
        }
    return results


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    parts: list[dict],
    examples: list[tuple[int, int]],
    point_count: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for start in range(0, len(examples), batch_size):
        selected = examples[start:start + batch_size]
        points, directions, masks, _, _ = make_query_inputs(
            parts, selected, point_count, device, False, None
        )
        if getattr(model, "query_area_head", None) is not None:
            area, logits, query_area = model.forward_conditioned_with_query_area(
                points, directions, masks
            )
            area = query_area
        else:
            area, logits = model.forward_conditioned(points, directions, masks)
        scores.extend(area.float().cpu().numpy())
        probabilities.extend(torch.sigmoid(logits.float()).cpu().numpy())
    return np.asarray(scores), np.asarray(probabilities)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=parse_checkpoint, action="append", required=True)
    parser.add_argument(
        "--area-checkpoint",
        help="checkpoint NAME used for area scores; defaults to the first checkpoint",
    )
    parser.add_argument(
        "--probability-checkpoint",
        action="append",
        help="checkpoint NAME included in the probability ensemble; defaults to all",
    )
    parser.add_argument("--point-count", type=int, default=0,
                        help="override point count for all checkpoints; default uses each checkpoint config")
    parser.add_argument("--batch-examples", type=int, default=4)
    parser.add_argument("--thresholds", default="0.4,0.45,0.5")
    parser.add_argument(
        "--feasible-probability-weights",
        default="0.0",
        help="comma-separated secondary penalties within predicted-feasible candidates",
    )
    parser.add_argument(
        "--candidate-pool-sizes",
        default="",
        help="optional comma-separated geometric verification budgets, e.g. 16,32,64,128",
    )
    parser.add_argument(
        "--candidate-ranking-mode",
        choices=["hard_threshold", "rank_fusion"],
        default="hard_threshold",
    )
    parser.add_argument("--area-rank-weight", type=float, default=1.5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if (
        (args.point_count and args.point_count < 16)
        or args.batch_examples < 1
    ):
        parser.error("point-count must be zero or >=16 and batch-examples must be positive")
    try:
        thresholds = [float(value) for value in args.thresholds.split(",")]
    except ValueError as error:
        parser.error(f"invalid thresholds: {error}")
    if not thresholds or any(value < 0 or value > 1 for value in thresholds):
        parser.error("thresholds must be between zero and one")
    try:
        probability_weights = [
            float(value) for value in args.feasible_probability_weights.split(",")
        ]
    except ValueError as error:
        parser.error(f"invalid feasible probability weights: {error}")
    if not probability_weights or any(value < 0 for value in probability_weights):
        parser.error("feasible probability weights must be nonnegative")
    try:
        pool_sizes = [
            int(value) for value in args.candidate_pool_sizes.split(",")
            if value.strip()
        ]
    except ValueError as error:
        parser.error(f"invalid candidate pool sizes: {error}")
    if any(size < 1 for size in pool_sizes):
        parser.error("candidate pool sizes must be positive")
    if args.area_rank_weight < 0:
        parser.error("area rank weight must be nonnegative")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    label_dir = (ROOT / args.label_dir).resolve()
    parts = load_dataset(discover_label_paths(label_dir))
    available_point_count = len(parts[0]["points"])
    examples = [
        (part_index, query_index)
        for part_index, part in enumerate(parts)
        for query_index in range(len(part["feasible"]))
    ]
    predictions: dict[str, dict[str, np.ndarray]] = {}
    model_point_counts: dict[str, int] = {}
    for name, raw_path in args.checkpoint:
        path = (ROOT / raw_path).resolve()
        model, config = load_query_model(path, device)
        point_count = args.point_count or int(config.get("point_count", available_point_count))
        if available_point_count < point_count:
            raise ValueError(f"{label_dir} has {available_point_count} points, {name} requires {point_count}")
        scores, probabilities = predict(
            model, parts, examples, point_count, args.batch_examples, device
        )
        model_point_counts[name] = point_count
        predictions[name] = {"scores": scores, "probabilities": probabilities}
        print(f"loaded {name}: {path}", flush=True)

    area_checkpoint = args.area_checkpoint or next(iter(predictions))
    if area_checkpoint not in predictions:
        parser.error(f"unknown area checkpoint: {area_checkpoint}")
    selected_scores = predictions[area_checkpoint]["scores"]
    probability_names = args.probability_checkpoint or list(predictions)
    unknown_probability_names = sorted(set(probability_names) - set(predictions))
    if unknown_probability_names:
        parser.error(f"unknown probability checkpoints: {unknown_probability_names}")
    probability_sets = {
        name: predictions[name]["probabilities"] for name in probability_names
    }
    raw_probability_stack = np.stack(
        [probability_sets[name] for name in probability_names],
        axis=0,
    )
    probability_sets = probability_aggregates(probability_sets)
    report = {
        "label_dir": str(label_dir),
        "point_count": args.point_count,
        "model_point_counts": model_point_counts,
        "area_checkpoint": area_checkpoint,
        "feasible_probability_weights": probability_weights,
        "part_count": len(parts),
        "query_count": len(examples),
        "checkpoints": {name: str((ROOT / path).resolve()) for name, path in args.checkpoint},
        "thresholds": thresholds,
        "candidate_ranking_mode": args.candidate_ranking_mode,
        "area_rank_weight": args.area_rank_weight,
        "ranking_sweeps": {},
    }
    area_costs = [-row for row in selected_scores]
    for probability_weight in probability_weights:
        weight_key = f"{probability_weight:.4f}"
        report["ranking_sweeps"][weight_key] = {}
        for name, probabilities in probability_sets.items():
            report["ranking_sweeps"][weight_key][name] = {}
            for threshold in thresholds:
                metrics = query_metrics(
                    parts,
                    examples,
                    probabilities,
                    threshold,
                    area_costs=area_costs,
                    feasible_probability_weight=probability_weight,
                )
                first_verified_ranks = []
                all_candidate_ranks = []
                for (part_index, query_index), probability, costs in zip(
                    examples, probabilities, area_costs, strict=True
                ):
                    ranking = hard_priority_ranking(
                        costs,
                        probability,
                        threshold,
                        feasible_probability_weight=probability_weight,
                    )
                    feasible = parts[part_index]["feasible"][query_index]
                    positions = np.flatnonzero(feasible[ranking["ranked_indices"]])
                    if len(positions):
                        first_verified_ranks.append(int(positions[0]) + 1)
                    else:
                        all_candidate_ranks.append(len(ranking["ranked_indices"]))
                metrics["first_geometry_verified_rank_median"] = (
                    float(np.median(first_verified_ranks))
                    if first_verified_ranks else None
                )
                metrics["first_geometry_verified_rank_p90"] = (
                    float(np.percentile(first_verified_ranks, 90))
                    if first_verified_ranks else None
                )
                metrics["first_geometry_verified_rank_mean"] = (
                    float(np.mean(first_verified_ranks))
                    if first_verified_ranks else None
                )
                metrics["no_verified_direction_count"] = len(all_candidate_ranks)
                size_bins = {"16_31": [], "32_127": [], "128_plus": []}
                for (part_index, query_index), probability, costs in zip(
                    examples, probabilities, area_costs, strict=True
                ):
                    part = parts[part_index]
                    point_start = int(part["query_point_offsets"][query_index])
                    point_stop = int(part["query_point_offsets"][query_index + 1])
                    query_point_count = point_stop - point_start
                    bin_name = query_point_count_bin(query_point_count)
                    ranking = hard_priority_ranking(
                        costs,
                        probability,
                        threshold,
                        feasible_probability_weight=probability_weight,
                    )
                    feasible = part["feasible"][query_index]
                    ranked = ranking["ranked_indices"]
                    near_area = (
                        float(part["areas"][feasible].min()) * 1.10
                        if feasible.any() else None
                    )
                    size_bins[bin_name].append({
                        "has_feasible": bool(feasible.any()),
                        "top1_feasible": bool(len(ranked) and feasible[ranked[0]]),
                        "top5_feasible": bool(feasible[ranked[:5]].any()),
                        "top5_near_optimal": bool(
                            near_area is not None
                            and (feasible[ranked[:5]]
                                 & (part["areas"][ranked[:5]] <= near_area + 1e-9)).any()
                        ),
                        "no_feasible_predicted": not ranking["has_feasible"],
                    })
                metrics["query_point_count_breakdown"] = {}
                for bin_name, rows in size_bins.items():
                    has_feasible = [row for row in rows if row["has_feasible"]]
                    metrics["query_point_count_breakdown"][bin_name] = {
                        "query_count": len(rows),
                        "queries_with_feasible_direction": len(has_feasible),
                        "top1_feasible_rate": (
                            float(np.mean([row["top1_feasible"] for row in has_feasible]))
                            if has_feasible else None
                        ),
                        "top5_feasible_coverage": (
                            float(np.mean([row["top5_feasible"] for row in has_feasible]))
                            if has_feasible else None
                        ),
                        "top5_near_optimal_coverage": (
                            float(np.mean([row["top5_near_optimal"] for row in has_feasible]))
                            if has_feasible else None
                        ),
                        "predicted_no_feasible_count": sum(
                            row["no_feasible_predicted"] for row in rows
                        ),
                    }
                report["ranking_sweeps"][weight_key][name][f"{threshold:.3f}"] = metrics
                if pool_sizes and (
                    args.candidate_ranking_mode != "rank_fusion"
                    or name == "mean"
                ):
                    pool_probabilities = (
                        raw_probability_stack
                        if args.candidate_ranking_mode == "rank_fusion"
                        else probabilities
                    )
                    report.setdefault("candidate_pool_sweeps", {}).setdefault(
                        weight_key, {}
                    ).setdefault(name, {})[f"{threshold:.3f}"] = candidate_pool_metrics(
                        parts,
                        examples,
                        pool_probabilities,
                        area_costs,
                        threshold,
                        pool_sizes,
                        ranking_mode=args.candidate_ranking_mode,
                        area_rank_weight=args.area_rank_weight,
                    )
    output = (ROOT / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
