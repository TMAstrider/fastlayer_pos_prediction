#!/usr/bin/env python3
"""Train a query-violation head on frozen point-direction geometry features."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.query_ptv3 import PTv3QueryScorer

try:
    from models.query_conditioned import PointDirectionInteractionScorer
    from models.query_transformer import LocalPointTransformerQueryScorer
    from models.query_support_scoring import hard_priority_ranking
    from tools.train_pointnet_direction_scorer import (
        random_rotations,
        seed_everything,
    )
except ModuleNotFoundError:
    from models.query_conditioned import PointDirectionInteractionScorer
    from models.query_transformer import LocalPointTransformerQueryScorer
    from models.query_support_scoring import hard_priority_ranking
    from train_pointnet_direction_scorer import (
        PointDirectionInteractionScorer,
        random_rotations,
        seed_everything,
    )


def load_conditional_part(path: Path) -> dict[str, Any]:
    """Load one conditional label file and its optional metadata."""
    with np.load(path) as data:
        required = {
            "points",
            "normals",
            "directions",
            "projected_area_mm2",
            "query_point_offsets",
            "query_point_indices",
            "violation_counts",
            "feasible",
        }
        if not required.issubset(data.files):
            missing = sorted(required - set(data.files))
            raise ValueError(f"{path} is missing arrays: {missing}")
        point_count = len(data["points"])
        direction_count = len(data["directions"])
        query_count = len(data["violation_counts"])
        arrays = {
            "points": np.asarray(data["points"], dtype=np.float32),
            "normals": np.asarray(data["normals"], dtype=np.float32),
            "directions": np.asarray(data["directions"], dtype=np.float32),
            "areas": np.asarray(
                data["projected_area_mm2"],
                dtype=np.float32,
            ),
            "query_point_offsets": np.asarray(
                data["query_point_offsets"],
                dtype=np.int64,
            ),
            "query_point_indices": np.asarray(
                data["query_point_indices"],
                dtype=np.int64,
            ),
            "violation_counts": np.asarray(
                data["violation_counts"],
                dtype=np.float32,
            ),
            "feasible": np.asarray(data["feasible"], dtype=bool),
        }
        query_ids = (
            np.asarray(data["query_ids"], dtype=str).tolist()
            if "query_ids" in data.files
            else [f"query_{index:03d}" for index in range(query_count)]
        )
    if arrays["points"].shape != arrays["normals"].shape:
        raise ValueError(f"point/normal mismatch in {path}")
    if arrays["points"].ndim != 2 or arrays["points"].shape[1] != 3:
        raise ValueError(f"invalid point shape in {path}")
    if arrays["directions"].shape != (direction_count, 3):
        raise ValueError(f"invalid direction shape in {path}")
    if arrays["areas"].shape != (direction_count,):
        raise ValueError(f"invalid area shape in {path}")
    if arrays["violation_counts"].shape != (query_count, direction_count):
        raise ValueError(f"invalid violation shape in {path}")
    if arrays["feasible"].shape != (query_count, direction_count):
        raise ValueError(f"invalid feasibility shape in {path}")
    if arrays["query_point_offsets"].shape != (query_count + 1,):
        raise ValueError(f"invalid query point offsets in {path}")
    if len(query_ids) != query_count:
        raise ValueError(f"invalid query id count in {path}")
    metadata_path = path.with_suffix(".json")
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {}
    )
    points_q = arrays["points"]
    normals_q = arrays["normals"]
    point_count = len(points_q)
    if not len(points_q):
        raise ValueError(f"empty point cloud in {path}")
    center = points_q.mean(axis=0, keepdims=True)
    radius = max(
        float(np.linalg.norm(points_q - center, axis=1).max()),
        1e-6,
    )
    arrays["points"] = (points_q - center) / radius
    arrays["normals"] = normals_q / np.maximum(
        np.linalg.norm(normals_q, axis=1, keepdims=True),
        1e-9,
    )
    if point_count != len(arrays["points"]):
        raise ValueError(f"point count changed while loading {path}")
    return {
        **arrays,
        "query_ids": query_ids,
        "path": str(path.resolve()),
        "metadata": metadata,
    }


def load_dataset(paths: list[Path]) -> list[dict[str, Any]]:
    if not paths:
        raise ValueError("conditional label dataset is empty")
    parts = [load_conditional_part(path) for path in paths]
    point_counts = {len(part["points"]) for part in parts}
    direction_counts = {len(part["directions"]) for part in parts}
    if len(point_counts) != 1 or len(direction_counts) != 1:
        raise ValueError(
            "all conditional parts must share point and direction counts"
        )
    return parts


def discover_label_paths(directory: Path) -> list[Path]:
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise ValueError(f"no conditional .npz labels in {directory}")
    return paths


def query_feasibility_pairwise_loss(
    violation_logits: torch.Tensor,
    violation_targets: torch.Tensor,
    margin: float = 0.0,
) -> torch.Tensor:
    """Rank every known violating direction behind feasible directions."""
    if violation_logits.shape != violation_targets.shape:
        raise ValueError("query logits and targets must have equal shape")
    feasible = violation_targets < 0.5
    violating = ~feasible
    pair_mask = feasible.unsqueeze(2) & violating.unsqueeze(1)
    if not bool(pair_mask.any()):
        return violation_logits.sum() * 0.0
    # Larger logits mean more likely to violate. Each pair therefore prefers
    # the violating candidate's logit to exceed the feasible candidate's logit.
    pairwise = F.softplus(
        margin
        + violation_logits.unsqueeze(2)
        - violation_logits.unsqueeze(1)
    )
    return pairwise.masked_select(pair_mask).mean()


def make_query_inputs(
    parts: list[dict[str, Any]],
    examples: list[tuple[int, int]],
    point_count: int,
    device: torch.device,
    augment: bool,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    points = np.empty((len(examples), point_count, 6), dtype=np.float32)
    directions = np.empty(
        (len(examples), len(parts[0]["directions"]), 3),
        dtype=np.float32,
    )
    query_masks = np.zeros((len(examples), point_count, 1), dtype=np.float32)
    violation_targets = np.empty(
        (len(examples), len(parts[0]["directions"])),
        dtype=np.float32,
    )
    areas = np.empty_like(violation_targets)
    selected_by_part: dict[int, np.ndarray] = {}
    for row, (part_index, query_index) in enumerate(examples):
        part = parts[part_index]
        if part_index not in selected_by_part:
            if augment:
                selected_by_part[part_index] = np.random.choice(
                    len(part["points"]),
                    point_count,
                    replace=False,
                )
            else:
                selected_by_part[part_index] = np.linspace(
                    0,
                    len(part["points"]) - 1,
                    point_count,
                    dtype=np.int64,
                )
        selected = selected_by_part[part_index]
        points[row, :, :3] = part["points"][selected]
        points[row, :, 3:] = part["normals"][selected]
        directions[row] = part["directions"]
        start = int(part["query_point_offsets"][query_index])
        stop = int(part["query_point_offsets"][query_index + 1])
        selected_query_points = part["query_point_indices"][start:stop]
        selected_mask = np.isin(selected, selected_query_points)
        query_masks[row, selected_mask, 0] = 1.0
        areas[row] = part["areas"]
        violation_targets[row] = (
            part["violation_counts"][query_index] > 0
        ).astype(np.float32)

    points_tensor = torch.from_numpy(points).to(device)
    direction_tensor = torch.from_numpy(directions).to(device)
    mask_tensor = torch.from_numpy(query_masks).to(device)
    violation_tensor = torch.from_numpy(violation_targets).to(device)
    area_tensor = torch.from_numpy(areas).to(device)
    if augment:
        if generator is None:
            raise ValueError("augmentation requires a random generator")
        part_indices = sorted(set(part_index for part_index, _ in examples))
        part_rotations = random_rotations(len(part_indices), generator, device)
        rotation_index = {
            part_index: index
            for index, part_index in enumerate(part_indices)
        }
        rotations = torch.stack([
            part_rotations[rotation_index[part_index]]
            for part_index, _ in examples
        ])
        points_tensor[:, :, :3] = torch.bmm(
            points_tensor[:, :, :3],
            rotations.transpose(1, 2),
        )
        points_tensor[:, :, 3:] = torch.bmm(
            points_tensor[:, :, 3:],
            rotations.transpose(1, 2),
        )
        direction_tensor = torch.bmm(
            direction_tensor,
            rotations.transpose(1, 2),
        )
    return (
        points_tensor,
        direction_tensor,
        mask_tensor,
        violation_tensor,
        area_tensor,
    )


def forward_conditioned_grouped(
    model: PointDirectionInteractionScorer | LocalPointTransformerQueryScorer | PTv3QueryScorer,
    points: torch.Tensor,
    directions: torch.Tensor,
    query_masks: torch.Tensor,
    part_indices: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate many queries while computing each part representation once."""
    if len(part_indices) != points.shape[0]:
        raise ValueError("part indices must match the query batch")
    area_scores = torch.empty(
        (points.shape[0], directions.shape[1]),
        dtype=points.dtype,
        device=points.device,
    )
    violation_logits = torch.empty_like(area_scores)
    if isinstance(model, PointDirectionInteractionScorer) and model.query_point_pool:
        grouped: dict[int, list[int]] = {}
        for row, part_index in enumerate(part_indices):
            grouped.setdefault(int(part_index), []).append(row)
        for rows in grouped.values():
            row_indices = torch.as_tensor(
                rows,
                dtype=torch.long,
                device=points.device,
            )
            anchor = rows[0]
            group_areas, group_logits = model.forward_query_batch(
                points[anchor:anchor + 1],
                directions[anchor:anchor + 1],
                query_masks[row_indices],
            )
            area_scores[row_indices] = group_areas
            violation_logits[row_indices] = group_logits
        return area_scores.float(), violation_logits.float()
    grouped: dict[int, list[int]] = {}
    for row, part_index in enumerate(part_indices):
        grouped.setdefault(int(part_index), []).append(row)
    for rows in grouped.values():
        row_indices = torch.as_tensor(
            rows,
            dtype=torch.long,
            device=points.device,
        )
        anchor = rows[0]
        part_points = points[anchor:anchor + 1]
        part_directions = directions[anchor:anchor + 1]
        if hasattr(model, "forward_conditioned_queries"):
            group_areas, group_logits = model.forward_conditioned_queries(
                part_points,
                part_directions,
                query_masks[row_indices],
            )
            area_scores[row_indices] = group_areas
            violation_logits[row_indices] = group_logits
            continue
        representations = model._direction_representations(
            part_points,
            part_directions,
        )
        group_area_scores = model.score_head(representations).squeeze(-1)[0]
        area_scores[row_indices] = group_area_scores.expand(len(rows), -1)
        query_features = model._query_direction_features(
            points[row_indices],
            directions[row_indices],
            query_masks[row_indices],
        )
        shared = representations.expand(len(rows), -1, -1)
        violation_logits[rows] = model.query_head(
            torch.cat([shared, query_features], dim=-1)
        ).squeeze(-1)
    return area_scores, violation_logits


@torch.no_grad()
def predict_query_example_outputs(
    model: PointDirectionInteractionScorer | LocalPointTransformerQueryScorer,
    parts: list[dict[str, Any]],
    examples: list[tuple[int, int]],
    point_count: int,
    device: torch.device,
    batch_size: int,
    zero_query_masks: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return query-independent area scores and violation probabilities."""
    model.eval()
    area_scores = []
    violation_probabilities = []
    for start in range(0, len(examples), batch_size):
        selected = examples[start:start + batch_size]
        (
            points,
            directions,
            query_masks,
            _,
            _,
        ) = make_query_inputs(
            parts,
            selected,
            point_count,
            device,
            augment=False,
            generator=None,
        )
        if zero_query_masks:
            query_masks.zero_()
        areas, logits = forward_conditioned_grouped(
            model,
            points,
            directions,
            query_masks,
            [part_index for part_index, _ in selected],
        )
        area_scores.extend(areas.cpu().numpy())
        violation_probabilities.extend(
            torch.sigmoid(logits).cpu().numpy()
        )
    return area_scores, violation_probabilities


def query_metrics(
    parts: list[dict[str, Any]],
    examples: list[tuple[int, int]],
    probabilities: list[np.ndarray],
    threshold: float,
    area_costs: list[np.ndarray] | None = None,
    evaluation_areas: list[np.ndarray] | None = None,
    feasible_probability_weight: float = 0.0,
) -> dict[str, float | int | None]:
    """Evaluate query feasibility and hard-priority recommendation quality.

    ``probabilities`` are violation probabilities. ``area_costs`` defaults to
    the geometry labels so a frozen query head can be evaluated independently
    from area-model error. Passing predicted costs evaluates the complete
    conditional recommender. ``evaluation_areas`` should remain the geometry
    labels when costs are model scores, so regret is still measured in mm².
    """
    if area_costs is None:
        area_costs = [
            parts[part_index]["areas"]
            for part_index, _ in examples
        ]
    if len(area_costs) != len(examples):
        raise ValueError("area cost and query example counts differ")
    if evaluation_areas is None:
        evaluation_areas = [
            parts[part_index]["areas"]
            for part_index, _ in examples
        ]
    if len(evaluation_areas) != len(examples):
        raise ValueError("evaluation area and query example counts differ")
    actual_positive = []
    predicted_positive = []
    top1_verified_feasible = []
    top5_verified_feasible = []
    top10_verified_feasible = []
    top5_within_10pct = 0
    top10_within_10pct = 0
    verified_area_ratios = []
    top1_area_ratios = []
    has_feasible_count = 0
    no_feasible_query_count = 0
    no_feasible_detected = 0
    predicted_no_feasible_count = 0
    missed_feasible_as_no_solution_count = 0
    for (
        (part_index, query_index),
        probability,
        area_cost,
        evaluation_area,
    ) in zip(
        examples,
        probabilities,
        area_costs,
        evaluation_areas,
    ):
        part = parts[part_index]
        actual_feasible = part["feasible"][query_index]
        costs = np.asarray(area_cost, dtype=np.float64).reshape(-1)
        if costs.shape != actual_feasible.shape:
            raise ValueError("area cost and feasibility shapes differ")
        geometry_areas = np.asarray(
            evaluation_area,
            dtype=np.float64,
        ).reshape(-1)
        if geometry_areas.shape != actual_feasible.shape:
            raise ValueError("evaluation area and feasibility shapes differ")
        predicted_feasible = probability <= threshold
        actual_positive.extend(actual_feasible.tolist())
        predicted_positive.extend(predicted_feasible.tolist())
        has_feasible = bool(actual_feasible.any())
        if has_feasible:
            has_feasible_count += 1
        else:
            no_feasible_query_count += 1
        ranking = hard_priority_ranking(
            costs,
            probability,
            violation_threshold=threshold,
            feasible_probability_weight=feasible_probability_weight,
        )
        if not ranking["has_feasible"]:
            predicted_no_feasible_count += 1
            if has_feasible:
                missed_feasible_as_no_solution_count += 1
        if not ranking["has_feasible"] and not has_feasible:
            no_feasible_detected += 1
        ranked = ranking["ranked_indices"]
        top1_verified_feasible.append(
            int(len(ranked) > 0 and actual_feasible[ranked[0]])
        )
        verified = ranked[actual_feasible[ranked]]
        top5_verified_feasible.append(
            int(bool(actual_feasible[ranked[:5]].any()))
        )
        top10_verified_feasible.append(
            int(bool(actual_feasible[ranked[:10]].any()))
        )
        condition_oracle_area = (
            float(geometry_areas[actual_feasible].min())
            if has_feasible else None
        )
        if condition_oracle_area is not None:
            near_optimal = actual_feasible & (
                geometry_areas <= 1.10 * condition_oracle_area + 1e-9
            )
            top5_within_10pct += int(near_optimal[ranked[:5]].any())
            top10_within_10pct += int(near_optimal[ranked[:10]].any())
        if (
            len(verified)
            and condition_oracle_area is not None
            and condition_oracle_area > 1e-9
        ):
            verified_area_ratios.append(
                float(geometry_areas[verified[0]]) / condition_oracle_area
            )
        if (
            len(ranked)
            and actual_feasible[ranked[0]]
            and condition_oracle_area is not None
            and condition_oracle_area > 1e-9
        ):
            top1_area_ratios.append(
                float(geometry_areas[ranked[0]]) / condition_oracle_area
            )
    actual = np.asarray(actual_positive, dtype=bool)
    predicted = np.asarray(predicted_positive, dtype=bool)
    true_positive = int((actual & predicted).sum())
    precision = true_positive / max(int(predicted.sum()), 1)
    recall = true_positive / max(int(actual.sum()), 1)
    actual_violation = ~actual
    predicted_violation = ~predicted
    violation_true_positive = int(
        (actual_violation & predicted_violation).sum()
    )
    false_feasible = int((actual_violation & predicted).sum())
    false_violation = int((actual & predicted_violation).sum())
    verified_ratios = np.asarray(verified_area_ratios, dtype=np.float64)
    top1_ratios = np.asarray(top1_area_ratios, dtype=np.float64)
    return {
        "query_direction_count": len(actual),
        "direction_accuracy": float((actual == predicted).mean()),
        "feasible_precision": float(precision),
        "feasible_recall": float(recall),
        "violation_precision": float(
            violation_true_positive
            / max(int(predicted_violation.sum()), 1)
        ),
        "violation_recall": float(
            violation_true_positive
            / max(int(actual_violation.sum()), 1)
        ),
        "false_feasible_direction_count": false_feasible,
        "false_feasible_direction_rate": float(
            false_feasible / max(int(actual_violation.sum()), 1)
        ),
        "false_violation_direction_count": false_violation,
        "top1_exact_verified_feasible_count": int(
            sum(top1_verified_feasible)
        ),
        "top5_exact_verified_feasible_count": int(
            sum(top5_verified_feasible)
        ),
        "top10_exact_verified_feasible_count": int(
            sum(top10_verified_feasible)
        ),
        "has_feasible_query_count": has_feasible_count,
        "top1_exact_verified_feasible_rate": (
            float(sum(top1_verified_feasible) / has_feasible_count)
            if has_feasible_count else None
        ),
        "top1_exact_verified_feasible_rate_all_queries": (
            float(np.mean(top1_verified_feasible))
            if top1_verified_feasible else None
        ),
        "top5_condition_oracle_coverage_rate": (
            float(sum(top5_verified_feasible) / has_feasible_count)
            if has_feasible_count else None
        ),
        "top10_condition_oracle_coverage_rate": (
            float(sum(top10_verified_feasible) / has_feasible_count)
            if has_feasible_count else None
        ),
        "top5_conditional_within_10pct_rate": (
            top5_within_10pct / has_feasible_count if has_feasible_count else None
        ),
        "top10_conditional_within_10pct_rate": (
            top10_within_10pct / has_feasible_count if has_feasible_count else None
        ),
        "no_feasible_query_count": no_feasible_query_count,
        "predicted_no_feasible_query_count": predicted_no_feasible_count,
        "missed_feasible_as_no_solution_count": (
            missed_feasible_as_no_solution_count
        ),
        "correctly_detected_no_feasible_count": no_feasible_detected,
        "no_feasible_detection_rate": (
            float(no_feasible_detected / no_feasible_query_count)
            if no_feasible_query_count else None
        ),
        "geometrically_verified_recommendation_count": int(
            verified_ratios.size
        ),
        "conditional_area_ratio_median": (
            float(np.median(verified_ratios))
            if verified_ratios.size else None
        ),
        "conditional_area_ratio_p90": (
            float(np.percentile(verified_ratios, 90))
            if verified_ratios.size else None
        ),
        "top1_conditional_area_ratio_median": (
            float(np.median(top1_ratios))
            if top1_ratios.size else None
        ),
        "count": len(examples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--init-model", type=Path)
    parser.add_argument("--name", default="query_conditioned_head")
    parser.add_argument("--point-count", type=int, default=4096)
    parser.add_argument("--batch-examples", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--query-hidden-dim", type=int, default=64)
    parser.add_argument(
        "--conditioning-stages",
        type=int,
        default=1,
        help="number of direction-conditioned refinement stages (1 preserves the old model)",
    )
    parser.add_argument("--query-point-pool", action="store_true")
    parser.add_argument("--query-support-angle-deg", type=float, default=45.0)
    parser.add_argument("--query-support-angle-feature", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--pairwise-weight",
        type=float,
        default=0.5,
        help="weight for ranking feasible directions ahead of violating ones",
    )
    parser.add_argument("--pairwise-margin", type=float, default=0.5)
    parser.add_argument(
        "--positive-class-weight",
        default="auto",
        help="'auto' or a positive BCE weight for actual query violations",
    )
    parser.add_argument(
        "--allow-random-backbone",
        action="store_true",
        help="allow smoke training without a pretrained area checkpoint",
    )
    parser.add_argument(
        "--fixed-epochs",
        action="store_true",
        help=(
            "train for exactly --epochs without validation; use a fixed "
            "epoch count selected on an earlier dev run"
        ),
    )
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if (
        args.point_count < 16
        or args.batch_examples < 1
        or args.epochs < 1
        or args.patience < 1
        or args.query_hidden_dim < 1
        or args.conditioning_stages < 1
        or args.pairwise_weight < 0
        or args.pairwise_margin < 0
        or not 0.0 < args.query_support_angle_deg < 90.0
    ):
        parser.error("dimensions and training counts must be positive")
    if args.threshold < 0 or args.threshold > 1:
        parser.error("threshold must be between zero and one")
    if args.positive_class_weight != "auto":
        try:
            manual_positive_weight = float(args.positive_class_weight)
        except ValueError:
            parser.error("positive-class-weight must be 'auto' or positive")
        if manual_positive_weight <= 0:
            parser.error("positive-class-weight must be positive")
    else:
        manual_positive_weight = None
    if args.init_model is None and not args.allow_random_backbone:
        parser.error(
            "provide --init-model for the frozen area backbone, or "
            "--allow-random-backbone for a smoke test"
        )
    if args.fixed_epochs and args.validation_dir is not None:
        parser.error(
            "--validation-dir must be omitted with --fixed-epochs"
        )
    if not args.fixed_epochs and args.validation_dir is None:
        parser.error(
            "--validation-dir is required unless --fixed-epochs is used"
        )

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    root = Path(__file__).resolve().parents[1]
    train_paths = discover_label_paths((root / args.train_dir).resolve())
    train_parts = load_dataset(train_paths)
    validation_parts = (
        []
        if args.fixed_epochs
        else load_dataset(
            discover_label_paths(
                (root / args.validation_dir).resolve()
            )
        )
    )
    if len(train_parts[0]["points"]) != args.point_count:
        raise ValueError("--point-count differs from conditional label files")
    if validation_parts and len(train_parts[0]["directions"]) != len(
        validation_parts[0]["directions"]
    ):
        raise ValueError("train and validation direction counts differ")

    if args.init_model:
        checkpoint_path = (root / args.init_model).resolve()
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        config = checkpoint["config"]
    else:
        checkpoint_path = None
        checkpoint = None
        config = {
            "architecture": "point_direction",
            "interaction_point_dim": 128,
            "interaction_hidden_dim": 64,
            "direction_hidden_dim": 128,
            "candidate_chunk_size": 16,
            "dropout": 0.1,
        }
    architecture = str(config.get("architecture", "point_direction"))
    if architecture == "ptv3":
        model = PTv3QueryScorer(**config["model_config"], enable_query_head=True,
                                query_hidden_dim=args.query_hidden_dim).to(device)
    elif architecture == "point_transformer":
        transformer_config = config.get("model_config", config)
        model = LocalPointTransformerQueryScorer(
            point_channels=int(transformer_config["point_channels"]),
            hidden_dim=int(transformer_config["hidden_dim"]),
            num_layers=int(transformer_config["num_layers"]),
            num_heads=int(transformer_config["num_heads"]),
            neighbor_count=int(transformer_config["neighbor_count"]),
            superpoint_count=int(transformer_config["superpoint_count"]),
            candidate_chunk_size=int(
                transformer_config["candidate_chunk_size"]
            ),
            direction_hidden_dim=int(
                transformer_config["direction_hidden_dim"]
            ),
            dropout=float(transformer_config["dropout"]),
            enable_query_head=True,
            query_hidden_dim=args.query_hidden_dim,
        ).to(device)
    elif architecture == "point_direction":
        model = PointDirectionInteractionScorer(
            point_channels=6,
            point_embedding_dim=int(config["interaction_point_dim"]),
            interaction_hidden_dim=int(config["interaction_hidden_dim"]),
            direction_hidden_dim=int(config["direction_hidden_dim"]),
            candidate_chunk_size=int(config["candidate_chunk_size"]),
            dropout=float(config["dropout"]),
            enable_query_head=True,
            query_hidden_dim=args.query_hidden_dim,
            conditioning_stages=args.conditioning_stages,
            query_point_pool=args.query_point_pool,
            query_support_angle_deg=args.query_support_angle_deg,
            query_support_angle_feature=args.query_support_angle_feature,
        ).to(device)
    else:
        raise ValueError(f"unsupported area architecture: {architecture}")
    if checkpoint is not None:
        incompatible = model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=False,
        )
        unexpected = list(incompatible.unexpected_keys)
        allowed_missing_prefixes = ("query_head.", "query_readout.")
        if architecture == "point_direction" and args.conditioning_stages > 1:
            allowed_missing_prefixes += (
                "extra_direction_conditions.",
                "extra_condition_refines.",
            )
        missing = [
            key for key in incompatible.missing_keys
            if not key.startswith(allowed_missing_prefixes)
        ]
        if unexpected or missing:
            raise RuntimeError(
                f"Area checkpoint mismatch: missing={missing}, "
                f"unexpected={unexpected}"
            )
    if architecture == "point_transformer":
        trainable_prefixes = (
            "query_head.",
            "query_direction_projection.",
            "query_attention.",
            "query_attention_norm.",
        )
    elif architecture == "ptv3":
        trainable_prefixes = ("query_head.", "query_readout.")
    else:
        trainable_prefixes = ("query_head.",)
        if args.conditioning_stages > 1:
            trainable_prefixes += (
                "extra_direction_conditions.",
                "extra_condition_refines.",
            )
    trainable_parameters = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(trainable_prefixes)
        if parameter.requires_grad:
            trainable_parameters.append(parameter)
    if not trainable_parameters:
        raise RuntimeError("query training selected no trainable parameters")
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.learning_rate * 0.02,
    )

    train_examples_by_part = [
        [
            (part_index, query_index)
            for query_index in range(len(part["feasible"]))
        ]
        for part_index, part in enumerate(train_parts)
    ]
    train_examples = [
        example
        for part_examples in train_examples_by_part
        for example in part_examples
    ]
    validation_examples = [
        (part_index, query_index)
        for part_index, part in enumerate(validation_parts)
        for query_index in range(len(part["feasible"]))
    ]
    train_positive_count = sum(
        int(
            train_parts[part_index]["violation_counts"][
                query_index
            ].astype(bool).sum()
        )
        for part_index, query_index in train_examples
    )
    train_direction_count = len(train_examples) * len(
        train_parts[0]["directions"]
    )
    train_negative_count = train_direction_count - train_positive_count
    if manual_positive_weight is None:
        positive_class_weight = min(
            max(
                train_negative_count / max(train_positive_count, 1),
                1.0,
            ),
            20.0,
        )
    else:
        positive_class_weight = manual_positive_weight
    positive_weight_tensor = torch.tensor(
        positive_class_weight,
        dtype=torch.float32,
        device=device,
    )
    run_dir = root / "runs" / args.name
    if run_dir.exists():
        parser.error(f"run directory exists: {run_dir}")
    run_dir.mkdir(parents=True)

    history = []
    best_loss = math.inf
    best_selection = None
    best_epoch = 0
    best_state = None
    stale = 0
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.eval()
        model.query_head.train()
        if architecture == "point_transformer":
            model.query_direction_projection.train()
            model.query_attention.train()
            model.query_attention_norm.train()
        part_order = np.random.permutation(len(train_parts))
        total_loss = 0.0
        batches = 0
        for raw_part_index in part_order:
            part_examples = train_examples_by_part[int(raw_part_index)]
            for start in range(0, len(part_examples), args.batch_examples):
                examples = part_examples[
                    start:start + args.batch_examples
                ]
                (
                    points,
                    directions,
                    query_masks,
                    targets,
                    _,
                ) = make_query_inputs(
                    train_parts,
                    examples,
                    args.point_count,
                    device,
                    augment=True,
                    generator=generator,
                )
                _, logits = forward_conditioned_grouped(
                    model,
                    points,
                    directions,
                    query_masks,
                    [part_index for part_index, _ in examples],
                )
                loss = F.binary_cross_entropy_with_logits(
                    logits,
                    targets,
                    pos_weight=positive_weight_tensor,
                )
                pairwise_loss = query_feasibility_pairwise_loss(
                    logits, targets, args.pairwise_margin
                )
                loss = loss + args.pairwise_weight * pairwise_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    2.0,
                )
                optimizer.step()
                total_loss += float(loss.item())
                batches += 1
        scheduler.step()
        total_loss /= batches
        if args.fixed_epochs:
            row = {
                "epoch": epoch,
                "train_loss": total_loss,
            }
            history.append(row)
            print(
                f"epoch {epoch:03d} train={total_loss:.4f} fixed",
                flush=True,
            )
            best_loss = total_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            continue
        predicted_area_scores, probabilities = predict_query_example_outputs(
            model,
            validation_parts,
            validation_examples,
            args.point_count,
            device,
            args.batch_examples,
        )
        validation_query_head = query_metrics(
            validation_parts,
            validation_examples,
            probabilities,
            args.threshold,
        )
        validation_complete = query_metrics(
            validation_parts,
            validation_examples,
            probabilities,
            args.threshold,
            area_costs=[
                -np.asarray(scores, dtype=np.float64)
                for scores in predicted_area_scores
            ],
        )
        validation_area_filter_baseline = query_metrics(
            validation_parts,
            validation_examples,
            [np.zeros_like(probability) for probability in probabilities],
            args.threshold,
            area_costs=[
                -np.asarray(scores, dtype=np.float64)
                for scores in predicted_area_scores
            ],
        )
        validation_loss_values = []
        for (part_index, query_index), probability in zip(
            validation_examples,
            probabilities,
        ):
            target = torch.from_numpy(
                validation_parts[part_index]["violation_counts"][
                    query_index
                ] > 0
            ).float()
            clipped = torch.from_numpy(probability).clamp(
                1e-6,
                1 - 1e-6,
            )
            validation_loss_values.append((
                -positive_class_weight * target * torch.log(clipped)
                - (1 - target) * torch.log1p(-clipped)
            ).mean().item())
        validation_loss = float(np.mean(validation_loss_values))
        selection = (
            float(validation_complete["top5_condition_oracle_coverage_rate"] or 0.0),
            float(validation_complete["top1_exact_verified_feasible_rate"] or 0.0),
            float(validation_complete["top5_conditional_within_10pct_rate"] or 0.0),
            -validation_loss,
        )
        row = {
            "epoch": epoch,
            "train_loss": total_loss,
            "validation_loss": validation_loss,
            **validation_query_head,
            "complete_recommender": validation_complete,
            "geometry_filtered_area_baseline": (
                validation_area_filter_baseline
            ),
        }
        history.append(row)
        print(
            f"epoch {epoch:03d} train={total_loss:.4f} "
            f"val={validation_loss:.4f} "
            f"acc={validation_query_head['direction_accuracy']:.4f} "
            f"recall={validation_query_head['feasible_recall']:.4f} "
            "top1_verified="
            f"{validation_complete['top1_exact_verified_feasible_rate']:.4f}",
            flush=True,
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
        if best_selection is None or selection > best_selection:
            best_selection = selection
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(best_state)
    output_config = {
        "name": args.name,
        "train_dir": str((root / args.train_dir).resolve()),
        "validation_dir": (
            str((root / args.validation_dir).resolve())
            if args.validation_dir is not None
            else None
        ),
        "init_model": str(checkpoint_path) if checkpoint_path else None,
        "train_part_count": len(train_parts),
        "validation_part_count": len(validation_parts),
        "train_query_count": len(train_examples),
        "validation_query_count": len(validation_examples),
        "point_count": args.point_count,
        "direction_count": len(train_parts[0]["directions"]),
        "query_hidden_dim": args.query_hidden_dim,
        "conditioning_stages": args.conditioning_stages,
        "query_point_pool": args.query_point_pool,
        "query_support_angle_deg": args.query_support_angle_deg,
        "query_support_angle_feature": args.query_support_angle_feature,
        "threshold": args.threshold,
        "pairwise_weight": args.pairwise_weight,
        "pairwise_margin": args.pairwise_margin,
        "positive_class_weight": positive_class_weight,
        "train_positive_direction_count": train_positive_count,
        "train_negative_direction_count": train_negative_count,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "backbone_frozen": True,
        "trainable_prefixes": list(trainable_prefixes),
        "architecture": architecture,
        "model_config": (
            {
                key: value
                for key, value in config.get("model_config", config).items()
                if key in {
                    "point_channels",
                    "hidden_dim",
                    "num_layers",
                    "num_heads",
                    "neighbor_count",
                    "superpoint_count",
                    "candidate_chunk_size",
                    "direction_hidden_dim",
                    "dropout",
                }
            }
            if architecture == "point_transformer"
            else config["model_config"] if architecture == "ptv3" else {
                "point_channels": 6,
                "interaction_point_dim": int(config["interaction_point_dim"]),
                "interaction_hidden_dim": int(
                    config["interaction_hidden_dim"]
                ),
                "direction_hidden_dim": int(config["direction_hidden_dim"]),
                "candidate_chunk_size": int(config["candidate_chunk_size"]),
                "dropout": float(config["dropout"]),
                "query_point_pool": args.query_point_pool,
                "query_support_angle_deg": args.query_support_angle_deg,
                "query_support_angle_feature": args.query_support_angle_feature,
                "conditioning_stages": args.conditioning_stages,
            }
        ),
    }
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": output_config,
    }, run_dir / "query_head_model.pt")
    (run_dir / "config.json").write_text(
        json.dumps(output_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "run": str(run_dir),
        "best_epoch": best_epoch,
        "best_validation": history[best_epoch - 1],
        "elapsed_seconds": time.monotonic() - started,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
