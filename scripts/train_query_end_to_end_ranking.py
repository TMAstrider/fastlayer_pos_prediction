#!/usr/bin/env python3
"""Train one query-conditioned score head on the final recommendation order.

For every part and protected query, the ground-truth target order is composed
directly with the product rule:

1. directions satisfying the query come first;
2. feasible directions are ordered by total layered support area;
3. infeasible directions are ordered by violation area;
4. total support area breaks remaining violation-area ties.

The point cloud, query mask, and candidate directions enter one shared
geometry network. One final score head predicts all 256 ranking scores and is
trained end to end; there are no separate area, feasibility, or violation
heads in this experiment.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.query_conditioned import PointDirectionInteractionScorer
from tools.train_pointnet_direction_scorer import (
    listwise_softmax_loss,
    topk_pairwise_loss,
)
from scripts.train_query_violation_area import (
    build_query_masks,
    load_part,
    random_rotation,
)

try:
    from scipy.stats import spearmanr
except ModuleNotFoundError:  # pragma: no cover - metrics-only fallback
    spearmanr = None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def initialize_distributed() -> tuple[bool, int, int, torch.device]:
    if "RANK" not in os.environ:
        return False, 0, 1, torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", device_id=device)
    return True, rank, world_size, device


def discover_label_paths(directory: Path) -> list[Path]:
    paths = sorted(directory.rglob("*.npz"))
    if not paths:
        raise ValueError(f"no label files below {directory}")
    return paths


def make_step_order(
    part_count: int,
    world_size: int,
    seed: int,
    epoch: int,
) -> list[int]:
    order = list(range(part_count))
    random.Random(seed + epoch).shuffle(order)
    required = math.ceil(part_count / world_size) * world_size
    while len(order) < required:
        order.extend(order[:required - len(order)])
    return order


def prepare_part_tensors(
    part: dict[str, Any],
    point_count: int,
    device: torch.device,
    augment: bool,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    points_np, masks_np = build_query_masks(part, point_count)
    points = torch.from_numpy(points_np[None]).to(device)
    directions = torch.from_numpy(part["directions"][None]).to(device)
    masks = torch.from_numpy(masks_np).to(device)
    if augment:
        rotation = random_rotation(generator, device)
        points = points.clone()
        points[:, :, :3] = torch.matmul(points[:, :, :3], rotation.T)
        points[:, :, 3:] = torch.matmul(points[:, :, 3:], rotation.T)
        directions = torch.matmul(directions, rotation.T)
    return points, directions, masks


def compose_final_ranking_targets(
    part: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return target positions and feasibility derived from the final rule.

    ``target_rank[q, i]`` is lower when direction ``i`` should be recommended
    earlier for query ``q``. Stable candidate order only breaks true ties.
    """
    support_area = np.asarray(part["support_area"], dtype=np.float32)
    violation_area = np.asarray(part["violation_area"], dtype=np.float32)
    tolerance = np.asarray(part["query_tolerance"], dtype=np.float32)
    feasible = violation_area <= tolerance[:, None]
    query_count, direction_count = violation_area.shape
    target_rank = np.empty(
        (query_count, direction_count),
        dtype=np.int64,
    )
    candidate_index = np.arange(direction_count, dtype=np.int64)
    support_key = np.broadcast_to(support_area, violation_area.shape)
    positions = np.arange(direction_count, dtype=np.int64)
    for query_index in range(query_count):
        feasible_group = (~feasible[query_index]).astype(np.int64)
        violation_key = np.where(
            feasible[query_index],
            0.0,
            violation_area[query_index],
        )
        # The last np.lexsort key is primary. Feasibility group is primary;
        # violation area is secondary only for infeasible directions; support
        # area is the final geometry-based tie-breaker.
        order = np.lexsort((
            candidate_index,
            support_key[query_index],
            violation_key,
            feasible_group,
        ))
        target_rank[query_index, order] = positions
    return target_rank, feasible


def build_model(
    checkpoint_path: Path,
    device: torch.device,
    dropout: float,
    candidate_chunk_size: int,
    query_point_pool: bool,
) -> tuple[PointDirectionInteractionScorer, dict[str, Any]]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    config = checkpoint.get("config", {})
    if not isinstance(config, dict):
        config = {}
    old_state = checkpoint.get("model_state_dict", checkpoint)
    old_state = {
        key.removeprefix("module."): value
        for key, value in old_state.items()
    }
    architecture = str(config.get("architecture", "point_direction"))
    if architecture not in {
        "point_direction",
        "pointnet_point_direction",
        "point_direction_multistage",
    }:
        raise ValueError(
            f"end-to-end ranking requires a point-direction backbone, "
            f"got {architecture}"
        )
    score_head_style = (
        "mlp"
        if any(key.startswith("score_head.0.") for key in old_state)
        else "linear"
    )
    point_encoder_hidden_dims = tuple(
        config.get("point_encoder_hidden_dims", (64, 128))
    )
    score_head_hidden_dims = tuple(
        config.get("score_head_hidden_dims", (128, 64))
    )
    model = PointDirectionInteractionScorer(
        point_channels=int(config.get("point_channels", 6)),
        point_embedding_dim=int(
            config.get(
                "interaction_point_dim",
                config.get("point_embedding_dim", 128),
            )
        ),
        interaction_hidden_dim=int(
            config.get("interaction_hidden_dim", 64)
        ),
        direction_hidden_dim=int(config.get("direction_hidden_dim", 128)),
        candidate_chunk_size=candidate_chunk_size,
        dropout=dropout,
        enable_history_head=False,
        enable_query_head=False,
        enable_query_area_head=False,
        enable_violation_area_head=False,
        enable_violation_ranking_head=False,
        query_point_pool=query_point_pool,
        query_conditioned_score=True,
        score_head_style=score_head_style,
        point_encoder_hidden_dims=point_encoder_hidden_dims,
        direction_mlp_layers=int(config.get("direction_mlp_layers", 2)),
        condition_refine_layers=int(
            config.get("condition_refine_layers", 1)
        ),
        score_head_hidden_dims=score_head_hidden_dims,
    ).to(device)

    new_state = model.state_dict()
    copied = 0
    for key, old_value in old_state.items():
        if key not in new_state:
            raise ValueError(f"unexpected checkpoint tensor: {key}")
        new_value = new_state[key]
        if old_value.shape == new_value.shape:
            new_state[key] = old_value.to(
                device=new_value.device,
                dtype=new_value.dtype,
            )
            copied += 1
            continue
        if key in {"score_head.0.weight", "score_head.weight"}:
            # Preserve the trained area head as the initialization of the
            # single final head. New query-feature columns start at zero, so
            # the model initially reproduces the area-only scores.
            prefix_width = old_value.shape[1]
            initialized = torch.zeros_like(new_value)
            initialized[:, :prefix_width] = old_value.to(
                device=new_value.device,
                dtype=new_value.dtype,
            )
            new_state[key] = initialized
            copied += 1
            continue
        raise ValueError(
            f"incompatible checkpoint tensor {key}: "
            f"{tuple(old_value.shape)} vs {tuple(new_value.shape)}"
        )
    model.load_state_dict(new_state, strict=True)
    point_embedding_dim = int(
        config.get(
            "interaction_point_dim",
            config.get("point_embedding_dim", 128),
        )
    )
    model.checkpoint_config = {
        "architecture": "point_direction_end_to_end_query_ranking",
        "initialized_from": str(checkpoint_path.resolve()),
        "point_channels": int(config.get("point_channels", 6)),
        "point_embedding_dim": point_embedding_dim,
        "point_encoder_hidden_dims": list(point_encoder_hidden_dims),
        "direction_hidden_dim": int(config.get("direction_hidden_dim", 128)),
        "direction_mlp_layers": int(config.get("direction_mlp_layers", 2)),
        "interaction_hidden_dim": int(
            config.get("interaction_hidden_dim", 64)
        ),
        "condition_refine_layers": int(
            config.get("condition_refine_layers", 1)
        ),
        "score_head_style": score_head_style,
        "score_head_hidden_dims": list(score_head_hidden_dims),
        "query_point_pool": bool(query_point_pool),
        "query_conditioned_score": True,
        "candidate_chunk_size": int(candidate_chunk_size),
        "dropout": float(dropout),
        "copied_checkpoint_tensors": copied,
    }
    return model, model.checkpoint_config


def direct_final_ranking_loss(
    scores: torch.Tensor,
    target_rank: torch.Tensor,
    feasible: torch.Tensor,
    *,
    pairwise_weight: float,
    topk_weight: float,
    listwise_weight: float,
    pairs_per_query: int,
    positive_count: int,
    topk_samples: int,
    listwise_temperature: float,
    feasibility_pair_weight: float,
    top_pair_weight: float,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Train one score vector directly against the composed total order."""
    if scores.shape != target_rank.shape or scores.shape != feasible.shape:
        raise ValueError("scores, rank targets, and feasibility must match")
    if pairs_per_query < 1 or positive_count < 1 or topk_samples < 1:
        raise ValueError("ranking sample counts must be positive")
    relevance = 1.0 / (target_rank.to(scores.dtype) + 1.0)
    # The score head is free to choose an arbitrary output scale. Standardize
    # each query before ranking losses so neither the copied area-head scale
    # nor one large per-part offset can dominate the three loss terms.
    ranking_scores = (
        scores - scores.mean(dim=1, keepdim=True)
    ) / scores.var(dim=1, keepdim=True, unbiased=False).sqrt().clamp_min(1e-4)
    losses: dict[str, torch.Tensor] = {}

    if pairwise_weight > 0:
        query_count, direction_count = scores.shape
        query_ids = torch.arange(
            query_count,
            device=scores.device,
        ).repeat_interleave(pairs_per_query)
        left = torch.randint(
            0,
            direction_count,
            (query_count * pairs_per_query,),
            device=scores.device,
            generator=generator,
        )
        right = torch.randint(
            0,
            direction_count,
            (query_count * pairs_per_query,),
            device=scores.device,
            generator=generator,
        )
        left_rank = target_rank[query_ids, left]
        right_rank = target_rank[query_ids, right]
        valid = left_rank != right_rank
        left_is_better = left_rank < right_rank
        left_score = ranking_scores[query_ids, left]
        right_score = ranking_scores[query_ids, right]
        better_score = torch.where(
            left_is_better,
            left_score,
            right_score,
        )
        worse_score = torch.where(
            left_is_better,
            right_score,
            left_score,
        )
        left_feasible = feasible[query_ids, left]
        right_feasible = feasible[query_ids, right]
        weights = torch.ones_like(better_score)
        weights = torch.where(
            left_feasible != right_feasible,
            weights * feasibility_pair_weight,
            weights,
        )
        weights = torch.where(
            torch.minimum(left_rank, right_rank) < 10,
            weights * top_pair_weight,
            weights,
        )
        pair_loss = F.softplus(worse_score - better_score)
        losses["pairwise"] = (
            (pair_loss * weights)[valid].sum()
            / weights[valid].sum().clamp_min(1e-9)
        )

    if listwise_weight > 0:
        losses["listwise"] = listwise_softmax_loss(
            ranking_scores,
            relevance,
            temperature=listwise_temperature,
        )

    if topk_weight > 0:
        losses["topk"] = topk_pairwise_loss(
            ranking_scores,
            relevance,
            positive_count=min(positive_count, scores.shape[1]),
            samples_per_shape=topk_samples,
        )

    total = scores.new_zeros(())
    if pairwise_weight > 0:
        total = total + pairwise_weight * losses["pairwise"]
    if listwise_weight > 0:
        total = total + listwise_weight * losses["listwise"]
    if topk_weight > 0:
        total = total + topk_weight * losses["topk"]
    return {"total": total, **losses}


def safe_spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if (
        spearmanr is None
        or len(left) < 3
        or np.allclose(left, left[0])
        or np.allclose(right, right[0])
    ):
        return None
    value = float(spearmanr(left, right).statistic)
    return value if math.isfinite(value) else None


def average_metric(
    records: list[dict[str, Any]],
    name: str,
) -> float | None:
    values = [
        float(record[name])
        for record in records
        if record.get(name) is not None
        and math.isfinite(float(record[name]))
    ]
    return float(np.mean(values)) if values else None


def collect_evaluation_records(
    model: PointDirectionInteractionScorer,
    paths: list[Path],
    point_count: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Collect per-query final recommendation metrics."""
    model.eval()
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for path in paths:
            part = load_part(str(path))
            points_np, masks_np = build_query_masks(part, point_count)
            points = torch.from_numpy(points_np[None]).to(device)
            directions = torch.from_numpy(part["directions"][None]).to(device)
            masks = torch.from_numpy(masks_np).to(device)
            scores = model.forward_query_final_ranking(
                points,
                directions,
                masks,
            ).cpu().numpy()
            target_rank, feasible = compose_final_ranking_targets(part)
            support_area = part["support_area"]
            violation_area = part["violation_area"]

            for query_index, query_id in enumerate(part["query_ids"]):
                query_scores = scores[query_index]
                order = np.argsort(-query_scores, kind="stable")
                actual_feasible = feasible[query_index]
                record: dict[str, Any] = {
                    "query_id": query_id,
                    "solvable": bool(actual_feasible.any()),
                    "final_order_spearman": safe_spearman(
                        query_scores,
                        -target_rank[query_index].astype(np.float32),
                    ),
                }
                feasible_indices = np.flatnonzero(actual_feasible)
                infeasible_indices = np.flatnonzero(~actual_feasible)
                if len(feasible_indices) and len(infeasible_indices):
                    cross_comparison = (
                        query_scores[feasible_indices, None]
                        > query_scores[None, infeasible_indices]
                    )
                    record["feasible_priority_accuracy"] = float(
                        cross_comparison.mean()
                    )
                if len(feasible_indices) >= 3:
                    record["feasible_area_spearman"] = safe_spearman(
                        -query_scores[feasible_indices],
                        support_area[feasible_indices],
                    )
                if len(infeasible_indices) >= 3:
                    record["infeasible_violation_spearman"] = safe_spearman(
                        -query_scores[infeasible_indices],
                        violation_area[query_index, infeasible_indices],
                    )

                if record["solvable"]:
                    oracle = float(support_area[actual_feasible].min())
                    near05 = actual_feasible & (
                        support_area <= oracle * 1.05 + 1e-9
                    )
                    record["top1_feasible_rate"] = float(
                        actual_feasible[order[0]]
                    )
                    record["top5_feasible_rate"] = float(
                        actual_feasible[order[:5]].any()
                    )
                    record["top10_feasible_rate"] = float(
                        actual_feasible[order[:10]].any()
                    )
                    record["top1_near5"] = float(near05[order[:1]].any())
                    record["top5_near5"] = float(near05[order[:5]].any())
                    record["top10_near5"] = float(near05[order[:10]].any())
                    record["top1_selected_area_ratio"] = float(
                        support_area[order[0]] / max(oracle, 1e-9)
                    )
                    first_verified = next((
                        rank
                        for rank, direction_index in enumerate(order, start=1)
                        if actual_feasible[direction_index]
                    ), None)
                    if first_verified is not None:
                        selected = order[first_verified - 1]
                        record["first_verified_rank"] = float(first_verified)
                        record["first_verified_area_ratio"] = float(
                            support_area[selected] / max(oracle, 1e-9)
                        )
                records.append(record)

    return records


def summarize_evaluation_records(
    records: list[dict[str, Any]],
    part_count: int,
    seconds: float,
) -> dict[str, Any]:
    metric_names = [
        "final_order_spearman",
        "feasible_priority_accuracy",
        "feasible_area_spearman",
        "infeasible_violation_spearman",
        "top1_feasible_rate",
        "top5_feasible_rate",
        "top10_feasible_rate",
        "top1_near5",
        "top5_near5",
        "top10_near5",
        "top1_selected_area_ratio",
        "first_verified_rank",
        "first_verified_area_ratio",
    ]
    summary = {
        "part_count": part_count,
        "query_count": len(records),
        "solvable_query_count": sum(
            int(record["solvable"]) for record in records
        ),
        "unsolvable_query_count": sum(
            int(not record["solvable"]) for record in records
        ),
    }
    summary.update({
        name: average_metric(records, name)
        for name in metric_names
    })
    summary["seconds"] = seconds
    return summary


def evaluate_model(
    model: PointDirectionInteractionScorer,
    paths: list[Path],
    point_count: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate final recommendations without separate head composition."""
    started = time.monotonic()
    records = collect_evaluation_records(
        model,
        paths,
        point_count,
        device,
    )
    return summarize_evaluation_records(
        records,
        len(paths),
        time.monotonic() - started,
    )


def evaluate_distributed(
    model: PointDirectionInteractionScorer,
    paths: list[Path],
    point_count: int,
    device: torch.device,
    distributed: bool,
    rank: int,
    world_size: int,
) -> dict[str, Any] | None:
    """Shard full evaluation across DDP ranks and gather raw query records."""
    started = time.monotonic()
    local_paths = paths[rank::world_size] if distributed else paths
    local_records = collect_evaluation_records(
        model,
        local_paths,
        point_count,
        device,
    )
    if distributed:
        gathered: list[list[dict[str, Any]] | None] = [
            None for _ in range(world_size)
        ]
        dist.all_gather_object(gathered, local_records)
        if rank != 0:
            return None
        records = [
            record
            for rank_records in gathered
            for record in (rank_records or [])
        ]
    else:
        records = local_records
    return summarize_evaluation_records(
        records,
        len(paths),
        time.monotonic() - started,
    )


def write_tensorboard(
    writer: Any,
    group: str,
    metrics: dict[str, Any],
    step: int,
) -> None:
    if writer is None:
        return
    for name, value in metrics.items():
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            writer.add_scalar(f"{group}/{name}", float(value), step)


def checkpoint_config(
    arguments: argparse.Namespace,
    model_config: dict[str, Any],
    max_steps: int,
) -> dict[str, Any]:
    return {
        "experiment": "query_end_to_end_final_ranking",
        "model": model_config,
        "target_order": (
            "actual feasible first; feasible by ascending support area; "
            "infeasible by ascending violation area then support area"
        ),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(arguments).items()
        },
        "resolved_max_steps": max_steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default="query_end_to_end_ranking")
    parser.add_argument("--point-count", type=int, default=32768)
    parser.add_argument("--candidate-chunk-size", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--query-point-pool", action="store_true", default=True)
    parser.add_argument(
        "--no-query-point-pool",
        dest="query_point_pool",
        action="store_false",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="0 resolves to the requested full epochs on the DDP train split.",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--minimum-learning-rate", type=float, default=6e-6)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pairwise-weight", type=float, default=1.0)
    parser.add_argument("--topk-weight", type=float, default=2.0)
    parser.add_argument("--listwise-weight", type=float, default=1.0)
    parser.add_argument("--pairs-per-query", type=int, default=512)
    parser.add_argument("--positive-count", type=int, default=10)
    parser.add_argument("--topk-samples", type=int, default=256)
    parser.add_argument("--listwise-temperature", type=float, default=0.1)
    parser.add_argument("--feasibility-pair-weight", type=float, default=8.0)
    parser.add_argument("--top-pair-weight", type=float, default=2.0)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--train-max-parts", type=int, default=0)
    parser.add_argument("--test-max-parts", type=int, default=0)
    parser.add_argument("--eval-train-max-parts", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261217)
    arguments = parser.parse_args()
    if (
        arguments.pairwise_weight < 0
        or arguments.topk_weight < 0
        or arguments.listwise_weight < 0
    ):
        raise ValueError("ranking loss weights must be non-negative")
    if arguments.pairwise_weight + arguments.topk_weight + arguments.listwise_weight <= 0:
        raise ValueError("at least one ranking loss weight must be positive")

    distributed, rank, world_size, device = initialize_distributed()
    seed_everything(arguments.seed + rank)
    train_paths = discover_label_paths(arguments.train_dir)
    test_paths = discover_label_paths(arguments.test_dir)
    if arguments.train_max_parts > 0:
        train_paths = train_paths[:arguments.train_max_parts]
    if arguments.test_max_parts > 0:
        test_paths = test_paths[:arguments.test_max_parts]
    steps_per_epoch = math.ceil(len(train_paths) / world_size)
    max_steps = (
        arguments.max_steps
        if arguments.max_steps > 0
        else arguments.epochs * steps_per_epoch
    )
    model, model_config = build_model(
        arguments.checkpoint,
        device,
        arguments.dropout,
        arguments.candidate_chunk_size,
        arguments.query_point_pool,
    )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    config = checkpoint_config(arguments, model_config, max_steps)
    if rank == 0:
        (arguments.output_dir / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (arguments.output_dir / "split_manifest.json").write_text(
            json.dumps({
                "train_part_count": len(train_paths),
                "test_part_count": len(test_paths),
                "world_size": world_size,
                "steps_per_epoch": steps_per_epoch,
                "resolved_max_steps": max_steps,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if distributed:
        dist.barrier(device_ids=[torch.cuda.current_device()])

    wrapped_model: torch.nn.Module = model
    if distributed:
        wrapped_model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index],
            output_device=device.index,
            find_unused_parameters=False,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
    )

    def scheduled_lr(step: int) -> float:
        if step < arguments.warmup_steps:
            return arguments.learning_rate
        progress = min(
            1.0,
            (step - arguments.warmup_steps)
            / max(1, max_steps - arguments.warmup_steps),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return arguments.minimum_learning_rate + (
            arguments.learning_rate - arguments.minimum_learning_rate
        ) * cosine

    writer = None
    if rank == 0:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(arguments.output_dir / "tensorboard")
        except ModuleNotFoundError:
            writer = None

    generator = torch.Generator(device=device)
    generator.manual_seed(arguments.seed + rank)
    eval_paths = test_paths
    train_eval_paths = (
        train_paths[:arguments.eval_train_max_parts]
        if arguments.eval_train_max_parts > 0
        else train_paths
    )

    def run_evaluation(step: int) -> None:
        model.eval()
        evaluation = evaluate_distributed(
            model,
            eval_paths,
            arguments.point_count,
            device,
            distributed,
            rank,
            world_size,
        )
        if rank == 0:
            if evaluation is None:
                raise RuntimeError("rank 0 did not receive test evaluation")
            with (arguments.output_dir / "eval_metrics.jsonl").open(
                "a",
                encoding="utf-8",
            ) as handle:
                handle.write(json.dumps(
                    {"step": step, **evaluation},
                    ensure_ascii=False,
                ) + "\n")
            write_tensorboard(
                writer,
                "eval/test/recommendation",
                {
                    key: evaluation.get(key)
                    for key in [
                        "top1_feasible_rate",
                        "top5_feasible_rate",
                        "top10_feasible_rate",
                        "top1_near5",
                        "top5_near5",
                        "top10_near5",
                    ]
                },
                step,
            )
            write_tensorboard(
                writer,
                "eval/test/ranking",
                {
                    key: evaluation.get(key)
                    for key in [
                        "final_order_spearman",
                        "feasible_priority_accuracy",
                        "feasible_area_spearman",
                        "infeasible_violation_spearman",
                        "first_verified_rank",
                    ]
                },
                step,
            )
            write_tensorboard(
                writer,
                "eval/test/area",
                {
                    key: evaluation.get(key)
                    for key in [
                        "top1_selected_area_ratio",
                        "first_verified_area_ratio",
                    ]
                },
                step,
            )
        if train_eval_paths:
            train_evaluation = evaluate_distributed(
                model,
                train_eval_paths,
                arguments.point_count,
                device,
                distributed,
                rank,
                world_size,
            )
            if rank == 0:
                if train_evaluation is None:
                    raise RuntimeError(
                        "rank 0 did not receive train evaluation"
                    )
                with (arguments.output_dir / "train_eval_metrics.jsonl").open(
                    "a",
                    encoding="utf-8",
                ) as handle:
                    handle.write(json.dumps(
                        {"step": step, **train_evaluation},
                        ensure_ascii=False,
                    ) + "\n")
                write_tensorboard(
                    writer,
                    "eval/train/recommendation",
                    {
                        key: train_evaluation.get(key)
                        for key in [
                            "top1_feasible_rate",
                            "top5_feasible_rate",
                            "top1_near5",
                            "top5_near5",
                        ]
                    },
                    step,
                )
        model.train()

    if distributed:
        dist.barrier(device_ids=[torch.cuda.current_device()])
    run_evaluation(0)
    if distributed:
        dist.barrier(device_ids=[torch.cuda.current_device()])

    model.train()
    history_path = arguments.output_dir / "metrics.jsonl"
    log_sums: dict[str, float] | None = None
    log_count = 0
    started = time.monotonic()
    step = 0

    for epoch in range(math.ceil(max_steps / steps_per_epoch)):
        order = make_step_order(
            len(train_paths),
            world_size,
            arguments.seed,
            epoch,
        )
        for local_step in range(steps_per_epoch):
            if step >= max_steps:
                break
            step += 1
            path = train_paths[order[local_step * world_size + rank]]
            part = load_part(str(path))
            target_rank_np, feasible_np = compose_final_ranking_targets(part)
            target_rank = torch.from_numpy(target_rank_np).to(device)
            feasible = torch.from_numpy(feasible_np).to(device)
            points, directions, masks = prepare_part_tensors(
                part,
                arguments.point_count,
                device,
                augment=True,
                generator=generator,
            )
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = scheduled_lr(step)
            optimizer.zero_grad(set_to_none=True)
            scores = wrapped_model(
                points,
                directions,
                query_masks=masks,
            )
            loss_terms = direct_final_ranking_loss(
                scores,
                target_rank,
                feasible,
                pairwise_weight=arguments.pairwise_weight,
                topk_weight=arguments.topk_weight,
                listwise_weight=arguments.listwise_weight,
                pairs_per_query=arguments.pairs_per_query,
                positive_count=arguments.positive_count,
                topk_samples=arguments.topk_samples,
                listwise_temperature=arguments.listwise_temperature,
                feasibility_pair_weight=arguments.feasibility_pair_weight,
                top_pair_weight=arguments.top_pair_weight,
                generator=generator,
            )
            loss_terms["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            if log_sums is None:
                log_sums = {name: 0.0 for name in loss_terms}
            for name, value in loss_terms.items():
                log_sums[name] += float(value.detach())
            log_count += 1
            if step % arguments.log_every == 0 or step == max_steps:
                record = {
                    "step": step,
                    "epoch": step / steps_per_epoch,
                    "learning_rate": scheduled_lr(step),
                    "elapsed_seconds": time.monotonic() - started,
                    **{
                        name: value / log_count
                        for name, value in log_sums.items()
                    },
                }
                if rank == 0:
                    with history_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record) + "\n")
                    write_tensorboard(writer, "train", record, step)
                log_sums = {name: 0.0 for name in log_sums}
                log_count = 0

            if (
                arguments.checkpoint_every
                and step % arguments.checkpoint_every == 0
            ):
                if rank == 0:
                    torch.save({
                        "step": step,
                        "epoch": step / steps_per_epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": config,
                    }, arguments.output_dir / f"step_{step:08d}.pt")
                if distributed:
                    dist.barrier(device_ids=[torch.cuda.current_device()])

            if arguments.eval_every and step % arguments.eval_every == 0:
                if distributed:
                    dist.barrier(device_ids=[torch.cuda.current_device()])
                run_evaluation(step)
                if distributed:
                    dist.barrier(device_ids=[torch.cuda.current_device()])

    if rank == 0:
        torch.save({
            "step": max_steps,
            "epoch": max_steps / steps_per_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        }, arguments.output_dir / f"step_{max_steps:08d}.pt")
    if writer is not None:
        writer.flush()
        writer.close()
    if distributed:
        dist.barrier(device_ids=[torch.cuda.current_device()])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
