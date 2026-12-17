#!/usr/bin/env python3
"""Train a continuous query-violation area head on a frozen area backbone.

The area backbone ranks support area independently of the query.  The new
head predicts violation area in mm^2 for a part, build direction, and protected
surface set. The default feasibility rule uses that continuous prediction:

    predicted_violation_area <= max(1, 0.01 * protected_surface_area)

An optional independent BCE head can instead gate feasibility. In that mode,
area regression and ranking can be restricted to actual violation samples.
Recommended directions are ordered lexicographically: predicted feasible
directions by descending support-area score, then predicted infeasible
directions by ascending violation area.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from functools import lru_cache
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

try:
    from scipy.stats import spearmanr
except ModuleNotFoundError:  # pragma: no cover - metrics-only fallback
    spearmanr = None


LOG_AREA_FLOOR_MM2 = 0.25


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_label_paths(directory: Path) -> list[Path]:
    paths = sorted(directory.rglob("*.npz"))
    if not paths:
        raise ValueError(f"no label files below {directory}")
    return paths


@lru_cache(maxsize=8)
def load_part(path_string: str) -> dict[str, Any]:
    """Load one part and normalize scale without using any GT area."""
    path = Path(path_string)
    required = {
        "points",
        "normals",
        "directions",
        "layered_area_mm2",
        "protected_area_mm2",
        "query_surface_area_mm2",
        "query_tolerance_mm2",
        "query_ids",
        "query_point_offsets",
        "query_point_indices",
    }
    with np.load(path) as data:
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f"{path} is missing arrays: {missing}")
        points_raw = np.asarray(data["points"], dtype=np.float32)
        normals = np.asarray(data["normals"], dtype=np.float32)
        directions = np.asarray(data["directions"], dtype=np.float32)
        support_area = np.asarray(
            data["layered_area_mm2"], dtype=np.float32
        )
        violation_area = np.asarray(
            data["protected_area_mm2"], dtype=np.float32
        )
        query_surface_area = np.asarray(
            data["query_surface_area_mm2"], dtype=np.float32
        )
        query_tolerance = np.asarray(
            data["query_tolerance_mm2"], dtype=np.float32
        )
        query_ids = np.asarray(data["query_ids"], str).tolist()
        query_offsets = np.asarray(
            data["query_point_offsets"], dtype=np.int64
        )
        query_indices = np.asarray(
            data["query_point_indices"], dtype=np.int64
        )

    query_count = len(query_ids)
    direction_count = len(directions)
    if points_raw.shape != normals.shape or points_raw.ndim != 2:
        raise ValueError(f"bad point/normal shape in {path}")
    if violation_area.shape != (query_count, direction_count):
        raise ValueError(f"bad violation shape in {path}")
    if query_offsets.shape != (query_count + 1,):
        raise ValueError(f"bad query offsets in {path}")
    if query_surface_area.shape != (query_count,):
        raise ValueError(f"bad query surface area shape in {path}")
    if query_tolerance.shape != (query_count,):
        raise ValueError(f"bad query tolerance shape in {path}")

    center = points_raw.mean(axis=0, keepdims=True)
    radius = max(
        float(np.linalg.norm(points_raw - center, axis=1).max()),
        1e-6,
    )
    points = ((points_raw - center) / radius).astype(np.float32)
    normal_lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = (normals / np.maximum(normal_lengths, 1e-9)).astype(np.float32)
    direction_lengths = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = (
        directions / np.maximum(direction_lengths, 1e-9)
    ).astype(np.float32)
    expected_tolerance = np.maximum(1.0, 0.01 * query_surface_area)
    if not np.allclose(query_tolerance, expected_tolerance, rtol=1e-5, atol=1e-4):
        raise ValueError(f"inconsistent query tolerance in {path}")
    return {
        "path": str(path),
        "job_id": path.stem,
        "points": points,
        "normals": normals,
        "directions": directions,
        "support_area": support_area,
        "violation_area": violation_area,
        "query_surface_area": query_surface_area,
        "query_tolerance": query_tolerance,
        "query_ids": query_ids,
        "query_point_offsets": query_offsets,
        "query_point_indices": query_indices,
        "geometry_radius": radius,
    }


def build_query_masks(
    part: dict[str, Any],
    point_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select points and create one binary mask per query."""
    all_points = part["points"]
    if point_count == len(all_points):
        selected = np.arange(len(all_points), dtype=np.int64)
    elif point_count > len(all_points):
        raise ValueError("point_count cannot exceed the label point count")
    else:
        selected = np.linspace(
            0, len(all_points) - 1, point_count, dtype=np.int64
        )
    points = np.concatenate(
        [all_points[selected], part["normals"][selected]],
        axis=1,
    ).astype(np.float32)
    masks = np.zeros(
        (len(part["query_ids"]), point_count, 1),
        dtype=np.float32,
    )
    selected_coordinates = all_points[selected]
    for query_index in range(len(part["query_ids"])):
        start = int(part["query_point_offsets"][query_index])
        stop = int(part["query_point_offsets"][query_index + 1])
        query_points = part["query_point_indices"][start:stop]
        mask = np.isin(selected, query_points)
        if not mask.any() and len(query_points):
            query_cloud = all_points[query_points]
            centroid = query_cloud.mean(axis=0)
            nearest = min(16, len(selected))
            indices = np.argpartition(
                np.linalg.norm(selected_coordinates - centroid, axis=1),
                nearest - 1,
            )[:nearest]
            mask[indices] = True
        masks[query_index, mask, 0] = 1.0
    return points, masks


def random_rotation(
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Uniform SO(3) rotation generated from a random unit quaternion."""
    quaternion = torch.randn(4, generator=generator, device=device)
    quaternion = quaternion / quaternion.square().sum().sqrt().clamp_min(1e-9)
    w, x, y, z = quaternion
    return torch.stack(
        [
            torch.stack([1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)]),
            torch.stack([2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)]),
            torch.stack([2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]),
        ]
    )


def prepare_part_tensors(
    part: dict[str, Any],
    point_count: int,
    device: torch.device,
    augment: bool,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    violation = torch.from_numpy(part["violation_area"][None]).to(device)
    tolerance = torch.from_numpy(part["query_tolerance"]).to(device)
    return points, directions, masks, violation, tolerance


def backbone_feature_path(cache_dir: Path, part: dict[str, Any]) -> Path:
    return cache_dir / f"{part['job_id']}.npz"


def extract_backbone_features(
    model: PointDirectionInteractionScorer,
    part: dict[str, Any],
    point_count: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run the frozen geometry network once and return head inputs."""
    model.eval()
    points_np, masks_np = build_query_masks(part, point_count)
    points = torch.from_numpy(points_np[None]).to(device)
    directions = torch.from_numpy(part["directions"][None]).to(device)
    masks = torch.from_numpy(masks_np).to(device)
    with torch.inference_mode():
        area_scores, query_inputs = model.query_violation_inputs(
            points,
            directions,
            masks,
        )
    return (
        query_inputs.detach().cpu().numpy().astype(np.float32),
        area_scores[0].detach().cpu().numpy().astype(np.float32),
        float(part["geometry_radius"] ** 2),
    )


def load_or_extract_backbone_features(
    model: PointDirectionInteractionScorer,
    part: dict[str, Any],
    point_count: int,
    device: torch.device,
    cache_dir: Path,
    backbone_checkpoint: Path,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Load cached frozen features or compute and atomically store them."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = backbone_feature_path(cache_dir, part)
    expected_checkpoint = str(backbone_checkpoint.resolve())
    feature_signature = (
        f"{expected_checkpoint}|point_count={point_count}|"
        f"query_point_pool={int(model.query_point_pool)}|"
        f"candidate_chunk_size={model.candidate_chunk_size}"
    )
    if path.exists():
        with np.load(path) as data:
            saved_checkpoint = str(data["backbone_checkpoint"].item())
            if saved_checkpoint != expected_checkpoint:
                raise ValueError(
                    f"feature cache {path} belongs to {saved_checkpoint}, "
                    f"not {expected_checkpoint}"
                )
            saved_signature = str(data["feature_signature"].item())
            if saved_signature != feature_signature:
                raise ValueError(
                    f"feature cache {path} has signature "
                    f"{saved_signature}, expected {feature_signature}"
                )
            return (
                np.asarray(data["query_inputs"], dtype=np.float32),
                np.asarray(data["area_scores"], dtype=np.float32),
                float(data["radius_squared"].item()),
            )

    query_inputs, area_scores, radius_squared = extract_backbone_features(
        model,
        part,
        point_count,
        device,
    )
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez(
                handle,
                query_inputs=query_inputs,
                area_scores=area_scores,
                radius_squared=np.asarray(radius_squared, dtype=np.float32),
                backbone_checkpoint=np.asarray(expected_checkpoint),
                feature_signature=np.asarray(feature_signature),
            )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return query_inputs, area_scores, radius_squared


def precompute_feature_cache(
    model: PointDirectionInteractionScorer,
    paths: list[Path],
    point_count: int,
    device: torch.device,
    cache_dir: Path,
    backbone_checkpoint: Path,
    rank: int,
    world_size: int,
) -> None:
    local_paths = paths[rank::world_size]
    for index, path in enumerate(local_paths, start=1):
        part = load_part(str(path))
        load_or_extract_backbone_features(
            model,
            part,
            point_count,
            device,
            cache_dir,
            backbone_checkpoint,
        )
        if rank == 0 and (index % 20 == 0 or index == len(local_paths)):
            print(
                f"feature cache: {index}/{len(local_paths)} "
                f"(global {min(len(paths), index * world_size)}/{len(paths)})",
                flush=True,
            )


def violation_ranking_loss(
    predicted_log_area: torch.Tensor,
    target_log_area: torch.Tensor,
    target_area: torch.Tensor,
    tolerance: torch.Tensor,
    pairs_per_query: int,
    generator: torch.Generator,
    margin: float = 0.05,
    sample_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pairwise loss on continuous violation areas, with boundary emphasis."""
    query_count, direction_count = target_area.shape
    left_parts: list[torch.Tensor] = []
    right_parts: list[torch.Tensor] = []
    query_parts: list[torch.Tensor] = []

    if pairs_per_query:
        if sample_mask is None:
            query_ids = torch.arange(
                query_count, device=target_area.device
            ).repeat_interleave(pairs_per_query)
            left = torch.randint(
                0,
                direction_count,
                (query_count * pairs_per_query,),
                generator=generator,
                device=target_area.device,
            )
            right = torch.randint(
                0,
                direction_count,
                (query_count * pairs_per_query,),
                generator=generator,
                device=target_area.device,
            )
            left_parts.append(left)
            right_parts.append(right)
            query_parts.append(query_ids)
        else:
            for query_index in range(query_count):
                allowed = torch.nonzero(
                    sample_mask[query_index],
                    as_tuple=False,
                ).flatten()
                if len(allowed) < 2:
                    continue
                left = allowed[
                    torch.randint(
                        0,
                        len(allowed),
                        (pairs_per_query,),
                        generator=generator,
                        device=target_area.device,
                    )
                ]
                right = allowed[
                    torch.randint(
                        0,
                        len(allowed),
                        (pairs_per_query,),
                        generator=generator,
                        device=target_area.device,
                    )
                ]
                left_parts.append(left)
                right_parts.append(right)
                query_parts.append(
                    torch.full_like(left, query_index)
                )

    # Add a smaller number of explicitly feasible/infeasible cross-boundary
    # pairs for the unconditional area head. A masked head is conditional on
    # a violation, so boundary pairs are handled by the BCE classifier.
    if sample_mask is None:
        boundary_pairs = min(64, max(8, pairs_per_query // 4))
        for query_index in range(query_count):
            feasible_ids = torch.nonzero(
                target_area[query_index] <= tolerance[query_index],
                as_tuple=False,
            ).flatten()
            infeasible_ids = torch.nonzero(
                target_area[query_index] > tolerance[query_index],
                as_tuple=False,
            ).flatten()
            if not len(feasible_ids) or not len(infeasible_ids):
                continue
            left = feasible_ids[
                torch.randint(
                    0, len(feasible_ids), (boundary_pairs,),
                    generator=generator, device=target_area.device,
                )
            ]
            right = infeasible_ids[
                torch.randint(
                    0, len(infeasible_ids), (boundary_pairs,),
                    generator=generator, device=target_area.device,
                )
            ]
            left_parts.append(left)
            right_parts.append(right)
            query_parts.append(
                torch.full_like(left, query_index)
            )

    if not left_parts:
        return torch.sum(predicted_log_area * 0.0)
    query_index = torch.cat(query_parts)
    left = torch.cat(left_parts)
    right = torch.cat(right_parts)
    target_left = target_log_area[query_index, left]
    target_right = target_log_area[query_index, right]
    valid = (target_left - target_right).abs() > 1e-6
    if not valid.any():
        return torch.sum(predicted_log_area * 0.0)
    query_index = query_index[valid]
    left = left[valid]
    right = right[valid]
    target_left = target_left[valid]
    target_right = target_right[valid]

    # If the right direction has a larger target, the left direction must
    # receive the smaller predicted area.  Multiplying by this sign turns both
    # directions into the same "smaller predicted area" objective.
    desired_sign = torch.sign(target_right - target_left)
    predicted_difference = (
        predicted_log_area[query_index, left]
        - predicted_log_area[query_index, right]
    )
    losses = F.softplus(margin + desired_sign * predicted_difference)
    target_gap = (target_right - target_left).abs()
    boundary = (
        (target_area[query_index, left] <= tolerance[query_index])
        != (target_area[query_index, right] <= tolerance[query_index])
    ).to(losses.dtype)
    zero_contrast = (
        (target_area[query_index, left] == 0)
        != (target_area[query_index, right] == 0)
    ).to(losses.dtype)
    weights = 1.0 + 0.25 * target_gap.clamp_max(2.0)
    weights = weights + 2.0 * boundary + 0.5 * zero_contrast
    return torch.sum(losses * weights) / weights.sum().clamp_min(1e-6)


def violation_score_ranking_loss(
    predicted_scores: torch.Tensor,
    target_area: torch.Tensor,
    tolerance: torch.Tensor,
    pairs_per_query: int,
    generator: torch.Generator,
    margin: float = 0.1,
) -> torch.Tensor:
    """Rank smaller violation areas with larger predicted scores.

    Every query contributes global pairs and additional pairs drawn only from
    actual violations. Equal-area pairs are ignored because they define no
    relative preference.
    """
    if pairs_per_query <= 0:
        return torch.sum(predicted_scores * 0.0)
    query_count, direction_count = target_area.shape
    all_indices = torch.arange(
        direction_count,
        device=target_area.device,
    )
    left_parts: list[torch.Tensor] = []
    right_parts: list[torch.Tensor] = []
    query_parts: list[torch.Tensor] = []
    weight_parts: list[torch.Tensor] = []

    def append_pairs(
        query_index: int,
        allowed: torch.Tensor,
        weight: float,
    ) -> None:
        if len(allowed) < 2:
            return
        left = allowed[
            torch.randint(
                0,
                len(allowed),
                (pairs_per_query,),
                generator=generator,
                device=target_area.device,
            )
        ]
        right = allowed[
            torch.randint(
                0,
                len(allowed),
                (pairs_per_query,),
                generator=generator,
                device=target_area.device,
            )
        ]
        left_parts.append(left)
        right_parts.append(right)
        query_parts.append(torch.full_like(left, query_index))
        weight_parts.append(
            torch.full(
                (pairs_per_query,),
                weight,
                dtype=predicted_scores.dtype,
                device=predicted_scores.device,
            )
        )

    for query_index in range(query_count):
        append_pairs(query_index, all_indices, 1.0)
        violating = torch.nonzero(
            target_area[query_index] > tolerance[query_index],
            as_tuple=False,
        ).flatten()
        append_pairs(query_index, violating, 4.0)

    if not left_parts:
        return torch.sum(predicted_scores * 0.0)
    query_index = torch.cat(query_parts)
    left = torch.cat(left_parts)
    right = torch.cat(right_parts)
    pair_weight = torch.cat(weight_parts)
    target_log = torch.log1p(
        torch.stack(
            (
                target_area[query_index, left],
                target_area[query_index, right],
            ),
            dim=1,
        ) / LOG_AREA_FLOOR_MM2
    )
    # Positive means the right candidate has more violation, so the left
    # candidate should receive the larger ranking score.
    target_gap = target_log[:, 1] - target_log[:, 0]
    valid = target_gap.abs() > 1e-6
    if not valid.any():
        return torch.sum(predicted_scores * 0.0)
    query_index = query_index[valid]
    left = left[valid]
    right = right[valid]
    pair_weight = pair_weight[valid]
    target_gap = target_gap[valid]
    predicted_gap = (
        predicted_scores[query_index, left]
        - predicted_scores[query_index, right]
    )
    losses = F.softplus(
        margin - torch.sign(target_gap) * predicted_gap
    )
    widths = pair_weight * (
        1.0 + 0.25 * target_gap.abs().clamp_max(2.0)
    )
    return torch.sum(losses * widths) / widths.sum().clamp_min(1e-6)


def violation_masked_ranking_losses(
    predicted_scores: torch.Tensor,
    target_area: torch.Tensor,
    tolerance: torch.Tensor,
    pairs_per_query: int,
    topk_positive_count: int,
    topk_samples: int,
    listwise_temperature: float,
    generator: torch.Generator,
    margin: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return pairwise, Top-K and listwise loss on actual violations only.

    Feasibility is supervised separately by BCE. Restricting this head to
    actual violations avoids spending capacity on the feasible/violating
    boundary and makes the three components directly comparable with the
    ordinary support-area ranking recipe.
    """
    pairwise_terms: list[torch.Tensor] = []
    topk_terms: list[torch.Tensor] = []
    listwise_terms: list[torch.Tensor] = []
    zero = torch.zeros((), device=predicted_scores.device)

    for query_index in range(target_area.shape[0]):
        violating_indices = torch.nonzero(
            target_area[query_index] > tolerance[query_index],
            as_tuple=False,
        ).flatten()
        if len(violating_indices) < 2:
            continue

        scores = predicted_scores[query_index, violating_indices]
        areas = target_area[query_index, violating_indices]
        log_areas = torch.log1p(areas / LOG_AREA_FLOOR_MM2)
        lower = log_areas.min()
        span = log_areas.max() - lower
        if span <= 1e-6:
            continue

        # Higher target score means less violation, matching the ordinary
        # support-area head's convention.
        target_scores = (log_areas.max() - log_areas) / span

        if pairs_per_query > 0:
            candidate_count = len(violating_indices)
            left = torch.randint(
                0,
                candidate_count,
                (pairs_per_query,),
                generator=generator,
                device=predicted_scores.device,
            )
            right = torch.randint(
                0,
                candidate_count,
                (pairs_per_query,),
                generator=generator,
                device=predicted_scores.device,
            )
            target_gap = target_scores[left] - target_scores[right]
            valid = target_gap.abs() > 1e-6
            if valid.any():
                pairwise_terms.append(F.softplus(
                    margin
                    - torch.sign(target_gap[valid])
                    * (scores[left][valid] - scores[right][valid])
                ).mean())

        if topk_positive_count > 0 and topk_samples > 0:
            topk_terms.append(topk_pairwise_loss(
                scores[None, :],
                target_scores[None, :],
                topk_positive_count,
                topk_samples,
            ))

        if listwise_temperature > 0:
            listwise_terms.append(listwise_softmax_loss(
                scores[None, :],
                target_scores[None, :],
                listwise_temperature,
            ))

    def mean_term(terms: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(terms).mean() if terms else zero

    return (
        mean_term(pairwise_terms),
        mean_term(topk_terms),
        mean_term(listwise_terms),
    )


def build_model(
    checkpoint_path: Path,
    device: torch.device,
    query_point_pool: bool,
    dropout: float,
    candidate_chunk_size: int,
    enable_violation_classifier: bool,
    enable_violation_area_head: bool = True,
    enable_violation_ranking_head: bool = False,
) -> PointDirectionInteractionScorer:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    backbone_config = checkpoint.get("config", {})
    if not isinstance(backbone_config, dict):
        backbone_config = {}
    architecture = str(
        backbone_config.get("architecture", "point_direction")
    )
    if architecture not in {
        "point_direction",
        "pointnet_point_direction",
        "point_direction_multistage",
    }:
        raise ValueError(
            f"query violation training requires a point-direction area "
            f"backbone, got {architecture}"
        )
    score_head_style = (
        "mlp"
        if any(key.startswith("score_head.0.") for key in state_dict)
        else "linear"
    )
    model = PointDirectionInteractionScorer(
        point_channels=int(backbone_config.get("point_channels", 6)),
        point_embedding_dim=int(
            backbone_config.get(
                "interaction_point_dim",
                backbone_config.get("point_embedding_dim", 128),
            )
        ),
        interaction_hidden_dim=int(
            backbone_config.get("interaction_hidden_dim", 64)
        ),
        direction_hidden_dim=int(
            backbone_config.get("direction_hidden_dim", 128)
        ),
        candidate_chunk_size=candidate_chunk_size,
        dropout=dropout,
        enable_query_head=enable_violation_classifier,
        query_point_pool=query_point_pool,
        enable_violation_area_head=enable_violation_area_head,
        violation_area_hidden_dim=128,
        enable_violation_ranking_head=enable_violation_ranking_head,
        violation_ranking_hidden_dim=128,
        score_head_style=score_head_style,
        point_encoder_hidden_dims=tuple(
            backbone_config.get(
                "point_encoder_hidden_dims",
                (64, 128),
            )
        ),
        direction_mlp_layers=int(
            backbone_config.get("direction_mlp_layers", 2)
        ),
        condition_refine_layers=int(
            backbone_config.get("condition_refine_layers", 1)
        ),
        score_head_hidden_dims=tuple(
            backbone_config.get(
                "score_head_hidden_dims",
                (128, 64),
            )
        ),
    ).to(device)
    incompatible = model.load_state_dict(state_dict, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith((
            "violation_area_head.",
            "violation_ranking_head.",
            "query_head.",
        ))
    ]
    if unexpected or missing:
        raise RuntimeError(
            f"checkpoint mismatch: missing={missing}, unexpected={unexpected}"
        )
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith((
            "violation_area_head.",
            "violation_ranking_head.",
            "query_head.",
        ))
    return model


def checkpoint_config(arguments: argparse.Namespace) -> dict[str, Any]:
    return {
        "name": arguments.name,
        "backbone_checkpoint": str(arguments.checkpoint),
        "resume_from": (
            str(arguments.resume_from)
            if arguments.resume_from is not None
            else None
        ),
        "train_dir": str(arguments.train_dir),
        "test_dir": str(arguments.test_dir),
        "architecture": "point_direction",
        "point_count": arguments.point_count,
        "direction_count": 256,
        "candidate_chunk_size": arguments.candidate_chunk_size,
        "frozen": "area backbone",
        "trainable": (
            "violation-area ranking head + BCE violation classifier"
            if arguments.violation_ranking_only
            else (
                "continuous query violation-area head + BCE violation classifier"
                if arguments.violation_classification_weight > 0.0
                else "continuous query violation-area head"
            )
        ),
        "violation_classifier_enabled": (
            arguments.violation_classification_weight > 0.0
        ),
        "violation_classification_weight": (
            arguments.violation_classification_weight
        ),
        "violation_ranking_only": bool(arguments.violation_ranking_only),
        "violation_ranking_head_weight": (
            arguments.violation_ranking_head_weight
        ),
        "violation_ranking_pairwise_weight": (
            arguments.violation_ranking_pairwise_weight
        ),
        "violation_ranking_loss_mode": arguments.violation_ranking_loss_mode,
        "violation_ranking_topk_weight": (
            arguments.violation_ranking_topk_weight
        ),
        "violation_ranking_listwise_weight": (
            arguments.violation_ranking_listwise_weight
        ),
        "violation_ranking_positive_count": (
            arguments.violation_ranking_positive_count
        ),
        "violation_ranking_topk_samples": (
            arguments.violation_ranking_topk_samples
        ),
        "violation_ranking_listwise_temperature": (
            arguments.violation_ranking_listwise_temperature
        ),
        "area_positive_only": bool(arguments.area_positive_only),
        "query_point_pool": bool(arguments.query_point_pool),
        "query_support_angle_feature": False,
        "violation_area_hidden_dim": 128,
        "violation_ranking_hidden_dim": 128,
        "dropout": arguments.dropout,
        "learning_rate": arguments.learning_rate,
        "minimum_learning_rate": arguments.minimum_learning_rate,
        "max_steps": arguments.max_steps,
        "accumulate_steps": arguments.accumulate_steps,
        "log_area_floor_mm2": LOG_AREA_FLOOR_MM2,
        "area_regression_weight": arguments.area_regression_weight,
        "area_ranking_weight": arguments.area_ranking_weight,
        "pairs_per_query": arguments.pairs_per_query,
        "eval_train_max_parts": arguments.eval_train_max_parts,
        "feature_cache_dir": (
            str(arguments.feature_cache_dir)
            if arguments.feature_cache_dir is not None
            else None
        ),
        "feature_cache_augmentation": False,
        "query_rule": "violation <= max(1 mm^2, 0.01 * protected_surface_area)",
        "recommendation_order": (
            "predicted feasible by descending support-area score; "
            "then predicted infeasible by descending violation-ranking "
            "score and descending support-area score as lexicographic "
            "tie-break"
            if arguments.violation_ranking_only
            else (
                "predicted feasible by descending support-area score, "
                "then predicted infeasible by ascending violation area"
            )
        ),
    }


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


def safe_rank_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if (
        spearmanr is None
        or len(left) < 3
        or np.allclose(left, left[0])
        or np.allclose(right, right[0])
    ):
        return None
    value = float(spearmanr(left, right).statistic)
    return value if math.isfinite(value) else None


def mean(values: list[float]) -> float | None:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def query_category(query_id: str) -> str:
    if query_id.startswith("feature_"):
        return "feature"
    if query_id == "all_recognized_internal_cylinders":
        return "all_cylinders"
    if query_id == "all_support_source_faces":
        return "all_support"
    if query_id.startswith("support_"):
        return "support_region"
    return "other"


def summarize_query_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-query observations into the experiment metric groups."""
    solvable = [row for row in records if row["solvable"]]
    unsolvable = [row for row in records if not row["solvable"]]
    tp = sum(int(row["tp"]) for row in records)
    tn = sum(int(row["tn"]) for row in records)
    fp = sum(int(row["fp"]) for row in records)
    fn = sum(int(row["fn"]) for row in records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    def average(name: str) -> float | None:
        return mean([
            float(row[name])
            for row in records
            if name in row and row[name] is not None
        ])

    summary: dict[str, Any] = {
        "query_count": len(records),
        "solvable_query_count": len(solvable),
        "unsolvable_query_count": len(unsolvable),
        "feasibility_precision": precision,
        "feasibility_recall": recall,
        "feasibility_balanced_accuracy": 0.5 * (recall + specificity),
        "feasibility_f1": f1,
    }
    for name in [
        "violation_spearman",
        "violation_mae_mm2",
        "violation_positive_mae_mm2",
        "violation_conditional_mae_mm2",
        "violation_conditional_rmse_mm2",
        "violation_conditional_spearman",
        "violation_ranking_spearman",
        "violation_ranking_global_spearman",
        "violation_rmse_mm2",
        "violation_log_mae",
        "area_only_top1_near5",
        "area_only_top5_near5",
        "top1_predicted_feasible",
        "top1_feasible_rate",
        "top5_feasible_rate",
        "top10_feasible_rate",
        "top1_near5",
        "top5_near5",
        "top10_near5",
        "top1_near10",
        "top5_near10",
        "top10_near10",
        "top1_area_ratio",
        "first_verified_area_ratio",
        "top1_actual_violation_mm2",
        "first_verified_rank",
        "no_solution_false_feasible_top1",
    ]:
        summary[name] = average(name)
    return summary


def evaluate_model(
    model: PointDirectionInteractionScorer,
    paths: list[Path],
    point_count: int,
    device: torch.device,
    feature_cache_dir: Path | None = None,
    backbone_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Evaluate direct query-aware recommendations without geometry post-check."""
    model.eval()
    records: list[dict[str, Any]] = []
    support_correlations: list[float] = []
    started = time.monotonic()
    with torch.no_grad():
        for path in paths:
            part = load_part(str(path))
            if feature_cache_dir is not None:
                if backbone_checkpoint is None:
                    raise ValueError("feature cache evaluation requires checkpoint")
                query_inputs_np, area_scores_np, radius_squared = (
                    load_or_extract_backbone_features(
                        model,
                        part,
                        point_count,
                        device,
                        feature_cache_dir,
                        backbone_checkpoint,
                    )
                )
                query_inputs = torch.from_numpy(query_inputs_np).to(device)
                normalized_violation = (
                    F.softplus(
                        model.violation_area_head(query_inputs).squeeze(-1)
                    )
                    if model.violation_area_head is not None
                    else None
                )
                violation_logits = (
                    model.query_head(query_inputs).squeeze(-1)
                    if model.query_head is not None
                    else None
                )
                violation_ranking_scores = (
                    model.violation_ranking_head(query_inputs).squeeze(-1)
                    if model.violation_ranking_head is not None
                    else None
                )
                area_scores = torch.from_numpy(
                    area_scores_np[None]
                ).to(device).expand(len(part["query_ids"]), -1)
            else:
                points_np, masks_np = build_query_masks(part, point_count)
                points = torch.from_numpy(points_np[None]).to(device)
                directions = torch.from_numpy(part["directions"][None]).to(device)
                masks = torch.from_numpy(masks_np).to(device)
                if model.violation_ranking_head is not None:
                    (
                        area_scores,
                        violation_logits,
                        violation_ranking_scores,
                    ) = model.forward_query_violation_ranking_batch(
                        points,
                        directions,
                        masks,
                    )
                    normalized_violation = None
                elif model.query_head is not None:
                    (
                        area_scores,
                        normalized_violation,
                        violation_logits,
                    ) = model.forward_query_violation_batch(
                        points,
                        directions,
                        masks,
                        return_violation_logits=True,
                    )
                    violation_ranking_scores = None
                else:
                    area_scores, normalized_violation = (
                        model.forward_query_violation_batch(
                            points, directions, masks
                        )
                    )
                    violation_logits = None
                    violation_ranking_scores = None
                radius_squared = part["geometry_radius"] ** 2
            predicted_violation = (
                normalized_violation.cpu().numpy() * radius_squared
                if normalized_violation is not None
                else None
            )
            predicted_violation_probability = (
                torch.sigmoid(violation_logits).cpu().numpy()
                if violation_logits is not None
                else None
            )
            predicted_ranking_scores = (
                violation_ranking_scores.cpu().numpy()
                if violation_ranking_scores is not None
                else None
            )
            area_scores_np = area_scores.cpu().numpy()
            target_violation = part["violation_area"]
            support_area = part["support_area"]
            tolerance = part["query_tolerance"]

            support_rho = safe_rank_correlation(
                -area_scores_np[0], support_area
            )
            if support_rho is not None:
                support_correlations.append(support_rho)
            for query_index, query_id in enumerate(part["query_ids"]):
                target_v = target_violation[query_index]
                predicted_v = (
                    predicted_violation[query_index]
                    if predicted_violation is not None
                    else None
                )
                ranking_score = (
                    predicted_ranking_scores[query_index]
                    if predicted_ranking_scores is not None
                    else None
                )
                scores = area_scores_np[query_index]
                actual_feasible = target_v <= tolerance[query_index]
                predicted_feasible = (
                    predicted_violation_probability[query_index] < 0.5
                    if predicted_violation_probability is not None
                    else predicted_v <= tolerance[query_index]
                )
                record: dict[str, Any] = {
                    "query_id": query_id,
                    "category": query_category(query_id),
                    "solvable": bool(actual_feasible.any()),
                    "tp": int(np.sum(actual_feasible & predicted_feasible)),
                    "tn": int(np.sum(~actual_feasible & ~predicted_feasible)),
                    "fp": int(np.sum(~actual_feasible & predicted_feasible)),
                    "fn": int(np.sum(actual_feasible & ~predicted_feasible)),
                }
                if ranking_score is not None:
                    record["violation_ranking_global_spearman"] = (
                        safe_rank_correlation(-ranking_score, target_v)
                    )
                conditional = target_v > tolerance[query_index]
                if ranking_score is not None and conditional.any():
                    record["violation_ranking_spearman"] = (
                        safe_rank_correlation(
                            -ranking_score[conditional],
                            target_v[conditional],
                        )
                    )
                if predicted_v is not None:
                    record["violation_spearman"] = safe_rank_correlation(
                        predicted_v, target_v
                    )
                    error = predicted_v - target_v
                    record["violation_mae_mm2"] = float(
                        np.mean(np.abs(error))
                    )
                    positive = target_v > 0
                    if positive.any():
                        record["violation_positive_mae_mm2"] = float(
                            np.mean(np.abs(error[positive]))
                        )
                    record["violation_rmse_mm2"] = float(
                        np.sqrt(np.mean(error ** 2))
                    )
                    record["violation_log_mae"] = float(np.mean(np.abs(
                        np.log1p(predicted_v / LOG_AREA_FLOOR_MM2)
                        - np.log1p(target_v / LOG_AREA_FLOOR_MM2)
                    )))
                    if conditional.any():
                        conditional_error = error[conditional]
                        record["violation_conditional_mae_mm2"] = float(
                            np.mean(np.abs(conditional_error))
                        )
                        record["violation_conditional_rmse_mm2"] = float(
                            np.sqrt(np.mean(conditional_error ** 2))
                        )
                        record["violation_conditional_spearman"] = (
                            safe_rank_correlation(
                                predicted_v[conditional],
                                target_v[conditional],
                            )
                        )

                area_order = np.argsort(-scores)
                actual_area_order = np.argsort(support_area)
                record["area_only_top1_near5"] = float(
                    support_area[area_order[0]]
                    <= support_area[actual_area_order[0]] * 1.05 + 1e-9
                )
                record["area_only_top5_near5"] = float(any(
                    support_area[index]
                    <= support_area[actual_area_order[0]] * 1.05 + 1e-9
                    for index in area_order[:5]
                ))

                feasible_indices = np.flatnonzero(predicted_feasible)
                infeasible_indices = np.flatnonzero(~predicted_feasible)
                feasible_order = feasible_indices[
                    np.argsort(
                        -scores[feasible_indices],
                        kind="stable",
                    )
                ]
                if ranking_score is not None:
                    infeasible_order = infeasible_indices[
                        np.lexsort((
                            -scores[infeasible_indices],
                            -ranking_score[infeasible_indices],
                        ))
                    ]
                else:
                    infeasible_order = infeasible_indices[
                        np.lexsort((
                            -scores[infeasible_indices],
                            predicted_v[infeasible_indices],
                        ))
                    ]
                order = np.concatenate([
                    feasible_order,
                    infeasible_order,
                ])
                record["top1_predicted_feasible"] = float(
                    predicted_feasible[order[0]]
                )
                record["top1_actual_violation_mm2"] = float(
                    target_v[order[0]]
                )
                if record["solvable"]:
                    oracle = float(support_area[actual_feasible].min())
                    near05 = actual_feasible & (
                        support_area <= oracle * 1.05 + 1e-9
                    )
                    near10 = actual_feasible & (
                        support_area <= oracle * 1.10 + 1e-9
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
                    for count, selected in (
                        (1, order[:1]),
                        (5, order[:5]),
                        (10, order[:10]),
                    ):
                        record[f"top{count}_near5"] = float(
                            near05[selected].any()
                        )
                        record[f"top{count}_near10"] = float(
                            near10[selected].any()
                        )
                    if actual_feasible[order[0]] and oracle > 1e-9:
                        record["top1_area_ratio"] = float(
                            support_area[order[0]] / oracle
                        )
                    first_verified = next((
                        rank
                        for rank, direction_index in enumerate(order, start=1)
                        if actual_feasible[direction_index]
                    ), None)
                    if first_verified is not None:
                        verified_direction = order[first_verified - 1]
                        record["first_verified_rank"] = float(first_verified)
                        if oracle > 1e-9:
                            record["first_verified_area_ratio"] = float(
                                support_area[verified_direction] / oracle
                            )
                else:
                    record["no_solution_false_feasible_top1"] = float(
                        predicted_feasible[order[0]]
                    )
                records.append(record)

    summary = summarize_query_records(records)
    summary["part_count"] = len(paths)
    summary["support_spearman"] = mean(support_correlations)
    summary["seconds"] = time.monotonic() - started
    categories = sorted({row["category"] for row in records})
    summary["query_groups"] = {
        category: summarize_query_records([
            row for row in records if row["category"] == category
        ])
        for category in categories
    }
    return summary


def write_tensorboard(
    writer: Any,
    prefix: str,
    metrics: dict[str, Any],
    step: int,
) -> None:
    if writer is None:
        return
    for name, value in metrics.items():
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            writer.add_scalar(f"{prefix}/{name}", float(value), step)


def write_evaluation_groups(
    writer: Any,
    prefix: str,
    evaluation: dict[str, Any],
    step: int,
) -> None:
    write_tensorboard(writer, f"{prefix}/feasibility", {
        key: evaluation.get(key)
        for key in [
            "feasibility_precision",
            "feasibility_recall",
            "feasibility_balanced_accuracy",
            "feasibility_f1",
            "no_solution_false_feasible_top1",
        ]
        if evaluation.get(key) is not None
    }, step)
    write_tensorboard(writer, f"{prefix}/recommendation", {
        key: evaluation.get(key)
        for key in [
            "top1_predicted_feasible",
            "top1_feasible_rate",
            "top5_feasible_rate",
            "top10_feasible_rate",
            "top1_near5",
            "top5_near5",
            "top10_near5",
            "top1_near10",
            "top5_near10",
            "top10_near10",
        ]
        if evaluation.get(key) is not None
    }, step)
    write_tensorboard(writer, f"{prefix}/area", {
        key: evaluation.get(key)
        for key in [
            "top1_area_ratio",
            "first_verified_area_ratio",
            "top1_actual_violation_mm2",
            "violation_mae_mm2",
            "violation_positive_mae_mm2",
            "violation_conditional_mae_mm2",
            "violation_conditional_rmse_mm2",
            "violation_rmse_mm2",
        ]
        if evaluation.get(key) is not None
    }, step)
    write_tensorboard(writer, f"{prefix}/ranking", {
        key: evaluation.get(key)
        for key in [
            "support_spearman",
            "violation_spearman",
            "violation_conditional_spearman",
            "violation_ranking_spearman",
            "violation_ranking_global_spearman",
            "violation_log_mae",
            "first_verified_rank",
        ]
        if evaluation.get(key) is not None
    }, step)


def write_evaluation_tensorboard(
    writer: Any,
    group: str,
    evaluation: dict[str, Any],
    step: int,
) -> None:
    write_evaluation_groups(writer, f"{group}/overall", evaluation, step)
    for category, group_metrics in evaluation.get("query_groups", {}).items():
        write_evaluation_groups(
            writer,
            f"{group}/by_query/{category}",
            group_metrics,
            step,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--resume-from",
        type=Path,
        help=(
            "Resume the query violation-area head from an independently saved "
            "step checkpoint while keeping the original cosine schedule."
        ),
    )
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default="query_violation_area")
    parser.add_argument("--point-count", type=int, default=32768)
    parser.add_argument("--candidate-chunk-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--query-point-pool", action="store_true", default=True)
    parser.add_argument(
        "--no-query-point-pool",
        dest="query_point_pool",
        action="store_false",
    )
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--accumulate-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--minimum-learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--area-regression-weight", type=float, default=1.0)
    parser.add_argument("--area-ranking-weight", type=float, default=0.5)
    parser.add_argument(
        "--violation-classification-weight",
        type=float,
        default=0.0,
        help=(
            "BCE weight for an independent violation classifier. Zero keeps "
            "the original area-only experiment."
        ),
    )
    parser.add_argument(
        "--area-positive-only",
        action="store_true",
        help=(
            "Train area regression/ranking only on directions whose actual "
            "violation area exceeds the query tolerance."
        ),
    )
    parser.add_argument(
        "--violation-ranking-head-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for an independent violation-ranking score head. The head "
            "is trained with ranking loss only and never predicts mm^2."
        ),
    )
    parser.add_argument(
        "--violation-ranking-loss-mode",
        choices=("weighted_global", "masked_violation"),
        default="weighted_global",
        help=(
            "weighted_global preserves the original all-direction weighted "
            "pairwise loss; masked_violation ranks actual violations only "
            "with pairwise, Top-K and optional listwise terms."
        ),
    )
    parser.add_argument(
        "--violation-ranking-pairwise-weight",
        type=float,
        default=0.5,
        help="Pairwise weight within actual violating directions.",
    )
    parser.add_argument(
        "--violation-ranking-topk-weight",
        type=float,
        default=2.0,
        help="Top-K pairwise weight within actual violating directions.",
    )
    parser.add_argument(
        "--violation-ranking-listwise-weight",
        type=float,
        default=0.0,
        help="Optional listwise weight within actual violating directions.",
    )
    parser.add_argument(
        "--violation-ranking-positive-count",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--violation-ranking-topk-samples",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--violation-ranking-listwise-temperature",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--violation-ranking-only",
        action="store_true",
        help=(
            "Train only BCE feasibility and violation ranking heads. No "
            "violation-area numeric output is produced."
        ),
    )
    parser.add_argument("--pairs-per-query", type=int, default=256)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument(
        "--eval-max-parts",
        type=int,
        default=0,
        help="0 evaluates the complete test split; positive values diagnose speed.",
    )
    parser.add_argument(
        "--eval-train-max-parts",
        type=int,
        default=512,
        help=(
            "Maximum training parts reported on each evaluation when using "
            "the feature cache. Use 0 to evaluate the complete training split."
        ),
    )
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--feature-cache-dir",
        type=Path,
        help=(
            "Cache frozen-backbone head inputs here. Strongly recommended for "
            "multi-epoch training on the 32768-point dataset."
        ),
    )
    parser.add_argument(
        "--prepare-features-only",
        action="store_true",
        help=(
            "Populate the feature cache for both train and test splits with "
            "all DDP ranks, then exit without training."
        ),
    )
    parser.add_argument("--seed", type=int, default=20261216)
    arguments = parser.parse_args()

    distributed, rank, world_size, device = initialize_distributed()
    seed_everything(arguments.seed + rank)
    enable_violation_classifier = (
        arguments.violation_classification_weight > 0.0
    )
    enable_violation_ranking_head = (
        arguments.violation_ranking_head_weight > 0.0
    )
    if arguments.violation_ranking_only:
        if not enable_violation_classifier:
            raise ValueError(
                "--violation-ranking-only requires a positive BCE weight"
            )
        if not enable_violation_ranking_head:
            raise ValueError(
                "--violation-ranking-only requires a positive "
                "--violation-ranking-head-weight"
            )
    if (
        arguments.violation_ranking_pairwise_weight < 0
        or arguments.violation_ranking_topk_weight < 0
        or arguments.violation_ranking_listwise_weight < 0
    ):
        raise ValueError("violation ranking loss weights must be non-negative")
    if arguments.violation_ranking_positive_count < 1:
        raise ValueError(
            "--violation-ranking-positive-count must be positive"
        )
    if arguments.violation_ranking_topk_samples < 1:
        raise ValueError("--violation-ranking-topk-samples must be positive")
    if arguments.violation_ranking_listwise_temperature <= 0:
        raise ValueError(
            "--violation-ranking-listwise-temperature must be positive"
        )
    if arguments.area_positive_only and not enable_violation_classifier:
        raise ValueError(
            "--area-positive-only requires a positive "
            "--violation-classification-weight"
        )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(
        arguments.checkpoint,
        device,
        arguments.query_point_pool,
        arguments.dropout,
        arguments.candidate_chunk_size,
        enable_violation_classifier,
        enable_violation_area_head=not arguments.violation_ranking_only,
        enable_violation_ranking_head=enable_violation_ranking_head,
    )
    resume_state: dict[str, Any] | None = None
    resume_step = 0
    if arguments.resume_from is not None:
        resume_state = torch.load(
            arguments.resume_from,
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(resume_state["model_state_dict"], strict=True)
        resume_step = int(resume_state["step"])
        if resume_step >= arguments.max_steps:
            raise ValueError(
                f"resume step {resume_step} must be smaller than "
                f"max_steps {arguments.max_steps}"
            )
    train_paths = discover_label_paths(arguments.train_dir)
    test_paths = discover_label_paths(arguments.test_dir)
    if arguments.prepare_features_only:
        if arguments.feature_cache_dir is None:
            raise ValueError(
                "--prepare-features-only requires --feature-cache-dir"
            )
        precompute_feature_cache(
            model,
            train_paths,
            arguments.point_count,
            device,
            arguments.feature_cache_dir,
            arguments.checkpoint,
            rank,
            world_size,
        )
        precompute_feature_cache(
            model,
            test_paths,
            arguments.point_count,
            device,
            arguments.feature_cache_dir,
            arguments.checkpoint,
            rank,
            world_size,
        )
        if distributed:
            dist.barrier(device_ids=[torch.cuda.current_device()])
            dist.destroy_process_group()
        return

    wrapped_model: torch.nn.Module = model
    if distributed:
        wrapped_model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index],
            output_device=device.index,
            find_unused_parameters=False,
        )
    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
    )

    def learning_rate_multiplier(step: int) -> float:
        if step < arguments.warmup_steps:
            return 1.0
        progress = min(
            1.0,
            (step - arguments.warmup_steps)
            / max(1, arguments.max_steps - arguments.warmup_steps),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        floor = arguments.minimum_learning_rate / arguments.learning_rate
        return floor + (1.0 - floor) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, learning_rate_multiplier
    )
    if resume_state is not None:
        if "optimizer_state_dict" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        optimizer.param_groups[0]["lr"] = (
            arguments.learning_rate * learning_rate_multiplier(resume_step)
        )
        scheduler.last_epoch = resume_step
    steps_per_epoch = math.ceil(len(train_paths) / world_size)
    generator = torch.Generator(device=device)
    generator.manual_seed(arguments.seed + rank)
    writer = None
    if rank == 0:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(arguments.output_dir / "tensorboard")
        except ModuleNotFoundError:
            writer = None
        (arguments.output_dir / "config.json").write_text(
            json.dumps(checkpoint_config(arguments), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    model.eval()
    if model.violation_area_head is not None:
        model.violation_area_head.train()
    if model.query_head is not None:
        model.query_head.train()
    if model.violation_ranking_head is not None:
        model.violation_ranking_head.train()
    optimizer.zero_grad(set_to_none=True)
    accumulated = 0
    log_sums = {"total": 0.0}
    if not arguments.violation_ranking_only:
        log_sums["log_area_regression"] = 0.0
        log_sums["area_ranking"] = 0.0
    if enable_violation_classifier:
        log_sums["violation_classification"] = 0.0
    if enable_violation_ranking_head:
        log_sums["violation_order_ranking"] = 0.0
        if arguments.violation_ranking_loss_mode == "masked_violation":
            log_sums["violation_order_pairwise"] = 0.0
            if arguments.violation_ranking_topk_weight > 0:
                log_sums["violation_order_topk"] = 0.0
            if arguments.violation_ranking_listwise_weight > 0:
                log_sums["violation_order_listwise"] = 0.0
    log_count = 0
    history_path = arguments.output_dir / "metrics.jsonl"
    started = time.monotonic()

    for step in range(resume_step + 1, arguments.max_steps + 1):
        epoch = (step - 1) // steps_per_epoch
        local_step = (step - 1) % steps_per_epoch
        order = make_step_order(
            len(train_paths), world_size, arguments.seed, epoch
        )
        path = train_paths[order[local_step * world_size + rank]]
        part = load_part(str(path))
        target_violation = torch.from_numpy(
            part["violation_area"][None]
        ).to(device)
        tolerance = torch.from_numpy(
            part["query_tolerance"]
        ).to(device)
        violation_ranking_scores: torch.Tensor | None = None
        normalized_violation: torch.Tensor | None = None
        if arguments.violation_ranking_only:
            if arguments.feature_cache_dir is not None:
                query_inputs_np, _, _ = (
                    load_or_extract_backbone_features(
                        model,
                        part,
                        arguments.point_count,
                        device,
                        arguments.feature_cache_dir,
                        arguments.checkpoint,
                    )
                )
                query_inputs = torch.from_numpy(query_inputs_np).to(device)
                (
                    area_scores,
                    violation_logits,
                    violation_ranking_scores,
                ) = wrapped_model(
                    None,
                    None,
                    query_inputs=query_inputs,
                    return_violation_ranking_scores=True,
                )
            else:
                points, directions, masks, target_violation, tolerance = (
                    prepare_part_tensors(
                        part,
                        arguments.point_count,
                        device,
                        augment=True,
                        generator=generator,
                    )
                )
                (
                    area_scores,
                    violation_logits,
                    violation_ranking_scores,
                ) = wrapped_model(
                    points,
                    directions,
                    query_masks=masks,
                    return_violation_ranking_scores=True,
                )
            del area_scores
            radius_squared = part["geometry_radius"] ** 2
        elif arguments.feature_cache_dir is not None:
            query_inputs_np, _, radius_squared = (
                load_or_extract_backbone_features(
                    model,
                    part,
                    arguments.point_count,
                    device,
                    arguments.feature_cache_dir,
                    arguments.checkpoint,
                )
            )
            query_inputs = torch.from_numpy(query_inputs_np).to(device)
            if enable_violation_classifier:
                area_scores, normalized_violation, violation_logits = (
                    wrapped_model(
                        None,
                        None,
                        query_inputs=query_inputs,
                        return_violation_logits=True,
                    )
                )
            else:
                area_scores, normalized_violation = wrapped_model(
                    None,
                    None,
                    query_inputs=query_inputs,
                )
                violation_logits = None
            del area_scores
        else:
            points, directions, masks, target_violation, tolerance = (
                prepare_part_tensors(
                    part,
                    arguments.point_count,
                    device,
                    augment=True,
                    generator=generator,
                )
            )
            if enable_violation_classifier:
                area_scores, normalized_violation, violation_logits = (
                    wrapped_model(
                        points,
                        directions,
                        query_masks=masks,
                        return_violation_logits=True,
                    )
                )
            else:
                area_scores, normalized_violation = wrapped_model(
                    points,
                    directions,
                    query_masks=masks,
                )
                violation_logits = None
            del area_scores
            radius_squared = part["geometry_radius"] ** 2
        violation_mask = (
            target_violation[0] > tolerance[:, None]
        )
        classification_loss = None
        area_mask: torch.Tensor | None = None
        if enable_violation_classifier:
            classification_loss = F.binary_cross_entropy_with_logits(
                violation_logits,
                violation_mask.to(violation_logits.dtype),
            )
            if arguments.area_positive_only:
                area_mask = violation_mask
        regression_loss = None
        ranking_loss = None
        violation_order_ranking_loss = None
        violation_order_pairwise_loss = None
        violation_order_topk_loss = None
        violation_order_listwise_loss = None
        if arguments.violation_ranking_only:
            if arguments.violation_ranking_loss_mode == "masked_violation":
                (
                    violation_order_pairwise_loss,
                    violation_order_topk_loss,
                    violation_order_listwise_loss,
                ) = violation_masked_ranking_losses(
                    violation_ranking_scores,
                    target_violation[0],
                    tolerance,
                    arguments.pairs_per_query,
                    arguments.violation_ranking_positive_count,
                    arguments.violation_ranking_topk_samples,
                    (
                        arguments.violation_ranking_listwise_temperature
                        if arguments.violation_ranking_listwise_weight > 0
                        else 0.0
                    ),
                    generator,
                )
                violation_order_ranking_loss = (
                    arguments.violation_ranking_pairwise_weight
                    * violation_order_pairwise_loss
                    + arguments.violation_ranking_topk_weight
                    * violation_order_topk_loss
                    + arguments.violation_ranking_listwise_weight
                    * violation_order_listwise_loss
                )
            else:
                violation_order_ranking_loss = violation_score_ranking_loss(
                    violation_ranking_scores,
                    target_violation[0],
                    tolerance,
                    arguments.pairs_per_query,
                    generator,
                )
            loss = (
                arguments.violation_classification_weight
                * classification_loss
                + arguments.violation_ranking_head_weight
                * violation_order_ranking_loss
            )
        else:
            predicted_violation = normalized_violation * radius_squared
            predicted_log_area = torch.log1p(
                predicted_violation / LOG_AREA_FLOOR_MM2
            )
            target_log_area = torch.log1p(
                target_violation[0] / LOG_AREA_FLOOR_MM2
            )
            tolerance_log = torch.log1p(
                tolerance / LOG_AREA_FLOOR_MM2
            )
            boundary_weight = 1.0 + 2.0 * torch.exp(
                -((target_log_area - tolerance_log[:, None]).abs() / 0.5)
            )
            area_weight = boundary_weight
            if area_mask is not None:
                area_weight = (
                    area_weight * area_mask.to(area_weight.dtype)
                )
            regression_loss = torch.sum(
                area_weight
                * F.smooth_l1_loss(
                    predicted_log_area,
                    target_log_area,
                    beta=0.5,
                    reduction="none",
                )
            ) / area_weight.sum().clamp_min(1e-6)
            ranking_loss = violation_ranking_loss(
                predicted_log_area,
                target_log_area,
                target_violation[0],
                tolerance,
                arguments.pairs_per_query,
                generator,
                sample_mask=area_mask,
            )
            loss = (
                arguments.area_regression_weight * regression_loss
                + arguments.area_ranking_weight * ranking_loss
            )
        if classification_loss is not None:
            loss = (
                loss
                + arguments.violation_classification_weight
                * classification_loss
            )
        (loss / arguments.accumulate_steps).backward()
        accumulated += 1
        log_sums["total"] += float(loss.detach())
        if regression_loss is not None:
            log_sums["log_area_regression"] += float(
                regression_loss.detach()
            )
        if ranking_loss is not None:
            log_sums["area_ranking"] += float(ranking_loss.detach())
        if classification_loss is not None:
            log_sums["violation_classification"] += float(
                classification_loss.detach()
            )
        if violation_order_ranking_loss is not None:
            log_sums["violation_order_ranking"] += float(
                violation_order_ranking_loss.detach()
            )
        if violation_order_pairwise_loss is not None:
            if "violation_order_pairwise" in log_sums:
                log_sums["violation_order_pairwise"] += float(
                    violation_order_pairwise_loss.detach()
                )
        if violation_order_topk_loss is not None:
            if "violation_order_topk" in log_sums:
                log_sums["violation_order_topk"] += float(
                    violation_order_topk_loss.detach()
                )
        if violation_order_listwise_loss is not None:
            if "violation_order_listwise" in log_sums:
                log_sums["violation_order_listwise"] += float(
                    violation_order_listwise_loss.detach()
                )
        log_count += 1
        if accumulated >= arguments.accumulate_steps:
            torch.nn.utils.clip_grad_norm_(
                trainable_parameters, 2.0
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            accumulated = 0

        if step % arguments.log_every == 0 and rank == 0:
            record = {
                "step": step,
                "epoch": step / steps_per_epoch,
                **{
                    name: value / max(1, log_count)
                    for name, value in log_sums.items()
                },
                "learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_seconds": time.monotonic() - started,
            }
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            write_tensorboard(writer, "train/loss", {
                name: record[name]
                for name in log_sums
            }, step)
            write_tensorboard(writer, "train/optimization", {
                "learning_rate": record["learning_rate"],
                "steps_per_second": step / max(record["elapsed_seconds"], 1e-6),
            }, step)
            log_sums = {name: 0.0 for name in log_sums}
            log_count = 0

        if arguments.checkpoint_every and step % arguments.checkpoint_every == 0:
            if rank == 0:
                torch.save({
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": checkpoint_config(arguments),
                }, arguments.output_dir / f"step_{step:08d}.pt")
            if distributed:
                dist.barrier(device_ids=[torch.cuda.current_device()])

        if arguments.eval_every and step % arguments.eval_every == 0:
            if distributed:
                dist.barrier(device_ids=[torch.cuda.current_device()])
            if rank == 0:
                model.eval()
                eval_paths = (
                    test_paths[:arguments.eval_max_parts]
                    if arguments.eval_max_parts > 0
                    else test_paths
                )
                evaluation = evaluate_model(
                    model,
                    eval_paths,
                    arguments.point_count,
                    device,
                    arguments.feature_cache_dir,
                    arguments.checkpoint,
                )
                with (arguments.output_dir / "eval_metrics.jsonl").open(
                    "a", encoding="utf-8"
                ) as handle:
                    handle.write(json.dumps(
                        {"step": step, **evaluation},
                        ensure_ascii=False,
                    ) + "\n")
                write_evaluation_tensorboard(writer, "eval/test", evaluation, step)
                if arguments.feature_cache_dir is not None:
                    train_eval_paths = (
                        train_paths[:arguments.eval_train_max_parts]
                        if arguments.eval_train_max_parts > 0
                        else train_paths
                    )
                    train_evaluation = evaluate_model(
                        model,
                        train_eval_paths,
                        arguments.point_count,
                        device,
                        arguments.feature_cache_dir,
                        arguments.checkpoint,
                    )
                    with (arguments.output_dir / "train_eval_metrics.jsonl").open(
                        "a", encoding="utf-8"
                    ) as handle:
                        handle.write(json.dumps(
                            {"step": step, **train_evaluation},
                            ensure_ascii=False,
                        ) + "\n")
                    write_evaluation_tensorboard(
                        writer, "eval/train", train_evaluation, step
                    )
                model.eval()
                if model.violation_area_head is not None:
                    model.violation_area_head.train()
                if model.query_head is not None:
                    model.query_head.train()
                if model.violation_ranking_head is not None:
                    model.violation_ranking_head.train()
            if distributed:
                dist.barrier(device_ids=[torch.cuda.current_device()])

    if accumulated:
        torch.nn.utils.clip_grad_norm_(trainable_parameters, 2.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    if rank == 0:
        torch.save({
            "step": arguments.max_steps,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": checkpoint_config(arguments),
        }, arguments.output_dir / f"step_{arguments.max_steps:08d}.pt")
    if writer is not None:
        writer.flush()
        writer.close()
    if distributed:
        dist.barrier(device_ids=[torch.cuda.current_device()])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
