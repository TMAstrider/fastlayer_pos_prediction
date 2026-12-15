#!/usr/bin/env python3
"""Train layered-area and continuous violation-area heads.

Differences from ``train_query_conditioned.py``:
* labels are ``layered_area_mm2`` and ``protected_area_mm2`` (mm^2), not
  sampling counts;
* the model predicts three values per direction: area score, violation
  logit, and nonnegative violation area;
* ranking is lexicographic: violation area first (with a tolerance), then
  support area;
* ``--freeze-area`` implements the two-stage recipe: load a stage-1 area
  backbone, freeze it, and train only the query and violation-area heads.
"""
from __future__ import annotations

import argparse
import json
import math
import random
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

from models.query_conditioned import PointDirectionInteractionScorer

try:
    from tools.train_pointnet_direction_scorer import (
        random_rotations,
        seed_everything,
    )
except ModuleNotFoundError:
    from train_pointnet_direction_scorer import (
        random_rotations,
        seed_everything,
    )


def discover_label_paths(directory: Path) -> list[Path]:
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise ValueError(f"no label files in {directory}")
    return paths


def load_layered_part(path: Path) -> dict[str, Any]:
    """Load one layered label file."""
    with np.load(path) as data:
        required = {
            "points", "normals", "directions",
            "layered_area_mm2", "protected_area_mm2",
            "query_point_offsets", "query_point_indices", "feasible",
        }
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f"{path} is missing arrays: {missing}")
        point_count = len(data["points"])
        direction_count = len(data["directions"])
        query_count = len(data["protected_area_mm2"])
        arrays = {
            "points": np.asarray(data["points"], dtype=np.float32),
            "normals": np.asarray(data["normals"], dtype=np.float32),
            "directions": np.asarray(data["directions"], dtype=np.float32),
            "areas": np.asarray(data["layered_area_mm2"], dtype=np.float32),
            "protected_areas": np.asarray(
                data["protected_area_mm2"], dtype=np.float32
            ),
            "feasible": np.asarray(data["feasible"], dtype=bool),
            "query_point_offsets": np.asarray(
                data["query_point_offsets"], dtype=np.int64
            ),
            "query_point_indices": np.asarray(
                data["query_point_indices"], dtype=np.int64
            ),
        }
        query_ids = (
            np.asarray(data["query_ids"], str).tolist()
            if "query_ids" in data.files
            else [f"query_{i:03d}" for i in range(query_count)]
        )
    if arrays["points"].shape != arrays["normals"].shape:
        raise ValueError(f"point/normal mismatch in {path}")
    if arrays["areas"].shape != (direction_count,):
        raise ValueError(f"invalid area shape in {path}")
    if arrays["protected_areas"].shape != (query_count, direction_count):
        raise ValueError(f"invalid protected area shape in {path}")
    if arrays["query_point_offsets"].shape != (query_count + 1,):
        raise ValueError(f"invalid query offsets in {path}")
    # Stage-1 area backbones are trained on centred, unit-radius clouds. The
    # layered label files store raw millimetre coordinates, so normalise here
    # to keep the frozen backbone numerically consistent with its training
    # distribution. Without this the area head sees an out-of-distribution
    # input and its ranking collapses.
    points_q = arrays["points"]
    normals_q = arrays["normals"]
    center = points_q.mean(axis=0, keepdims=True)
    radius = max(
        float(np.linalg.norm(points_q - center, axis=1).max()),
        1e-6,
    )
    arrays["points"] = ((points_q - center) / radius).astype(np.float32)
    arrays["normals"] = (
        normals_q
        / np.maximum(
            np.linalg.norm(normals_q, axis=1, keepdims=True),
            1e-9,
        )
    ).astype(np.float32)
    return {
        "job_id": path.stem,
        "points": arrays["points"],
        "normals": arrays["normals"],
        "directions": arrays["directions"],
        "areas": arrays["areas"],
        "protected_areas": arrays["protected_areas"],
        "feasible": arrays["feasible"],
        "query_point_offsets": arrays["query_point_offsets"],
        "query_point_indices": arrays["query_point_indices"],
        "query_ids": query_ids,
    }


def load_dataset(paths: list[Path]) -> list[dict[str, Any]]:
    return [load_layered_part(path) for path in paths]


class ExampleCache:
    """Precompute point selections and query masks per part.

    Rebuilding 4096-point tensors and ``np.isin`` masks for every batch
    dominates the step time; the selections only depend on (part, query), so
    they are cached on CPU and sliced per batch.
    """

    def __init__(
        self,
        parts: list[dict[str, Any]],
        examples: list[tuple[int, int]],
        point_count: int,
    ) -> None:
        self.parts = parts
        self.examples = examples
        self.point_count = point_count
        self.selected: dict[int, np.ndarray] = {}
        self.masks: dict[tuple[int, int], np.ndarray] = {}
        self._cpu_points: torch.Tensor | None = None
        self._cpu_directions: torch.Tensor | None = None
        self._cpu_masks: torch.Tensor | None = None
        self._cpu_violation: torch.Tensor | None = None
        self._cpu_protected: torch.Tensor | None = None
        self._cpu_ratio: torch.Tensor | None = None
        self._cpu_areas: torch.Tensor | None = None
        for part_index, query_index in examples:
            if part_index not in self.selected:
                part = parts[part_index]
                self.selected[part_index] = np.linspace(
                    0, len(part["points"]) - 1, point_count, dtype=np.int64
                )
            key = (part_index, query_index)
            if key not in self.masks:
                part = parts[part_index]
                selected = self.selected[part_index]
                start = int(part["query_point_offsets"][query_index])
                stop = int(part["query_point_offsets"][query_index + 1])
                mask = np.zeros(point_count, dtype=np.float32)
                mask[np.isin(selected, part["query_point_indices"][start:stop])] = 1.0
                self.masks[key] = mask

    def tensors(
        self,
        rows: list[int],
        device: torch.device,
        augment: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cached CPU tensors sliced to ``rows`` and moved to ``device``."""
        if self._cpu_points is None:
            self._materialize()
        points = self._cpu_points[rows].to(device, non_blocking=True)
        directions = self._cpu_directions[rows].to(device, non_blocking=True)
        masks = self._cpu_masks[rows].to(device, non_blocking=True)
        violation = self._cpu_violation[rows].to(device, non_blocking=True)
        protected = self._cpu_protected[rows].to(device, non_blocking=True)
        ratio = self._cpu_ratio[rows].to(device, non_blocking=True)
        areas = self._cpu_areas[rows].to(device, non_blocking=True)
        if augment:
            if generator is None:
                raise ValueError("augmentation requires a generator")
            examples = [self.examples[row] for row in rows]
            part_indices = sorted(set(p for p, _ in examples))
            rotations = random_rotations(len(part_indices), generator, device)
            index_of = {p: i for i, p in enumerate(part_indices)}
            rotation_per_row = torch.stack([
                rotations[index_of[p]] for p, _ in examples
            ])
            points = points.clone()
            points[:, :, :3] = torch.bmm(
                points[:, :, :3], rotation_per_row.transpose(1, 2)
            )
            points[:, :, 3:] = torch.bmm(
                points[:, :, 3:], rotation_per_row.transpose(1, 2)
            )
            directions = torch.bmm(
                directions, rotation_per_row.transpose(1, 2)
            )
        return points, directions, masks, violation, protected, areas, ratio

    def _materialize(self) -> None:
        """Build one CPU tensor for the whole epoch."""
        count = len(self.examples)
        point_count = self.point_count
        direction_count = len(self.parts[0]["directions"])
        points = np.zeros((count, point_count, 6), dtype=np.float32)
        directions = np.empty((count, direction_count, 3), dtype=np.float32)
        masks = np.zeros((count, point_count, 1), dtype=np.float32)
        violation = np.empty((count, direction_count), dtype=np.float32)
        protected = np.empty((count, direction_count), dtype=np.float32)
        ratio = np.empty((count, direction_count), dtype=np.float32)
        areas = np.empty((count, direction_count), dtype=np.float32)
        for row, (part_index, query_index) in enumerate(self.examples):
            part = self.parts[part_index]
            selected = self.selected[part_index]
            points[row, :, :3] = part["points"][selected]
            points[row, :, 3:] = part["normals"][selected]
            directions[row] = part["directions"]
            masks[row, :, 0] = self.masks[(part_index, query_index)]
            # Per-part normalization: the head should learn "which direction
            # is better for this part", not the absolute size of the part.
            log_area = np.log1p(part["areas"])
            spread = max(float(log_area.std()), 1e-3)
            areas[row] = (log_area - log_area.mean()) / spread
            log_protected = np.log1p(part["protected_areas"][query_index])
            protected[row] = log_protected
            violation[row] = (
                part["protected_areas"][query_index] > 0
            ).astype(np.float32)
            # Violation as a fraction of that direction's total support area.
            # The absolute areas span five orders of magnitude, which drowns
            # the small-query signal; the ratio is bounded in [0, 1] and keeps
            # a small hole's violation comparable to a large face's.
            ratio[row] = part["protected_areas"][query_index] / np.maximum(
                part["areas"], 1e-6
            )
        self._cpu_points = torch.from_numpy(points)
        self._cpu_directions = torch.from_numpy(directions)
        self._cpu_masks = torch.from_numpy(masks)
        self._cpu_violation = torch.from_numpy(violation)
        self._cpu_protected = torch.from_numpy(protected)
        self._cpu_ratio = torch.from_numpy(ratio)
        self._cpu_areas = torch.from_numpy(areas)


def build_example_tensors(
    parts: list[dict[str, Any]],
    examples: list[tuple[int, int]],
    point_count: int,
    device: torch.device,
    augment: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, ...]:
    """Build (points, directions, masks, violation, protected, area, ratio)."""
    points = np.zeros((len(examples), point_count, 6), dtype=np.float32)
    directions = np.empty(
        (len(examples), len(parts[0]["directions"]), 3), dtype=np.float32
    )
    query_masks = np.zeros((len(examples), point_count, 1), dtype=np.float32)
    violation_targets = np.empty(
        (len(examples), len(parts[0]["directions"])), dtype=np.float32
    )
    protected_targets = np.empty_like(violation_targets)
    ratio_targets = np.empty_like(violation_targets)
    areas = np.empty_like(violation_targets)
    selected_by_part: dict[int, np.ndarray] = {}
    for row, (part_index, query_index) in enumerate(examples):
        part = parts[part_index]
        if part_index not in selected_by_part:
            if augment:
                selected_by_part[part_index] = np.random.choice(
                    len(part["points"]), point_count, replace=False
                )
            else:
                selected_by_part[part_index] = np.linspace(
                    0, len(part["points"]) - 1, point_count, dtype=np.int64
                )
        selected = selected_by_part[part_index]
        points[row, :, :3] = part["points"][selected]
        points[row, :, 3:] = part["normals"][selected]
        directions[row] = part["directions"]
        start = int(part["query_point_offsets"][query_index])
        stop = int(part["query_point_offsets"][query_index + 1])
        selected_query_points = part["query_point_indices"][start:stop]
        query_masks[row, np.isin(selected, selected_query_points), 0] = 1.0
        # Match ExampleCache: per-part normalisation keeps the logged area
        # loss comparable across parts of different sizes.
        log_area = np.log1p(part["areas"])
        spread = max(float(log_area.std()), 1e-3)
        areas[row] = (log_area - log_area.mean()) / spread
        protected_targets[row] = part["protected_areas"][query_index]
        ratio_targets[row] = part["protected_areas"][query_index] / np.maximum(
            part["areas"], 1e-6
        )
        violation_targets[row] = (
            part["protected_areas"][query_index] > 0
        ).astype(np.float32)

    points_tensor = torch.from_numpy(points).to(device)
    direction_tensor = torch.from_numpy(directions).to(device)
    mask_tensor = torch.from_numpy(query_masks).to(device)
    violation_tensor = torch.from_numpy(violation_targets).to(device)
    protected_tensor = torch.from_numpy(protected_targets).to(device)
    ratio_tensor = torch.from_numpy(ratio_targets).to(device)
    area_tensor = torch.from_numpy(areas).to(device)
    if augment:
        if generator is None:
            raise ValueError("augmentation requires a generator")
        part_indices = sorted(set(p for p, _ in examples))
        rotations = random_rotations(len(part_indices), generator, device)
        index_of = {p: i for i, p in enumerate(part_indices)}
        rotation_per_row = torch.stack([
            rotations[index_of[p]] for p, _ in examples
        ])
        points_tensor[:, :, :3] = torch.bmm(
            points_tensor[:, :, :3], rotation_per_row.transpose(1, 2)
        )
        points_tensor[:, :, 3:] = torch.bmm(
            points_tensor[:, :, 3:], rotation_per_row.transpose(1, 2)
        )
        direction_tensor = torch.bmm(
            direction_tensor, rotation_per_row.transpose(1, 2)
        )
    return (
        points_tensor, direction_tensor, mask_tensor,
        violation_tensor, protected_tensor, area_tensor, ratio_tensor,
    )


def forward_grouped(
    model: PointDirectionInteractionScorer,
    points: torch.Tensor,
    directions: torch.Tensor,
    masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate all queries of one part with a shared geometry encoding."""
    if points.shape[0] != 1:
        raise ValueError("grouped forward expects one part")
    outputs = model.forward_query_batch(points, directions, masks)
    if len(outputs) == 2:
        area, logit = outputs
        return area, logit, torch.zeros_like(logit)
    area, logit, violation_area = outputs
    return area, logit, violation_area


def evaluate_ranking(
    parts: list[dict[str, Any]],
    examples: list[tuple[int, int]],
    predictions: dict[str, np.ndarray],
    area_tolerance_ratio: float = 0.01,
) -> dict[str, Any]:
    """Lexicographic ranking: violation area first, then support area."""
    top1_feasible, top5_feasible, top10_feasible = [], [], []
    top5_near, top10_near = [], []
    violation_regret, area_regret = [], []
    per_query = []
    top1_near: list[bool] = []
    top1_near_5pct: list[bool] = []
    top10_near_5pct: list[bool] = []
    top5_near_5pct: list[bool] = []
    for row, (part_index, query_index) in enumerate(examples):
        part = parts[part_index]
        protected = part["protected_areas"][query_index].astype(np.float64)
        areas = part["areas"].astype(np.float64)
        predicted_violation = predictions["violation_area"][row]
        predicted_area = predictions["area"][row]
        tolerance = max(1.0, float(protected.max()) * area_tolerance_ratio)
        order = np.lexsort((
            predicted_area,
            predicted_violation <= tolerance,
            predicted_violation,
        ))
        # lexsort sorts by last key first; rebuild explicitly instead.
        satisfies = predicted_violation <= tolerance
        # ``score_head`` is trained so that a HIGHER score means LESS support
        # area, so sort descending. Violation area is still ascending.
        order = np.concatenate([
            np.flatnonzero(satisfies)[
                np.argsort(-predicted_area[satisfies], kind="stable")
            ],
            np.flatnonzero(~satisfies)[
                np.lexsort((-predicted_area[~satisfies], predicted_violation[~satisfies]))
            ],
        ])
        # Recompute feasibility with the same tolerance used for ranking; the
        # ``feasible`` array written at label time uses a different rule.
        actual_feasible = protected <= tolerance
        oracle = areas[actual_feasible].min() if actual_feasible.any() else None
        if oracle is None:
            continue
        near_10 = actual_feasible & (areas <= oracle * 1.10 + 1e-9)
        near_05 = actual_feasible & (areas <= oracle * 1.05 + 1e-9)
        top1_feasible.append(bool(actual_feasible[order[0]]))
        top5_feasible.append(bool(actual_feasible[order[:5]].any()))
        top10_feasible.append(bool(actual_feasible[order[:10]].any()))
        top1_near.append(bool(near_10[order[0]]))
        top5_near.append(bool(near_10[order[:5]].any()))
        top10_near.append(bool(near_10[order[:10]].any()))
        top1_near_5pct.append(bool(near_05[order[0]]))
        top5_near_5pct.append(bool(near_05[order[:5]].any()))
        top10_near_5pct.append(bool(near_05[order[:10]].any()))
        first = next(
            (i for i in order if actual_feasible[i]), None
        )
        # Absolute violation of the model's top choice; zero means the
        # recommended direction fully satisfies the query.
        violation_regret.append(float(protected[order[0]]))
        area_regret.append(
            float(areas[first] / oracle)
            if first is not None and oracle > 1e-9
            else (1.0 if first is not None else float("nan"))
        )
        per_query.append({
            "job_id": part["job_id"],
            "query_id": part["query_ids"][query_index],
            "top1_feasible": top1_feasible[-1],
            "top5_feasible": top5_feasible[-1],
            "top5_near": top5_near[-1],
            "first_verified_rank": (order.tolist().index(first) + 1) if first is not None else None,
        })
    count = len(top1_feasible)
    def rate(values: list[bool]) -> float:
        return float(np.mean(values)) if count else 0.0

    return {
        "query_count": count,
        "top1_feasible_rate": rate(top1_feasible),
        "top5_feasible_rate": rate(top5_feasible),
        "top10_feasible_rate": rate(top10_feasible),
        "top1_near_rate": rate(top1_near),
        "top5_near_rate": rate(top5_near),
        "top10_near_rate": rate(top10_near),
        "top1_near_5pct_rate": rate(top1_near_5pct),
        "top5_near_5pct_rate": rate(top5_near_5pct),
        "top10_near_5pct_rate": rate(top10_near_5pct),
        "top1_violation_area_median": (
            float(np.median(violation_regret)) if count else 0.0
        ),
        "top1_violation_area_p90": (
            float(np.percentile(violation_regret, 90)) if count else 0.0
        ),
        "area_regret_median": float(np.nanmedian(area_regret)) if count else 0.0,
        "area_regret_p90": float(np.nanpercentile(area_regret, 90)) if count else 0.0,
        "per_query": per_query,
    }


def predict_all(
    model: PointDirectionInteractionScorer,
    parts: list[dict[str, Any]],
    examples: list[tuple[int, int]],
    point_count: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Predict area scores, violation logits and violation AREAS (mm^2).

    The violation head is trained on ``violation / total_area``, so its raw
    output is a ratio in [0, 1]. Converting back to mm^2 here keeps the
    ranking and reporting code working in physical units.
    """
    model.eval()
    by_part: dict[int, list[int]] = {}
    for row, (part_index, _) in enumerate(examples):
        by_part.setdefault(part_index, []).append(row)
    area_scores = np.empty((len(examples), len(parts[0]["directions"])))
    violation_logits = np.empty_like(area_scores)
    violation_areas = np.empty_like(area_scores)
    with torch.no_grad():
        for part_index, rows in by_part.items():
            part = parts[part_index]
            selected = np.linspace(
                0, len(part["points"]) - 1, point_count, dtype=np.int64
            )
            points = np.zeros((1, point_count, 6), dtype=np.float32)
            points[0, :, :3] = part["points"][selected]
            points[0, :, 3:] = part["normals"][selected]
            masks = np.zeros((len(rows), point_count, 1), dtype=np.float32)
            for local, row in enumerate(rows):
                query_index = examples[row][1]
                start = int(part["query_point_offsets"][query_index])
                stop = int(part["query_point_offsets"][query_index + 1])
                query_points = part["query_point_indices"][start:stop]
                masks[local, np.isin(selected, query_points), 0] = 1.0
            area, logit, violation_area = forward_grouped(
                model,
                torch.from_numpy(points).to(device),
                torch.from_numpy(part["directions"][None]).to(device),
                torch.from_numpy(masks).to(device),
            )
            for local, row in enumerate(rows):
                area_scores[row] = area[local].cpu().numpy()
                violation_logits[row] = logit[local].cpu().numpy()
                part_areas = part["areas"].astype(np.float64)
                violation_areas[row] = (
                    violation_area[local].cpu().numpy() * part_areas
                )
    return {
        "area": area_scores,
        "violation_logit": violation_logits,
        "violation_area": violation_areas,
    }


def train_model(
    train_parts: list[dict[str, Any]],
    validation_parts: list[dict[str, Any]],
    arguments: argparse.Namespace,
    device: torch.device,
    test_parts: list[dict[str, Any]] | None = None,
) -> tuple[PointDirectionInteractionScorer, dict[str, Any]]:
    """Train the area and violation heads.

    When ``--validation-dir`` is omitted the run keeps the weights from the
    final epoch instead of selecting a checkpoint. That avoids picking a
    checkpoint on a handful of dev queries.
    """
    score_head_style = "linear"
    init_state = None
    if arguments.init_model:
        checkpoint = torch.load(arguments.init_model, map_location="cpu")
        init_state = checkpoint.get("model_state_dict", checkpoint)
        # Stage-1 checkpoints written by tools/train_pointnet_direction_scorer
        # use an MLP score head. Keep that head so the trained area ranking is
        # preserved bit-exactly instead of being re-initialised.
        if any(key.startswith("score_head.0.") for key in init_state):
            score_head_style = "mlp"
    model = PointDirectionInteractionScorer(
        point_channels=6,
        point_embedding_dim=arguments.point_dim,
        interaction_hidden_dim=64,
        direction_hidden_dim=128,
        candidate_chunk_size=16,
        dropout=0.1,
        enable_query_head=True,
        query_hidden_dim=arguments.query_hidden_dim,
        query_point_pool=arguments.query_point_pool,
        query_support_angle_deg=45.0,
        enable_violation_area_head=True,
        violation_area_hidden_dim=arguments.query_hidden_dim,
        score_head_style=score_head_style,
    ).to(device)
    if init_state is not None:
        incompatible = model.load_state_dict(init_state, strict=False)
        missing = [k for k in incompatible.missing_keys
                   if not k.startswith(("query_head.", "violation_area_head."))]
        if missing or incompatible.unexpected_keys:
            raise RuntimeError(
                f"area checkpoint mismatch: missing={missing} "
                f"unexpected={list(incompatible.unexpected_keys)}"
            )
        print(
            f"loaded init: {arguments.init_model} "
            f"(score_head_style={score_head_style})",
            flush=True,
        )
    if arguments.freeze_area:
        trainable_prefixes = ("query_head.", "violation_area_head.")
        trainable = []
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith(trainable_prefixes)
            if parameter.requires_grad:
                trainable.append(parameter)
        if not trainable:
            raise RuntimeError("freeze_area selected no trainable parameters")
        model.eval()
        # BatchNorm running statistics belong to the frozen area backbone.
        # They must not be updated by the query-head training batches.
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm1d):
                module.momentum = 0.0
        print(
            f"frozen area backbone; trainable tensors={len(trainable)}",
            flush=True,
        )
    optimizer = torch.optim.AdamW(
        trainable if arguments.freeze_area else model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(arguments.seed)
    train_examples = [
        (part_index, query_index)
        for part_index, part in enumerate(train_parts)
        for query_index in range(len(part["query_ids"]))
    ]
    validation_examples = [
        (part_index, query_index)
        for part_index, part in enumerate(validation_parts)
        for query_index in range(len(part["query_ids"]))
    ] if validation_parts else []
    track_examples = [
        (part_index, query_index)
        for part_index, part in enumerate(test_parts or [])
        for query_index in range(len(part["query_ids"]))
    ]
    cache = (
        ExampleCache(train_parts, train_examples, arguments.point_count)
        if arguments.cache_examples
        else None
    )
    history = []
    best_score = -float("inf")
    best_state = None
    patience_left = arguments.patience
    for epoch in range(arguments.epochs):
        model.train()
        if arguments.freeze_area:
            # Keep dropout and BatchNorm statistics of the frozen backbone in
            # inference mode; only the query heads see training mode. LayerNorm
            # has no running state, so this leaves the area ranking unchanged.
            for module in model.modules():
                if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.Dropout)):
                    module.eval()
        order = list(range(len(train_examples)))
        random.Random(arguments.seed + epoch).shuffle(order)
        losses, area_losses, pair_losses, bce_losses, reg_losses = [], [], [], [], []
        violation_pair_losses: list[float] = []
        score_stds: list[float] = []
        # One step per part: all queries of that part share the geometry
        # encoding, which is ~3.6x cheaper than scoring them one by one.
        rows_by_part: dict[int, list[int]] = {}
        for row in order:
            part_index = train_examples[row][0]
            rows_by_part.setdefault(part_index, []).append(row)
        part_order = list(rows_by_part)
        random.Random(arguments.seed + epoch).shuffle(part_order)
        accumulated = 0
        for part_index in part_order:
            batch_rows = rows_by_part[part_index]
            if len(batch_rows) > arguments.max_queries_per_step:
                batch_rows = batch_rows[:arguments.max_queries_per_step]
            examples = [train_examples[row] for row in batch_rows]
            if cache is not None:
                tensors = cache.tensors(
                    batch_rows, device, augment=True, generator=generator
                )
            else:
                tensors = build_example_tensors(
                    train_parts,
                    [train_examples[row] for row in batch_rows],
                    arguments.point_count,
                    device,
                    augment=True,
                    generator=generator,
                )
            points, directions, masks, violation, protected, areas, ratio = tensors
            area_pred, logit_pred, violation_area_pred = forward_grouped(
                model, points[:1], directions[:1], masks
            )
            area_loss = F.mse_loss(
                area_pred, areas[:1].expand(len(examples), -1)
            )
            # Pairwise ranking loss on the same part's directions: the head
            # must order directions, which a constant output cannot satisfy.
            target_area = areas[0]
            direction_count = target_area.shape[-1]
            left = torch.randint(0, direction_count, (arguments.pairs_per_step,), device=device)
            right = torch.randint(0, direction_count, (arguments.pairs_per_step,), device=device)
            valid = target_area[left] != target_area[right]
            if valid.any():
                left, right = left[valid], right[valid]
                should_left_be_higher = (target_area[left] < target_area[right]).float()
                margin = (target_area[right] - target_area[left]).abs()
                pair_loss = F.binary_cross_entropy_with_logits(
                    (area_pred[0, left] - area_pred[0, right]) * arguments.pair_scale,
                    should_left_be_higher,
                    reduction="none",
                )
                # Weight harder pairs (bigger area gap) more.
                pair_loss = (pair_loss * (1.0 + margin)).mean()
            else:
                pair_loss = torch.zeros((), device=device)
            # Violation is predicted as a FRACTION of that direction's total
            # support area. Absolute areas span 0.25 to 125077 mm^2, which
            # drowns small-query signal; the ratio is bounded in [0, 1] and
            # keeps a small hole comparable to a large face. The head already
            # emits softplus >= 0, so reinterpret that output as the ratio.
            ratio_pred = torch.clamp(violation_area_pred, 0.0, 1.0)
            # Two views of one output: is it zero, and how large. Splitting the
            # loss stops the magnitude term from washing out the zero boundary,
            # without adding a separate classification head.
            bce_loss = F.binary_cross_entropy_with_logits(
                logit_pred, (ratio > 0).float()
            )
            positive = ratio > 0
            if positive.any():
                # log1p keeps resolution near zero, where the narrow small-query
                # decision boundary lives; eps sets the 1e-4 resolution floor.
                reg_loss = F.smooth_l1_loss(
                    torch.log1p(ratio_pred[positive] / arguments.ratio_epsilon),
                    torch.log1p(ratio[positive] / arguments.ratio_epsilon),
                )
            else:
                reg_loss = torch.zeros((), device=device)
            # Violation pairwise ranking: within one query, a direction with
            # less violation must score higher than one with more. This is the
            # ordering-only counterpart to the area pairwise loss above, so
            # both heads learn order rather than absolute values.
            target_violation = ratio[0]
            v_left = torch.randint(
                0, direction_count, (arguments.pairs_per_step,), device=device
            )
            v_right = torch.randint(
                0, direction_count, (arguments.pairs_per_step,), device=device
            )
            v_valid = (target_violation[v_left] - target_violation[v_right]).abs() > 1e-7
            if v_valid.any():
                v_left, v_right = v_left[v_valid], v_right[v_valid]
                v_should_left_be_higher = (
                    target_violation[v_left] < target_violation[v_right]
                ).float()
                v_margin = (
                    target_violation[v_right] - target_violation[v_left]
                ).abs()
                violation_pair_loss = F.binary_cross_entropy_with_logits(
                    (
                        -ratio_pred[0, v_left] + ratio_pred[0, v_right]
                    ) * arguments.pair_scale,
                    v_should_left_be_higher,
                    reduction="none",
                )
                violation_pair_loss = (
                    violation_pair_loss * (1.0 + v_margin)
                ).mean()
            else:
                violation_pair_loss = torch.zeros((), device=device)
            loss = (
                arguments.area_loss_weight * area_loss
                + arguments.pair_loss_weight * pair_loss
                + arguments.bce_loss_weight * bce_loss
                + arguments.reg_loss_weight * reg_loss
                + arguments.violation_pair_weight * violation_pair_loss
            )
            if arguments.freeze_area:
                # The area backbone is frozen; only the query heads receive
                # gradient. Area terms are still logged for monitoring.
                loss = (
                    arguments.bce_loss_weight * bce_loss
                    + arguments.reg_loss_weight * reg_loss
                    + arguments.violation_pair_weight * violation_pair_loss
                )
            # Gradient accumulation: each step still sees one part (so query
            # groups stay intact and memory stays flat), but the optimizer only
            # updates every --accumulate-parts parts. That gives an effective
            # batch of N parts instead of 1 and smooths the epoch-to-epoch
            # swings caused by variable query counts per part.
            if arguments.accumulate_parts > 1:
                (loss / arguments.accumulate_parts).backward()
            else:
                loss.backward()
            total = float(loss.detach())
            area_losses.append(float(area_loss.detach()))
            pair_losses.append(float(pair_loss.detach()))
            score_stds.append(float(area_pred[0].std().detach()))
            bce_losses.append(float(bce_loss.detach()))
            reg_losses.append(float(reg_loss.detach()))
            violation_pair_losses.append(float(violation_pair_loss.detach()))
            accumulated += 1
            if accumulated >= arguments.accumulate_parts:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
            losses.append(total)
        # Flush a trailing partial accumulation window so the last few parts
        # of an epoch are not silently dropped.
        if accumulated:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accumulated = 0
        metrics = {}
        tracked_metrics = {}
        if arguments.track_test_each_epoch and track_examples:
            # Diagnostic only: these numbers never influence which weights
            # are kept. They exist to see whether the final epoch is still
            # improving or has already started to degrade.
            tracked_predictions = predict_all(
                model, test_parts, track_examples,
                arguments.point_count, device,
            )
            tracked_metrics = evaluate_ranking(
                test_parts, track_examples, tracked_predictions,
                arguments.area_tolerance_ratio,
            )
            tracked_metrics.pop("per_query", None)
        if validation_examples:
            predictions = predict_all(
                model, validation_parts, validation_examples,
                arguments.point_count, device,
            )
            metrics = evaluate_ranking(
                validation_parts, validation_examples, predictions,
                arguments.area_tolerance_ratio,
            )
            metrics.pop("per_query", None)
            history.append({
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "area_loss": float(np.mean(area_losses)),
                "pair_loss": float(np.mean(pair_losses)),
                "score_std": float(np.mean(score_stds)),
                "bce_loss": float(np.mean(bce_losses)),
                "reg_loss": float(np.mean(reg_losses)),
                "violation_pair_loss": float(np.mean(violation_pair_losses)),
                **{f"val_{k}": v for k, v in metrics.items()},
                **{f"test_{k}": v for k, v in tracked_metrics.items()},
            })
            print(json.dumps(history[-1], ensure_ascii=False), flush=True)
            if not arguments.select_last:
                score = (
                    metrics["top5_feasible_rate"] + 0.5 * metrics["top5_near_rate"]
                )
                if arguments.selection_metric != "default":
                    value = float(metrics[arguments.selection_metric])
                    # Regret-style metrics are minimised; all others are rates.
                    score = (
                        -value
                        if arguments.selection_metric.endswith("regret_median")
                        else value
                    )
                if score > best_score:
                    best_score = score
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    }
                    patience_left = arguments.patience
                    # Save immediately so intermediate analysis can load it.
                    arguments.output_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {"model_state_dict": best_state, "epoch": epoch},
                        arguments.output_dir / "best_model.pt",
                    )
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        break
        else:
            history.append({
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "area_loss": float(np.mean(area_losses)),
                "pair_loss": float(np.mean(pair_losses)),
                "score_std": float(np.mean(score_stds)),
                "bce_loss": float(np.mean(bce_losses)),
                "reg_loss": float(np.mean(reg_losses)),
                "violation_pair_loss": float(np.mean(violation_pair_losses)),
                **{f"test_{k}": v for k, v in tracked_metrics.items()},
            })
            print(json.dumps(history[-1]), flush=True)
    if arguments.select_last:
        best_score = float("nan")
    elif best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": history, "best_score": best_score}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-model", type=Path)
    parser.add_argument(
        "--freeze-area", action="store_true",
        help=(
            "Freeze everything except query_head and violation_area_head. "
            "Requires --init-model; area/pair losses are logged only."
        ),
    )
    parser.add_argument("--name", default="layered_query_scorer")
    parser.add_argument("--point-count", type=int, default=4096)
    parser.add_argument("--point-dim", type=int, default=128)
    parser.add_argument("--query-hidden-dim", type=int, default=64)
    parser.add_argument("--query-point-pool", action="store_true")
    parser.add_argument("--batch-examples", type=int, default=8)
    parser.add_argument(
        "--no-cache-examples", dest="cache_examples", action="store_false",
        help=(
            "Skip the per-epoch CPU tensor cache. Use when host memory is "
            "contended; trades step time for a much smaller resident set."
        ),
    )
    parser.add_argument(
        "--max-queries-per-step", type=int, default=8,
        help="cap on queries sharing one geometry encoding per step",
    )
    parser.add_argument(
        "--accumulate-parts", type=int, default=1,
        help=(
            "Number of parts whose gradients are summed before one optimizer "
            "step. One step still processes one part (query groups stay "
            "intact, memory stays flat); this only raises the effective batch "
            "size to smooth gradient noise."
        ),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--area-loss-weight", type=float, default=0.0)
    parser.add_argument("--bce-loss-weight", type=float, default=0.25)
    parser.add_argument("--reg-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--violation-pair-weight", type=float, default=0.0,
        help=(
            "Pairwise ranking loss on the violation score. Use this instead "
            "of --reg-loss-weight when the head should learn ordering only."
        ),
    )
    parser.add_argument(
        "--ratio-epsilon", type=float, default=1e-4,
        help=(
            "Resolution floor for log1p on the violation ratio. 1e-4 means "
            "the loss can still distinguish a violation that is one part in "
            "ten thousand of the total support area."
        ),
    )
    parser.add_argument("--pair-loss-weight", type=float, default=4.0)
    parser.add_argument("--pairs-per-step", type=int, default=4096)
    parser.add_argument("--pair-scale", type=float, default=8.0)
    parser.add_argument("--area-tolerance-ratio", type=float, default=0.01)
    parser.add_argument(
        "--select-last", action="store_true",
        help=(
            "Keep the final epoch's weights instead of selecting a checkpoint "
            "on the validation set. Runs all --epochs and ignores --patience."
        ),
    )
    parser.add_argument(
        "--track-test-each-epoch", action="store_true",
        help=(
            "Record test metrics every epoch for training-dynamic analysis. "
            "Never used for checkpoint selection."
        ),
    )
    parser.add_argument(
        "--selection-metric", default="default",
        choices=["default", "top5_feasible_rate", "top5_near_rate",
                 "top10_feasible_rate", "top10_near_rate", "area_regret_median"],
        help="Validation metric used for checkpoint selection.",
    )
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = (
        torch.device(args.device)
        if args.device != "auto"
        else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    )
    train_paths = discover_label_paths(args.train_dir)
    validation_paths = (
        discover_label_paths(args.validation_dir)
        if args.validation_dir
        else []
    )
    test_paths = discover_label_paths(args.test_dir) if args.test_dir else []
    train_parts = load_dataset(train_paths)
    validation_parts = load_dataset(validation_paths) if validation_paths else []
    test_parts = load_dataset(test_paths) if test_paths else []
    print(
        f"train={len(train_parts)} validation={len(validation_parts)} "
        f"test={len(test_parts)} device={device}",
        flush=True,
    )
    model, training_report = train_model(
        train_parts, validation_parts, args, device, test_parts
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "arguments": vars(args)},
        args.output_dir / "best_model.pt",
    )
    report = {
        "name": args.name,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "training": training_report,
        "device": str(device),
    }
    if test_parts:
        test_examples = [
            (part_index, query_index)
            for part_index, part in enumerate(test_parts)
            for query_index in range(len(part["query_ids"]))
        ]
        predictions = predict_all(
            model, test_parts, test_examples, args.point_count, device
        )
        test_metrics = evaluate_ranking(
            test_parts, test_examples, predictions, args.area_tolerance_ratio
        )
        report["test"] = test_metrics
        print(json.dumps({
            key: value for key, value in test_metrics.items()
            if key != "per_query"
        }, ensure_ascii=False, indent=2), flush=True)
    # Report the training split with the same code path so train and test
    # numbers are directly comparable. This is a diagnostic, not a reason to
    # pick a checkpoint.
    train_eval_examples = [
        (part_index, query_index)
        for part_index, part in enumerate(train_parts)
        for query_index in range(len(part["query_ids"]))
    ]
    train_predictions = predict_all(
        model, train_parts, train_eval_examples, args.point_count, device
    )
    train_metrics = evaluate_ranking(
        train_parts, train_eval_examples, train_predictions,
        args.area_tolerance_ratio,
    )
    report["train"] = train_metrics
    print(json.dumps({
        "train_" + key: value
        for key, value in train_metrics.items()
        if key != "per_query"
    }, ensure_ascii=False, indent=2), flush=True)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
