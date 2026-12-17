#!/usr/bin/env python3
"""Train PointNet direction scorers with optional geometric prior features."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

try:
    from tools.train_pointnet_projection_scorer import (
        choose_development_project,
        enriched_rows,
        evaluate_parts,
        fixed_point_indices,
        normalise_cloud,
        normalise_features,
        random_rotations,
        seed_everything,
        summarise_rows,
        write_csv,
    )
    from tools.train_projection_score_mlp import score_from_lower_is_better
except ModuleNotFoundError:
    from train_pointnet_projection_scorer import (
        choose_development_project,
        enriched_rows,
        evaluate_parts,
        fixed_point_indices,
        normalise_cloud,
        normalise_features,
        random_rotations,
        seed_everything,
        summarise_rows,
        write_csv,
    )
    from train_projection_score_mlp import score_from_lower_is_better


class PointNetDirectionScorer(nn.Module):
    """Encode a shape once, then score directions with optional prior features."""

    def __init__(
        self,
        point_channels: int = 6,
        point_embedding_dim: int = 1024,
        shape_hidden_dim: int = 256,
        direction_hidden_dim: int = 128,
        candidate_feature_dim: int = 0,
        global_feature_dim: int = 0,
        global_hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Conv1d(point_channels, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(inplace=True),
            nn.Conv1d(128, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Conv1d(256, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.SiLU(inplace=True),
            nn.Conv1d(512, point_embedding_dim, 1, bias=False),
            nn.BatchNorm1d(point_embedding_dim),
            nn.SiLU(inplace=True),
        )
        self.shape_head = nn.Sequential(
            nn.Linear(point_embedding_dim, shape_hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(shape_hidden_dim),
        )
        self.global_feature_dim = global_feature_dim
        self.global_hidden_dim = global_hidden_dim if global_feature_dim else 0
        self.global_head = (
            nn.Sequential(
                nn.Linear(global_feature_dim, self.global_hidden_dim),
                nn.SiLU(inplace=True),
                nn.LayerNorm(self.global_hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(self.global_hidden_dim, self.global_hidden_dim),
                nn.SiLU(inplace=True),
            )
            if global_feature_dim
            else None
        )
        self.direction_head = nn.Sequential(
            nn.Linear(3 + candidate_feature_dim, direction_hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(direction_hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(direction_hidden_dim, direction_hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(direction_hidden_dim),
        )
        self.score_head = nn.Sequential(
            nn.Linear(
                shape_hidden_dim
                + self.global_hidden_dim
                + direction_hidden_dim,
                256,
            ),
            nn.SiLU(inplace=True),
            nn.LayerNorm(256),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        global_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = points.shape[0]
        direction_count = candidate_features.shape[1]
        point_features = self.point_mlp(
            points.transpose(1, 2).contiguous()
        )
        shape_embedding = self.shape_head(point_features.amax(dim=2))
        if self.global_head is not None:
            if global_features is None:
                raise ValueError(
                    "global_features are required by this model"
                )
            shape_embedding = torch.cat(
                [shape_embedding, self.global_head(global_features)],
                dim=-1,
            )
        normalized_direction = F.normalize(
            candidate_features[:, :, :3],
            dim=-1,
        )
        if candidate_features.shape[-1] > 3:
            direction_input = torch.cat(
                [
                    normalized_direction,
                    candidate_features[:, :, 3:],
                ],
                dim=-1,
            )
        else:
            direction_input = normalized_direction
        direction_embedding = self.direction_head(
            direction_input
        )
        shape_context = shape_embedding[:, None, :].expand(
            -1,
            direction_count,
            -1,
        )
        scores = self.score_head(
            torch.cat([shape_context, direction_embedding], dim=-1)
        )
        return scores.squeeze(-1)


class PointDirectionInteractionScorer(nn.Module):
    """Score each direction after interacting with retained per-point features."""

    def __init__(
        self,
        point_channels: int = 6,
        point_embedding_dim: int = 128,
        interaction_hidden_dim: int = 64,
        direction_hidden_dim: int = 64,
        candidate_chunk_size: int = 32,
        dropout: float = 0.1,
        enable_history_head: bool = False,
        history_hidden_dim: int = 64,
        enable_query_head: bool = False,
        query_hidden_dim: int = 64,
        point_encoder_hidden_dims: tuple[int, ...] = (64, 128),
        direction_mlp_layers: int = 2,
        condition_refine_layers: int = 1,
        score_head_hidden_dims: tuple[int, ...] = (128, 64),
    ) -> None:
        super().__init__()
        if point_embedding_dim < 1 or interaction_hidden_dim < 1:
            raise ValueError("Point and interaction dimensions must be positive")
        if (
            direction_hidden_dim < 1
            or candidate_chunk_size < 1
            or history_hidden_dim < 1
            or query_hidden_dim < 1
            or direction_mlp_layers < 1
            or condition_refine_layers < 1
        ):
            raise ValueError("Direction, chunk and head dimensions must be positive")
        if (
            not point_encoder_hidden_dims
            or any(dim < 1 for dim in point_encoder_hidden_dims)
            or not score_head_hidden_dims
            or any(dim < 1 for dim in score_head_hidden_dims)
        ):
            raise ValueError("MLP hidden dimensions must be non-empty positive values")
        self.candidate_chunk_size = candidate_chunk_size
        point_encoder: list[nn.Module] = []
        point_width = point_channels
        for hidden_dim in point_encoder_hidden_dims:
            point_encoder.extend(
                [
                    nn.Conv1d(point_width, hidden_dim, 1, bias=False),
                    nn.BatchNorm1d(hidden_dim),
                    nn.SiLU(inplace=True),
                ]
            )
            point_width = hidden_dim
        point_encoder.extend(
            [
                nn.Conv1d(point_width, point_embedding_dim, 1, bias=False),
                nn.BatchNorm1d(point_embedding_dim),
                nn.SiLU(inplace=True),
            ]
        )
        self.point_mlp = nn.Sequential(*point_encoder)
        direction_layers: list[nn.Module] = []
        direction_width = 3
        for layer_index in range(direction_mlp_layers):
            direction_layers.append(
                nn.Linear(direction_width, direction_hidden_dim)
            )
            direction_layers.append(nn.SiLU(inplace=True))
            if layer_index + 1 < direction_mlp_layers:
                direction_layers.append(nn.LayerNorm(direction_hidden_dim))
            direction_width = direction_hidden_dim
        self.direction_mlp = nn.Sequential(*direction_layers)
        # n.u, p.u, tangential radius, |n.u|, and raw coordinate radius.
        self.geometry_mlp = nn.Sequential(
            nn.Linear(5, interaction_hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(interaction_hidden_dim),
        )
        self.point_condition = nn.Linear(
            point_embedding_dim,
            interaction_hidden_dim,
            bias=False,
        )
        self.direction_condition = nn.Linear(
            direction_hidden_dim,
            2 * interaction_hidden_dim,
        )
        condition_refine: list[nn.Module] = []
        for _ in range(condition_refine_layers):
            condition_refine.extend(
                [
                    nn.SiLU(inplace=True),
                    nn.LayerNorm(interaction_hidden_dim),
                    nn.Dropout(dropout),
                    nn.Linear(
                        interaction_hidden_dim,
                        interaction_hidden_dim,
                    ),
                ]
            )
        condition_refine.extend(
            [
                nn.SiLU(inplace=True),
                nn.LayerNorm(interaction_hidden_dim),
            ]
        )
        self.condition_refine = nn.Sequential(*condition_refine)
        self.salience_head = nn.Linear(interaction_hidden_dim, 1)
        representation_dim = (
            direction_hidden_dim + 2 * interaction_hidden_dim
        )
        score_layers: list[nn.Module] = []
        score_width = representation_dim
        for layer_index, hidden_dim in enumerate(score_head_hidden_dims):
            score_layers.append(nn.Linear(score_width, hidden_dim))
            score_layers.append(nn.SiLU(inplace=True))
            if layer_index == 0:
                score_layers.extend(
                    [
                        nn.LayerNorm(hidden_dim),
                        nn.Dropout(dropout),
                    ]
                )
            score_width = hidden_dim
        score_layers.append(nn.Linear(score_width, 1))
        self.score_head = nn.Sequential(*score_layers)
        representation_dim = (
            direction_hidden_dim + 2 * interaction_hidden_dim
        )
        self.history_head = (
            nn.Sequential(
                nn.Linear(representation_dim + 3, history_hidden_dim),
                nn.SiLU(inplace=True),
                nn.LayerNorm(history_hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(history_hidden_dim, 1),
            )
            if enable_history_head
            else None
        )
        query_feature_dim = 12
        self.query_head = (
            nn.Sequential(
                nn.Linear(
                    representation_dim + query_feature_dim,
                    query_hidden_dim,
                ),
                nn.SiLU(inplace=True),
                nn.LayerNorm(query_hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(query_hidden_dim, 1),
            )
            if enable_query_head
            else None
        )

    def _direction_representations(
        self,
        points: torch.Tensor,
        directions: torch.Tensor,
    ) -> torch.Tensor:
        direction_count = directions.shape[1]
        coordinates = points[:, :, :3]
        normals = points[:, :, 3:6]
        point_features = self.point_mlp(
            points.transpose(1, 2).contiguous()
        ).transpose(1, 2)
        point_base = self.point_condition(point_features)
        coordinate_radius = torch.linalg.vector_norm(
            coordinates,
            dim=-1,
        )
        representations = []
        for start in range(
            0,
            direction_count,
            self.candidate_chunk_size,
        ):
            chunk_directions = F.normalize(
                directions[
                    :,
                    start:start + self.candidate_chunk_size,
                ],
                dim=-1,
            )
            chunk_size = chunk_directions.shape[1]
            point_height = torch.einsum(
                "bnd,bud->bun",
                coordinates,
                chunk_directions,
            )
            normal_dot = torch.einsum(
                "bnd,bud->bun",
                normals,
                chunk_directions,
            )
            tangential_radius = torch.sqrt(
                (
                    coordinate_radius[:, None, :].square()
                    - point_height.square()
                ).clamp_min(0.0)
            )
            geometry = torch.stack(
                [
                    normal_dot,
                    point_height,
                    tangential_radius,
                    normal_dot.abs(),
                    coordinate_radius[:, None, :].expand(
                        -1,
                        chunk_size,
                        -1,
                    ),
                ],
                dim=-1,
            )
            geometry_embedding = self.geometry_mlp(geometry)
            direction_embedding = self.direction_mlp(chunk_directions)
            direction_scale, direction_bias = (
                self.direction_condition(direction_embedding)
                .chunk(2, dim=-1)
            )
            conditioned = (
                point_base[:, None, :, :].expand(
                    -1,
                    chunk_size,
                    -1,
                    -1,
                )
                * (1.0 + direction_scale[:, :, None, :].tanh())
                + direction_bias[:, :, None, :]
                + geometry_embedding
            )
            conditioned = self.condition_refine(conditioned)
            salience = self.salience_head(conditioned).squeeze(-1)
            weighted = torch.sum(
                conditioned
                * torch.softmax(salience, dim=-1).unsqueeze(-1),
                dim=2,
            )
            maximum = conditioned.amax(dim=2)
            representations.append(torch.cat(
                [
                    direction_embedding,
                    weighted,
                    maximum,
                ],
                dim=-1,
            ))
        return torch.cat(representations, dim=1)

    def forward(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        global_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del global_features
        if candidate_features.shape[-1] != 3:
            raise ValueError(
                "Point-direction interaction accepts direction XYZ only"
            )
        representations = self._direction_representations(
            points,
            candidate_features[:, :, :3],
        )
        return self.score_head(representations).squeeze(-1)

    def forward_dual(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        history_directions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return area scores and history logits for candidates plus history."""
        if self.history_head is None:
            raise RuntimeError("History head was not enabled")
        if candidate_features.shape[-1] != 3:
            raise ValueError(
                "Point-direction interaction accepts direction XYZ only"
            )
        if history_directions.shape != (
            points.shape[0],
            3,
        ):
            raise ValueError(
                "history_directions must have shape [batch, 3]"
            )
        direction_count = candidate_features.shape[1]
        directions = torch.cat(
            [
                candidate_features[:, :, :3],
                history_directions[:, None, :],
            ],
            dim=1,
        )
        normalized_directions = F.normalize(directions, dim=-1)
        representations = self._direction_representations(points, directions)
        area_scores = self.score_head(
            representations[:, :direction_count]
        ).squeeze(-1)
        history_logits = self.history_head(
            torch.cat(
                [representations, normalized_directions],
                dim=-1,
            )
        ).squeeze(-1)
        return (
            area_scores,
            history_logits[:, :direction_count],
            history_logits[:, -1],
        )

    def _query_direction_features(
        self,
        points: torch.Tensor,
        directions: torch.Tensor,
        query_masks: torch.Tensor,
    ) -> torch.Tensor:
        coordinates = points[:, :, :3]
        normals = points[:, :, 3:6]
        if query_masks.ndim == 2:
            query_masks = query_masks[:, :, None]
        if query_masks.shape != (*points.shape[:2], 1):
            raise ValueError("query_masks must have shape [batch, points, 1]")
        mask = query_masks[:, :, 0].to(points.dtype).clamp(0.0, 1.0)
        count = mask.sum(dim=1, keepdim=True).clamp_min(1e-6)
        fraction = mask.mean(dim=1, keepdim=True).expand(-1, 3)
        query_centroid = torch.sum(
            coordinates * mask[:, :, None],
            dim=1,
        ) / count
        query_normal = torch.sum(
            normals * mask[:, :, None],
            dim=1,
        ) / count
        features = []
        for start in range(
            0,
            directions.shape[1],
            self.candidate_chunk_size,
        ):
            chunk_directions = F.normalize(
                directions[:, start:start + self.candidate_chunk_size, :3],
                dim=-1,
            )
            point_height = torch.einsum(
                "bnd,bud->bun",
                coordinates,
                chunk_directions,
            )
            normal_dot = torch.einsum(
                "bnd,bud->bun",
                normals,
                chunk_directions,
            )
            weighted_height = point_height * mask[:, None, :]
            weighted_normal_dot = normal_dot * mask[:, None, :]
            height_mean = weighted_height.sum(dim=2) / count
            height_second = (
                point_height.square() * mask[:, None, :]
            ).sum(dim=2) / count
            height_std = torch.sqrt(
                (height_second - height_mean.square()).clamp_min(0.0)
            )
            height_max = torch.where(
                mask[:, None, :] > 0.5,
                point_height,
                torch.full_like(point_height, -torch.inf),
            ).amax(dim=2)
            has_query = (mask.sum(dim=1) > 0)[:, None].expand(
                -1,
                chunk_directions.shape[1],
            )
            height_max = torch.where(
                has_query,
                height_max,
                torch.zeros_like(height_max),
            )
            normal_dot_mean = weighted_normal_dot.sum(dim=2) / count
            normal_dot_abs_mean = (
                normal_dot.abs() * mask[:, None, :]
            ).sum(dim=2) / count
            downward_fraction = (
                F.relu(-normal_dot) * mask[:, None, :]
            ).sum(dim=2) / count
            centroid_dot = torch.einsum(
                "bd,bud->bu",
                query_centroid,
                chunk_directions,
            )
            query_normal_dot = torch.einsum(
                "bd,bud->bu",
                query_normal,
                chunk_directions,
            )
            chunk_count = chunk_directions.shape[1]
            features.append(torch.cat([
                fraction[:, None, :].expand(-1, chunk_count, -1),
                height_mean[:, :, None],
                height_std[:, :, None],
                height_max[:, :, None],
                normal_dot_mean[:, :, None],
                normal_dot_abs_mean[:, :, None],
                downward_fraction[:, :, None],
                centroid_dot[:, :, None],
                query_normal_dot[:, :, None],
                query_normal_dot.abs()[:, :, None],
            ], dim=-1))
        return torch.cat(features, dim=1)

    def forward_conditioned(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        query_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return query-independent area scores and query violation logits."""
        if self.query_head is None:
            raise RuntimeError("Query head was not enabled")
        if candidate_features.shape[-1] != 3:
            raise ValueError(
                "Point-direction interaction accepts direction XYZ only"
            )
        representations = self._direction_representations(
            points,
            candidate_features[:, :, :3],
        )
        area_scores = self.score_head(representations).squeeze(-1)
        query_features = self._query_direction_features(
            points,
            candidate_features[:, :, :3],
            query_masks,
        )
        violation_logits = self.query_head(
            torch.cat([representations, query_features], dim=-1)
        ).squeeze(-1)
        return area_scores, violation_logits


def load_geometry_feature_records(
    directory: Path,
) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    """Load a 30-degree prior manifest and index records by job ID."""
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("target_values_used_as_inputs"):
        raise ValueError(
            "Geometry prior manifest unexpectedly declares target leakage"
        )
    records = {
        str(record["job_id"]): record
        for record in manifest["records"]
    }
    candidate_names = [str(name) for name in manifest["candidate_feature_names"]]
    global_names = [str(name) for name in manifest["global_feature_names"]]
    return records, candidate_names, global_names


def stacked_feature_standardisation(
    parts: list[dict[str, Any]],
    field: str,
) -> tuple[np.ndarray, np.ndarray]:
    values = [part[field] for part in parts if part[field].size]
    if not values:
        return (
            np.zeros(0, dtype=np.float32),
            np.ones(0, dtype=np.float32),
        )
    stacked = (
        np.stack(values, axis=0)
        if values[0].ndim == 1
        else np.concatenate(values, axis=0)
    )
    mean = stacked.mean(axis=0)
    std = np.maximum(stacked.std(axis=0), 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


def load_part_rows(
    records: list[dict[str, Any]],
    point_count: int,
    geometry_feature_records: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    parts = []
    for record in records:
        with np.load(record["label_file"]) as data:
            if "points" not in data.files or "normals" not in data.files:
                raise ValueError(
                    f"Missing point cloud or normals in {record['label_file']}"
                )
            raw_points = np.asarray(data["points"], dtype=np.float32)
            raw_normals = np.asarray(data["normals"], dtype=np.float32)
            if len(raw_points) < point_count or len(raw_normals) != len(raw_points):
                raise ValueError(
                    f"Invalid point cloud shape in {record['label_file']}"
                )
            directions = np.asarray(data["directions"], dtype=np.float32)
            if directions.ndim != 2 or directions.shape[1] != 3:
                raise ValueError(
                    f"Invalid direction shape {directions.shape} in "
                    f"{record['label_file']}"
                )
            areas = np.asarray(data["projected_area_mm2"], dtype=np.float32)
            targets = np.asarray(data["score"], dtype=np.float32)
            retained_surface = np.asarray(
                data["retained_surface_mm2"],
                dtype=np.float32,
            )
        candidate_prior = np.empty(
            (len(directions), 0),
            dtype=np.float32,
        )
        global_features = np.empty(0, dtype=np.float32)
        projected_area_30 = None
        anchor_scores = np.empty(0, dtype=np.float32)
        if geometry_feature_records is not None:
            try:
                geometry_record = geometry_feature_records[record["job_id"]]
            except KeyError as error:
                raise KeyError(
                    f"Missing geometry prior for {record['job_id']}"
                ) from error
            with np.load(
                geometry_record["geometry_feature_file"]
            ) as data:
                prior_directions = np.asarray(
                    data["directions"],
                    dtype=np.float32,
                )
                if not np.allclose(
                    prior_directions,
                    directions,
                    atol=1e-7,
                ):
                    raise ValueError(
                        f"Direction mismatch for {record['job_id']}"
                    )
                candidate_prior = np.asarray(
                    data["candidate_features"],
                    dtype=np.float32,
                )
                global_features = np.asarray(
                    data["global_features"],
                    dtype=np.float32,
                )
                projected_area_30 = np.asarray(
                    data["projected_area_mm2_30"],
                    dtype=np.float32,
                )
                anchor_scores = score_from_lower_is_better(
                    projected_area_30
                ).astype(np.float32)
        points, normals = normalise_cloud(raw_points, raw_normals)
        directions /= np.clip(
            np.linalg.norm(directions, axis=1, keepdims=True),
            1e-9,
            None,
        )
        parts.append({
            "record": record,
            "points": points,
            "normals": normals,
            "directions": directions.astype(np.float32),
            "history_direction": np.asarray(
                record.get("gt_up_axis", [0.0, 0.0, 1.0]),
                dtype=np.float32,
            ),
            "areas": areas,
            "targets": targets,
            "retained_surface": retained_surface,
            "candidate_prior": candidate_prior,
            "global_features": global_features,
            "projected_area_30": projected_area_30,
            "anchor_scores": anchor_scores,
        })
    if not parts:
        raise ValueError("No labelled parts found")
    direction_count = len(parts[0]["directions"])
    if any(len(part["directions"]) != direction_count for part in parts):
        raise ValueError("Inconsistent candidate direction counts")
    return parts


def make_model_inputs(
    parts: list[dict[str, Any]],
    point_count: int,
    prior_mean: np.ndarray,
    prior_std: np.ndarray,
    global_mean: np.ndarray,
    global_std: np.ndarray,
    device: torch.device,
    augment: bool,
    generator: torch.Generator | None,
    include_areas: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    batch = len(parts)
    direction_count = len(parts[0]["directions"])
    prior_dim = len(prior_mean)
    global_dim = len(global_mean)
    points = np.empty((batch, point_count, 6), dtype=np.float32)
    candidate_features = np.empty(
        (batch, direction_count, 3 + prior_dim),
        dtype=np.float32,
    )
    global_features = np.empty(
        (batch, global_dim),
        dtype=np.float32,
    )
    targets = np.empty((batch, direction_count), dtype=np.float32)
    areas = (
        np.empty((batch, direction_count), dtype=np.float32)
        if include_areas
        else None
    )
    anchors = np.empty((batch, direction_count), dtype=np.float32)
    history_directions = np.empty((batch, 3), dtype=np.float32)
    for index, part in enumerate(parts):
        if augment:
            ids = np.random.choice(
                len(part["points"]),
                point_count,
                replace=False,
            )
        else:
            ids = fixed_point_indices(point_count, len(part["points"]))
        points[index, :, :3] = part["points"][ids]
        points[index, :, 3:] = part["normals"][ids]
        part_directions = np.asarray(part["directions"], dtype=np.float32)
        normalized_directions = part_directions / np.clip(
            np.linalg.norm(part_directions, axis=1, keepdims=True),
            1e-9,
            None,
        )
        if prior_dim:
            candidate_features[index, :, :3] = normalized_directions
            candidate_features[index, :, 3:] = normalise_features(
                part["candidate_prior"],
                prior_mean,
                prior_std,
            )
        else:
            candidate_features[index] = normalized_directions
        if global_dim:
            global_features[index] = normalise_features(
                part["global_features"],
                global_mean,
                global_std,
            )
        targets[index] = part["targets"]
        if areas is not None:
            areas[index] = part["areas"]
        if part["anchor_scores"].size:
            anchors[index] = part["anchor_scores"]
        else:
            anchors[index] = 0.0
        history_direction = np.asarray(
            part["history_direction"],
            dtype=np.float32,
        )
        history_directions[index] = history_direction / np.clip(
            np.linalg.norm(history_direction),
            1e-9,
            None,
        )

    points_tensor = torch.from_numpy(points).to(device)
    candidate_tensor = torch.from_numpy(candidate_features).to(device)
    global_tensor = torch.from_numpy(global_features).to(device)
    targets_tensor = torch.from_numpy(targets).to(device)
    areas_tensor = (
        torch.from_numpy(areas).to(device)
        if areas is not None
        else None
    )
    anchors_tensor = torch.from_numpy(anchors).to(device)
    history_tensor = torch.from_numpy(history_directions).to(device)
    if augment:
        if generator is None:
            raise ValueError("A random generator is required for training")
        rotations = random_rotations(batch, generator, device)
        points_tensor[:, :, :3] = torch.bmm(
            points_tensor[:, :, :3],
            rotations.transpose(1, 2),
        )
        points_tensor[:, :, 3:] = torch.bmm(
            points_tensor[:, :, 3:],
            rotations.transpose(1, 2),
        )
        candidate_tensor[:, :, :3] = torch.bmm(
            candidate_tensor[:, :, :3],
            rotations.transpose(1, 2),
        )
        history_tensor = torch.bmm(
            history_tensor[:, None, :],
            rotations.transpose(1, 2),
        ).squeeze(1)
    common_outputs = (
        points_tensor,
        candidate_tensor,
        global_tensor,
        targets_tensor,
    )
    if include_areas:
        return (
            *common_outputs,
            areas_tensor,
            anchors_tensor,
            history_tensor,
        )
    return (
        *common_outputs,
        anchors_tensor,
        history_tensor,
    )


def zero_last_linear_layer(model: nn.Module) -> None:
    """Make an anchor-residual model start from an exact zero residual."""
    last = model.score_head[-1]
    if not isinstance(last, nn.Linear):
        raise TypeError("PointNetDirectionScorer score head must end in Linear")
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)


def combine_anchor_residual(
    residual: torch.Tensor,
    anchors: torch.Tensor,
    anchor_weight: float,
    residual_scale: float,
) -> torch.Tensor:
    """Apply the explicit lower-threshold anchor before residual correction."""
    if residual.shape != anchors.shape:
        raise ValueError("Residual and anchor tensors must have matching shapes")
    return residual_scale * residual + anchor_weight * anchors


def step_cosine_learning_rate(
    base_learning_rate: float,
    minimum_learning_rate: float,
    step: int,
    decay_start_step: int,
    decay_end_step: int,
) -> float:
    """Hold the base LR through the start step, then cosine-decay per step."""
    if decay_end_step <= decay_start_step:
        raise ValueError("decay_end_step must be greater than decay_start_step")
    if step <= decay_start_step:
        return base_learning_rate
    if step >= decay_end_step:
        return minimum_learning_rate
    progress = (step - decay_start_step) / (
        decay_end_step - decay_start_step
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return minimum_learning_rate + (
        base_learning_rate - minimum_learning_rate
    ) * cosine


def listwise_softmax_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Match the target score distribution over each part's candidates."""
    if temperature <= 0:
        raise ValueError("Listwise temperature must be positive")
    target_probabilities = F.softmax(targets / temperature, dim=1)
    log_prediction_probabilities = F.log_softmax(
        predictions / temperature,
        dim=1,
    )
    return -(
        target_probabilities * log_prediction_probabilities
    ).sum(dim=1).mean()


def acceptable_global_listwise_loss(
    predictions: torch.Tensor,
    acceptable: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Maximize acceptable-candidate probability mass over all directions.

    This is a multi-positive listwise loss:

        -log(sum_{i in G5} softmax(p_i / T))

    The softmax denominator contains every candidate direction, so every
    direction participates in the global comparison. Unlike the older
    listwise target-distribution loss, it does not require ranking directions
    inside G5 or ranking one wrong direction against another.
    """
    if temperature <= 0:
        raise ValueError("Listwise temperature must be positive")
    if predictions.shape != acceptable.shape:
        raise ValueError(
            "Predictions and acceptable mask must have matching shapes"
        )
    if not acceptable.any(dim=1).all():
        raise ValueError("Every shape must have an acceptable direction")
    scaled = predictions / temperature
    log_partition = torch.logsumexp(scaled, dim=1)
    positive_scores = scaled.masked_fill(~acceptable, -torch.inf)
    positive_log_mass = torch.logsumexp(positive_scores, dim=1)
    return (log_partition - positive_log_mass).mean()


def topk_pairwise_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    positive_count: int,
    samples_per_shape: int,
) -> torch.Tensor:
    """Rank 45-degree target top-k candidates above sampled negatives."""
    if positive_count < 1 or samples_per_shape < 1:
        raise ValueError("Top-k loss counts must be positive")
    batch, candidate_count = targets.shape
    k = min(positive_count, candidate_count)
    positive_indices = torch.topk(
        targets,
        k=k,
        dim=1,
        sorted=False,
    ).indices
    positive_indices = torch.gather(
        positive_indices,
        1,
        torch.randint(
            0,
            k,
            (batch, samples_per_shape),
            device=predictions.device,
        ),
    )
    negative_indices = torch.randint(
        0,
        candidate_count,
        (batch, samples_per_shape),
        device=predictions.device,
    )
    positive_targets = torch.gather(targets, 1, positive_indices)
    negative_targets = torch.gather(targets, 1, negative_indices)
    gaps = (positive_targets - negative_targets).clamp_min(0.0)
    valid = gaps > 1e-6
    if not valid.any():
        return torch.zeros((), device=predictions.device)
    positive_scores = torch.gather(
        predictions,
        1,
        positive_indices,
    )
    negative_scores = torch.gather(
        predictions,
        1,
        negative_indices,
    )
    losses = F.softplus(negative_scores - positive_scores) * gaps
    return losses[valid].sum() / gaps[valid].sum().clamp_min(1e-9)


def acceptable_set_mask(
    areas: torch.Tensor,
    relative_tolerance: float,
    absolute_tolerance: float,
    fallback_count: int = 5,
) -> torch.Tensor:
    """Accept the union of near-oracle and lowest-area directions.

    Every direction within the relative/absolute area tolerance is accepted.
    The ``fallback_count`` lowest-area directions are also accepted, ensuring
    at least five acceptable candidates even when the tolerance set is small.

    For a zero-area oracle, the absolute tolerance defines the near-oracle
    set because a relative threshold would remain zero.
    """
    if areas.ndim != 2 or fallback_count < 1:
        raise ValueError("areas must be [batch, candidates] and count positive")
    minimum = areas.min(dim=1, keepdim=True).values
    threshold = torch.where(
        minimum > 0,
        minimum * (1.0 + relative_tolerance),
        minimum + absolute_tolerance,
    )
    near_oracle = areas <= threshold
    candidate_count = min(fallback_count, areas.shape[1])
    lowest_indices = torch.topk(
        areas,
        k=candidate_count,
        dim=1,
        largest=False,
        sorted=False,
    ).indices
    lowest_mask = torch.zeros_like(near_oracle).scatter_(
        1,
        lowest_indices,
        True,
    )
    return near_oracle | lowest_mask


def top1_hit_loss(
    scores: torch.Tensor,
    acceptable: torch.Tensor,
    margin: float,
    negative_samples: int = 16,
) -> torch.Tensor:
    """Push the best acceptable direction above the hardest wrong directions.

    Comparing against one tied hard negative gives an unstable, sparse
    gradient when all candidates start with nearly equal scores. Averaging
    over the highest-scoring ``negative_samples`` wrong directions keeps the
    same Top-1 objective while distributing the early gradient across the
    acceptable boundary.
    """
    if negative_samples < 1:
        raise ValueError("negative_samples must be positive")
    neg_inf = torch.finfo(scores.dtype).min
    best_good = scores.masked_fill(~acceptable, neg_inf).amax(dim=1)
    negative_scores = scores.masked_fill(acceptable, neg_inf)
    negative_count = min(negative_samples, scores.shape[1] - 1)
    hard_negative = torch.topk(
        negative_scores,
        k=negative_count,
        dim=1,
    ).values
    valid = hard_negative > neg_inf / 2
    losses = F.softplus(
        margin + hard_negative - best_good[:, None]
    ) * valid
    return (losses.sum(dim=1) / valid.sum(dim=1).clamp_min(1)).mean()


def topk_coverage_margin_loss(
    scores: torch.Tensor,
    acceptable: torch.Tensor,
    k: int,
    margin: float,
    negative_samples: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Margin objective for acceptable directions inside the predicted top-k.

    The top-k acceptable scores are compared with the hardest wrong
    directions. Using multiple hard negatives avoids the noisy symmetry
    breaking of a single argmax/topk boundary when candidate scores are tied
    at initialization, while still optimizing how many acceptable directions
    reach top-k.

    Only q <= n_acceptable positive ranks are active per part. Returns the
    mean loss and the hard (detached) mean count of acceptable directions in
    top-k.
    """
    if k < 1 or k > scores.shape[1]:
        raise ValueError("k must be between 1 and the candidate count")
    if negative_samples < 1:
        raise ValueError("negative_samples must be positive")
    dtype = scores.dtype
    device = scores.device
    neg_fill = torch.finfo(dtype).min
    n_acceptable = acceptable.sum(dim=1)
    positive = scores.masked_fill(~acceptable, neg_fill)
    negative = scores.masked_fill(acceptable, neg_fill)
    positive_top = torch.topk(positive, k=k, dim=1).values
    negative_count = min(negative_samples, scores.shape[1] - 1)
    negative_top = torch.topk(
        negative,
        k=negative_count,
        dim=1,
    ).values
    q_values = torch.arange(1, k + 1, device=device)
    valid = q_values.unsqueeze(0) <= n_acceptable.unsqueeze(1)
    comparisons = (
        margin
        + negative_top[:, :, None]
        - positive_top[:, None, :]
    )
    valid_negative = negative_top > neg_fill / 2
    valid_pairs = (
        valid_negative[:, :, None]
        & valid[:, None, :]
    )
    safe_comparisons = torch.where(
        valid_pairs,
        comparisons,
        torch.zeros_like(comparisons),
    )
    terms = F.softplus(safe_comparisons) * valid_pairs
    per_part = terms.sum(dim=(1, 2)) / valid_pairs.sum(
        dim=(1, 2)
    ).clamp_min(1).to(dtype)
    topk_indices = torch.topk(scores, k=k, dim=1).indices
    inside = acceptable.gather(1, topk_indices).sum(dim=1).to(dtype)
    return per_part.mean(), inside.mean()


def development_selection_score(metrics: dict[str, Any]) -> float:
    """Select checkpoints by practical Top-K support-area quality."""
    def ratio_quality(name: str) -> float:
        ratio = metrics.get(name)
        return 0.0 if ratio is None else 1.0 / max(float(ratio), 1.0)

    return (
        0.20 * ratio_quality("top1_area_ratio_median")
        + 0.25 * ratio_quality("top5_area_ratio_median")
        + 0.25 * ratio_quality("top10_area_ratio_median")
        + 0.15 * metrics["top5_within_10pct_rate"]
        + 0.15 * metrics["top10_within_10pct_rate"]
    )


def evaluate_and_maybe_stop(
    model: nn.Module,
    development_parts: list[dict[str, Any]],
    args: argparse.Namespace,
    prior_mean: np.ndarray,
    prior_std: np.ndarray,
    global_mean: np.ndarray,
    global_std: np.ndarray,
    device: torch.device,
    rank: int,
    distributed: bool,
    run_dir: Path,
    tensorboard_writer,
    history: list[dict[str, float]],
    best_state,
    best_score: float,
    best_epoch: int,
    stale: int,
    global_step: int,
    started: float,
    max_steps: int = 0,
) -> tuple:
    """Run the dev evaluation at the current step and sync the stop decision.

    Rank 0 evaluates, updates best_model.pt, logs to TensorBoard and decides
    on early stopping; every other rank only waits for the broadcast stop
    flag. Returns the (possibly updated) best checkpoint state, score, epoch,
    staleness counter and the stop decision.
    """
    model.eval()
    should_stop = False
    if distributed and rank != 0:
        stop_flag = torch.zeros(1, device=device, dtype=torch.int64)
        dist.broadcast(stop_flag, src=0)
        return best_state, best_score, best_epoch, stale, bool(stop_flag.item())

    development_predictions = predict_parts(
        model,
        development_parts,
        args.point_count,
        prior_mean,
        prior_std,
        global_mean,
        global_std,
        device,
        anchor_weight=args.anchor_weight,
        residual_scale=args.residual_scale,
    )
    development_rows = enriched_rows(development_predictions, development_parts)
    development_metrics = summarise_rows(development_rows)
    current_score = development_selection_score(development_metrics)
    acceptable_counts = []
    for prediction, part in zip(development_predictions, development_parts):
        acceptable = acceptable_set_mask(
            torch.as_tensor(np.asarray(part["areas"], dtype=np.float32))[None, :],
            args.acceptable_relative_tolerance,
            args.acceptable_absolute_tolerance,
            args.coverage_k,
        )
        top5 = np.argsort(-prediction)[: args.coverage_k]
        acceptable_counts.append(
            int(acceptable[0, torch.as_tensor(top5)].sum().item())
        )
    row = {
        "step": global_step,
        "validation_spearman": development_metrics["spearman_median"],
        "validation_ndcg_at_5": development_metrics["ndcg_at_5_median"],
        "validation_top1_regret": development_metrics["top1_regret_median"],
        "validation_top5_regret": development_metrics["top5_regret_median"],
        "validation_top10_regret": development_metrics["top10_regret_median"],
        "validation_top1_area_ratio": development_metrics["top1_area_ratio_median"],
        "validation_top5_area_ratio": development_metrics["top5_area_ratio_median"],
        "validation_top10_area_ratio": development_metrics["top10_area_ratio_median"],
        "validation_top1_within_5pct": development_metrics["top1_within_5pct_rate"],
        "validation_top5_within_5pct": development_metrics["top5_within_5pct_rate"],
        "validation_top5_within_10pct": development_metrics["top5_within_10pct_rate"],
        "validation_top10_within_5pct": development_metrics["top10_within_5pct_rate"],
        "validation_top10_within_10pct": development_metrics["top10_within_10pct_rate"],
        "validation_acceptable_in_top5_mean": float(np.mean(acceptable_counts)),
        "validation_selection_score": current_score,
        "elapsed_seconds": time.monotonic() - started,
    }
    history.append(row)
    # Every evaluation point gets its own immutable checkpoint so later runs
    # can never overwrite an earlier one, and so any step can be re-evaluated.
    if rank == 0:
        step_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        torch.save(
            {"epoch": global_step, "model_state_dict": step_state},
            run_dir / f"step_{global_step:08d}.pt",
        )
    if tensorboard_writer is not None:
        # Split metrics into named groups so the headline Top-K numbers are
        # visually separate from global ranking and training diagnostics.
        headline = {
            "top1_within_5pct": "validation_top1_within_5pct",
            "top5_within_5pct": "validation_top5_within_5pct",
            "top10_within_5pct": "validation_top10_within_5pct",
            "top1_area_ratio": "validation_top1_area_ratio",
        }
        ranking = {
            "spearman": "validation_spearman",
            "ndcg_at_5": "validation_ndcg_at_5",
            "top1_regret": "validation_top1_regret",
            "top5_regret": "validation_top5_regret",
        }
        for group, mapping in (
            ("headline", headline),
            ("ranking", ranking),
        ):
            for name, key in mapping.items():
                tensorboard_writer.add_scalar(
                    f"test/{group}/{name}", row[key], global_step
                )
        if "validation_acceptable_in_top5_mean" in row:
            tensorboard_writer.add_scalar(
                "test/headline/acceptable_in_top5",
                row["validation_acceptable_in_top5_mean"],
                global_step,
            )

    if current_score > best_score:
        best_score = current_score
        best_epoch = global_step
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        torch.save(
            {"epoch": global_step, "model_state_dict": best_state},
            run_dir / "best_model.pt",
        )
        stale = 0
    else:
        stale += 1

    print(
        f"step {global_step} "
        f"spearman={row['validation_spearman']:.4f} "
        f"ndcg5={row['validation_ndcg_at_5']:.4f} "
        f"top1_5pct={row['validation_top1_within_5pct']:.3f} "
        f"top5_5pct={row['validation_top5_within_5pct']:.3f} "
        f"best={best_epoch}",
        flush=True,
    )
    reached_max_steps = max_steps > 0 and global_step >= max_steps
    if distributed:
        stop_flag = torch.tensor(
            [
                1
                if (
                    (args.patience > 0 and stale >= args.patience)
                    or reached_max_steps
                )
                else 0
            ],
            device=device,
            dtype=torch.int64,
        )
        dist.broadcast(stop_flag, src=0)
        should_stop = bool(stop_flag.item())
    else:
        should_stop = (
            (args.patience > 0 and stale >= args.patience)
            or reached_max_steps
        )
    model.train()
    return best_state, best_score, best_epoch, stale, should_stop


@torch.no_grad()
def predict_parts(
    model: nn.Module,
    parts: list[dict[str, Any]],
    point_count: int,
    prior_mean: np.ndarray,
    prior_std: np.ndarray,
    global_mean: np.ndarray,
    global_std: np.ndarray,
    device: torch.device,
    batch_shapes: int = 8,
    anchor_weight: float = 0.0,
    residual_scale: float = 1.0,
) -> list[np.ndarray]:
    model.eval()
    predictions = []
    for start in range(0, len(parts), batch_shapes):
        selected = parts[start:start + batch_shapes]
        (
            points,
            candidate_features,
            global_features,
            _,
            anchors,
            _,
        ) = make_model_inputs(
            selected,
            point_count,
            prior_mean,
            prior_std,
            global_mean,
            global_std,
            device,
            augment=False,
            generator=None,
        )
        residual = model(
                points,
                candidate_features,
                global_features if len(global_mean) else None,
            )
        prediction = combine_anchor_residual(
            residual,
            anchors,
            anchor_weight,
            residual_scale,
        )
        predictions.extend(prediction.float().cpu().numpy())
    return predictions


def load_reference_model(path: Path) -> dict[str, Any]:
    reference = json.loads(path.read_text(encoding="utf-8"))
    test = reference["test"]
    for key in (
        "model",
        "pointnet_direction_only",
        "pointnet",
    ):
        if key in test:
            return test[key]
    raise KeyError(f"No supported model metrics found in {path}")


def write_report(
    path: Path,
    arguments: argparse.Namespace,
    metrics: dict[str, Any],
) -> None:
    network = metrics["test"]["network"]
    direction_only = metrics["test"]["direction_only_reference"]
    prior30 = metrics["test"]["geometry_prior_30deg_baseline"]
    baseline = metrics["test"]["retained_surface_baseline"]
    anchor_weight = metrics["model"]["anchor_weight"]
    residual_scale = metrics["model"]["residual_scale"]
    point_encoding_lines = (
        f"- 每个零件的全部点先通过全局 max pooling 压缩成 "
        f"{arguments.point_embedding_dim} 维 embedding。\n"
        "- 全局形状 embedding 在之后才与候选方向 embedding 拼接。"
    )
    anchor_lines = (
        "- 网络直接输出候选分数，本实验不使用 30° anchor 或残差尺度。"
    )
    if prior30 is None:
        title = (
            "4096 点逐点方向交互评分器"
            if arguments.architecture == "point_direction"
            else "4096 点 PointNet 方向-only 评分器"
        )
        comparison_header = (
            "逐点方向交互"
            if arguments.architecture == "point_direction"
            else "方向-only PointNet"
        )
        comparison_values = direction_only
        if arguments.architecture == "point_direction":
            point_encoding_lines = (
                f"- 每件零件的逐点特征只编码一次，得到 "
                f"{arguments.interaction_point_dim} 维逐点表示。\n"
                "- 对每个候选方向，网络在保留逐点表示时计算 "
                "`n·u`、`p·u`、切向半径等基础关系。\n"
                "- 方向条件化后的逐点表示通过 salience 加权和与最大值汇总，"
                "再输出该方向的分数。"
            )
            input_lines = (
                "- 每个候选方向只输入 3 维 XYZ。\n"
                "- 不使用任何30°候选面积特征或几何 baseline。"
            )
        else:
            input_lines = (
                "- 每个候选方向只输入 3 维 XYZ。\n"
                "- 不使用候选几何特征或几何 baseline。"
            )
        results_table = f"""| 指标 | 当前网络 | 方向-only参考 | 45°保留面规则 |
|---|---:|---:|---:|
| Spearman 均值 | {network["spearman_mean"]:.4f} | {direction_only["spearman_mean"]:.4f} | {baseline["spearman_mean"]:.4f} |
| Spearman 中位数 | {network["spearman_median"]:.4f} | {direction_only["spearman_median"]:.4f} | {baseline["spearman_median"]:.4f} |
| Kendall 中位数 | {network["kendall_median"]:.4f} | {direction_only["kendall_median"]:.4f} | {baseline["kendall_median"]:.4f} |
| NDCG@5 均值 | {network["ndcg_at_5_mean"]:.4f} | {direction_only["ndcg_at_5_mean"]:.4f} | {baseline["ndcg_at_5_mean"]:.4f} |
| NDCG@5 中位数 | {network["ndcg_at_5_median"]:.4f} | {direction_only["ndcg_at_5_median"]:.4f} | {baseline["ndcg_at_5_median"]:.4f} |
| NDCG@10 中位数 | {network["ndcg_at_10_median"]:.4f} | {direction_only["ndcg_at_10_median"]:.4f} | {baseline["ndcg_at_10_median"]:.4f} |
| Top-1 regret 中位数 | {network["top1_regret_median"]:.4f} | {direction_only["top1_regret_median"]:.4f} | {baseline["top1_regret_median"]:.4f} |
| Top-1 面积/oracle 中位数 | {network["top1_area_ratio_median"]:.4f} | {direction_only["top1_area_ratio_median"]:.4f} | {baseline["top1_area_ratio_median"]:.4f} |
| Top-5 精确命中 | {network["top5_exact_count"]}/{network["count"]} | {direction_only["top5_exact_count"]}/{direction_only["count"]} | {baseline["top5_exact_count"]}/{baseline["count"]} |"""
    else:
        title = "4096 点 PointNet＋30° 几何先验评分器"
        comparison_header = "PointNet＋30°先验"
        comparison_values = network
        point_encoding_lines = (
            f"- 每个零件的全部点先通过全局 max pooling 压缩成 "
            f"{arguments.point_embedding_dim} 维 embedding。\n"
            "- PointNet 形状向量额外拼接旋转不变全局形状特征。"
        )
        anchor_lines = (
            f"- `anchor_weight={anchor_weight:g}`，"
            f"`residual_scale={residual_scale:g}`。\n"
            "- 残差头零初始化；训练前输出精确等于30°规则分数。"
        )
        input_lines = (
            f"- 每个候选方向输入 3 维方向、"
            f"{len(metrics['dataset']['candidate_input']) - 3} 维 "
            "30°候选几何特征。\n"
            f"- PointNet 形状向量额外拼接 "
            f"{metrics['dataset']['global_input_dim']} 维旋转不变全局形状特征。\n"
            "- 30°先验不应用小孔豁免，也不读取 45°目标面积。"
        )
        results_table = f"""| 指标 | {comparison_header} | 方向-only PointNet | 30°规则直接排序 | 45°保留面规则 |
|---|---:|---:|---:|---:|
| Spearman 均值 | {comparison_values["spearman_mean"]:.4f} | {direction_only["spearman_mean"]:.4f} | {prior30["spearman_mean"]:.4f} | {baseline["spearman_mean"]:.4f} |
| Spearman 中位数 | {comparison_values["spearman_median"]:.4f} | {direction_only["spearman_median"]:.4f} | {prior30["spearman_median"]:.4f} | {baseline["spearman_median"]:.4f} |
| Kendall 中位数 | {comparison_values["kendall_median"]:.4f} | {direction_only["kendall_median"]:.4f} | {prior30["kendall_median"]:.4f} | {baseline["kendall_median"]:.4f} |
| NDCG@5 均值 | {comparison_values["ndcg_at_5_mean"]:.4f} | {direction_only["ndcg_at_5_mean"]:.4f} | {prior30["ndcg_at_5_mean"]:.4f} | {baseline["ndcg_at_5_mean"]:.4f} |
| NDCG@5 中位数 | {comparison_values["ndcg_at_5_median"]:.4f} | {direction_only["ndcg_at_5_median"]:.4f} | {prior30["ndcg_at_5_median"]:.4f} | {baseline["ndcg_at_5_median"]:.4f} |
| NDCG@10 中位数 | {comparison_values["ndcg_at_10_median"]:.4f} | {direction_only["ndcg_at_10_median"]:.4f} | {prior30["ndcg_at_10_median"]:.4f} | {baseline["ndcg_at_10_median"]:.4f} |
| Top-1 regret 中位数 | {comparison_values["top1_regret_median"]:.4f} | {direction_only["top1_regret_median"]:.4f} | {prior30["top1_regret_median"]:.4f} | {baseline["top1_regret_median"]:.4f} |
| Top-1 面积/oracle 中位数 | {comparison_values["top1_area_ratio_median"]:.4f} | {direction_only["top1_area_ratio_median"]:.4f} | {prior30["top1_area_ratio_median"]:.4f} | {baseline["top1_area_ratio_median"]:.4f} |
| Top-5 精确命中 | {comparison_values["top5_exact_count"]}/{comparison_values["count"]} | {direction_only["top5_exact_count"]}/{direction_only["count"]} | {prior30["top5_exact_count"]}/{prior30["count"]} | {baseline["top5_exact_count"]}/{baseline["count"]} |"""
    path.write_text(
        f"""# {title}

## 输入与网络

- 每件零件 {arguments.point_count} 点，输入 XYZ＋法向，共 6 个通道。
{point_encoding_lines}
{input_lines}
- 每个候选方向使用同一个评分函数，输出一个标量分数。
- 训练时对点云、法向和候选方向施加同一个随机 SO(3) 旋转。
{anchor_lines}
- 45°投影面积目标只进入损失和评价，不进入输入。

## Test 结果

{results_table}

## 推荐质量

| 指标 | Top-1 | Top-5 | Top-10 |
|---|---:|---:|---:|
| 最小面积 / oracle，中位数 | {network["top1_area_ratio_median"]:.4f} | {network["top5_area_ratio_median"]:.4f} | {network["top10_area_ratio_median"]:.4f} |
| 最小面积 / oracle，P90 | {network["top1_area_ratio_p90"]:.4f} | {network["top5_area_ratio_p90"]:.4f} | {network["top10_area_ratio_p90"]:.4f} |
| 面积误差 ≤5% | {network["top1_within_5pct_count"]}/{network["count"]} | {network["top5_within_5pct_count"]}/{network["count"]} | {network["top10_within_5pct_count"]}/{network["count"]} |
| 面积误差 ≤10% | {network["top1_within_10pct_count"]}/{network["count"]} | {network["top5_within_10pct_count"]}/{network["count"]} | {network["top10_within_10pct_count"]}/{network["count"]} |
| 绝对面积差中位数 (mm²) | {network["top1_area_excess_mm2_median"]:.2f} | {network["top5_area_excess_mm2_median"]:.2f} | {network["top10_area_excess_mm2_median"]:.2f} |
| 绝对面积差 P90 (mm²) | {network["top1_area_excess_mm2_p90"]:.2f} | {network["top5_area_excess_mm2_p90"]:.2f} | {network["top10_area_excess_mm2_p90"]:.2f} |

面积比只在 oracle 面积大于零时定义。oracle 面积为零时，只有候选也达到零面积才算阈值成功。

## 训练

- 参数更新零件：{metrics["dataset"]["fit_count"]}
- development 零件：{metrics["dataset"]["development_count"]}
- test 零件：{metrics["dataset"]["test_count"]}
- 最佳 epoch：{metrics["training"]["best_epoch"]}
- 完成 epoch：{metrics["training"]["epochs_completed"]}
- 参数量：{metrics["model"]["parameters"]}
- 30°几何先验：{metrics["dataset"]["uses_30deg_geometry_prior"]}
- test 零件加载耗时：{metrics["timing"]["test_parts_load_seconds"]:.4f} 秒
- test 模型前向耗时：{metrics["timing"]["test_model_forward_seconds"]:.4f} 秒
- Top-K 候选精确复核耗时：需针对实际支撑实现单独测量

## 产物

- `metrics.json`
- `per_part.csv`
- `history.json`
- `config.json`

生成数据不提交到 Git。
""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("labels/projection_support_area_v0_256"),
    )
    parser.add_argument(
        "--pointnet-reference-report",
        type=Path,
        default=Path(
            "reports/pointnet_direction_only_4096_expanded_932_100_2026-11-20/metrics.json"
        ),
    )
    parser.add_argument(
        "--name",
        default="pointnet_direction_only_4096_2026-11-20",
    )
    parser.add_argument(
        "--architecture",
        choices=["global", "point_direction"],
        default="global",
        help=(
            "global pools points before direction interaction; "
            "point_direction interacts with retained per-point features"
        ),
    )
    parser.add_argument(
        "--geometry-features",
        type=Path,
        help="30-degree prior feature directory with manifest.json",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        help=(
            "Optional split JSON inside the dataset. Defaults to the "
            "dataset's split.json."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=120,
        help="Maximum epochs; set 0 to run until manually stopped.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help=(
            "Optional hard stop at this global optimizer step. If that step "
            "is also an evaluation point, the checkpoint and test metrics "
            "are written before all DDP ranks exit. 0 disables the limit."
        ),
    )
    parser.add_argument(
        "--lr-decay-epochs",
        type=int,
        default=0,
        help=(
            "Cosine-decay horizon in epochs. After the horizon the minimum "
            "learning rate is held. 0 follows --epochs, or 120 when --epochs=0."
        ),
    )
    parser.add_argument(
        "--lr-decay-start-step",
        type=int,
        default=-1,
        help=(
            "Optional absolute optimizer step where step-based cosine decay "
            "starts. Hold the base learning rate through this step."
        ),
    )
    parser.add_argument(
        "--lr-decay-end-step",
        type=int,
        default=-1,
        help=(
            "Optional absolute optimizer step where step-based cosine decay "
            "reaches its minimum learning rate."
        ),
    )
    parser.add_argument(
        "--start-step",
        type=int,
        default=0,
        help="Global step offset when warm-starting from an existing run.",
    )
    parser.add_argument("--batch-shapes", type=int, default=16)
    parser.add_argument("--point-count", type=int, default=4096)
    parser.add_argument("--point-embedding-dim", type=int, default=1024)
    parser.add_argument("--shape-hidden-dim", type=int, default=256)
    parser.add_argument("--direction-hidden-dim", type=int, default=128)
    parser.add_argument("--interaction-point-dim", type=int, default=128)
    parser.add_argument("--interaction-hidden-dim", type=int, default=64)
    parser.add_argument("--candidate-chunk-size", type=int, default=16)
    parser.add_argument(
        "--point-encoder-hidden-dims",
        type=int,
        nargs="+",
        default=[64, 128],
        help=(
            "Hidden output channels before the final point embedding layer "
            "for point_direction models. The default preserves the original "
            "3-layer point encoder."
        ),
    )
    parser.add_argument(
        "--direction-mlp-layers",
        type=int,
        default=2,
        help="Number of linear layers in the point_direction direction MLP.",
    )
    parser.add_argument(
        "--condition-refine-layers",
        type=int,
        default=1,
        help="Number of hidden refinement blocks after FiLM conditioning.",
    )
    parser.add_argument(
        "--score-head-hidden-dims",
        type=int,
        nargs="+",
        default=[128, 64],
        help=(
            "Hidden widths in the point_direction area score MLP. The "
            "default preserves the B-experiment 256→128→64→1 head."
        ),
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pairwise-weight", type=float, default=0.5)
    parser.add_argument("--pairwise-samples", type=int, default=128)
    parser.add_argument("--mse-weight", type=float, default=1.0)
    parser.add_argument("--listwise-weight", type=float, default=0.0)
    parser.add_argument("--listwise-temperature", type=float, default=0.1)
    parser.add_argument("--topk-weight", type=float, default=0.0)
    parser.add_argument("--topk-positive-count", type=int, default=10)
    parser.add_argument("--topk-pairwise-samples", type=int, default=64)
    parser.add_argument(
        "--hit-weight", type=float, default=0.0,
        help="Weight on the Top-1 hit loss (hard negative vs. best in G_5).",
    )
    parser.add_argument(
        "--coverage-weight", type=float, default=0.0,
        help="Weight on the Top-5 coverage margin loss.",
    )
    parser.add_argument(
        "--global-listwise-weight",
        type=float,
        default=0.0,
        help=(
            "Weight on the multi-positive acceptable-set listwise loss "
            "against all candidate directions."
        ),
    )
    parser.add_argument(
        "--loss-negative-samples",
        type=int,
        default=16,
        help=(
            "Number of highest-scoring wrong directions compared against "
            "acceptable directions in each Top-K loss."
        ),
    )
    parser.add_argument(
        "--acceptable-relative-tolerance", type=float, default=0.05,
        help="Accept the union of the lowest coverage-k areas and areas "
             "within this fraction of the oracle area. Default 0.05 matches "
             "the evaluation's within_5pct metric.",
    )
    parser.add_argument(
        "--acceptable-absolute-tolerance", type=float, default=0.0,
        help="Optional near-oracle area tolerance for zero-oracle parts, in mm^2. "
             "The lowest-area five remain acceptable regardless.",
    )
    parser.add_argument("--hit-margin", type=float, default=0.5)
    parser.add_argument("--coverage-k", type=int, default=5)
    parser.add_argument(
        "--coverage-margin", type=float, default=0.2,
        help="Margin between the acceptable and unacceptable scores in the "
             "Top-K coverage loss.",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Warm-start the model from a saved checkpoint (for example the "
             "area backbone from an earlier run).",
    )
    parser.add_argument(
        "--anchor-weight",
        type=float,
        default=0.0,
        help=(
            "Weight on the lower-threshold anchor score. Set to 1 with a "
            "geometry prior to train an anchored residual model."
        ),
    )
    parser.add_argument(
        "--residual-scale",
        type=float,
        default=1.0,
        help="Multiplier on the network residual when an anchor is enabled.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=30,
        help="Early-stop patience in evaluations; set 0 to disable.",
    )
    parser.add_argument(
        "--eval-every", type=int, default=1,
        help="Run the dev evaluation every N epochs (the final epoch is "
             "always evaluated). Checkpoints are still saved every epoch.",
    )
    parser.add_argument(
        "--eval-every-steps", type=int, default=0,
        help="Evaluate every N optimizer steps instead of every N epochs. "
             "0 disables step-based evaluation. Checkpoints are saved at "
             "every evaluation point.",
    )
    parser.add_argument(
        "--accumulate-steps", type=int, default=1,
        help=(
            "Number of optimizer steps whose gradients are summed before "
            "updating. Effective batch = batch_shapes x accumulate_steps x "
            "world_size."
        ),
    )
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--no-dev",
        action="store_true",
        help=(
            "Two-way split: fit on every training record and evaluate on the "
            "held-out test split instead of carving a dev project out of the "
            "training data."
        ),
    )
    parser.add_argument(
        "--save-every-epoch",
        action="store_true",
        help="Keep a numbered checkpoint for every epoch (epoch_001.pt, ...).",
    )
    args = parser.parse_args()
    if (
        args.epochs < 0
        or args.max_steps < 0
        or args.start_step < 0
        or args.lr_decay_epochs < 0
    ):
        parser.error(
            "epochs, max-steps, start-step, and lr-decay-epochs "
            "must be non-negative"
        )
    if args.max_steps and args.start_step >= args.max_steps:
        parser.error("start-step must be lower than max-steps")
    step_lr_enabled = (
        args.lr_decay_start_step >= 0
        or args.lr_decay_end_step >= 0
    )
    if step_lr_enabled and (
        args.lr_decay_start_step < 0
        or args.lr_decay_end_step <= args.lr_decay_start_step
    ):
        parser.error(
            "lr-decay-start-step and lr-decay-end-step must both be set, "
            "with end greater than start"
        )
    if args.batch_shapes < 1 or args.point_count < 16:
        parser.error("batch-shapes and point-count must be positive")
    if args.mse_weight < 0 or args.pairwise_weight < 0:
        parser.error("MSE and pairwise weights must be non-negative")
    if args.listwise_weight < 0 or args.topk_weight < 0:
        parser.error("Listwise and Top-K weights must be non-negative")
    if (
        args.hit_weight < 0
        or args.coverage_weight < 0
        or args.global_listwise_weight < 0
    ):
        parser.error(
            "Hit, coverage, and global-listwise weights must be non-negative"
        )
    if args.loss_negative_samples < 1:
        parser.error("loss-negative-samples must be positive")
    if (
        args.acceptable_relative_tolerance < 0
        or args.acceptable_absolute_tolerance < 0
    ):
        parser.error("Acceptable-area tolerances must be non-negative")
    if args.hit_margin < 0:
        parser.error("Hit margin must be non-negative")
    if args.coverage_k < 1:
        parser.error("Coverage k must be positive")
    if args.coverage_margin < 0:
        parser.error("Coverage margin must be non-negative")
    if args.patience < 0:
        parser.error("Patience must be non-negative")
    if args.listwise_temperature <= 0:
        parser.error("Listwise temperature must be positive")
    if (
        args.topk_positive_count < 1
        or args.topk_pairwise_samples < 1
    ):
        parser.error("Top-K loss counts must be positive")
    if args.anchor_weight and args.geometry_features is None:
        parser.error("--anchor-weight requires --geometry-features")
    if args.architecture == "point_direction" and args.geometry_features:
        parser.error(
            "--architecture point_direction accepts point cloud and direction "
            "XYZ only; remove --geometry-features"
        )
    if args.interaction_point_dim < 1:
        parser.error("--interaction-point-dim must be positive")
    if args.interaction_hidden_dim < 1:
        parser.error("--interaction-hidden-dim must be positive")
    if (
        not args.point_encoder_hidden_dims
        or any(dim < 1 for dim in args.point_encoder_hidden_dims)
        or not args.score_head_hidden_dims
        or any(dim < 1 for dim in args.score_head_hidden_dims)
    ):
        parser.error("MLP hidden dimensions must be positive")
    if args.direction_mlp_layers < 1:
        parser.error("--direction-mlp-layers must be positive")
    if args.condition_refine_layers < 1:
        parser.error("--condition-refine-layers must be positive")
    if args.candidate_chunk_size < 1:
        parser.error("--candidate-chunk-size must be positive")

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    # DDP: launched via torchrun --nproc_per_node=N. Each rank owns one GPU
    # and sees a disjoint shard of the training parts, so the effective batch
    # is batch_shapes x accumulate_steps x world_size.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    if distributed and device.type == "cuda":
        device = torch.device(f"cuda:{local_rank}")
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed + rank)

    root = Path(__file__).resolve().parents[1]
    dataset_dir = (root / args.dataset).resolve()
    split_path = (
        (root / args.split_file).resolve()
        if args.split_file is not None
        else dataset_dir / "split.json"
    )
    geometry_features_dir = (
        (root / args.geometry_features).resolve()
        if args.geometry_features is not None
        else None
    )
    pointnet_reference_path = (root / args.pointnet_reference_report).resolve()
    split = json.loads(split_path.read_text(encoding="utf-8"))
    source_train_records = split["train_records"]
    test_records = split["validation_records"]
    if args.no_dev:
        # Two-way split: every training record is used for fitting and the
        # held-out test split doubles as the evaluation set. Test metrics are
        # then model-selection metrics, which is the intended usage here.
        development_project = None
        fit_records = list(source_train_records)
        development_records = list(test_records)
    else:
        development_project = choose_development_project(source_train_records)
        fit_records = [
            record
            for record in source_train_records
            if record["source_project"] != development_project
        ]
        development_records = [
            record
            for record in source_train_records
            if record["source_project"] == development_project
        ]
    fit_hashes = {record["mesh_hash_sha256"] for record in fit_records}
    development_hashes = {
        record["mesh_hash_sha256"] for record in development_records
    }
    test_hashes = {record["mesh_hash_sha256"] for record in test_records}
    # In two-way (--no-dev) mode development_records *is* the test split, so
    # only the train/test overlap is a real error.
    if fit_hashes & test_hashes or (
        not args.no_dev
        and (
            fit_hashes & development_hashes
            or development_hashes & test_hashes
        )
    ):
        raise ValueError("Geometry hash overlap detected between data splits")

    geometry_feature_records = None
    candidate_prior_names: list[str] = []
    global_feature_names: list[str] = []
    if geometry_features_dir is not None:
        (
            geometry_feature_records,
            candidate_prior_names,
            global_feature_names,
        ) = load_geometry_feature_records(geometry_features_dir)

    fit_parts = load_part_rows(
        fit_records,
        args.point_count,
        geometry_feature_records,
    )
    development_parts = load_part_rows(
        development_records,
        args.point_count,
        geometry_feature_records,
    )
    test_load_started = time.monotonic()
    test_parts = load_part_rows(
        test_records,
        args.point_count,
        geometry_feature_records,
    )
    test_data_load_seconds = time.monotonic() - test_load_started

    prior_mean, prior_std = stacked_feature_standardisation(
        fit_parts,
        "candidate_prior",
    )
    global_mean, global_std = stacked_feature_standardisation(
        fit_parts,
        "global_features",
    )
    if len(prior_mean) != len(candidate_prior_names):
        raise ValueError(
            "Candidate prior feature names and values have inconsistent sizes"
        )
    if len(global_mean) != len(global_feature_names):
        raise ValueError(
            "Global feature names and values have inconsistent sizes"
        )

    if args.architecture == "point_direction":
        model = PointDirectionInteractionScorer(
            point_channels=6,
            point_embedding_dim=args.interaction_point_dim,
            interaction_hidden_dim=args.interaction_hidden_dim,
            direction_hidden_dim=args.direction_hidden_dim,
            candidate_chunk_size=args.candidate_chunk_size,
            dropout=args.dropout,
            point_encoder_hidden_dims=tuple(
                args.point_encoder_hidden_dims
            ),
            direction_mlp_layers=args.direction_mlp_layers,
            condition_refine_layers=args.condition_refine_layers,
            score_head_hidden_dims=tuple(args.score_head_hidden_dims),
        ).to(device)
    else:
        model = PointNetDirectionScorer(
            point_channels=6,
            point_embedding_dim=args.point_embedding_dim,
            shape_hidden_dim=args.shape_hidden_dim,
            direction_hidden_dim=args.direction_hidden_dim,
            candidate_feature_dim=len(prior_mean),
            global_feature_dim=len(global_mean),
            dropout=args.dropout,
        ).to(device)
    if args.init_from is not None:
        init_path = (root / args.init_from).resolve()
        initial = torch.load(init_path, map_location="cpu")
        initial_state = initial.get("model_state_dict", initial)
        initial_state = {
            key.removeprefix("module."): value
            for key, value in initial_state.items()
        }
        model.load_state_dict(initial_state)
        if rank == 0:
            print(f"warm-started model weights from {init_path}", flush=True)
    if args.anchor_weight:
        zero_last_linear_layer(model)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    train_model = model
    if distributed:
        train_model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    lr_decay_epochs = args.lr_decay_epochs or (
        args.epochs if args.epochs > 0 else 120
    )
    scheduler = (
        None
        if step_lr_enabled
        else torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=lr_decay_epochs,
            eta_min=args.learning_rate * 0.02,
        )
    )

    run_dir = root / "runs" / args.name
    report_dir = root / "reports" / args.name
    if rank == 0 and (run_dir.exists() or report_dir.exists()):
        parser.error("Existing run/report directory; choose a new --name")
    if rank == 0:
        run_dir.mkdir(parents=True)
        report_dir.mkdir(parents=True)
        # Keep the exact launch arguments from the start of the run. The
        # richer final config.json is written after training, so this file
        # still makes an interrupted run reproducible.
        launch_arguments = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
        (run_dir / "launch_args.json").write_text(
            json.dumps(launch_arguments, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if distributed:
        dist.barrier()
    tensorboard_writer = None
    if rank == 0:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tensorboard_writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))
        except ImportError:
            print("tensorboard not available; logging to jsonl only", flush=True)

    history: list[dict[str, float]] = []
    best_score = -math.inf
    best_epoch = 0
    best_state = None
    stale = 0
    started = time.monotonic()
    global_step = args.start_step
    step_level_stop = False
    epoch = 0
    while args.epochs == 0 or epoch < args.epochs:
        epoch += 1
        model.train()
        # Every rank shuffles identically then takes a strided shard, so the
        # parts are disjoint across ranks and cover the whole split.
        order = np.random.permutation(len(fit_parts))
        order = order[rank::world_size]
        # DDP performs an all-reduce of gradients on every backward pass, so
        # all ranks must execute exactly the same number of optimizer steps.
        # With 922 parts over 3 ranks the shards are 308/308/306; truncate
        # every shard to the shortest one (dropping at most world_size - 1
        # parts per epoch) to keep the collectives aligned.
        per_rank_steps = len(fit_parts) // world_size // args.batch_shapes
        order = order[:per_rank_steps * args.batch_shapes]
        totals = {
            "total": 0.0,
            "mse": 0.0,
            "rank": 0.0,
            "listwise": 0.0,
            "topk": 0.0,
            "hit": 0.0,
            "coverage": 0.0,
            "global_listwise": 0.0,
            "acceptable_in_topk": 0.0,
            "score_spread": 0.0,
        }
        batches = 0
        accumulate_count = 0
        for start in range(0, len(order), args.batch_shapes):
            if step_lr_enabled:
                learning_rate = step_cosine_learning_rate(
                    args.learning_rate,
                    args.learning_rate * 0.02,
                    global_step + 1,
                    args.lr_decay_start_step,
                    args.lr_decay_end_step,
                )
                for parameter_group in optimizer.param_groups:
                    parameter_group["lr"] = learning_rate
            selected = [
                fit_parts[int(index)]
                for index in order[start:start + args.batch_shapes]
            ]
            (
                points,
                candidate_features,
                global_features,
                targets,
                areas,
                anchors,
                _,
            ) = make_model_inputs(
                selected,
                args.point_count,
                prior_mean,
                prior_std,
                global_mean,
                global_std,
                device,
                augment=True,
                generator=generator,
                include_areas=True,
            )
            residual = train_model(
                points,
                candidate_features,
                global_features if len(global_mean) else None,
            )
            predictions = combine_anchor_residual(
                residual,
                anchors,
                args.anchor_weight,
                args.residual_scale,
            )
            mse = F.mse_loss(predictions, targets)
            batch, candidates = targets.shape
            left = torch.randint(
                0,
                candidates,
                (batch, args.pairwise_samples),
                device=device,
            )
            right = torch.randint(
                0,
                candidates,
                (batch, args.pairwise_samples),
                device=device,
            )
            target_difference = (
                torch.gather(targets, 1, left)
                - torch.gather(targets, 1, right)
            )
            valid = target_difference.abs() > 1e-5
            if valid.any():
                rank_loss = F.softplus(
                    -torch.sign(target_difference[valid])
                    * (
                        torch.gather(predictions, 1, left)[valid]
                        - torch.gather(predictions, 1, right)[valid]
                    )
                ).mean()
            else:
                rank_loss = torch.zeros((), device=device)
            listwise_loss = (
                listwise_softmax_loss(
                    predictions,
                    targets,
                    args.listwise_temperature,
                )
                if args.listwise_weight
                else torch.zeros((), device=device)
            )
            topk_loss = (
                topk_pairwise_loss(
                    predictions,
                    targets,
                    args.topk_positive_count,
                    args.topk_pairwise_samples,
                )
                if args.topk_weight
                else torch.zeros((), device=device)
            )
            if (
                args.hit_weight
                or args.coverage_weight
                or args.global_listwise_weight
            ):
                acceptable = acceptable_set_mask(
                    areas,
                    args.acceptable_relative_tolerance,
                    args.acceptable_absolute_tolerance,
                    args.coverage_k,
                )
                topk_indices = torch.topk(
                    predictions,
                    k=min(args.coverage_k, candidates),
                    dim=1,
                ).indices
                acceptable_in_topk = (
                    acceptable.gather(1, topk_indices)
                    .sum(dim=1)
                    .to(predictions.dtype)
                    .mean()
                    .detach()
                )
            hit_loss = (
                top1_hit_loss(
                    predictions,
                    acceptable,
                    args.hit_margin,
                    args.loss_negative_samples,
                )
                if args.hit_weight
                else torch.zeros((), device=device)
            )
            if args.coverage_weight:
                coverage_loss, acceptable_in_topk = topk_coverage_margin_loss(
                    predictions,
                    acceptable,
                    args.coverage_k,
                    args.coverage_margin,
                    args.loss_negative_samples,
                )
                acceptable_in_topk = acceptable_in_topk.detach()
            else:
                coverage_loss = torch.zeros((), device=device)
                if not (
                    args.hit_weight
                    or args.coverage_weight
                    or args.global_listwise_weight
                ):
                    acceptable_in_topk = torch.zeros((), device=device)
            global_listwise_loss = (
                acceptable_global_listwise_loss(
                    predictions,
                    acceptable,
                    args.listwise_temperature,
                )
                if args.global_listwise_weight
                else torch.zeros((), device=device)
            )
            loss = (
                args.mse_weight * mse
                + args.pairwise_weight * rank_loss
                + args.listwise_weight * listwise_loss
                + args.topk_weight * topk_loss
                + args.hit_weight * hit_loss
                + args.coverage_weight * coverage_loss
                + args.global_listwise_weight * global_listwise_loss
            )
            # Gradient accumulation: --accumulate-steps batches of
            # --batch-shapes parts are summed before one optimizer step, so
            # the effective batch is their product. Each forward still runs
            # at --batch-shapes, which keeps memory flat on cards that cannot
            # fit a larger batch.
            if args.accumulate_steps > 1:
                (loss / args.accumulate_steps).backward()
            else:
                loss.backward()
            accumulate_count += 1
            if accumulate_count >= args.accumulate_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulate_count = 0
            totals["total"] += float(loss.item())
            totals["mse"] += float(mse.item())
            totals["hit"] += float(hit_loss.item())
            totals["coverage"] += float(coverage_loss.item())
            totals["global_listwise"] += float(
                global_listwise_loss.item()
            )
            totals["acceptable_in_topk"] += float(acceptable_in_topk.item())
            totals["score_spread"] += float(
                (
                    predictions.amax(dim=1) - predictions.amin(dim=1)
                ).mean().item()
            )
            totals["rank"] += float(rank_loss.item())
            totals["listwise"] += float(listwise_loss.item())
            totals["topk"] += float(topk_loss.item())
            batches += 1
            global_step += 1
            if rank == 0 and tensorboard_writer is not None:
                tensorboard_writer.add_scalar(
                    "train/optimization/total_loss", float(loss.item()), global_step
                )
                tensorboard_writer.add_scalar(
                    "train/optimization/lr",
                    optimizer.param_groups[0]["lr"],
                    global_step,
                )
                tensorboard_writer.add_scalar(
                    "train/optimization/mse", float(mse.item()), global_step
                )
                tensorboard_writer.add_scalar(
                    "train/objectives/top1_hit", float(hit_loss.item()), global_step
                )
                tensorboard_writer.add_scalar(
                    "train/objectives/top5_coverage",
                    float(coverage_loss.item()),
                    global_step,
                )
                tensorboard_writer.add_scalar(
                    "train/objectives/top5_global_listwise",
                    float(global_listwise_loss.item()),
                    global_step,
                )
                tensorboard_writer.add_scalar(
                    "train/objectives/acceptable_in_top5",
                    float(acceptable_in_topk.item()),
                    global_step,
                )
                tensorboard_writer.add_scalar(
                    "train/objectives/score_spread",
                    float(
                        (
                            predictions.amax(dim=1)
                            - predictions.amin(dim=1)
                        ).mean().item()
                    ),
                    global_step,
                )
                tensorboard_writer.add_scalar(
                    "train/objectives/pairwise", float(rank_loss.item()), global_step
                )
                tensorboard_writer.add_scalar(
                    "train/objectives/legacy_topk", float(topk_loss.item()), global_step
                )
            # Step-based evaluation: every rank reaches this point at the
            # same global_step, so the rank-0 evaluation plus broadcast
            # below stays in lockstep across ranks.
            if args.eval_every_steps and global_step % args.eval_every_steps == 0:
                stop_now = evaluate_and_maybe_stop(
                    model,
                    development_parts,
                    args,
                    prior_mean,
                    prior_std,
                    global_mean,
                    global_std,
                    device,
                    rank,
                    distributed,
                    run_dir,
                    tensorboard_writer,
                    history,
                    best_state,
                    best_score,
                    best_epoch,
                    stale,
                    global_step,
                    started,
                    args.max_steps,
                )
                (
                    best_state,
                    best_score,
                    best_epoch,
                    stale,
                    should_stop,
                ) = stop_now
                if should_stop:
                    step_level_stop = True
                    break
        if step_level_stop:
            break
        # Flush a trailing partial window so the last parts of an epoch are
        # not silently dropped.
        if accumulate_count:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accumulate_count = 0
        if scheduler is not None and epoch <= lr_decay_epochs:
            scheduler.step()

        evaluate_this_epoch = (
            not args.eval_every_steps
            and (
                epoch % args.eval_every == 0
                or (args.epochs > 0 and epoch == args.epochs)
            )
        )
        # Save the rolling checkpoint on every epoch so a killed or stopped
        # run never loses more than one epoch of progress.
        last_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        train_summary = {
            "epoch": epoch,
            "train_total_loss": totals["total"] / batches,
            "train_mse": totals["mse"] / batches,
            "train_rank_loss": totals["rank"] / batches,
            "train_listwise_loss": totals["listwise"] / batches,
            "train_topk_loss": totals["topk"] / batches,
            "train_hit_loss": totals["hit"] / batches,
            "train_coverage_loss": totals["coverage"] / batches,
            "train_global_listwise_loss": (
                totals["global_listwise"] / batches
            ),
            "train_acceptable_in_topk": totals["acceptable_in_topk"] / batches,
            "train_score_spread": totals["score_spread"] / batches,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": time.monotonic() - started,
        }
        if rank == 0:
            torch.save(
                {"epoch": epoch, "model_state_dict": last_state},
                run_dir / "last_model.pt",
            )
            if args.save_every_epoch:
                torch.save(
                    {"epoch": epoch, "model_state_dict": last_state},
                    run_dir / f"epoch_{epoch:03d}.pt",
                )
            with (run_dir / "train_log.jsonl").open("a") as handle:
                handle.write(json.dumps(train_summary) + "\n")
            if not evaluate_this_epoch or args.eval_every_steps:
                print(
                    f"epoch {epoch:03d} "
                    f"loss={train_summary['train_total_loss']:.5f} "
                    f"rank={train_summary['train_rank_loss']:.5f} "
                    f"topk={train_summary['train_topk_loss']:.5f} "
                    f"hit={train_summary['train_hit_loss']:.4f} "
                    f"cov={train_summary['train_coverage_loss']:.4f} "
                    f"in5={train_summary['train_acceptable_in_topk']:.2f} "
                    f"lr={train_summary['learning_rate']:.2e}",
                    flush=True,
                )

        if distributed and not evaluate_this_epoch:
            # Plain training epoch: every rank goes straight to the next one.
            continue
        if distributed and rank != 0:
            # Evaluation epoch: rank 0 evaluates, updates best_model.pt and
            # broadcasts the early-stop decision. Other ranks wait for that
            # broadcast below instead of running the evaluation themselves.
            stop_flag = torch.zeros(1, device=device, dtype=torch.int64)
            dist.broadcast(stop_flag, src=0)
            if bool(stop_flag.item()):
                break
            continue
        development_predictions = predict_parts(
            model,
            development_parts,
            args.point_count,
            prior_mean,
            prior_std,
            global_mean,
            global_std,
            device,
            anchor_weight=args.anchor_weight,
            residual_scale=args.residual_scale,
        )
        development_rows = enriched_rows(
            development_predictions,
            development_parts,
        )
        development_metrics = summarise_rows(development_rows)
        current_score = development_selection_score(development_metrics)
        row = {
            "epoch": epoch,
            "train_total_loss": totals["total"] / batches,
            "train_mse": totals["mse"] / batches,
            "train_rank_loss": totals["rank"] / batches,
            "train_listwise_loss": totals["listwise"] / batches,
            "train_topk_loss": totals["topk"] / batches,
            "validation_spearman": development_metrics["spearman_median"],
            "validation_ndcg_at_5": development_metrics["ndcg_at_5_median"],
            "validation_top1_regret": development_metrics["top1_regret_median"],
            "validation_top5_regret": development_metrics["top5_regret_median"],
            "validation_top10_regret": development_metrics["top10_regret_median"],
            "validation_top1_area_ratio": (
                development_metrics["top1_area_ratio_median"]
            ),
            "validation_top5_area_ratio": (
                development_metrics["top5_area_ratio_median"]
            ),
            "validation_top10_area_ratio": (
                development_metrics["top10_area_ratio_median"]
            ),
            "validation_top10_area_ratio_p90": (
                development_metrics["top10_area_ratio_p90"]
            ),
            "validation_top5_within_10pct": (
                development_metrics["top5_within_10pct_rate"]
            ),
            "validation_top10_within_10pct": (
                development_metrics["top10_within_10pct_rate"]
            ),
            "validation_top5_within_20pct": (
                development_metrics["top5_within_20pct_count"]
                / development_metrics["count"]
            ),
            "validation_selection_score": current_score,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": time.monotonic() - started,
        }
        history.append(row)
        if current_score > best_score:
            best_score = current_score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            # Persist the new best immediately. Only writing it after the
            # loop loses it when the run is stopped early or crashes.
            torch.save(
                {"epoch": epoch, "model_state_dict": best_state},
                run_dir / "best_model.pt",
            )
            stale = 0
        else:
            stale += 1
        print(
            f"epoch {epoch:03d} "
            f"loss={row['train_total_loss']:.5f} "
            f"val_spearman={row['validation_spearman']:.4f} "
            f"val_ndcg5={row['validation_ndcg_at_5']:.4f} "
            f"val_top5_regret={row['validation_top5_regret']:.4f} "
            f"val_top5_20={row['validation_top5_within_20pct']:.2f} "
            f"best={best_epoch}",
            flush=True,
        )
        should_stop = args.patience > 0 and stale >= args.patience
        if distributed:
            # Keep every rank in lockstep: rank 0 decides, others follow.
            stop_flag = torch.tensor(
                [1 if should_stop else 0], device=device, dtype=torch.int64
            )
            dist.broadcast(stop_flag, src=0)
            should_stop = bool(stop_flag.item())
        if should_stop:
            break

    if distributed and rank != 0:
        # Non-zero ranks never evaluate, so they hold no best_state. Their job
        # ends here; rank 0 writes the checkpoint and the report.
        dist.destroy_process_group()
        return
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    test_inference_started = time.monotonic()
    test_predictions = predict_parts(
        model,
        test_parts,
        args.point_count,
        prior_mean,
        prior_std,
        global_mean,
        global_std,
        device,
        anchor_weight=args.anchor_weight,
        residual_scale=args.residual_scale,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    test_inference_seconds = time.monotonic() - test_inference_started
    baseline_predictions = [
        score_from_lower_is_better(part["retained_surface"])
        for part in test_parts
    ]
    test_network, test_rows = evaluate_parts(
        test_parts,
        test_predictions,
    )
    test_baseline, baseline_rows = evaluate_parts(
        test_parts,
        baseline_predictions,
    )
    test_prior30 = None
    prior30_rows = None
    if geometry_feature_records is not None:
        prior30_predictions = [
            score_from_lower_is_better(part["projected_area_30"])
            for part in test_parts
        ]
        test_prior30, prior30_rows = evaluate_parts(
            test_parts,
            prior30_predictions,
    )
    pointnet_reference = load_reference_model(pointnet_reference_path)
    network_name = {
        "global": (
            "PointNetGeometryPrior30Scorer"
            if geometry_feature_records is not None
            else "PointNetDirectionScorer"
        ),
        "point_direction": "PointDirectionInteractionScorer",
    }[args.architecture]
    geometry_prior_timing = None
    if geometry_features_dir is not None:
        geometry_manifest = json.loads(
            (geometry_features_dir / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        test_job_ids = {
            record["job_id"] for record in test_records
        }
        geometry_test_records = [
            record
            for record in geometry_manifest["records"]
            if record["job_id"] in test_job_ids
        ]
        geometry_test_seconds = [
            float(record["elapsed_seconds"])
            for record in geometry_test_records
        ]
        geometry_test_values = np.asarray(
            geometry_test_seconds,
            dtype=np.float64,
        )
        geometry_prior_timing = {
            "manifest_full_dataset_parallel_seconds": float(
                geometry_manifest["elapsed_seconds"]
            ),
            "test_part_count": len(geometry_test_records),
            "test_cpu_compute_seconds": (
                float(np.sum(geometry_test_values))
                if geometry_test_values.size
                else None
            ),
            "test_cpu_compute_seconds_per_part_median": (
                float(np.median(geometry_test_values))
                if geometry_test_values.size
                else None
            ),
            "test_cpu_compute_seconds_per_part_p90": (
                float(np.percentile(geometry_test_values, 90))
                if geometry_test_values.size
                else None
            ),
        }

    metrics = {
        "dataset": {
            "path": str(dataset_dir),
            "split_file": str(split_path),
            "fit_count": len(fit_parts),
            "development_count": len(development_parts),
            "test_count": len(test_parts),
            "direction_count": int(len(fit_parts[0]["targets"])),
            "candidate_input_dim": 3 + len(prior_mean),
            "candidate_input": [
                "direction_x",
                "direction_y",
                "direction_z",
                *candidate_prior_names,
            ],
            "global_input_dim": len(global_mean),
            "global_input": global_feature_names,
            "point_count": args.point_count,
            "point_channels": ["x", "y", "z", "normal_x", "normal_y", "normal_z"],
            "uses_18_candidate_geometry_features": False,
            "uses_30deg_geometry_prior": bool(prior_mean.size),
            "geometry_features": (
                str(geometry_features_dir)
                if geometry_features_dir is not None
                else None
            ),
            "development_project": development_project,
            "test_projects": sorted({
                record["source_project"] for record in test_records
            }),
        },
        "training": {
            "best_epoch": best_epoch,
            "epochs_completed": epoch,
            "best_selection_score": best_score,
            "device": str(device),
            "elapsed_seconds": time.monotonic() - started,
        },
        "timing": {
            "test_parts_load_seconds": test_data_load_seconds,
            "test_model_forward_seconds": test_inference_seconds,
            "test_model_forward_milliseconds_per_part": (
                1000.0 * test_inference_seconds / len(test_parts)
            ),
            "geometry_prior": geometry_prior_timing,
            "candidate_recheck_seconds": None,
            "candidate_recheck_note": (
                "Candidate recheck must be measured against the target "
                "support implementation; proxy-label files are cached."
            ),
        },
        "model": {
            "name": network_name,
            "architecture": args.architecture,
            "parameters": parameter_count,
            "anchor_weight": args.anchor_weight,
            "residual_scale": args.residual_scale,
            "mse_weight": args.mse_weight,
            "pairwise_weight": args.pairwise_weight,
            "listwise_weight": args.listwise_weight,
            "listwise_temperature": args.listwise_temperature,
            "topk_weight": args.topk_weight,
            "topk_positive_count": args.topk_positive_count,
            "topk_pairwise_samples": args.topk_pairwise_samples,
            "geometry_fusion": bool(prior_mean.size),
            "uses_18_candidate_geometry_features": False,
            "uses_30deg_geometry_prior": bool(prior_mean.size),
            "interaction_point_dim": (
                args.interaction_point_dim
                if args.architecture == "point_direction"
                else None
            ),
            "interaction_hidden_dim": (
                args.interaction_hidden_dim
                if args.architecture == "point_direction"
                else None
            ),
            "candidate_chunk_size": (
                args.candidate_chunk_size
                if args.architecture == "point_direction"
                else None
            ),
            "point_encoder_hidden_dims": (
                list(args.point_encoder_hidden_dims)
                if args.architecture == "point_direction"
                else None
            ),
            "direction_mlp_layers": (
                args.direction_mlp_layers
                if args.architecture == "point_direction"
                else None
            ),
            "condition_refine_layers": (
                args.condition_refine_layers
                if args.architecture == "point_direction"
                else None
            ),
            "score_head_hidden_dims": (
                list(args.score_head_hidden_dims)
                if args.architecture == "point_direction"
                else None
            ),
        },
        "test": {
            "network": test_network,
            "network_name": network_name,
            "direction_only_reference": pointnet_reference,
            "geometry_prior_30deg_baseline": test_prior30,
            "retained_surface_baseline": test_baseline,
            "per_part": test_rows,
            "baseline_per_part": baseline_rows,
            "prior30_per_part": prior30_rows,
        },
        "limitations": [
            "The target is a deterministic projected-area proxy, not Magics output.",
            "The expanded split contains 100 validation parts, but 95 come from projects also represented in training.",
            "The model scores 256 sampled directions rather than a continuous sphere.",
            "PointNet rotation robustness is encouraged by augmentation but is not mathematically guaranteed.",
            *(
                ["The 30-degree prior is a geometric proxy and is strongly related to the 45-degree target by construction."]
                if prior_mean.size
                else []
            ),
        ],
    }
    config = {
        "name": args.name,
        "architecture": args.architecture,
        "dataset": str(dataset_dir),
        "split_file": str(split_path),
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "start_step": args.start_step,
        "batch_shapes": args.batch_shapes,
        "accumulate_steps": args.accumulate_steps,
        "point_count": args.point_count,
        "point_channels": 6,
        "candidate_input_dim": 3 + len(prior_mean),
        "candidate_input": [
            "direction_x",
            "direction_y",
            "direction_z",
            *candidate_prior_names,
        ],
        "candidate_feature_names": candidate_prior_names,
        "global_input_dim": len(global_mean),
        "global_feature_names": global_feature_names,
        "uses_18_candidate_geometry_features": False,
        "uses_30deg_geometry_prior": bool(prior_mean.size),
        "geometry_features": (
            str(geometry_features_dir)
            if geometry_features_dir is not None
            else None
        ),
        "point_embedding_dim": args.point_embedding_dim,
        "shape_hidden_dim": args.shape_hidden_dim,
        "direction_hidden_dim": args.direction_hidden_dim,
        "interaction_point_dim": (
            args.interaction_point_dim
            if args.architecture == "point_direction"
            else None
        ),
        "interaction_hidden_dim": (
            args.interaction_hidden_dim
            if args.architecture == "point_direction"
            else None
        ),
        "candidate_chunk_size": (
            args.candidate_chunk_size
            if args.architecture == "point_direction"
            else None
        ),
        "point_encoder_hidden_dims": (
            list(args.point_encoder_hidden_dims)
            if args.architecture == "point_direction"
            else None
        ),
        "direction_mlp_layers": (
            args.direction_mlp_layers
            if args.architecture == "point_direction"
            else None
        ),
        "condition_refine_layers": (
            args.condition_refine_layers
            if args.architecture == "point_direction"
            else None
        ),
        "score_head_hidden_dims": (
            list(args.score_head_hidden_dims)
            if args.architecture == "point_direction"
            else None
        ),
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "lr_decay_epochs": lr_decay_epochs,
        "lr_decay_start_step": (
            args.lr_decay_start_step if step_lr_enabled else None
        ),
        "lr_decay_end_step": (
            args.lr_decay_end_step if step_lr_enabled else None
        ),
        "lr_minimum": args.learning_rate * 0.02,
        "weight_decay": args.weight_decay,
        "pairwise_weight": args.pairwise_weight,
        "pairwise_samples": args.pairwise_samples,
        "mse_weight": args.mse_weight,
        "listwise_weight": args.listwise_weight,
        "listwise_temperature": args.listwise_temperature,
        "topk_weight": args.topk_weight,
        "topk_positive_count": args.topk_positive_count,
        "topk_pairwise_samples": args.topk_pairwise_samples,
        "hit_weight": args.hit_weight,
        "hit_margin": args.hit_margin,
        "coverage_weight": args.coverage_weight,
        "coverage_margin": args.coverage_margin,
        "coverage_k": args.coverage_k,
        "global_listwise_weight": args.global_listwise_weight,
        "loss_negative_samples": args.loss_negative_samples,
        "acceptable_relative_tolerance": args.acceptable_relative_tolerance,
        "acceptable_absolute_tolerance": args.acceptable_absolute_tolerance,
        "anchor_weight": args.anchor_weight,
        "residual_scale": args.residual_scale,
        "patience": args.patience,
        "no_dev": args.no_dev,
        "eval_every_steps": args.eval_every_steps,
        "seed": args.seed,
        "device": str(device),
        "parameters": parameter_count,
        "best_epoch": best_epoch,
        "anchor_weight": args.anchor_weight,
        "residual_scale": args.residual_scale,
        "geometry_fusion": bool(prior_mean.size),
        "candidate_prior_mean": prior_mean.tolist(),
        "candidate_prior_std": prior_std.tolist(),
        "global_feature_mean": global_mean.tolist(),
        "global_feature_std": global_std.tolist(),
    }
    torch.save({
        "model_state_dict": best_state,
        "best_epoch": best_epoch,
        "config": config,
    }, run_dir / "best_model.pt")
    for directory in (run_dir, report_dir):
        (directory / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (directory / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (directory / "split.json").write_text(
            json.dumps(split, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    (report_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_csv(report_dir / "per_part.csv", test_rows)
    write_report(report_dir / "README.md", args, metrics)
    print(json.dumps({
        "name": args.name,
        "best_epoch": best_epoch,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "test": metrics["test"]["network"],
        "prior30_baseline": metrics["test"][
            "geometry_prior_30deg_baseline"
        ],
        "baseline": metrics["test"]["retained_surface_baseline"],
        "report": str(report_dir),
    }, ensure_ascii=False, indent=2))
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
