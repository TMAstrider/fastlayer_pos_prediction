"""Point-direction network used by the query-conditioned pose scorer."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointDirectionInteractionScorer(nn.Module):
    """Score query-conditioned and area objectives over candidate directions."""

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
        conditioning_stages: int = 1,
        query_point_pool: bool = False,
        query_support_angle_deg: float = 45.0,
        query_support_angle_feature: bool = False,
        enable_query_area_head: bool = False,
        query_area_hidden_dim: int = 64,
        enable_violation_area_head: bool = False,
        violation_area_hidden_dim: int = 64,
        enable_violation_ranking_head: bool = False,
        violation_ranking_hidden_dim: int = 64,
        query_conditioned_score: bool = False,
        score_head_style: str = "linear",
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
            or query_area_hidden_dim < 1
            or violation_area_hidden_dim < 1
            or violation_ranking_hidden_dim < 1
            or conditioning_stages < 1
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
        if score_head_style not in {"linear", "mlp"}:
            raise ValueError("score_head_style must be 'linear' or 'mlp'")
        self.candidate_chunk_size = candidate_chunk_size
        self.conditioning_stages = int(conditioning_stages)
        self.dropout = float(dropout)
        self.query_point_pool = query_point_pool
        self.query_area_hidden_dim = int(query_area_hidden_dim)
        self.query_support_angle_feature = query_support_angle_feature
        self.query_conditioned_score = bool(query_conditioned_score)
        self.score_head_style = score_head_style
        if not 0.0 < query_support_angle_deg < 90.0:
            raise ValueError("query support angle must be between zero and 90 degrees")
        self.query_support_angle_deg = float(query_support_angle_deg)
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
        self.extra_direction_conditions = nn.ModuleList()
        self.extra_condition_refines = nn.ModuleList()
        for _ in range(self.conditioning_stages - 1):
            direction_film = nn.Linear(
                direction_hidden_dim, 2 * interaction_hidden_dim
            )
            nn.init.zeros_(direction_film.weight)
            nn.init.zeros_(direction_film.bias)
            self.extra_direction_conditions.append(direction_film)
            residual_refine = nn.Sequential(
                nn.SiLU(inplace=True),
                nn.LayerNorm(interaction_hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(interaction_hidden_dim, interaction_hidden_dim),
            )
            nn.init.zeros_(residual_refine[-1].weight)
            nn.init.zeros_(residual_refine[-1].bias)
            self.extra_condition_refines.append(residual_refine)
        self.salience_head = nn.Linear(interaction_hidden_dim, 1)
        representation_dim = direction_hidden_dim + 2 * interaction_hidden_dim
        query_feature_dim = (
            12
            + int(query_support_angle_feature)
            + (interaction_hidden_dim if query_point_pool else 0)
        )
        self.query_feature_dim = query_feature_dim
        score_input_dim = (
            representation_dim + query_feature_dim
            if self.query_conditioned_score
            else representation_dim
        )
        if score_head_style == "mlp":
            # Legacy head written by tools/train_pointnet_direction_scorer.py.
            # Kept so a stage-2 query run can load a stage-1 area checkpoint
            # bit-exactly instead of silently dropping the trained head.
            score_layers: list[nn.Module] = []
            score_width = score_input_dim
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
        else:
            # A deep MLP here tended to collapse toward a per-part constant,
            # so the current head is a single linear map.
            self.score_head = nn.Linear(score_input_dim, 1)
        representation_dim = (
            direction_hidden_dim + 2 * interaction_hidden_dim
        )
        self.representation_dim = representation_dim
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
        self.query_area_head = (
            self._make_query_head(query_area_hidden_dim)
            if enable_query_area_head
            else None
        )
        self.violation_area_head = (
            self._make_query_head(violation_area_hidden_dim)
            if enable_violation_area_head
            else None
        )
        self.violation_ranking_head = (
            self._make_query_head(violation_ranking_hidden_dim)
            if enable_violation_ranking_head
            else None
        )

    def _make_query_head(self, hidden_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(
                self.representation_dim + self.query_feature_dim,
                hidden_dim,
            ),
            nn.SiLU(inplace=True),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(self.dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _direction_representations(
        self,
        points: torch.Tensor,
        directions: torch.Tensor,
    ) -> torch.Tensor:
        return self._encode_directions(points, directions)[0]

    def _encode_directions(
        self,
        points: torch.Tensor,
        directions: torch.Tensor,
        query_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mask = None
        if query_masks is not None:
            mask = query_masks.reshape(-1, points.shape[1]).to(points.dtype).clamp(0, 1)
            mask = mask / mask.sum(dim=1, keepdim=True).clamp_min(1e-6)
        query_pool = []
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
            for direction_film, refine in zip(
                self.extra_direction_conditions,
                self.extra_condition_refines,
                strict=True,
            ):
                scale, bias = direction_film(direction_embedding).chunk(2, dim=-1)
                modulated = (
                    conditioned * (1.0 + scale[:, :, None, :].tanh())
                    + bias[:, :, None, :]
                )
                conditioned = conditioned + refine(modulated)
            salience = self.salience_head(conditioned).squeeze(-1)
            weighted = torch.sum(
                conditioned
                * torch.softmax(salience, dim=-1).unsqueeze(-1),
                dim=2,
            )
            maximum = conditioned.amax(dim=2)
            if mask is not None:
                if conditioned.shape[0] == 1 and mask.shape[0] != 1:
                    # One part with several query masks.
                    query_pool.append(torch.einsum("bunh,qn->quh", conditioned, mask))
                else:
                    # Ordinary batched evaluation: keep each part paired with
                    # its own query mask.
                    query_pool.append(torch.einsum("bunh,bn->buh", conditioned, mask))
            representations.append(torch.cat(
                [
                    direction_embedding,
                    weighted,
                    maximum,
                ],
                dim=-1,
            ))
        return (
            torch.cat(representations, dim=1),
            torch.cat(query_pool, dim=1) if query_pool else None,
        )

    def forward(
        self,
        points: torch.Tensor | None,
        candidate_features: torch.Tensor | None,
        global_features: torch.Tensor | None = None,
        *,
        query_masks: torch.Tensor | None = None,
        query_inputs: torch.Tensor | None = None,
        return_violation_logits: bool = False,
        return_violation_ranking_scores: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if query_inputs is not None:
            if return_violation_ranking_scores:
                if (
                    self.query_head is None
                    or self.violation_ranking_head is None
                ):
                    raise RuntimeError(
                        "Violation classifier and ranking head must be enabled"
                    )
                violation_logits = self.query_head(query_inputs).squeeze(-1)
                violation_ranking_scores = (
                    self.violation_ranking_head(query_inputs).squeeze(-1)
                )
                return (
                    torch.zeros_like(violation_ranking_scores),
                    violation_logits,
                    violation_ranking_scores,
                )
            if self.violation_area_head is None:
                raise RuntimeError("Violation area head was not enabled")
            normalized_violation_area = F.softplus(
                self.violation_area_head(query_inputs).squeeze(-1)
            )
            if return_violation_logits:
                if self.query_head is None:
                    raise RuntimeError(
                        "Violation classifier was not enabled"
                    )
                violation_logits = self.query_head(query_inputs).squeeze(-1)
                return (
                    torch.zeros_like(normalized_violation_area),
                    normalized_violation_area,
                    violation_logits,
                )
            # The support-area score is irrelevant in this cached-feature
            # path. Keeping the return shape makes it interchangeable with
            # the full forward used during online inference.
            return torch.zeros_like(normalized_violation_area), normalized_violation_area
        if query_masks is not None:
            if points is None or candidate_features is None:
                raise ValueError("full query forward requires point and direction input")
            if self.query_conditioned_score:
                return self.forward_query_final_ranking(
                    points,
                    candidate_features,
                    query_masks,
                )
            if return_violation_ranking_scores:
                return self.forward_query_violation_ranking_batch(
                    points,
                    candidate_features,
                    query_masks,
                )
            return self.forward_query_violation_batch(
                points,
                candidate_features,
                query_masks,
                return_violation_logits=return_violation_logits,
            )
        del global_features
        if points is None or candidate_features is None:
            raise ValueError("point and direction input are required")
        if candidate_features.shape[-1] != 3:
            raise ValueError(
                "Point-direction interaction accepts direction XYZ only"
            )
        representations = self._direction_representations(
            points,
            candidate_features[:, :, :3],
        )
        return self.score_head(representations).squeeze(-1)

    def forward_query_final_ranking(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        query_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Score the lexicographic final recommendation for every query.

        The point cloud and query masks enter the shared direction-conditioned
        geometry encoder. A single score head then returns one final ordering
        score per query and direction; no intermediate area or violation heads
        are produced.
        """
        if not self.query_conditioned_score:
            raise RuntimeError("A query-conditioned score head was not enabled")
        if points.shape[0] != 1 or candidate_features.shape[0] != 1:
            raise ValueError("grouped query evaluation expects one part")
        if candidate_features.shape[-1] != 3:
            raise ValueError(
                "Point-direction interaction accepts direction XYZ only"
            )
        if query_masks.ndim == 2:
            query_masks = query_masks[:, :, None]
        if query_masks.ndim != 3 or query_masks.shape[1] != points.shape[1]:
            raise ValueError("query_masks must have shape [queries, points, 1]")

        directions = candidate_features[:, :, :3]
        query_count = query_masks.shape[0]
        representations, pooled = self._encode_directions(
            points,
            directions,
            query_masks,
        )
        query_features = self._grouped_query_direction_features(
            points,
            directions,
            query_masks,
        )
        if self.query_point_pool:
            if pooled is None:
                raise RuntimeError("query point pooling did not produce features")
            query_features = torch.cat((query_features, pooled), dim=-1)
        query_input = torch.cat(
            [
                representations.expand(query_count, -1, -1),
                query_features,
            ],
            dim=-1,
        )
        return self.score_head(query_input).squeeze(-1)

    def forward_dual(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        history_directions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return area scores and history logits."""
        if self.history_head is None:
            raise RuntimeError("History head was not enabled")
        if candidate_features.shape[-1] != 3:
            raise ValueError(
                "Point-direction interaction accepts direction XYZ only"
            )
        if history_directions.shape != (points.shape[0], 3):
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
        representations = self._direction_representations(
            points,
            directions,
        )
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
            if self.query_support_angle_feature:
                support_cosine = torch.cos(
                    torch.as_tensor(
                        self.query_support_angle_deg * torch.pi / 180.0,
                        dtype=points.dtype,
                        device=points.device,
                    )
                )
                support_fraction = (
                    (normal_dot <= -support_cosine).to(points.dtype)
                    * mask[:, None, :]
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
            feature_parts = [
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
            ]
            if self.query_support_angle_feature:
                feature_parts.insert(7, support_fraction[:, :, None])
            features.append(torch.cat(feature_parts, dim=-1))
        return torch.cat(features, dim=1)

    def _grouped_query_direction_features(
        self,
        points: torch.Tensor,
        directions: torch.Tensor,
        query_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Extract lightweight query features for several masks of one part."""
        if points.shape[0] != 1 or directions.shape[0] != 1:
            raise ValueError("grouped query features expect one part")
        return torch.cat(
            [
                self._query_direction_features(
                    points,
                    directions,
                    query_masks[index:index + 1],
                )
                for index in range(query_masks.shape[0])
            ],
            dim=0,
        )

    def query_violation_inputs(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        query_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return area scores and shared features for the violation-area head.

        The expensive point/direction encoding is evaluated once for all
        queries of a part.  The query masks only select and summarize those
        direction-conditioned features.
        """
        if (
            self.violation_area_head is None
            and self.violation_ranking_head is None
        ):
            raise RuntimeError(
                "A violation area or ranking head must be enabled"
            )
        if points.shape[0] != 1 or candidate_features.shape[0] != 1:
            raise ValueError("grouped query evaluation expects one part")
        if candidate_features.shape[-1] != 3:
            raise ValueError(
                "Point-direction interaction accepts direction XYZ only"
            )
        if query_masks.ndim == 2:
            query_masks = query_masks[:, :, None]
        if query_masks.ndim != 3 or query_masks.shape[1] != points.shape[1]:
            raise ValueError("query_masks must have shape [queries, points, 1]")

        directions = candidate_features[:, :, :3]
        query_count = query_masks.shape[0]
        representations, pooled = self._encode_directions(
            points,
            directions,
            query_masks,
        )
        query_features = self._grouped_query_direction_features(
            points,
            directions,
            query_masks,
        )
        if self.query_point_pool:
            if pooled is None:
                raise RuntimeError("query point pooling did not produce features")
            query_features = torch.cat((query_features, pooled), dim=-1)
        query_input = torch.cat(
            [
                representations.expand(query_count, -1, -1),
                query_features,
            ],
            dim=-1,
        )
        area_scores = self.score_head(representations).squeeze(-1)
        return area_scores.expand(query_count, -1), query_input

    def forward_query_violation_ranking_batch(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        query_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return support-area scores, violation logits and rank scores.

        Higher violation-ranking scores mean a smaller predicted violation.
        No physical violation area is predicted by this path.
        """
        if self.query_head is None or self.violation_ranking_head is None:
            raise RuntimeError(
                "Violation classifier and ranking head must be enabled"
            )
        area_scores, query_input = self.query_violation_inputs(
            points,
            candidate_features,
            query_masks,
        )
        violation_logits = self.query_head(query_input).squeeze(-1)
        violation_ranking_scores = (
            self.violation_ranking_head(query_input).squeeze(-1)
        )
        return area_scores, violation_logits, violation_ranking_scores

    def forward_query_violation_batch(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        query_masks: torch.Tensor,
        return_violation_logits: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Return support-area scores and dimensionless violation areas.

        The second output is nonnegative and does not depend on any ground
        truth area.  Callers multiply it by the input geometry radius squared
        to obtain millimetres squared.
        """
        area_scores, query_input = self.query_violation_inputs(
            points,
            candidate_features,
            query_masks,
        )
        normalized_violation_area = F.softplus(
            self.violation_area_head(query_input).squeeze(-1)
        )
        if return_violation_logits:
            if self.query_head is None:
                raise RuntimeError("Violation classifier was not enabled")
            violation_logits = self.query_head(query_input).squeeze(-1)
            return (
                area_scores,
                normalized_violation_area,
                violation_logits,
            )
        return area_scores, normalized_violation_area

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
        query_features = self._query_direction_features(
            points,
            candidate_features[:, :, :3],
            query_masks,
        )
        representations, pooled = self._encode_directions(
            points, candidate_features, query_masks if self.query_point_pool else None
        )
        area_scores = self.score_head(representations).squeeze(-1)
        if pooled is not None:
            query_features = torch.cat((query_features, pooled), dim=-1)
        violation_logits = self.query_head(
            torch.cat([representations, query_features], dim=-1)
        ).squeeze(-1)
        return area_scores, violation_logits

    def forward_conditioned_with_query_area(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        query_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return global area, query violation, and query-conditioned area scores."""
        if self.query_area_head is None:
            raise RuntimeError("Query area head was not enabled")
        if candidate_features.shape[-1] != 3:
            raise ValueError(
                "Point-direction interaction accepts direction XYZ only"
            )
        query_features = self._query_direction_features(
            points,
            candidate_features[:, :, :3],
            query_masks,
        )
        representations, pooled = self._encode_directions(
            points,
            candidate_features,
            query_masks if self.query_point_pool else None,
        )
        global_area_scores = self.score_head(representations).squeeze(-1)
        if pooled is not None:
            query_features = torch.cat((query_features, pooled), dim=-1)
        query_input = torch.cat([representations, query_features], dim=-1)
        violation_logits = (
            self.query_head(query_input).squeeze(-1)
            if self.query_head is not None
            else torch.zeros_like(global_area_scores)
        )
        query_area_scores = self.query_area_head(query_input).squeeze(-1)
        return global_area_scores, violation_logits, query_area_scores

    def forward_conditioned_queries(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        query_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate several queries for one part while sharing its geometry encoding.

        ``points`` and ``candidate_features`` have batch size one.  The first
        dimension of ``query_masks`` is the number of queries attached to that
        same part.  This avoids recomputing the point MLP and direction
        representations for every protected region.
        """
        if self.query_area_head is None:
            raise RuntimeError("Query area head was not enabled")
        if points.shape[0] != 1 or candidate_features.shape[0] != 1:
            raise ValueError("grouped query evaluation expects one part")
        if query_masks.ndim == 2:
            query_masks = query_masks[:, :, None]
        if query_masks.ndim != 3 or query_masks.shape[1] != points.shape[1]:
            raise ValueError("query_masks must have shape [queries, points, 1]")
        directions = candidate_features[:, :, :3]
        representations = self._direction_representations(points, directions)
        query_count = query_masks.shape[0]
        query_points = points.expand(query_count, -1, -1)
        query_directions = directions.expand(query_count, -1, -1)
        query_features = self._query_direction_features(
            query_points,
            query_directions,
            query_masks,
        )
        if self.query_point_pool:
            _, pooled = self._encode_directions(
                points,
                directions,
                query_masks,
            )
            if pooled is None:
                raise RuntimeError("query point pooling did not produce features")
            query_features = torch.cat((query_features, pooled), dim=-1)
        query_input = torch.cat(
            [representations.expand(query_count, -1, -1), query_features],
            dim=-1,
        )
        global_area_scores = self.score_head(representations).squeeze(-1)
        violation_logits = (
            self.query_head(query_input).squeeze(-1)
            if self.query_head is not None
            else torch.zeros_like(query_input[..., 0])
        )
        query_area_scores = (
            self.query_area_head(query_input).squeeze(-1)
            if self.query_area_head is not None
            else torch.zeros_like(violation_logits)
        )
        violation_area = (
            nn.functional.softplus(
                self.violation_area_head(query_input).squeeze(-1)
            )
            if self.violation_area_head is not None
            else torch.zeros_like(violation_logits)
        )
        return (
            global_area_scores.expand(query_count, -1),
            violation_logits,
            query_area_scores,
            violation_area,
        )

    def forward_query_batch(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        query_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Score several queries for one part while sharing point-direction encoding."""
        if self.query_head is None:
            raise RuntimeError("Query head was not enabled")
        if points.shape[0] != 1 or candidate_features.shape[0] != 1:
            raise ValueError("grouped query evaluation expects one part")
        if query_masks.ndim == 2:
            query_masks = query_masks[:, :, None]
        if query_masks.ndim != 3 or query_masks.shape[1] != points.shape[1]:
            raise ValueError("query_masks must have shape [queries, points, 1]")

        directions = candidate_features[:, :, :3]
        query_count = query_masks.shape[0]
        representations, pooled = self._encode_directions(
            points,
            directions,
            query_masks if self.query_point_pool else None,
        )
        query_points = points.expand(query_count, -1, -1)
        query_directions = directions.expand(query_count, -1, -1)
        query_features = self._query_direction_features(
            query_points,
            query_directions,
            query_masks,
        )
        if pooled is not None:
            query_features = torch.cat((query_features, pooled), dim=-1)
        query_representations = representations.expand(query_count, -1, -1)
        area_scores = self.score_head(representations).squeeze(-1)
        query_input = torch.cat((query_representations, query_features), dim=-1)
        violation_logits = self.query_head(query_input).squeeze(-1)
        if self.violation_area_head is None:
            return area_scores.expand(query_count, -1), violation_logits
        violation_area = nn.functional.softplus(
            self.violation_area_head(query_input).squeeze(-1)
        )
        return (
            area_scores.expand(query_count, -1),
            violation_logits,
            violation_area,
        )
