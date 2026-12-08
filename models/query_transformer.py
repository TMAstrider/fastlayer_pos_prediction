"""Local Point Transformer scorer for query-conditioned pose selection."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def chunked_knn(
    points: torch.Tensor,
    k: int,
    query_chunk_size: int = 256,
) -> torch.Tensor:
    """Return k nearest point indices using bounded-memory distance chunks."""
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("points must have shape [batch, points, 3]")
    point_count = points.shape[1]
    if point_count < 2:
        raise ValueError("at least two points are required for KNN")
    k = min(int(k), point_count - 1)
    if k < 1 or query_chunk_size < 1:
        raise ValueError("k and query_chunk_size must be positive")
    chunks = []
    for start in range(0, point_count, query_chunk_size):
        stop = min(start + query_chunk_size, point_count)
        distances = torch.cdist(points[:, start:stop], points)
        chunks.append(
            torch.topk(
                distances,
                k=k + 1,
                dim=-1,
                largest=False,
                sorted=True,
            ).indices[..., 1:]
        )
    return torch.cat(chunks, dim=1)


def gather_neighbors(
    features: torch.Tensor,
    neighbor_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather [batch, points, dim] features into [batch, points, k, dim]."""
    if features.ndim != 3 or neighbor_indices.ndim != 3:
        raise ValueError("features and neighbor indices must be rank three")
    batch, point_count, feature_dim = features.shape
    if neighbor_indices.shape[:2] != (batch, point_count):
        raise ValueError("neighbor indices do not match features")
    index = neighbor_indices[..., None].expand(
        -1,
        -1,
        -1,
        feature_dim,
    )
    expanded = features[:, None, :, :].expand(
        -1,
        neighbor_indices.shape[1],
        -1,
        -1,
    )
    return torch.gather(expanded, 2, index)


class LocalPointTransformerBlock(nn.Module):
    """Pre-norm local self-attention block with relative-position attention bias."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.position_bias = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, num_heads),
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        coordinates: torch.Tensor,
        neighbor_indices: torch.Tensor,
    ) -> torch.Tensor:
        batch, point_count, hidden_dim = tokens.shape
        normalized = self.norm1(tokens)
        query, key, value = self.qkv(normalized).chunk(3, dim=-1)
        query = query.reshape(
            batch,
            point_count,
            self.num_heads,
            self.head_dim,
        )
        neighbor_key = gather_neighbors(
            key,
            neighbor_indices,
        ).reshape(
            batch,
            point_count,
            neighbor_indices.shape[-1],
            self.num_heads,
            self.head_dim,
        )
        neighbor_value = gather_neighbors(
            value,
            neighbor_indices,
        ).reshape(
            batch,
            point_count,
            neighbor_indices.shape[-1],
            self.num_heads,
            self.head_dim,
        )
        attention = torch.einsum(
            "bnhd,bnkhd->bhnk",
            query,
            neighbor_key,
        ) * self.scale

        relative = (
            coordinates[:, :, None, :]
            - gather_neighbors(coordinates, neighbor_indices)
        )
        attention = attention + self.position_bias(relative).permute(
            0,
            3,
            1,
            2,
        )
        attention = self.attention_dropout(
            torch.softmax(attention, dim=-1)
        )
        updated = torch.einsum(
            "bhnk,bnkhd->bnhd",
            attention,
            neighbor_value,
        ).reshape(batch, point_count, hidden_dim)
        tokens = tokens + self.dropout(self.projection(updated))
        return tokens + self.dropout(
            self.feed_forward(self.norm2(tokens))
        )


class LocalPointTransformerQueryScorer(nn.Module):
    """Local point self-attention followed by direction and query cross-attention."""

    def __init__(
        self,
        point_channels: int = 6,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        neighbor_count: int = 16,
        superpoint_count: int = 512,
        candidate_chunk_size: int = 32,
        direction_hidden_dim: int = 128,
        dropout: float = 0.1,
        enable_query_head: bool = False,
        query_hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if point_channels != 6:
            raise ValueError("Point Transformer expects XYZ plus normals")
        if min(
            hidden_dim,
            num_layers,
            num_heads,
            neighbor_count,
            superpoint_count,
            candidate_chunk_size,
            direction_hidden_dim,
            query_hidden_dim,
        ) < 1:
            raise ValueError("all transformer dimensions must be positive")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.direction_hidden_dim = direction_hidden_dim
        self.num_heads = num_heads
        self.neighbor_count = neighbor_count
        self.superpoint_count = superpoint_count
        self.candidate_chunk_size = candidate_chunk_size

        self.point_stem = nn.Sequential(
            nn.Linear(point_channels, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.point_blocks = nn.ModuleList([
            LocalPointTransformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.direction_mlp = nn.Sequential(
            nn.Linear(3, direction_hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(direction_hidden_dim),
            nn.Linear(direction_hidden_dim, direction_hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(direction_hidden_dim),
        )
        self.direction_geometry_bias = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.direction_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.direction_attention_norm = nn.LayerNorm(hidden_dim)
        self.direction_fusion = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(hidden_dim),
        )
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.query_direction_projection = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(hidden_dim),
        )
        self.query_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.query_attention_norm = nn.LayerNorm(hidden_dim)
        query_feature_dim = 12
        self.query_head = (
            nn.Sequential(
                nn.Linear(
                    2 * hidden_dim + query_feature_dim,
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

    def _point_tokens(
        self,
        points: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Encode points and retain the shared local neighborhood graph."""
        coordinates = points[:, :, :3]
        tokens = self.point_stem(points)
        neighbors = chunked_knn(
            coordinates,
            self.neighbor_count,
        )
        for block in self.point_blocks:
            tokens = block(tokens, coordinates, neighbors)
        return tokens, coordinates, neighbors

    def _superpoint_tokens(
        self,
        tokens: torch.Tensor,
        coordinates: torch.Tensor,
        neighbors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        point_count = coordinates.shape[1]
        count = min(self.superpoint_count, point_count)
        indices = torch.linspace(
            0,
            point_count - 1,
            count,
            device=coordinates.device,
        ).round().long()
        center_tokens = torch.gather(
            tokens,
            1,
            indices[None, :, None].expand(
                tokens.shape[0],
                count,
                tokens.shape[-1],
            ),
        )
        center_neighbors = torch.gather(
            neighbors,
            1,
            indices[None, :, None].expand(
                neighbors.shape[0],
                count,
                neighbors.shape[-1],
            ),
        )
        neighbor_index = center_neighbors[..., None].expand(
            -1,
            -1,
            -1,
            tokens.shape[-1],
        )
        local_tokens = torch.gather(
            tokens[:, None, :, :].expand(
                -1,
                count,
                -1,
                -1,
            ),
            2,
            neighbor_index,
        ).mean(dim=2)
        super_tokens = 0.5 * (center_tokens + local_tokens)
        super_coordinates = torch.gather(
            coordinates,
            1,
            indices[None, :, None].expand(
                coordinates.shape[0],
                count,
                3,
            ),
        )
        return super_tokens, super_coordinates

    def _direction_geometry_bias(
        self,
        superpoints: torch.Tensor,
        super_normals: torch.Tensor,
        directions: torch.Tensor,
    ) -> torch.Tensor:
        normalized_directions = F.normalize(directions, dim=-1)
        radius = torch.linalg.vector_norm(
            superpoints,
            dim=-1,
        )
        height = torch.einsum(
            "bnd,bud->bun",
            superpoints,
            normalized_directions,
        )
        normal_dot = torch.einsum(
            "bnd,bud->bun",
            super_normals,
            normalized_directions,
        )
        tangential = torch.sqrt(
            (
                radius[:, None, :].square()
                - height.square()
            ).clamp_min(0.0)
        )
        geometry = torch.stack(
            [
                normal_dot,
                height,
                tangential,
                normal_dot.abs(),
                radius[:, None, :].expand(
                    -1,
                    normalized_directions.shape[1],
                    -1,
                ),
            ],
            dim=-1,
        )
        return self.direction_geometry_bias(geometry).squeeze(-1)

    def _encode_direction_representations(
        self,
        points: torch.Tensor,
        directions: torch.Tensor,
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        tokens, coordinates, neighbors = self._point_tokens(points)
        super_tokens, super_coordinates = self._superpoint_tokens(
            tokens,
            coordinates,
            neighbors,
        )
        super_normals = super_coordinates.new_zeros(super_coordinates.shape)
        point_count = coordinates.shape[1]
        count = super_coordinates.shape[1]
        indices = torch.linspace(
            0,
            point_count - 1,
            count,
            device=coordinates.device,
        ).round().long()
        super_normals = torch.gather(
            points[:, :, 3:6],
            1,
            indices[None, :, None].expand(
                points.shape[0],
                count,
                3,
            ),
        )

        normalized_directions = F.normalize(directions, dim=-1)
        direction_embeddings = self.direction_mlp(normalized_directions)
        bias = self._direction_geometry_bias(
            super_coordinates,
            super_normals,
            normalized_directions,
        )
        context, _ = self.direction_attention(
            direction_embeddings,
            super_tokens,
            super_tokens,
            attn_mask=bias[:, None, :, :]
            .expand(-1, self.num_heads, -1, -1)
            .reshape(-1, bias.shape[1], bias.shape[2]),
            need_weights=False,
        )
        fused = self.direction_fusion(torch.cat(
            [
                direction_embeddings,
                self.direction_attention_norm(context),
            ],
            dim=-1,
        ))
        cache = {
            "tokens": tokens,
            "coordinates": coordinates,
            "neighbors": neighbors,
        }
        return cache, direction_embeddings, fused

    def _direction_representations(
        self,
        points: torch.Tensor,
        directions: torch.Tensor,
    ) -> torch.Tensor:
        _, _, representations = self._encode_direction_representations(
            points,
            directions,
        )
        return representations

    def _query_direction_statistics(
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
        centroid = torch.sum(
            coordinates * mask[:, :, None],
            dim=1,
        ) / count
        mean_normal = torch.sum(
            normals * mask[:, :, None],
            dim=1,
        ) / count
        features = []
        for start in range(
            0,
            directions.shape[1],
            self.candidate_chunk_size,
        ):
            chunk = F.normalize(
                directions[:, start:start + self.candidate_chunk_size, :3],
                dim=-1,
            )
            height = torch.einsum(
                "bnd,bud->bun",
                coordinates,
                chunk,
            )
            normal_dot = torch.einsum(
                "bnd,bud->bun",
                normals,
                chunk,
            )
            weighted_height = height * mask[:, None, :]
            weighted_normal_dot = normal_dot * mask[:, None, :]
            height_mean = weighted_height.sum(dim=2) / count
            height_second = (
                height.square() * mask[:, None, :]
            ).sum(dim=2) / count
            height_std = torch.sqrt(
                (height_second - height_mean.square()).clamp_min(0.0)
            )
            height_max = torch.where(
                mask[:, None, :] > 0.5,
                height,
                torch.full_like(height, -torch.inf),
            ).amax(dim=2)
            has_query = (mask.sum(dim=1) > 0)[:, None].expand(
                -1,
                chunk.shape[1],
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
            centroid_dot = torch.einsum("bd,bud->bu", centroid, chunk)
            mean_normal_dot = torch.einsum(
                "bd,bud->bu",
                mean_normal,
                chunk,
            )
            features.append(torch.cat([
                fraction[:, None, :].expand(-1, chunk.shape[1], -1),
                height_mean[:, :, None],
                height_std[:, :, None],
                height_max[:, :, None],
                normal_dot_mean[:, :, None],
                normal_dot_abs_mean[:, :, None],
                downward_fraction[:, :, None],
                centroid_dot[:, :, None],
                mean_normal_dot[:, :, None],
                mean_normal_dot.abs()[:, :, None],
            ], dim=-1))
        return torch.cat(features, dim=1)

    def _masked_query_context(
        self,
        queries: torch.Tensor,
        point_tokens: torch.Tensor,
        query_masks: torch.Tensor,
    ) -> torch.Tensor:
        if queries.ndim != 3 or point_tokens.ndim != 3:
            raise ValueError("queries and point tokens must be rank three")
        if query_masks.ndim == 2:
            query_masks = query_masks[:, :, None]
        query_count, direction_count, hidden_dim = queries.shape
        contexts = point_tokens.new_zeros(
            query_count,
            direction_count,
            hidden_dim,
        )
        for index in range(query_count):
            selected = torch.nonzero(
                query_masks[index, :, 0] > 0.5,
                as_tuple=False,
            ).squeeze(1)
            if not len(selected):
                continue
            tokens = point_tokens[index][selected]
            context, _ = self.query_attention(
                queries[index],
                tokens,
                tokens,
                need_weights=False,
            )
            contexts[index] = self.query_attention_norm(context)
        return contexts

    def forward(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        global_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del global_features
        if candidate_features.shape[-1] != 3:
            raise ValueError(
                "Point Transformer accepts direction XYZ only"
            )
        return self.score_head(self._direction_representations(
            points,
            candidate_features,
        )).squeeze(-1)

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
                "Point Transformer accepts direction XYZ only"
            )
        cache, direction_embeddings, representations = (
            self._encode_direction_representations(
                points,
                candidate_features,
            )
        )
        area_scores = self.score_head(representations).squeeze(-1)
        statistics = self._query_direction_statistics(
            points,
            candidate_features,
            query_masks,
        )
        query_input = self.query_direction_projection(torch.cat(
            [
                representations,
                direction_embeddings,
            ],
            dim=-1,
        ))
        query_context = self._masked_query_context(
            query_input,
            cache["tokens"],
            query_masks,
        )
        violation_logits = self.query_head(torch.cat(
            [
                representations,
                query_context,
                statistics,
            ],
            dim=-1,
        )).squeeze(-1)
        return area_scores, violation_logits

    def forward_conditioned_queries(
        self,
        points: torch.Tensor,
        candidate_features: torch.Tensor,
        query_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Share point and area encoding across queries for one part."""
        if self.query_head is None:
            raise RuntimeError("Query head was not enabled")
        if points.shape[0] != 1 or candidate_features.shape[0] != 1:
            raise ValueError(
                "shared query evaluation expects one anchor part"
            )
        query_count = query_masks.shape[0]
        canonical_points = points.expand(query_count, -1, -1)
        canonical_directions = candidate_features.expand(
            query_count,
            -1,
            -1,
        )
        cache, direction_embeddings, representations = (
            self._encode_direction_representations(
                points,
                candidate_features,
            )
        )
        areas = self.score_head(representations).squeeze(-1)
        statistics = self._query_direction_statistics(
            canonical_points,
            canonical_directions,
            query_masks,
        )
        shared = representations.expand(query_count, -1, -1)
        directions = direction_embeddings.expand(query_count, -1, -1)
        query_input = self.query_direction_projection(torch.cat(
            [shared, directions],
            dim=-1,
        ))
        token_rows = cache["tokens"].expand(
            query_count,
            -1,
            -1,
        )
        query_context = self._masked_query_context(
            query_input,
            token_rows,
            query_masks,
        )
        logits = self.query_head(torch.cat(
            [
                shared,
                query_context,
                statistics,
            ],
            dim=-1,
        )).squeeze(-1)
        return areas[0], logits
