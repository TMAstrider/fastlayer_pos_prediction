"""Runtime adapter for the query-conditioned pose scoring checkpoint.

This module intentionally stops at candidate ranking.  The caller must run the
same deterministic support/query geometry check before accepting a pose.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from models.query_conditioned import PointDirectionInteractionScorer
    from models.query_transformer import LocalPointTransformerQueryScorer
    from models.query_support_scoring import hard_priority_ranking
    from models.query_ptv3 import PTv3QueryScorer
except ModuleNotFoundError:  # pragma: no cover - direct script imports
    from query_conditioned import PointDirectionInteractionScorer
    from query_transformer import LocalPointTransformerQueryScorer
    from query_support_scoring import hard_priority_ranking
    from query_ptv3 import PTv3QueryScorer


def load_query_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[
    PointDirectionInteractionScorer | LocalPointTransformerQueryScorer | PTv3QueryScorer,
    dict[str, Any],
]:
    """Load the query-conditioned checkpoint for inference or evaluation."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    config = checkpoint["config"]
    model_config = config.get("model_config")
    state_dict = checkpoint["model_state_dict"]
    if not isinstance(model_config, dict):
        has_violation_output = (
            "violation_area_head.0.weight" in state_dict
            or "violation_ranking_head.0.weight" in state_dict
        )
        if not has_violation_output:
            raise ValueError(
                "query checkpoint has no model_config and no violation output"
            )
        model_config = {
            "point_channels": 6,
            "interaction_point_dim": int(
                config.get("point_embedding_dim", 128)
            ),
            "interaction_hidden_dim": int(
                config.get("interaction_hidden_dim", 64)
            ),
            "direction_hidden_dim": int(
                config.get("direction_hidden_dim", 128)
            ),
            "candidate_chunk_size": int(
                config.get("candidate_chunk_size", 128)
            ),
            "dropout": float(config.get("dropout", 0.05)),
            "query_point_pool": bool(config.get("query_point_pool", False)),
            "query_support_angle_feature": bool(
                config.get("query_support_angle_feature", False)
            ),
            "query_support_angle_deg": float(
                config.get("query_support_angle_deg", 45.0)
            ),
        }
    architecture = str(config.get("architecture", "point_direction"))
    if architecture == "ptv3":
        model = PTv3QueryScorer(**model_config, enable_query_head=True,
                                query_hidden_dim=int(config["query_hidden_dim"])).to(device)
    elif architecture == "point_transformer":
        model = LocalPointTransformerQueryScorer(
            point_channels=int(model_config["point_channels"]),
            hidden_dim=int(model_config["hidden_dim"]),
            num_layers=int(model_config["num_layers"]),
            num_heads=int(model_config["num_heads"]),
            neighbor_count=int(model_config["neighbor_count"]),
            superpoint_count=int(model_config["superpoint_count"]),
            candidate_chunk_size=int(model_config["candidate_chunk_size"]),
            direction_hidden_dim=int(model_config["direction_hidden_dim"]),
            dropout=float(model_config["dropout"]),
            enable_query_head=True,
            query_hidden_dim=int(config["query_hidden_dim"]),
        ).to(device)
    elif architecture in {
        "point_direction", "pointnet_point_direction", "point_direction_multistage"
    }:
        # Older experimental runs wrote the requested query flags before the
        # point-direction constructor received them. Infer the actual feature
        # layout from the first query-head layer so those checkpoints remain
        # evaluable and cannot be mistaken for a different model.
        query_weight = state_dict.get("query_head.0.weight")
        query_head_enabled = bool(
            query_weight is not None
            or "query_head.0.weight" in state_dict
        )
        violation_area_enabled = "violation_area_head.0.weight" in state_dict
        violation_ranking_enabled = (
            "violation_ranking_head.0.weight" in state_dict
        )
        query_area_enabled = bool(
            model_config.get("enable_query_area_head", False)
            or "query_area_head.0.weight" in state_dict
        )
        pool = bool(model_config.get("query_point_pool", False))
        angle_feature = bool(model_config.get("query_support_angle_feature", pool))
        if query_weight is not None:
            base_dim = int(model_config["direction_hidden_dim"]) + 2 * int(
                model_config["interaction_hidden_dim"]
            )
            width = int(query_weight.shape[1]) - base_dim
            pool_dim = int(model_config["interaction_hidden_dim"])
            if width == 12:
                pool, angle_feature = False, False
            elif width == 13:
                pool, angle_feature = False, True
            elif width == 12 + pool_dim:
                pool, angle_feature = True, False
            elif width == 13 + pool_dim:
                pool, angle_feature = True, True
            else:
                raise ValueError(f"cannot infer query feature layout from width {width}")
        model = PointDirectionInteractionScorer(
            point_channels=int(model_config["point_channels"]),
            point_embedding_dim=int(model_config["interaction_point_dim"]),
            interaction_hidden_dim=int(model_config["interaction_hidden_dim"]),
            direction_hidden_dim=int(model_config["direction_hidden_dim"]),
            candidate_chunk_size=int(model_config["candidate_chunk_size"]),
            dropout=float(model_config["dropout"]),
            enable_query_head=query_head_enabled,
            query_hidden_dim=int(config.get("query_hidden_dim", 64)),
            conditioning_stages=int(model_config.get("conditioning_stages", 1)),
            query_point_pool=pool,
            query_support_angle_deg=float(model_config.get("query_support_angle_deg", 45.0)),
            query_support_angle_feature=bool(
                angle_feature
            ),
            enable_query_area_head=query_area_enabled,
            query_area_hidden_dim=int(config.get("query_area_hidden_dim", 64)),
            enable_violation_area_head=violation_area_enabled,
            violation_area_hidden_dim=int(
                config.get("violation_area_hidden_dim", 128)
            ),
            enable_violation_ranking_head=violation_ranking_enabled,
            violation_ranking_hidden_dim=int(
                config.get("violation_ranking_hidden_dim", 128)
            ),
            score_head_style=(
                "mlp"
                if any(key.startswith("score_head.0.") for key in state_dict)
                else "linear"
            ),
            point_encoder_hidden_dims=tuple(
                model_config.get("point_encoder_hidden_dims", (64, 128))
            ),
            direction_mlp_layers=int(
                model_config.get("direction_mlp_layers", 2)
            ),
            condition_refine_layers=int(
                model_config.get("condition_refine_layers", 1)
            ),
            score_head_hidden_dims=tuple(
                model_config.get("score_head_hidden_dims", (128, 64))
            ),
        ).to(device)
    else:
        raise ValueError(f"unsupported query model architecture: {architecture}")
    model.load_state_dict(state_dict)
    model.eval()
    return model, config


class QueryCheckpointRuntime:
    """Load one exported bundle and rank its fixed candidate directions."""

    def __init__(
        self,
        bundle_dir: str | Path,
        device: str = "auto",
    ) -> None:
        self.bundle_dir = Path(bundle_dir).resolve()
        manifest_path = self.bundle_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing bundle manifest: {manifest_path}")
        import json

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.point_count = int(self.manifest["input"]["point_count"])
        self.threshold = float(
            self.manifest["inference"].get("threshold", 0.5)
        )
        self.directions = np.load(
            self.bundle_dir / self.manifest["files"]["directions"]
        ).astype(np.float32)
        if self.directions.shape != (
            int(self.manifest["input"]["direction_count"]),
            3,
        ):
            raise ValueError("bundle directions do not match manifest")
        requested = (
            "cpu"
            if device == "auto" and not torch.cuda.is_available()
            else "cuda"
            if device == "auto"
            else device
        )
        self.device = torch.device(requested)
        self.model, _ = load_query_model(
            self.bundle_dir / self.manifest["files"]["checkpoint"],
            self.device,
        )

    def _prepare_inputs(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        query_mask: np.ndarray,
        allow_empty_query: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        points = np.asarray(points, dtype=np.float32)
        normals = np.asarray(normals, dtype=np.float32)
        query_mask = np.asarray(query_mask, dtype=np.float32).reshape(-1)
        if points.shape != (self.point_count, 3):
            raise ValueError(f"points must have shape ({self.point_count}, 3)")
        if normals.shape != points.shape or query_mask.shape != (self.point_count,):
            raise ValueError("normals and query_mask must match points")
        if not np.isfinite(points).all() or not np.isfinite(normals).all():
            raise ValueError("points and normals must be finite")
        if not np.isfinite(query_mask).all():
            raise ValueError("query_mask must contain at least one protected point")
        if not allow_empty_query and not np.any(query_mask > 0.5):
            raise ValueError("query_mask must contain at least one protected point")
        center = points.mean(axis=0, keepdims=True)
        radius = max(float(np.linalg.norm(points - center, axis=1).max()), 1e-6)
        normalized_points = (points - center) / radius
        normalized_normals = normals / np.maximum(
            np.linalg.norm(normals, axis=1, keepdims=True), 1e-9
        )
        point_tensor = torch.from_numpy(
            np.concatenate([normalized_points, normalized_normals], axis=1)[None]
        ).to(self.device)
        direction_tensor = torch.from_numpy(self.directions[None]).to(self.device)
        mask_tensor = torch.from_numpy(query_mask[None, :, None]).to(self.device)
        return point_tensor, direction_tensor, mask_tensor, radius

    @torch.no_grad()
    def predict(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        query_mask: np.ndarray,
        top_k: int = 10,
        threshold: float | None = None,
        allow_empty_query: bool = False,
        feasible_probability_weight: float = 0.0,
        protected_surface_area_mm2: float | None = None,
    ) -> dict[str, Any]:
        """Return ranked candidates; geometry verification remains external."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        continuous_violation = (
            getattr(self.model, "violation_area_head", None) is not None
            and getattr(self.model, "query_head", None) is None
        )
        point_tensor, direction_tensor, mask_tensor, radius = self._prepare_inputs(
            points, normals, query_mask, allow_empty_query
        )
        if continuous_violation:
            if protected_surface_area_mm2 is None:
                raise ValueError(
                    "protected_surface_area_mm2 is required for a continuous "
                    "violation-area checkpoint"
                )
            protected_surface_area = float(protected_surface_area_mm2)
            if protected_surface_area <= 0.0:
                raise ValueError(
                    "protected_surface_area_mm2 must be positive"
                )
            area_scores, normalized_violation = (
                self.model.forward_query_violation_batch(
                    point_tensor,
                    direction_tensor,
                    mask_tensor,
                )
            )
            scores_np = area_scores[0].cpu().numpy().astype(np.float64)
            violation_np = (
                normalized_violation[0].cpu().numpy().astype(np.float64)
                * radius * radius
            )
            tolerance = max(1.0, 0.01 * protected_surface_area)
            predicted_feasible = violation_np <= tolerance
            order = np.concatenate([
                np.flatnonzero(predicted_feasible)[
                    np.argsort(
                        -scores_np[predicted_feasible], kind="stable"
                    )
                ],
                np.flatnonzero(~predicted_feasible)[
                    np.argsort(
                        violation_np[~predicted_feasible], kind="stable"
                    )
                ],
            ])
            ranked = order[:top_k]
            return {
                "has_predicted_feasible": bool(predicted_feasible.any()),
                "directions": self.directions[ranked].tolist(),
                "direction_indices": [int(index) for index in ranked],
                "score": scores_np[ranked].tolist(),
                "predicted_violation_area_mm2": violation_np[ranked].tolist(),
                "violation_tolerance_mm2": float(tolerance),
                "protected_surface_area_mm2": protected_surface_area,
                "requires_deterministic_geometry_verification": True,
            }

        violation_ranking = (
            getattr(self.model, "violation_ranking_head", None) is not None
            and getattr(self.model, "query_head", None) is not None
        )
        if violation_ranking:
            (
                area_scores,
                violation_logits,
                violation_ranking_scores,
            ) = self.model.forward_query_violation_ranking_batch(
                point_tensor,
                direction_tensor,
                mask_tensor,
            )
            threshold_value = (
                self.threshold if threshold is None else float(threshold)
            )
            if not 0.0 <= threshold_value <= 1.0:
                raise ValueError(
                    "threshold must be between zero and one"
                )
            support_scores = (
                area_scores[0].cpu().numpy().astype(np.float64)
            )
            probabilities = torch.sigmoid(
                violation_logits
            )[0].cpu().numpy().astype(np.float64)
            ranking_scores = (
                violation_ranking_scores[0]
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            predicted_feasible = probabilities < threshold_value
            feasible = np.flatnonzero(predicted_feasible)
            infeasible = np.flatnonzero(~predicted_feasible)
            feasible_order = feasible[
                np.argsort(
                    -support_scores[feasible],
                    kind="stable",
                )
            ]
            infeasible_order = infeasible[
                np.lexsort((
                    -support_scores[infeasible],
                    -ranking_scores[infeasible],
                ))
            ]
            order = np.concatenate([feasible_order, infeasible_order])
            ranked = order[:top_k]
            return {
                "threshold": threshold_value,
                "has_predicted_feasible": bool(
                    predicted_feasible.any()
                ),
                "directions": self.directions[ranked].tolist(),
                "direction_indices": [
                    int(index) for index in ranked
                ],
                "score": support_scores[ranked].tolist(),
                "predicted_violation_probability": (
                    probabilities[ranked].tolist()
                ),
                "violation_ranking_score": (
                    ranking_scores[ranked].tolist()
                ),
                "requires_deterministic_geometry_verification": True,
            }

        threshold_value = self.threshold if threshold is None else float(threshold)
        if not 0.0 <= threshold_value <= 1.0:
            raise ValueError("threshold must be between zero and one")
        if feasible_probability_weight < 0:
            raise ValueError("feasible probability weight must be nonnegative")
        if getattr(self.model, "query_area_head", None) is not None:
            _, logits, areas = self.model.forward_conditioned_with_query_area(
                point_tensor, direction_tensor, mask_tensor
            )
        else:
            areas, logits = self.model.forward_conditioned(
                point_tensor, direction_tensor, mask_tensor
            )
        probabilities = torch.sigmoid(logits)[0].cpu().numpy().astype(np.float64)
        # The trained score is higher for lower support area.  Convert it to a
        # lower-is-better cost for the shared hard-priority ranker.
        costs = (-areas[0]).cpu().numpy().astype(np.float64)
        ranking = hard_priority_ranking(
            costs,
            probabilities,
            violation_threshold=threshold_value,
            limit=top_k,
            feasible_probability_weight=feasible_probability_weight,
        )
        ranked = ranking["ranked_indices"]
        return {
            "threshold": threshold_value,
            "feasible_probability_weight": float(feasible_probability_weight),
            "has_predicted_feasible": bool(ranking["has_feasible"]),
            "directions": self.directions[ranked].tolist(),
            "direction_indices": ranked.tolist(),
            "predicted_violation_probability": probabilities[ranked].tolist(),
            "score": areas[0].cpu().numpy()[ranked].tolist(),
            "requires_deterministic_geometry_verification": True,
        }
