"""ONNX Runtime adapter for the packaged FastPose command-line application.

The ONNX graph owns point normalization, the fixed candidate directions, and
the two model heads. This module only performs mesh sampling and turns model
outputs into a deterministic candidate ranking.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

try:
    from models.query_support_scoring import hard_priority_ranking
    from tools.extract_pointclouds import sample_surface
except ModuleNotFoundError:  # pragma: no cover - direct script imports
    from query_support_scoring import hard_priority_ranking
    from extract_pointclouds import sample_surface


def sample_query_inputs(
    vertices: np.ndarray,
    faces: np.ndarray,
    protected_faces: np.ndarray,
    point_count: int,
    seed: int,
    minimum_query_points: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample surface points and build the network query mask with NumPy only."""
    point_count = int(point_count)
    minimum_query_points = int(minimum_query_points)
    if point_count < 1 or minimum_query_points < 1:
        raise ValueError("point counts must be positive")
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    protected_faces = np.unique(
        np.asarray(protected_faces, dtype=np.int64).reshape(-1)
    )
    points, normals, sampled_faces, _ = sample_surface(
        vertices,
        faces,
        point_count,
        np.random.default_rng(int(seed)),
    )
    selected = set(
        int(index)
        for index in np.flatnonzero(
            np.isin(sampled_faces, protected_faces)
        )
    )
    if len(protected_faces) and len(selected) < minimum_query_points:
        triangles = vertices[faces[protected_faces]]
        targets = triangles.mean(axis=1)
        if len(targets) < minimum_query_points:
            targets = triangles.reshape(-1, 3)
        if not len(targets):
            raise ValueError("query selected no faces")
        for start in range(0, len(targets), 256):
            target_chunk = targets[start:start + 256]
            distances = np.sum(
                (
                    points[:, None, :].astype(np.float64)
                    - target_chunk[None, :, :]
                )
                ** 2,
                axis=2,
            )
            selected.update(
                int(index)
                for index in np.argmin(distances, axis=0)
            )
            if len(selected) >= minimum_query_points:
                break
    if (
        len(protected_faces)
        and len(selected) < minimum_query_points
    ):
        raise ValueError(
            "could not attach enough sampled points to the query faces"
        )
    mask = np.zeros(point_count, dtype=np.float32)
    mask[np.asarray(sorted(selected), dtype=np.int64)] = 1.0
    return (
        points.astype(np.float32, copy=False),
        normals.astype(np.float32, copy=False),
        mask,
        sampled_faces.astype(np.int64, copy=False),
    )


class OnnxPoseRuntime:
    """Run one packaged query-conditioned ONNX model."""

    def __init__(self, model_path: str | Path) -> None:
        try:
            import onnxruntime as ort
        except ModuleNotFoundError as exc:  # pragma: no cover - Windows package
            raise RuntimeError(
                "onnxruntime is missing; install requirements-windows-runtime.txt"
            ) from exc

        self.model_path = Path(model_path).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        options = ort.SessionOptions()
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        options.intra_op_num_threads = max(
            1, min(4, options.intra_op_num_threads or 4)
        )
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        metadata = dict(self.session.get_modelmeta().custom_metadata_map)
        self.metadata = metadata
        self.point_count = int(metadata.get("point_count", "4096"))
        self.direction_count = int(
            metadata.get("direction_count", "256")
        )
        self.threshold = float(metadata.get("threshold", "0.5"))
        self.input_names = {
            item.name for item in self.session.get_inputs()
        }
        required = {"points", "query_mask"}
        if not required.issubset(self.input_names):
            raise ValueError(
                f"ONNX inputs must include {sorted(required)}, "
                f"found {sorted(self.input_names)}"
            )
        digest = hashlib.sha256()
        with self.model_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        self._model_sha256 = digest.hexdigest()

    @property
    def model_sha256(self) -> str:
        return self._model_sha256

    def predict(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        query_mask: np.ndarray,
        top_k: int = 5,
        threshold: float | None = None,
        allow_empty_query: bool = False,
    ) -> dict[str, Any]:
        points = np.asarray(points, dtype=np.float32)
        normals = np.asarray(normals, dtype=np.float32)
        query_mask = np.asarray(query_mask, dtype=np.float32).reshape(-1)
        if points.shape != (self.point_count, 3):
            raise ValueError(
                f"points must have shape ({self.point_count}, 3)"
            )
        if normals.shape != points.shape:
            raise ValueError("normals must match points")
        if query_mask.shape != (self.point_count,):
            raise ValueError("query_mask must match points")
        if not allow_empty_query and not np.any(query_mask > 0.5):
            raise ValueError("query_mask contains no protected points")
        threshold_value = (
            self.threshold if threshold is None else float(threshold)
        )
        if not 0.0 <= threshold_value <= 1.0:
            raise ValueError("threshold must be between zero and one")

        point_input = np.concatenate(
            [points, normals], axis=1
        ).astype(np.float32)[None, ...]
        model_outputs = self.session.run(
            ["area_scores", "violation_probabilities", "directions"],
            {
                "points": point_input,
                "query_mask": query_mask.reshape(
                    1, self.point_count, 1
                ),
            },
        )
        area_scores = np.asarray(
            model_outputs[0], dtype=np.float64
        ).reshape(-1)
        probabilities = np.asarray(
            model_outputs[1], dtype=np.float64
        ).reshape(-1)
        directions = np.asarray(
            model_outputs[2], dtype=np.float32
        ).reshape(-1, 3)
        if len(area_scores) != self.direction_count:
            raise ValueError("ONNX area output has an unexpected size")
        if probabilities.shape != area_scores.shape:
            raise ValueError(
                "ONNX violation output has an unexpected size"
            )
        if directions.shape != (self.direction_count, 3):
            raise ValueError(
                "ONNX direction output has an unexpected shape"
            )
        ranking = hard_priority_ranking(
            -area_scores,
            probabilities,
            violation_threshold=threshold_value,
        )
        ranked = np.asarray(ranking["ranked_indices"], dtype=np.int64)
        selected = ranked[:min(int(top_k), len(ranked))]
        return {
            "threshold": threshold_value,
            "has_predicted_feasible": bool(ranking["has_feasible"]),
            "predicted_feasible_direction_count": int(
                len(ranking["predicted_feasible_indices"])
            ),
            "all_direction_indices": ranked.tolist(),
            "direction_indices": selected.tolist(),
            "predicted_violation_probability": probabilities.tolist(),
            "area_score": area_scores.tolist(),
            "directions": directions,
        }
