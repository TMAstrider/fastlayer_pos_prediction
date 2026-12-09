"""Query-conditioned support contact labels and hard-priority ranking."""
from __future__ import annotations

from typing import Any

import numpy as np


def validate_face_indices(
    face_indices: Any,
    face_count: int,
) -> np.ndarray:
    """Return unique sorted face indices after validating the mesh bounds."""
    indices = np.asarray(face_indices, dtype=np.int64).reshape(-1)
    if face_count < 0:
        raise ValueError("face_count must be nonnegative")
    if len(indices) and (
        int(indices.min()) < 0 or int(indices.max()) >= face_count
    ):
        raise ValueError("query contains an out-of-range face index")
    return np.unique(indices)


def query_face_mask(
    face_indices: Any,
    face_count: int,
) -> np.ndarray:
    """Build a boolean no-support mask over mesh faces."""
    mask = np.zeros(int(face_count), dtype=bool)
    mask[validate_face_indices(face_indices, face_count)] = True
    return mask


def point_query_mask(
    point_face_indices: np.ndarray,
    protected_face_indices: Any,
    face_count: int | None = None,
) -> np.ndarray:
    """Map protected mesh faces to sampled points."""
    point_faces = np.asarray(point_face_indices, dtype=np.int64).reshape(-1)
    if face_count is None:
        face_count = int(point_faces.max()) + 1 if len(point_faces) else 0
    protected = query_face_mask(protected_face_indices, face_count)
    if len(point_faces) and (
        int(point_faces.min()) < 0 or int(point_faces.max()) >= face_count
    ):
        raise ValueError("point cloud references an out-of-range face index")
    return protected[point_faces]


def query_violation_labels(
    source_face_indices: np.ndarray,
    landing_face_indices: np.ndarray,
    protected_face_indices: Any,
    face_count: int,
) -> dict[str, Any]:
    """Measure support contact with one no-support face query.

    A support sample violates the query when its source face requires support
    on a protected surface, or when its support column lands on one. The
    all-in-one count treats one sample as one violation when both endpoints
    are protected.
    """
    source_faces = np.asarray(source_face_indices, dtype=np.int64).reshape(-1)
    landing_faces = np.asarray(landing_face_indices, dtype=np.int64).reshape(-1)
    if source_faces.shape != landing_faces.shape:
        raise ValueError("source and landing face arrays must have equal shape")
    protected = query_face_mask(protected_face_indices, face_count)

    source_contact = np.zeros(len(source_faces), dtype=bool)
    valid_source = source_faces >= 0
    source_contact[valid_source] = protected[source_faces[valid_source]]
    landing_contact = np.zeros(len(landing_faces), dtype=bool)
    valid_landing = landing_faces >= 0
    landing_contact[valid_landing] = protected[
        landing_faces[valid_landing]
    ]
    violation = source_contact | landing_contact
    return {
        "feasible": bool(not violation.any()),
        "violation_count": int(violation.sum()),
        "source_contact_count": int(source_contact.sum()),
        "landing_contact_count": int(landing_contact.sum()),
        "source_and_landing_count": int(
            (source_contact & landing_contact).sum()
        ),
        "violation_sample_indices": np.flatnonzero(violation).astype(
            np.int64
        ),
        "source_contact_sample_indices": np.flatnonzero(source_contact).astype(
            np.int64
        ),
        "landing_contact_sample_indices": np.flatnonzero(
            landing_contact
        ).astype(np.int64),
    }


def hard_priority_ranking(
    areas: np.ndarray,
    predicted_violation: np.ndarray,
    violation_threshold: float = 0.5,
    limit: int | None = None,
    feasible_probability_weight: float = 0.0,
) -> dict[str, Any]:
    """Rank predicted-feasible directions before lower-area violations.

    Predicted feasibility is a fast pre-filter only. Callers must still verify
    the selected directions with deterministic geometry.
    """
    area_values = np.asarray(areas, dtype=np.float64).reshape(-1)
    violation_values = np.asarray(
        predicted_violation,
        dtype=np.float64,
    ).reshape(-1)
    if area_values.shape != violation_values.shape:
        raise ValueError("area and violation arrays must have equal shape")
    if not np.isfinite(area_values).all() or not np.isfinite(
        violation_values
    ).all():
        raise ValueError("area and violation arrays must be finite")
    if violation_threshold < 0 or violation_threshold > 1:
        raise ValueError("violation_threshold must be between zero and one")
    if feasible_probability_weight < 0:
        raise ValueError("feasible probability weight must be nonnegative")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")

    feasible = violation_values <= float(violation_threshold)
    feasible_indices = np.flatnonzero(feasible)
    infeasible_indices = np.flatnonzero(~feasible)
    feasible_costs = area_values[feasible_indices].copy()
    if feasible_probability_weight and len(feasible_indices):
        cost_min = feasible_costs.min()
        cost_max = feasible_costs.max()
        cost_span = max(float(cost_max - cost_min), 1e-12)
        # The probability term is only a tie-breaker within predicted
        # feasible directions. Normalize model costs per candidate set so the
        # weight has the same meaning across parts with different score scale.
        feasible_costs = (
            (feasible_costs - cost_min) / cost_span
            + float(feasible_probability_weight)
            * violation_values[feasible_indices]
        )
    feasible_order = feasible_indices[
        np.argsort(feasible_costs, kind="stable")
    ]
    infeasible_order = infeasible_indices[
        np.lexsort((
            area_values[infeasible_indices],
            violation_values[infeasible_indices],
        ))
    ]
    order = np.concatenate([feasible_order, infeasible_order])
    if limit is not None:
        order = order[:limit]
    return {
        "has_feasible": bool(len(feasible_indices)),
        "predicted_feasible_indices": feasible_indices.astype(np.int64),
        "ranked_indices": order.astype(np.int64),
        "selected_indices": order[:limit].astype(np.int64),
    }
