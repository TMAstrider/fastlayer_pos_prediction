"""Deterministic support-projection scoring for candidate build directions.

This module intentionally models only the support requirement:

1. rotate the part so a candidate build direction becomes +Z;
2. classify down-facing overhang triangles with the configured angle threshold;
3. apply explicit and automatically recognized small-feature exemptions;
4. project retained overhang triangles onto the build plane;
5. rasterize their union and report the projected area.

It does not ray-cast support columns or evaluate user no-support queries. Those
operations belong to the full support proxy and the inference-time query filter.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from tools.generate_simplified_supports import (
        annotation_masks,
        classify_overhang_faces,
        rotation_align_to_z,
        triangle_geometry,
    )
    from tools.recognize_part_features import (
        merge_annotations,
        reclassify_features_for_build_direction,
    )
except ModuleNotFoundError:
    from generate_simplified_supports import (
        annotation_masks,
        classify_overhang_faces,
        rotation_align_to_z,
        triangle_geometry,
    )
    from recognize_part_features import (
        merge_annotations,
        reclassify_features_for_build_direction,
    )

try:
    from tools import native_raster as _native_raster
except Exception:  # pragma: no cover - direct script imports
    try:
        import native_raster as _native_raster
    except Exception:
        _native_raster = None


@dataclass(frozen=True)
class ProjectedAreaMask:
    occupied: np.ndarray
    area_mm2: float
    cell_size_mm: float
    minimum_cell_x: int
    minimum_cell_y: int


def normalise_projected_areas(
    areas: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Map projected areas to scores where the smallest area receives 1.0."""
    values = np.asarray(areas, dtype=np.float64)
    minimum = float(values.min()) if len(values) else 0.0
    maximum = float(values.max()) if len(values) else 0.0
    if maximum - minimum <= 1e-12:
        return np.ones_like(values), minimum, maximum
    return 1.0 - (values - minimum) / (maximum - minimum), minimum, maximum


def dense_area_ranks(areas: np.ndarray) -> np.ndarray:
    """Return one-based dense ranks, assigning equal areas the same rank."""
    unique = np.unique(np.asarray(areas, dtype=np.float64))
    return np.searchsorted(unique, np.asarray(areas, dtype=np.float64)) + 1


def projected_triangle_area_sum(
    triangles: np.ndarray,
    face_indices: np.ndarray,
) -> float:
    """Return the sum of triangle areas projected onto the XY build plane."""
    indices = np.asarray(face_indices, dtype=np.int64)
    if not len(indices):
        return 0.0
    projected = np.asarray(triangles, dtype=np.float64)[indices, :, :2]
    cross = (
        (projected[:, 1, 0] - projected[:, 0, 0])
        * (projected[:, 2, 1] - projected[:, 0, 1])
        - (projected[:, 1, 1] - projected[:, 0, 1])
        * (projected[:, 2, 0] - projected[:, 0, 0])
    )
    return float(np.abs(cross).sum() * 0.5)


def rasterize_projected_union(
    triangles: np.ndarray,
    face_indices: np.ndarray,
    cell_size_mm: float = 0.5,
    max_cells: int = 10_000_000,
) -> ProjectedAreaMask:
    """Rasterize the union of projected triangles on a build-plane grid.

    Pixel centers are used as occupancy samples. The grid is anchored at the
    coordinate origin, so translating the input mesh does not change the area
    estimate. Overlapping triangles at different build heights are counted once.
    """
    if not np.isfinite(cell_size_mm) or cell_size_mm <= 0:
        raise ValueError("projection cell size must be finite and positive")
    if max_cells <= 0:
        raise ValueError("max projected cells must be positive")

    indices = np.asarray(face_indices, dtype=np.int64)
    if not len(indices):
        return ProjectedAreaMask(
            occupied=np.zeros((0, 0), dtype=bool),
            area_mm2=0.0,
            cell_size_mm=float(cell_size_mm),
            minimum_cell_x=0,
            minimum_cell_y=0,
        )

    projected = np.asarray(triangles, dtype=np.float64)[indices, :, :2]
    flat_projected = projected.reshape(-1, 2)
    # Reductions along a 2-wide trailing axis are pathologically slow in NumPy;
    # one-dimensional column reductions are ~60x faster here.
    xs = flat_projected[:, 0]
    ys = flat_projected[:, 1]
    cell = float(cell_size_mm)
    minimum = np.array(
        [np.floor(xs.min() / cell), np.floor(ys.min() / cell)],
        dtype=np.int64,
    )
    maximum = np.array(
        [np.floor(xs.max() / cell), np.floor(ys.max() / cell)],
        dtype=np.int64,
    )
    width, height = (maximum - minimum + 1).tolist()
    if width * height > max_cells:
        raise ValueError(
            f"projected raster would contain {width * height} cells, "
            f"above the configured limit {max_cells}; increase cell size"
        )

    if _native_raster is not None:
        native = _native_raster.rasterize(
            projected,
            float(cell_size_mm),
            minimum,
            maximum,
        )
        if native is not None:
            occupied, covered_cells = native
            return ProjectedAreaMask(
                occupied=occupied,
                area_mm2=float(
                    covered_cells * float(cell_size_mm) ** 2
                ),
                cell_size_mm=float(cell_size_mm),
                minimum_cell_x=int(minimum[0]),
                minimum_cell_y=int(minimum[1]),
            )

    # Build one x interval per (triangle, raster row) by sampling cell centers,
    # then merge the intervals per row. The work is vectorised over all
    # triangles because high-polygon meshes otherwise spend seconds in
    # per-triangle Python loops.
    tolerance = 1e-10
    cell = float(cell_size_mm)
    first_vertex = projected[:, 0, :]
    second_vertex = projected[:, 1, :]
    third_vertex = projected[:, 2, :]
    cross = (
        (second_vertex[:, 0] - first_vertex[:, 0])
        * (third_vertex[:, 1] - first_vertex[:, 1])
        - (second_vertex[:, 1] - first_vertex[:, 1])
        * (third_vertex[:, 0] - first_vertex[:, 0])
    )
    keep = np.abs(cross) > 1e-12
    if not keep.any():
        return ProjectedAreaMask(
            occupied=np.zeros((int(width), int(height)), dtype=bool),
            area_mm2=0.0,
            cell_size_mm=cell,
            minimum_cell_x=int(minimum[0]),
            minimum_cell_y=int(minimum[1]),
        )
    first_vertex = first_vertex[keep]
    second_vertex = second_vertex[keep]
    third_vertex = third_vertex[keep]

    y_min = np.minimum(
        np.minimum(first_vertex[:, 1], second_vertex[:, 1]),
        third_vertex[:, 1],
    )
    y_max = np.maximum(
        np.maximum(first_vertex[:, 1], second_vertex[:, 1]),
        third_vertex[:, 1],
    )
    row_start = np.ceil(y_min / cell - 0.5 - tolerance).astype(np.int64)
    row_end = np.floor(y_max / cell - 0.5 + tolerance).astype(np.int64)
    np.maximum(row_start, int(minimum[1]), out=row_start)
    np.minimum(row_end, int(maximum[1]), out=row_end)
    rows_per_triangle = row_end - row_start + 1
    spans_rows = rows_per_triangle > 0
    first_vertex = first_vertex[spans_rows]
    second_vertex = second_vertex[spans_rows]
    third_vertex = third_vertex[spans_rows]
    rows_per_triangle = rows_per_triangle[spans_rows]
    row_start = row_start[spans_rows]
    if not len(rows_per_triangle):
        return ProjectedAreaMask(
            occupied=np.zeros((int(width), int(height)), dtype=bool),
            area_mm2=0.0,
            cell_size_mm=cell,
            minimum_cell_x=int(minimum[0]),
            minimum_cell_y=int(minimum[1]),
        )

    total = int(rows_per_triangle.sum())
    triangle_of_row = np.repeat(
        np.arange(len(rows_per_triangle), dtype=np.int64),
        rows_per_triangle,
    )
    group_offsets = np.repeat(
        np.cumsum(rows_per_triangle) - rows_per_triangle,
        rows_per_triangle,
    )
    row_indices = (
        np.arange(total, dtype=np.int64)
        - group_offsets
        + np.repeat(row_start, rows_per_triangle)
    )
    y_centers = (row_indices + 0.5) * cell

    x_lower = np.full(total, np.inf, dtype=np.float64)
    x_upper = np.full(total, -np.inf, dtype=np.float64)
    vertices = (first_vertex, second_vertex, third_vertex)
    with np.errstate(divide="ignore", invalid="ignore"):
        for edge in range(3):
            first = vertices[edge][triangle_of_row]
            second = vertices[(edge + 1) % 3][triangle_of_row]
            delta_y = second[:, 1] - first[:, 1]
            edge_low = np.minimum(first[:, 1], second[:, 1])
            edge_high = np.maximum(first[:, 1], second[:, 1])
            active = (
                (np.abs(delta_y) > tolerance)
                & (y_centers >= edge_low - tolerance)
                & (y_centers <= edge_high + tolerance)
            )
            x_values = (
                first[:, 0]
                + (y_centers - first[:, 1])
                / delta_y
                * (second[:, 0] - first[:, 0])
            )
            np.minimum(
                x_lower, x_values, out=x_lower, where=active
            )
            np.maximum(
                x_upper, x_values, out=x_upper, where=active
            )

    valid_rows = np.isfinite(x_lower) & np.isfinite(x_upper)
    if not valid_rows.any():
        return ProjectedAreaMask(
            occupied=np.zeros((int(width), int(height)), dtype=bool),
            area_mm2=0.0,
            cell_size_mm=cell,
            minimum_cell_x=int(minimum[0]),
            minimum_cell_y=int(minimum[1]),
        )
    row_indices = row_indices[valid_rows]
    x_lower = x_lower[valid_rows]
    x_upper = x_upper[valid_rows]

    column_start = np.ceil(
        x_lower / cell - 0.5 - tolerance
    ).astype(np.int64)
    column_end = np.floor(
        x_upper / cell - 0.5 + tolerance
    ).astype(np.int64)
    np.maximum(column_start, int(minimum[0]), out=column_start)
    np.minimum(column_end, int(maximum[0]), out=column_end)
    covers_columns = column_start <= column_end
    row_indices = row_indices[covers_columns]
    column_start = column_start[covers_columns]
    column_end = column_end[covers_columns]
    if not len(row_indices):
        return ProjectedAreaMask(
            occupied=np.zeros((int(width), int(height)), dtype=bool),
            area_mm2=0.0,
            cell_size_mm=cell,
            minimum_cell_x=int(minimum[0]),
            minimum_cell_y=int(minimum[1]),
        )

    # Sort intervals by row then start; the running maximum of the end column
    # gives the union width without materialising every covered cell.
    row_offset = row_indices - int(minimum[1])
    order = np.lexsort((column_start, row_offset))
    row_offset = row_offset[order]
    column_start = column_start[order]
    column_end = column_end[order]
    row_scale = np.int64(width + 2)
    reach = (
        np.maximum.accumulate(column_end + row_offset * row_scale)
        - row_offset * row_scale
    )
    previous_reach = np.empty_like(reach)
    previous_reach[1:] = reach[:-1]
    row_changed = np.empty(len(reach), dtype=bool)
    row_changed[0] = True
    row_changed[1:] = row_offset[1:] != row_offset[:-1]
    previous_reach[row_changed] = column_start[row_changed] - 1
    new_start = np.maximum(column_start, previous_reach + 1)
    contribution = np.maximum(column_end - new_start + 1, 0)
    covered_cells = int(contribution.sum())

    # The mask itself is used only for the selected best direction's diagnostic
    # image. Fill it in bounded chunks so pathological grids cannot allocate a
    # second full-size intermediate.
    occupied_by_row = np.zeros((int(height), int(width)), dtype=bool)
    flat_view = occupied_by_row.reshape(-1)
    filled = contribution > 0
    run_start = new_start[filled] - int(minimum[0])
    run_row = row_offset[filled]
    run_length = contribution[filled]
    cumulative = np.cumsum(run_length)
    chunk_limit = 2_000_000
    offset = 0
    while offset < len(run_length):
        before = int(cumulative[offset - 1]) if offset else 0
        stop = int(np.searchsorted(cumulative, before + chunk_limit, side="right"))
        stop = max(stop, offset + 1)
        lengths = run_length[offset:stop]
        flat = np.repeat(
            run_row[offset:stop] * width + run_start[offset:stop],
            lengths,
        )
        flat += np.arange(int(lengths.sum()), dtype=np.int64) - np.repeat(
            np.cumsum(lengths) - lengths, lengths
        )
        flat_view[flat] = True
        offset = stop
    occupied = np.ascontiguousarray(occupied_by_row.T)
    return ProjectedAreaMask(
        occupied=occupied,
        area_mm2=float(covered_cells * float(cell_size_mm) ** 2),
        cell_size_mm=float(cell_size_mm),
        minimum_cell_x=int(minimum[0]),
        minimum_cell_y=int(minimum[1]),
    )


def evaluate_support_projection(
    vertices: np.ndarray,
    faces: np.ndarray,
    limits: dict[str, float],
    annotations: dict[str, Any] | None = None,
    up: np.ndarray | None = None,
    recognized_features: dict[str, Any] | None = None,
    projection_grid_mm: float = 0.5,
    max_projection_cells: int = 10_000_000,
) -> dict[str, Any]:
    """Evaluate angle-filtered support projection for one build direction."""
    up_vector = np.asarray(up if up is not None else [0.0, 0.0, 1.0], dtype=np.float64)
    norm = float(np.linalg.norm(up_vector))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("build-up vector must be finite and nonzero")
    up_vector /= norm

    rotation = rotation_align_to_z(up_vector)
    aligned_vertices = np.asarray(vertices, dtype=np.float64) @ rotation.T
    triangles, normals, areas = triangle_geometry(aligned_vertices, faces)

    oriented_features = None
    merged_annotations = annotations or {}
    if recognized_features is not None:
        oriented_features = reclassify_features_for_build_direction(
            recognized_features,
            up_vector,
            limits["horizontal_hole_diameter_threshold_mm"],
        )
        merged_annotations = merge_annotations(
            annotations,
            oriented_features,
            len(faces),
        )

    no_support, feature_exempt, feature_face_counts = annotation_masks(
        len(faces),
        merged_annotations,
        limits,
    )
    angle_candidates, candidate_faces, face_angles = classify_overhang_faces(
        normals,
        areas,
        limits["self_support_angle_threshold_deg"],
        feature_exempt,
    )
    exempt_faces = angle_candidates & feature_exempt
    candidate_indices = np.flatnonzero(candidate_faces)
    projected_sum = projected_triangle_area_sum(triangles, candidate_indices)
    projected_mask = rasterize_projected_union(
        triangles,
        candidate_indices,
        projection_grid_mm,
        max_projection_cells,
    )

    report = {
        "algorithm": "support_projection_proxy_v0",
        "build_up_input": up_vector.tolist(),
        "thresholds": dict(limits),
        "projection": {
            "cell_size_mm": float(projection_grid_mm),
            "occupied_cells": int(projected_mask.occupied.sum()),
            "union_area_mm2": float(projected_mask.area_mm2),
            "triangle_area_sum_mm2": float(projected_sum),
            "duplicate_projection_overlap_mm2": float(
                max(projected_sum - projected_mask.area_mm2, 0.0)
            ),
        },
        "face_counts": {
            "total": int(len(faces)),
            "downward_angle_candidates": int(angle_candidates.sum()),
            "feature_exempt": int(exempt_faces.sum()),
            "support_candidate_after_exemptions": int(candidate_faces.sum()),
            "no_support_faces": int(no_support.sum()),
            "support_candidate_face_indices": candidate_indices.tolist(),
        },
        "areas_mm2": {
            "downward_angle_candidates": float(areas[angle_candidates].sum()),
            "feature_exempt": float(areas[exempt_faces].sum()),
            "retained_overhang_surface": float(areas[candidate_faces].sum()),
            "projected_triangle_sum": float(projected_sum),
            "projected_union": float(projected_mask.area_mm2),
        },
        "feature_exempt_face_counts_by_kind": feature_face_counts,
        "recognized_feature_summary": (
            oriented_features.get("summary", {}) if oriented_features is not None else None
        ),
        "limitations": [
            "This evaluator applies deterministic angle and small-feature rules only.",
            "Projected area is a rasterized union of retained overhang triangles, not a support solid or Magics output.",
            "User no-support queries are intentionally excluded from this training label.",
        ],
    }
    return {
        "report": report,
        "aligned_vertices": aligned_vertices,
        "triangles": triangles,
        "normals": normals,
        "areas": areas,
        "face_angles": face_angles,
        "candidate_faces": candidate_faces,
        "exempt_faces": exempt_faces,
        "no_support_faces": no_support,
        "projected_mask": projected_mask,
        "oriented_features": oriented_features,
    }
