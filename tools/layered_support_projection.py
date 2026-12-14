"""Layered support-projection scoring for candidate build directions.

The v0 projection union collapses stacked overhangs into a single XY
footprint: three parallel plates lying flat project to one plate. This module
counts each independent support layer separately.

Per candidate direction:
1. rotate the part so the build direction becomes +Z;
2. classify down-facing overhang faces with the configured angle threshold;
3. apply explicit and automatically recognized small-feature exemptions;
4. rasterize retained overhang triangles into per-row column intervals;
5. within each grid cell, cluster the covering triangle heights into
   independent layers (gaps larger than ``layer_gap_mm`` split layers);
6. area = sum over cells of layer_count x cell_area.

Query violation uses the same intervals: a cell layer whose covering triangle
is protected contributes to the protected area.
"""
from __future__ import annotations

from dataclasses import dataclass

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
    from tools import native_layered_projection as _native_layered
except Exception:  # pragma: no cover - direct script imports
    try:
        import native_layered_projection as _native_layered
    except Exception:
        _native_layered = None


@dataclass(frozen=True)
class LayeredProjectionResult:
    area_mm2: float
    union_area_mm2: float
    protected_area_mm2: float
    layer_count: int
    mean_layers_per_cell: float
    cell_size_mm: float
    layer_gap_mm: float


def _row_intervals(
    triangles: np.ndarray,
    cell: float,
    minimum: np.ndarray,
    maximum: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (row, col_start, col_end, triangle_index) covering intervals.

    This mirrors the interval construction in
    ``support_area_scoring.rasterize_projected_union`` but keeps the source
    triangle index so heights can be clustered per cell afterwards.
    """
    tolerance = 1e-10
    first_vertex = triangles[:, 0, :]
    second_vertex = triangles[:, 1, :]
    third_vertex = triangles[:, 2, :]
    cross = (
        (second_vertex[:, 0] - first_vertex[:, 0])
        * (third_vertex[:, 1] - first_vertex[:, 1])
        - (second_vertex[:, 1] - first_vertex[:, 1])
        * (third_vertex[:, 0] - first_vertex[:, 0])
    )
    keep = np.abs(cross) > 1e-12
    if not keep.any():
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty
    triangle_indices = np.flatnonzero(keep)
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
    if not spans_rows.any():
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty
    first_vertex = first_vertex[spans_rows]
    second_vertex = second_vertex[spans_rows]
    third_vertex = third_vertex[spans_rows]
    triangle_indices = triangle_indices[spans_rows]
    rows_per_triangle = rows_per_triangle[spans_rows]
    row_start = row_start[spans_rows]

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
            np.minimum(x_lower, x_values, out=x_lower, where=active)
            np.maximum(x_upper, x_values, out=x_upper, where=active)

    valid_rows = np.isfinite(x_lower) & np.isfinite(x_upper)
    if not valid_rows.any():
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty
    row_indices = row_indices[valid_rows]
    x_lower = x_lower[valid_rows]
    x_upper = x_upper[valid_rows]
    triangle_of_row = triangle_of_row[valid_rows]

    column_start = np.ceil(x_lower / cell - 0.5 - tolerance).astype(np.int64)
    column_end = np.floor(x_upper / cell - 0.5 + tolerance).astype(np.int64)
    np.maximum(column_start, int(minimum[0]), out=column_start)
    np.minimum(column_end, int(maximum[0]), out=column_end)
    covers_columns = column_start <= column_end
    return (
        row_indices[covers_columns],
        column_start[covers_columns],
        column_end[covers_columns],
        triangle_indices[triangle_of_row][covers_columns],
    )


def layered_projection_area(
    triangles: np.ndarray,
    candidate_face_indices: np.ndarray,
    protected_face_mask: np.ndarray | None = None,
    cell_size_mm: float = 2.0,
    layer_gap_mm: float = 0.5,
) -> LayeredProjectionResult:
    """Return layered projected area for one build direction.

    ``triangles`` are already rotated so +Z is the build direction. Within
    each grid cell, covering triangle heights within ``layer_gap_mm`` form
    one layer; separate height clusters count as separate support layers.
    """
    if cell_size_mm <= 0 or layer_gap_mm < 0:
        raise ValueError("cell size must be positive and layer gap nonnegative")
    triangle_array = np.asarray(triangles, dtype=np.float64)
    indices = np.asarray(candidate_face_indices, dtype=np.int64)

    empty = LayeredProjectionResult(
        area_mm2=0.0,
        union_area_mm2=0.0,
        protected_area_mm2=0.0,
        layer_count=0,
        mean_layers_per_cell=0.0,
        cell_size_mm=float(cell_size_mm),
        layer_gap_mm=float(layer_gap_mm),
    )
    if not len(indices):
        return empty

    protected = (
        np.zeros(len(triangle_array), dtype=bool)
        if protected_face_mask is None
        else np.asarray(protected_face_mask, dtype=bool)
    )
    if protected.shape != (len(triangle_array),):
        raise ValueError("protected mask must match the face count")

    cell = float(cell_size_mm)
    if _native_layered is not None:
        native = _native_layered.layered_projection(
            triangle_array[indices],
            protected[indices].astype(np.uint8),
            cell,
            float(layer_gap_mm),
        )
        if native is not None:
            layer_count, protected_layers, cell_count = native
            return LayeredProjectionResult(
                area_mm2=float(layer_count * cell * cell),
                union_area_mm2=float(cell_count * cell * cell),
                protected_area_mm2=float(protected_layers * cell * cell),
                layer_count=int(layer_count),
                mean_layers_per_cell=float(layer_count / cell_count) if cell_count else 0.0,
                cell_size_mm=cell,
                layer_gap_mm=float(layer_gap_mm),
            )

    projected = triangle_array[indices, :, :2]
    flat_projected = projected.reshape(-1, 2)
    minimum = np.floor(flat_projected.min(axis=0) / cell).astype(np.int64)
    maximum = np.floor(flat_projected.max(axis=0) / cell).astype(np.int64)

    rows, col_starts, col_ends, tri_ids = _row_intervals(
        triangle_array[indices], cell, minimum, maximum
    )
    if not len(rows):
        return empty
    global_face_ids = indices[tri_ids]
    heights = triangle_array[global_face_ids, :, 2].mean(axis=1)
    protected_intervals = protected[global_face_ids]

    # Expand each (row, column interval, height) into one record per covered
    # cell, then group records by cell to cluster heights into layers.
    run_lengths = (col_ends - col_starts + 1).astype(np.int64)
    total_events = int(run_lengths.sum())
    event_offsets = np.repeat(
        np.cumsum(run_lengths) - run_lengths, run_lengths
    )
    events_row = np.repeat(rows, run_lengths)
    events_col = (
        np.repeat(col_starts, run_lengths)
        + np.arange(total_events, dtype=np.int64)
        - event_offsets
    )
    events_height = np.repeat(heights, run_lengths)
    events_protected = np.repeat(protected_intervals, run_lengths)

    # Sort by (row, column, height) so equal cells are contiguous and heights
    # within a cell are ascending for the gap-based layer split.
    order = np.lexsort((events_height, events_col, events_row))
    events_row = events_row[order]
    events_col = events_col[order]
    events_height = events_height[order]
    events_protected = events_protected[order]

    # A new layer starts when the cell changes or the height jumps by more
    # than the layer gap. Everything is vectorised: no per-cell Python loop.
    cell_changed = np.empty(len(events_row), dtype=bool)
    cell_changed[0] = True
    cell_changed[1:] = (
        (events_row[1:] != events_row[:-1])
        | (events_col[1:] != events_col[:-1])
    )
    cell_ids = np.cumsum(cell_changed) - 1
    layer_start = cell_changed.copy()
    layer_start[1:] |= np.diff(events_height) > layer_gap_mm
    layer_ids = np.cumsum(layer_start) - 1
    # The first event of each layer carries its cell id and protection flag.
    layer_cell_ids = cell_ids[layer_start]
    layer_protected = events_protected[layer_start]
    cell_count = int(cell_ids[-1]) + 1
    layers_per_cell = np.bincount(layer_cell_ids, minlength=cell_count)
    protected_per_cell = np.bincount(
        layer_cell_ids[layer_protected], minlength=cell_count
    )

    cell_area = cell * cell
    return LayeredProjectionResult(
        area_mm2=float(layers_per_cell.sum() * cell_area),
        union_area_mm2=float(cell_count * cell_area),
        protected_area_mm2=float(protected_per_cell.sum() * cell_area),
        layer_count=int(layers_per_cell.sum()),
        mean_layers_per_cell=float(layers_per_cell.mean()),
        cell_size_mm=cell,
        layer_gap_mm=float(layer_gap_mm),
    )


def layered_projection_areas_multi(
    triangles: np.ndarray,
    candidate_face_indices: np.ndarray,
    protected_masks: np.ndarray | None = None,
    cell_size_mm: float = 2.0,
    layer_gap_mm: float = 0.5,
) -> tuple[float, float, np.ndarray]:
    """Return (layered_area, union_area, protected_area_per_query).

    ``protected_masks`` has shape (query_count, face_count). One rasterization
    pass produces every query's protected area, so adding queries is cheap.
    """
    if cell_size_mm <= 0 or layer_gap_mm < 0:
        raise ValueError("cell size must be positive and layer gap nonnegative")
    triangle_array = np.asarray(triangles, dtype=np.float64)
    indices = np.asarray(candidate_face_indices, dtype=np.int64)
    query_count = 0 if protected_masks is None else len(protected_masks)
    if not len(indices):
        return 0.0, 0.0, np.zeros(query_count, dtype=np.float64)

    cell = float(cell_size_mm)
    if protected_masks is None:
        masks = np.zeros((0, len(triangle_array)), dtype=bool)
    else:
        masks = np.asarray(protected_masks, dtype=bool)
        if masks.ndim != 2 or masks.shape[1] != len(triangle_array):
            raise ValueError("protected masks must be (queries, faces)")

    projected = triangle_array[indices, :, :2]
    flat_projected = projected.reshape(-1, 2)
    minimum = np.floor(flat_projected.min(axis=0) / cell).astype(np.int64)
    maximum = np.floor(flat_projected.max(axis=0) / cell).astype(np.int64)

    rows, col_starts, col_ends, tri_ids = _row_intervals(
        triangle_array[indices], cell, minimum, maximum
    )
    if not len(rows):
        return 0.0, 0.0, np.zeros(query_count, dtype=np.float64)
    global_face_ids = indices[tri_ids]
    heights = triangle_array[global_face_ids, :, 2].mean(axis=1)

    run_lengths = (col_ends - col_starts + 1).astype(np.int64)
    total_events = int(run_lengths.sum())
    event_offsets = np.repeat(
        np.cumsum(run_lengths) - run_lengths, run_lengths
    )
    events_row = np.repeat(rows, run_lengths)
    events_col = (
        np.repeat(col_starts, run_lengths)
        + np.arange(total_events, dtype=np.int64)
        - event_offsets
    )
    events_height = np.repeat(heights, run_lengths)
    events_face = np.repeat(global_face_ids, run_lengths)

    order = np.lexsort((events_height, events_col, events_row))
    events_row = events_row[order]
    events_col = events_col[order]
    events_height = events_height[order]
    events_face = events_face[order]

    cell_changed = np.empty(len(events_row), dtype=bool)
    cell_changed[0] = True
    cell_changed[1:] = (
        (events_row[1:] != events_row[:-1])
        | (events_col[1:] != events_col[:-1])
    )
    cell_ids = np.cumsum(cell_changed) - 1
    layer_start = cell_changed.copy()
    layer_start[1:] |= np.diff(events_height) > layer_gap_mm
    layer_ids = np.cumsum(layer_start) - 1
    layer_cell_ids = cell_ids[layer_start]
    cell_count = int(cell_ids[-1]) + 1
    layers_per_cell = np.bincount(layer_cell_ids, minlength=cell_count)

    # A layer is protected for query q when any event in that layer belongs
    # to a face protected by q.
    protected_area = np.zeros(query_count, dtype=np.float64)
    if query_count:
        layer_total = int(layer_ids[-1]) + 1
        # events sorted by layer id already (layers are contiguous runs)
        event_protected = masks[:, events_face]
        for query_index in range(query_count):
            protected_layers = np.logical_or.reduceat(
                event_protected[query_index], np.flatnonzero(layer_start)
            )
            protected_area[query_index] = float(
                protected_layers.sum() * cell * cell
            )

    cell_area = cell * cell
    return (
        float(layers_per_cell.sum() * cell_area),
        float(cell_count * cell_area),
        protected_area,
    )


def evaluate_layered_support_projection(
    vertices: np.ndarray,
    faces: np.ndarray,
    limits: dict[str, float],
    annotations: dict | None = None,
    up: np.ndarray | None = None,
    recognized_features: dict | None = None,
    protected_face_indices: np.ndarray | None = None,
    protected_face_index_groups: list[np.ndarray] | None = None,
    projection_grid_mm: float = 2.0,
    layer_gap_mm: float = 0.5,
) -> dict:
    """Evaluate layered support projection for one build direction."""
    up_vector = np.asarray(
        up if up is not None else [0.0, 0.0, 1.0], dtype=np.float64
    )
    norm = float(np.linalg.norm(up_vector))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("build-up vector must be finite and nonzero")
    up_vector = up_vector / norm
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
            annotations or {}, oriented_features, len(faces)
        )
    _, feature_exempt, _ = annotation_masks(
        len(faces), merged_annotations, limits
    )
    angle_candidates, candidate_faces, face_angles = classify_overhang_faces(
        normals,
        areas,
        limits["self_support_angle_threshold_deg"],
        feature_exempt,
    )
    groups = (
        protected_face_index_groups
        if protected_face_index_groups is not None
        else (
            [np.asarray(protected_face_indices, dtype=np.int64)]
            if protected_face_indices is not None
            else []
        )
    )
    masks = np.zeros((len(groups), len(faces)), dtype=bool)
    for group_index, group in enumerate(groups):
        valid = np.asarray(group, dtype=np.int64)
        masks[group_index, valid[valid >= 0]] = True

    area, union, protected_areas = layered_projection_areas_multi(
        triangles,
        np.flatnonzero(candidate_faces),
        masks if len(groups) else None,
        projection_grid_mm,
        layer_gap_mm,
    )
    layer_count = int(round(area / (projection_grid_mm ** 2)))
    union_cells = int(round(union / (projection_grid_mm ** 2)))

    return {
        "report": {
            "algorithm": "layered_support_projection_proxy_v1",
            "build_up_input": up_vector.tolist(),
            "projection": {
                "cell_size_mm": float(projection_grid_mm),
                "layer_gap_mm": float(layer_gap_mm),
                "union_area_mm2": union,
                "layered_area_mm2": area,
                "layer_count": layer_count,
                "mean_layers_per_cell": (
                    float(layer_count / union_cells) if union_cells else 0.0
                ),
            },
        },
        "aligned_vertices": aligned_vertices,
        "triangles": triangles,
        "normals": normals,
        "areas": areas,
        "face_angles": face_angles,
        "candidate_faces": candidate_faces,
        "protected_areas": protected_areas,
    }
