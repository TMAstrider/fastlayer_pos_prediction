#!/usr/bin/env python3
"""Build reusable no-support face-query labels for one labelled part."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    from tools.generate_simplified_supports import (
        evaluate_supports,
        process_config,
        read_mesh,
        rotation_align_to_z,
        triangle_geometry,
    )
    from tools.recognize_part_features import (
        recognize_features,
        reclassify_features_for_build_direction,
        resolve_support_query,
    )
except ModuleNotFoundError:
    from generate_simplified_supports import (
        evaluate_supports,
        process_config,
        read_mesh,
        rotation_align_to_z,
        triangle_geometry,
    )
    from recognize_part_features import (
        recognize_features,
        reclassify_features_for_build_direction,
        resolve_support_query,
    )


def load_query_specs(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    queries = payload.get("queries", payload)
    if isinstance(queries, dict):
        queries = [queries]
    if not isinstance(queries, list) or not queries:
        raise ValueError("query file must contain a nonempty 'queries' list")
    identifiers: set[str] = set()
    normalized = []
    for index, query in enumerate(queries):
        if not isinstance(query, dict):
            raise ValueError("each query must be an object")
        query_id = str(query.get("query_id", f"query_{index:03d}"))
        if query_id in identifiers:
            raise ValueError(f"duplicate query id {query_id!r}")
        identifiers.add(query_id)
        block = query.get("no_support", query)
        if not isinstance(block, dict):
            raise ValueError("query no_support field must be an object")
        normalized.append({**query, "query_id": query_id})
    return normalized


def automatic_query_specs(
    recognized: dict[str, Any],
    areas: np.ndarray,
    source_faces_by_direction: list[np.ndarray],
    landing_faces_by_direction: list[np.ndarray],
    include_features: bool,
    include_support_regions: bool,
    include_all_support_source_query: bool,
    max_feature_queries: int,
    max_support_queries: int,
) -> list[dict[str, Any]]:
    """Create deterministic face queries for self-supervised query training."""
    if max_feature_queries < 0 or max_support_queries < 0:
        raise ValueError("automatic query limits must be nonnegative")
    queries: list[dict[str, Any]] = []

    if include_features and max_feature_queries:
        features = sorted(
            recognized.get("features", []),
            key=lambda item: (
                -float(item.get("surface_area_mm2", 0.0)),
                str(item["feature_id"]),
            ),
        )
        selected_features = features[:max_feature_queries]
        for feature in selected_features:
            faces = np.asarray(feature["face_indices"], dtype=np.int64)
            if not faces.size:
                continue
            queries.append({
                "query_id": f"feature_{feature['feature_id']}",
                "query_text": (
                    "Protect the recognized internal hole or channel surface "
                    f"{feature['feature_id']} from all support."
                ),
                "source": "automatic_recognized_feature",
                "feature_id": str(feature["feature_id"]),
                "no_support": {"face_indices": faces.tolist()},
            })
        if len(features) > 1:
            faces = np.unique(np.concatenate([
                np.asarray(feature["face_indices"], dtype=np.int64)
                for feature in features
                if len(feature["face_indices"])
            ]))
            if faces.size:
                queries.append({
                    "query_id": "all_recognized_internal_cylinders",
                    "query_text": (
                        "Protect all recognized internal hole and channel "
                        "surfaces from support."
                    ),
                    "source": "automatic_recognized_features_combined",
                    "no_support": {"face_indices": faces.tolist()},
                })

    if include_support_regions and max_support_queries:
        area_values = np.asarray(areas, dtype=np.float64)
        minimum_index = int(np.argmin(area_values))
        candidate_regions = [
            (
                "minimum_area_source_faces",
                source_faces_by_direction[minimum_index],
                "Protect surfaces that require support at the minimum-area pose.",
            ),
            (
                "minimum_area_landing_faces",
                landing_faces_by_direction[minimum_index],
                "Protect part surfaces hit by support at the minimum-area pose.",
            ),
        ]
        seen_face_sets: set[tuple[int, ...]] = set()
        support_query_count = 0
        for name, raw_faces, query_text in candidate_regions:
            if support_query_count >= max_support_queries:
                break
            faces = np.unique(
                np.asarray(raw_faces, dtype=np.int64).reshape(-1)
            )
            faces = faces[faces >= 0]
            key = tuple(int(index) for index in faces)
            if not len(faces) or key in seen_face_sets:
                continue
            seen_face_sets.add(key)
            queries.append({
                "query_id": f"support_{name}",
                "query_text": query_text,
                "source": "automatic_support_contact_region",
                "no_support": {"face_indices": faces.tolist()},
            })
            support_query_count += 1

    if include_all_support_source_query and source_faces_by_direction:
        all_source_faces = np.unique(np.concatenate([
            np.asarray(faces, dtype=np.int64).reshape(-1)
            for faces in source_faces_by_direction
        ]))
        all_source_faces = all_source_faces[all_source_faces >= 0]
        if all_source_faces.size:
            queries.append({
                "query_id": "all_support_source_faces",
                "query_text": (
                    "Protect every part face used as a support source by at "
                    "least one sampled build direction."
                ),
                "source": "automatic_all_support_sources",
                "no_support": {
                    "face_indices": all_source_faces.tolist(),
                },
            })
    return queries


def append_unique_queries(
    target: list[dict[str, Any]],
    additions: list[dict[str, Any]],
) -> None:
    identifiers = {str(query["query_id"]) for query in target}
    for query in additions:
        base = str(query["query_id"])
        query_id = base
        suffix = 2
        while query_id in identifiers:
            query_id = f"{base}_{suffix:02d}"
            suffix += 1
        target.append({**query, "query_id": query_id})
        identifiers.add(query_id)


def summarize_query_metadata(query: dict[str, Any]) -> dict[str, Any]:
    """Remove duplicated face arrays from JSON; NPZ remains authoritative."""
    summary = {
        key: value
        for key, value in query.items()
        if key != "no_support"
    }
    block = query.get("no_support", {})
    if isinstance(block, dict):
        summary["no_support"] = {
            key: value
            for key, value in block.items()
            if key != "face_indices"
        }
        summary["no_support"]["direct_face_count"] = len(
            block.get("face_indices", [])
        )
    return summary


def summarize_resolved_query_metadata(
    resolved: dict[str, Any],
) -> dict[str, Any]:
    summary = {
        key: value
        for key, value in resolved.items()
        if key != "no_support_face_indices"
    }
    summary["no_support_face_count"] = len(
        resolved.get("no_support_face_indices", [])
    )
    return summary


def map_points_to_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    points: np.ndarray,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, float]:
    """Assign sampled points to the nearest triangle in the label mesh."""
    import trimesh

    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
        validate=False,
    )
    if len(mesh.faces) != len(faces):
        raise ValueError(
            "point-to-face mapping changed the mesh face count; "
            "query face indices would no longer be stable"
        )
    point_faces = np.empty(len(points), dtype=np.int64)
    distances = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), chunk_size):
        _, local_distances, local_faces = trimesh.proximity.closest_point(
            mesh,
            np.asarray(points[start:start + chunk_size], dtype=np.float64),
        )
        stop = start + len(local_distances)
        distances[start:stop] = local_distances
        point_faces[start:stop] = local_faces
    return point_faces, float(distances.max()) if len(distances) else 0.0


def source_only_source_faces_by_direction(
    directions: np.ndarray,
    face_normals: np.ndarray,
    face_areas: np.ndarray,
    recognized: dict[str, Any],
    limits: dict[str, float],
    horizontal_tolerance_deg: float = 10.0,
) -> list[np.ndarray]:
    """Classify support-source faces without rotating the mesh per direction."""
    direction_values = np.asarray(directions, dtype=np.float64)
    normals = np.asarray(face_normals, dtype=np.float64)
    areas = np.asarray(face_areas, dtype=np.float64)
    if direction_values.ndim != 2 or direction_values.shape[1] != 3:
        raise ValueError("directions must have shape (N, 3)")
    if normals.shape != areas.shape[:1] + (3,):
        raise ValueError("face normals and areas have inconsistent shapes")

    feature_face_parts: list[np.ndarray] = []
    feature_axes: list[np.ndarray] = []
    small_hole_threshold = float(
        limits["horizontal_hole_diameter_threshold_mm"]
    )
    for feature in recognized.get("features", []):
        if float(feature["diameter_mm"]) >= small_hole_threshold:
            continue
        face_ids = np.asarray(
            feature["face_indices"],
            dtype=np.int64,
        )
        if not len(face_ids):
            continue
        axis = np.asarray(feature["axis_input"], dtype=np.float64)
        axis /= np.linalg.norm(axis)
        feature_face_parts.append(face_ids)
        feature_axes.append(axis)

    source_parts: list[np.ndarray] = []
    threshold_deg = float(limits["self_support_angle_threshold_deg"])
    horizontal_sine = np.sin(np.deg2rad(float(horizontal_tolerance_deg)))
    # Comparing the cosine avoids an arccos over every downward face. Faces
    # whose cosine is within a small band of the threshold are re-evaluated
    # with the exact angle formula so the classification is unchanged.
    cosine_limit = math.cos(math.radians(threshold_deg + 1e-10))
    cosine_band = 1e-9
    acceptance_limit = max(cosine_limit - cosine_band, 1e-9)
    rejection_limit = max(cosine_limit + cosine_band, acceptance_limit)
    downward = areas > 1e-12
    all_faces_have_area = bool(downward.all())
    for raw_direction in direction_values:
        direction = raw_direction / np.linalg.norm(raw_direction)
        upward_normal = normals @ direction
        candidate = upward_normal <= -rejection_limit
        if not all_faces_have_area:
            candidate &= downward
        boundary_mask = (
            (upward_normal > -rejection_limit)
            & (upward_normal <= -acceptance_limit)
        )
        if not all_faces_have_area:
            boundary_mask &= downward
        boundary = np.flatnonzero(boundary_mask)
        if len(boundary):
            angles = np.degrees(np.arccos(np.clip(
                -upward_normal[boundary],
                0.0,
                1.0,
            )))
            candidate[boundary[angles <= threshold_deg + 1e-10]] = True
        for face_ids, axis in zip(feature_face_parts, feature_axes):
            if abs(float(axis @ direction)) <= horizontal_sine + 1e-12:
                candidate[face_ids] = False
        source_parts.append(
            np.flatnonzero(candidate).astype(np.int64)
        )
    return source_parts


def build_query_support_labels(
    label_file: Path,
    mesh_path: Path,
    queries: list[dict[str, Any]],
    limits: dict[str, float],
    lift_mm: float = 4.0,
    sample_spacing_mm: float = 2.0,
    max_samples: int = 250_000,
    support_radius_mm: float = 0.4,
    minimum_query_points: int = 16,
    include_feature_queries: bool = False,
    include_support_region_queries: bool = False,
    include_all_support_source_query: bool = False,
    max_feature_queries: int = 8,
    max_support_queries: int = 2,
    direction_limit: int | None = None,
    label_mode: str = "support_contact",
    resample_point_count: int | None = None,
    resample_seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Evaluate query violations while reusing area labels and direction order."""
    if (
        lift_mm < 0
        or sample_spacing_mm <= 0
        or max_samples < 1
        or minimum_query_points < 1
        or max_feature_queries < 0
        or max_support_queries < 0
        or (
            direction_limit is not None
            and direction_limit < 1
        )
        or label_mode not in {"support_contact", "source_only"}
    ):
        raise ValueError(
            "lift must be nonnegative, support sampling positive, and "
            "minimum query points at least one"
        )
    with np.load(label_file) as data:
        required = {"directions", "projected_area_mm2", "points", "normals"}
        if not required.issubset(data.files):
            missing = sorted(required - set(data.files))
            raise ValueError(f"label file is missing arrays: {missing}")
        directions = np.asarray(data["directions"], dtype=np.float32)
        areas = np.asarray(data["projected_area_mm2"], dtype=np.float32)
        points = np.asarray(data["points"], dtype=np.float32)
        normals = np.asarray(data["normals"], dtype=np.float32)
    if direction_limit is not None:
        directions = directions[:direction_limit]
        areas = areas[:direction_limit]
    if (
        directions.ndim != 2
        or directions.shape[1] != 3
        or areas.shape != (len(directions),)
        or points.shape != normals.shape
    ):
        raise ValueError("label file contains inconsistent arrays")

    vertices, faces = read_mesh(mesh_path)
    if resample_point_count is None:
        point_face_indices, maximum_surface_distance = map_points_to_faces(
            vertices, faces, points
        )
    else:
        _, mesh_normals, mesh_areas = triangle_geometry(vertices, faces)
        if resample_point_count < 1 or mesh_areas.sum() <= 0:
            raise ValueError("surface resampling requires positive point count and mesh area")
        rng = np.random.default_rng(resample_seed)
        point_face_indices = rng.choice(
            len(faces), size=resample_point_count, p=mesh_areas / mesh_areas.sum()
        )
        triangles = vertices[faces[point_face_indices]]
        a, b = rng.random((2, resample_point_count, 1))
        a = np.sqrt(a)
        points = ((1 - a) * triangles[:, 0] + a * (1 - b) * triangles[:, 1]
                  + a * b * triangles[:, 2]).astype(np.float32)
        normals = mesh_normals[point_face_indices].astype(np.float32)
        maximum_surface_distance = 0.0
    recognized = recognize_features(
        vertices,
        faces,
        build_up=np.array([0.0, 0.0, 1.0]),
        small_hole_diameter_mm=limits[
            "horizontal_hole_diameter_threshold_mm"
        ],
    )

    direction_count = len(directions)
    source_offsets = np.zeros(direction_count + 1, dtype=np.int64)
    landing_offsets = np.zeros(direction_count + 1, dtype=np.int64)
    if label_mode == "source_only":
        _, face_normals, face_areas = triangle_geometry(vertices, faces)
        source_parts = source_only_source_faces_by_direction(
            directions,
            face_normals,
            face_areas,
            recognized,
            limits,
        )
        source_offsets[1:] = np.cumsum(
            [len(faces) for faces in source_parts],
            dtype=np.int64,
        )
        landing_parts = [
            np.empty(0, dtype=np.int64)
            for _ in source_parts
        ]
    else:
        source_parts = []
        landing_parts = []
        for direction_index, direction in enumerate(directions):
            direction = np.asarray(direction, dtype=np.float64)
            direction /= np.linalg.norm(direction)
            oriented_features = reclassify_features_for_build_direction(
                recognized,
                direction,
                limits["horizontal_hole_diameter_threshold_mm"],
            )
            rotation = rotation_align_to_z(direction)
            minimum_aligned_z = float((vertices @ rotation.T)[:, 2].min())
            platform_z = minimum_aligned_z - float(lift_mm)
            result = evaluate_supports(
                vertices,
                faces,
                limits,
                annotations={},
                up=direction,
                sample_spacing_mm=sample_spacing_mm,
                max_samples=max_samples,
                support_radius_mm=support_radius_mm,
                platform_z_mm=platform_z,
                recognized_features=oriented_features,
            )
            source_faces = np.asarray(
                result["source_face_indices"],
                dtype=np.int64,
            )
            landing_faces = np.asarray(
                result["landing_face_indices"],
                dtype=np.int64,
            )
            if source_faces.shape != landing_faces.shape:
                raise ValueError(
                    "support source and landing arrays must align by sample"
                )
            source_parts.append(source_faces)
            landing_parts.append(landing_faces)
            source_offsets[direction_index + 1] = (
                source_offsets[direction_index] + len(source_faces)
            )
            landing_offsets[direction_index + 1] = (
                landing_offsets[direction_index] + len(landing_faces)
            )

    all_queries = [
        {**query, "query_id": str(query["query_id"])}
        for query in queries
    ]
    append_unique_queries(
        all_queries,
        automatic_query_specs(
            recognized,
            areas,
            source_parts,
            landing_parts,
            include_feature_queries,
            include_support_region_queries,
            include_all_support_source_query,
            max_feature_queries,
            max_support_queries,
        ),
    )
    if not all_queries:
        raise ValueError(
            "no queries were supplied and automatic query generation "
            "selected no face regions"
        )
    resolved_queries = [
        resolve_support_query(recognized, query, len(faces))
        for query in all_queries
    ]
    protected_faces_by_query = [
        np.asarray(
            resolved["no_support_face_indices"],
            dtype=np.int64,
        )
        for resolved in resolved_queries
    ]
    if any(not len(protected) for protected in protected_faces_by_query):
        empty_ids = [
            all_queries[index]["query_id"]
            for index, protected in enumerate(protected_faces_by_query)
            if not len(protected)
        ]
        raise ValueError(f"queries selected no faces: {empty_ids}")

    query_count = len(all_queries)
    violation_counts = np.zeros(
        (query_count, direction_count),
        dtype=np.int32,
    )
    source_contact_counts = np.zeros_like(violation_counts)
    landing_contact_counts = np.zeros_like(violation_counts)
    feasible = np.zeros((query_count, direction_count), dtype=bool)
    query_face_parts = []
    query_face_offsets = np.zeros(query_count + 1, dtype=np.int64)
    for query_index, protected in enumerate(protected_faces_by_query):
        query_face_parts.append(protected)
        query_face_offsets[query_index + 1] = (
            query_face_offsets[query_index] + len(protected)
        )

    protected_matrix = np.zeros(
        (len(faces), query_count),
        dtype=bool,
    )
    for query_index, protected in enumerate(protected_faces_by_query):
        protected_matrix[protected, query_index] = True
    for direction_index in range(direction_count):
        source_faces = source_parts[direction_index]
        landing_faces = landing_parts[direction_index]
        source_membership = protected_matrix[source_faces]
        landing_membership = (
            protected_matrix[landing_faces[landing_faces >= 0]]
            if len(landing_faces)
            else np.zeros((0, query_count), dtype=bool)
        )
        source_counts = source_membership.sum(axis=0)
        landing_counts = landing_membership.sum(axis=0)
        source_contact_counts[:, direction_index] = source_counts
        landing_contact_counts[:, direction_index] = landing_counts
        if label_mode == "source_only":
            violations = source_counts
        else:
            paired_landing = np.zeros_like(source_membership)
            valid_landing = landing_faces >= 0
            paired_landing[valid_landing] = protected_matrix[
                landing_faces[valid_landing]
            ]
            violations = (source_membership | paired_landing).sum(axis=0)
        violation_counts[:, direction_index] = violations
        feasible[:, direction_index] = violations == 0

    point_face_ids = np.asarray(point_face_indices, dtype=np.int32)
    query_point_counts = np.zeros(query_count, dtype=np.int32)
    query_exact_point_counts = np.zeros(query_count, dtype=np.int32)
    query_fallback_point_counts = np.zeros(query_count, dtype=np.int32)
    query_point_indices = []
    from scipy.spatial import cKDTree

    point_tree = cKDTree(points)
    for query_index, selected_faces in enumerate(
        protected_faces_by_query
    ):
        exact_indices = np.flatnonzero(
            np.isin(point_face_ids, selected_faces)
        ).astype(np.int64)
        target_count = min(
            len(points),
            max(int(minimum_query_points), len(exact_indices)),
        )
        selected_indices = set(int(index) for index in exact_indices)
        if selected_faces.size and len(selected_indices) < target_count:
            target_points = np.asarray(
                vertices[faces[selected_faces]].reshape(-1, 3),
                dtype=np.float64,
            )
            if len(target_points):
                _, nearest = point_tree.query(
                    target_points,
                    k=min(target_count, len(points)),
                )
                nearest = np.asarray(nearest, dtype=np.int64)
                if nearest.ndim == 1:
                    selected_indices.update(int(index) for index in nearest)
                else:
                    for row in nearest:
                        selected_indices.update(int(index) for index in row)
            if len(selected_indices) < target_count:
                centers = np.asarray(
                    vertices[faces[selected_faces]].mean(axis=1),
                    dtype=np.float64,
                )
                _, nearest = point_tree.query(
                    centers,
                    k=min(target_count, len(points)),
                )
                selected_indices.update(int(index) for index in np.ravel(nearest))
        point_indices = np.asarray(
            sorted(selected_indices),
            dtype=np.int32,
        )
        query_point_indices.append(point_indices)
        query_point_counts[query_index] = len(point_indices)
        query_exact_point_counts[query_index] = len(exact_indices)
        query_fallback_point_counts[query_index] = max(
            len(point_indices) - len(exact_indices),
            0,
        )

    source_face_indices = (
        np.concatenate(source_parts)
        if source_parts
        else np.empty(0, dtype=np.int64)
    )
    landing_face_indices = (
        np.concatenate(landing_parts)
        if landing_parts
        else np.empty(0, dtype=np.int64)
    )
    query_face_indices = np.concatenate(query_face_parts)
    payload = {
        "directions": directions,
        "projected_area_mm2": areas,
        "points": points,
        "normals": normals,
        "source_face_offsets": source_offsets.astype(np.int64),
        "source_face_indices": source_face_indices.astype(np.int32),
        "landing_face_offsets": landing_offsets.astype(np.int64),
        "landing_face_indices": landing_face_indices.astype(np.int32),
        "point_face_indices": point_face_ids,
        "query_ids": np.asarray(
            [str(query["query_id"]) for query in all_queries],
            dtype="U128",
        ),
        "query_face_offsets": query_face_offsets.astype(np.int64),
        "query_face_indices": query_face_indices.astype(np.int32),
        "query_point_offsets": np.concatenate([
            np.zeros(1, dtype=np.int64),
            np.cumsum(query_point_counts, dtype=np.int64),
        ]),
        "query_point_indices": (
            np.concatenate(query_point_indices).astype(np.int32)
            if query_point_indices
            else np.empty(0, dtype=np.int32)
        ),
        "query_exact_point_counts": query_exact_point_counts,
        "query_fallback_point_counts": query_fallback_point_counts,
        "violation_counts": violation_counts,
        "source_contact_counts": source_contact_counts,
        "landing_contact_counts": landing_contact_counts,
        "feasible": feasible,
    }
    metadata = {
        "schema_version": 1,
        "label_mode": label_mode,
        "label_file": str(label_file.resolve()),
        "mesh_path": str(mesh_path.resolve()),
        "query_count": query_count,
        "direction_count": direction_count,
        "point_count": len(points),
        "minimum_query_points": minimum_query_points,
        "query_exact_point_counts": query_exact_point_counts.tolist(),
        "query_fallback_point_counts": (
            query_fallback_point_counts.tolist()
        ),
        "face_count": len(faces),
        "maximum_point_to_mesh_distance_mm": maximum_surface_distance,
        "supported_query_semantics": (
            "No support source on selected faces."
            if label_mode == "source_only"
            else (
                "No support source on selected faces and no support column "
                "landing on selected faces."
            )
        ),
        "unsupported_query_semantics": (
            "Protected volume traversal is not included. Landing-face checks "
            "are disabled in source_only mode."
            if label_mode == "source_only"
            else (
                "Protected volume traversal is not included in this label "
                "version."
            )
        ),
        "queries": [
            summarize_query_metadata(query) for query in all_queries
        ],
        "resolved_queries": [
            summarize_resolved_query_metadata(resolved)
            for resolved in resolved_queries
        ],
        "automatic_query_generation": {
            "include_feature_queries": bool(include_feature_queries),
            "include_support_region_queries": bool(
                include_support_region_queries
            ),
            "include_all_support_source_query": bool(
                include_all_support_source_query
            ),
            "max_feature_queries": int(max_feature_queries),
            "max_support_queries": int(max_support_queries),
        },
        "feasible_counts": feasible.sum(axis=1).astype(int).tolist(),
    }
    return payload, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-file", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--queries", type=Path)
    parser.add_argument(
        "--include-feature-queries",
        action="store_true",
        help="add one query for each recognized internal cylinder/channel",
    )
    parser.add_argument(
        "--include-support-region-queries",
        action="store_true",
        help="add source/landing face queries from the minimum-area direction",
    )
    parser.add_argument(
        "--include-all-support-source-query",
        action="store_true",
        help=(
            "add one query protecting every face used as a support source "
            "in any sampled direction"
        ),
    )
    parser.add_argument("--max-feature-queries", type=int, default=8)
    parser.add_argument("--max-support-queries", type=int, default=2)
    parser.add_argument("--material", choices=["316L", "AlSi10Mg", "TC4"], default="AlSi10Mg")
    parser.add_argument("--mode", choices=["standard", "am_build"], default="standard")
    parser.add_argument("--rules", type=Path, default=Path("configs/support_rules_v0.json"))
    parser.add_argument("--lift-mm", type=float, default=4.0)
    parser.add_argument("--sample-spacing-mm", type=float, default=2.0)
    parser.add_argument("--max-samples", type=int, default=250_000)
    parser.add_argument("--support-radius-mm", type=float, default=0.4)
    parser.add_argument("--minimum-query-points", type=int, default=16)
    parser.add_argument("--direction-limit", type=int)
    parser.add_argument(
        "--label-mode",
        choices=["support_contact", "source_only"],
        default="support_contact",
        help=(
            "support_contact runs source and landing rays; source_only skips "
            "rays for fast query iterations"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    limits = process_config(rules, args.material, args.mode)
    if (
        args.queries is None
        and not args.include_feature_queries
        and not args.include_support_region_queries
        and not args.include_all_support_source_query
    ):
        parser.error(
            "provide --queries or enable automatic feature/support queries"
        )
    if args.max_feature_queries < 0 or args.max_support_queries < 0:
        parser.error("automatic query limits must be nonnegative")
    if args.direction_limit is not None and args.direction_limit < 1:
        parser.error("direction-limit must be positive")
    queries = load_query_specs(args.queries) if args.queries else []
    payload, metadata = build_query_support_labels(
        args.label_file,
        args.mesh,
        queries,
        limits,
        lift_mm=args.lift_mm,
        sample_spacing_mm=args.sample_spacing_mm,
        max_samples=args.max_samples,
        support_radius_mm=args.support_radius_mm,
        minimum_query_points=args.minimum_query_points,
        include_feature_queries=args.include_feature_queries,
        include_support_region_queries=(
            args.include_support_region_queries
        ),
        include_all_support_source_query=(
            args.include_all_support_source_query
        ),
        max_feature_queries=args.max_feature_queries,
        max_support_queries=args.max_support_queries,
        direction_limit=args.direction_limit,
        label_mode=args.label_mode,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output.resolve()),
        "query_count": metadata["query_count"],
        "direction_count": metadata["direction_count"],
        "feasible_counts": metadata["feasible_counts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
