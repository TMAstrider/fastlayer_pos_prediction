#!/usr/bin/env python3
"""Build layered-area and continuous violation-area labels for one part.

Replaces the sampling-count query labels of ``build_query_support_labels.py``
with rasterized areas on the same grid as the support projection:

* ``layered_area_mm2``  - sum over cells of (support layers x cell area)
* ``protected_area_mm2`` - same, restricted to layers touching protected faces

Both come from one rasterization pass per direction, so the extra cost of the
query labels is negligible. Directions are sharded across worker processes.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

try:
    from tools.build_query_support_labels import (
        append_unique_queries,
        automatic_query_specs,
        load_query_specs,
        map_points_to_faces,
        resolve_support_query,
        source_only_source_faces_by_direction,
        summarize_query_metadata,
        summarize_resolved_query_metadata,
    )
    from tools.generate_simplified_supports import (
        process_config,
        read_mesh,
        triangle_geometry,
    )
    from tools.recognize_part_features import recognize_features
    from tools.layered_support_projection import (
        evaluate_layered_support_projection,
    )
except ModuleNotFoundError:
    from build_query_support_labels import (
        append_unique_queries,
        automatic_query_specs,
        load_query_specs,
        map_points_to_faces,
        resolve_support_query,
        source_only_source_faces_by_direction,
        summarize_query_metadata,
        summarize_resolved_query_metadata,
    )
    from generate_simplified_supports import (
        process_config,
        read_mesh,
        triangle_geometry,
    )
    from recognize_part_features import recognize_features
    from layered_support_projection import evaluate_layered_support_projection


def _direction_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Score a chunk of directions for one part."""
    job = payload["job"]
    vertices, faces = read_mesh(Path(job["mesh_path"]))
    recognized = recognize_features(
        vertices,
        faces,
        build_up=np.array([0.0, 0.0, 1.0]),
        small_hole_diameter_mm=payload["limits"][
            "horizontal_hole_diameter_threshold_mm"
        ],
    )
    limits = payload["limits"]
    protected_by_query = payload["protected_by_query"]
    query_count = len(protected_by_query)
    indices = payload["indices"]
    directions = payload["directions"]
    grid_mm = payload["projection_grid_mm"]
    gap_mm = payload["layer_gap_mm"]

    layered = np.empty(len(indices), dtype=np.float64)
    union = np.empty(len(indices), dtype=np.float64)
    protected = np.empty((query_count, len(indices)), dtype=np.float64)
    for local, direction_index in enumerate(indices):
        direction = np.asarray(directions[direction_index], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        base = evaluate_layered_support_projection(
            vertices,
            faces,
            limits,
            up=direction,
            recognized_features=recognized,
            protected_face_index_groups=protected_by_query,
            projection_grid_mm=grid_mm,
            layer_gap_mm=gap_mm,
        )
        report = base["report"]["projection"]
        layered[local] = report["layered_area_mm2"]
        union[local] = report["union_area_mm2"]
        protected[:, local] = base["protected_areas"]
    return {
        "indices": indices,
        "layered_area_mm2": layered,
        "union_area_mm2": union,
        "protected_area_mm2": protected,
    }


def build_layered_query_labels(
    label_file: Path,
    mesh_path: Path,
    queries: list[dict[str, Any]],
    limits: dict[str, float],
    minimum_query_points: int = 16,
    include_feature_queries: bool = False,
    include_support_region_queries: bool = False,
    include_all_support_source_query: bool = False,
    max_feature_queries: int = 8,
    max_support_queries: int = 2,
    direction_limit: int | None = None,
    resample_point_count: int | None = None,
    resample_seed: int = 0,
    projection_grid_mm: float = 0.5,
    layer_gap_mm: float = 0.5,
    workers: int = 32,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build labels for one part."""
    if minimum_query_points < 1 or max_feature_queries < 0 or max_support_queries < 0:
        raise ValueError("query point count and query limits must be positive")
    with np.load(label_file) as data:
        required = {"directions", "points", "normals"}
        if not required.issubset(data.files):
            missing = sorted(required - set(data.files))
            raise ValueError(f"label file is missing arrays: {missing}")
        directions = np.asarray(data["directions"], dtype=np.float32)
        points = np.asarray(data["points"], dtype=np.float32)
        normals = np.asarray(data["normals"], dtype=np.float32)
    if direction_limit is not None:
        if direction_limit < 1:
            raise ValueError("direction limit must be positive")
        directions = directions[:direction_limit]
    if directions.ndim != 2 or directions.shape[1] != 3 or points.shape != normals.shape:
        raise ValueError("label file contains inconsistent arrays")

    vertices, faces = read_mesh(mesh_path)
    _, mesh_normals, mesh_areas = triangle_geometry(vertices, faces)
    if resample_point_count is None:
        point_face_indices, maximum_surface_distance = map_points_to_faces(
            vertices, faces, points
        )
    else:
        if resample_point_count < 1 or mesh_areas.sum() <= 0:
            raise ValueError("resampling requires positive point count and mesh area")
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
    # Source faces are needed only to synthesize the support-region queries;
    # the violation labels themselves are rasterized per query.
    source_parts = source_only_source_faces_by_direction(
        directions,
        mesh_normals,
        mesh_areas,
        recognized,
        limits,
    )

    all_queries = [{**query, "query_id": str(query["query_id"])} for query in queries]
    append_unique_queries(
        all_queries,
        automatic_query_specs(
            recognized,
            np.zeros(len(directions), dtype=np.float32),
            source_parts,
            [np.empty(0, dtype=np.int64) for _ in source_parts],
            include_feature_queries,
            include_support_region_queries,
            include_all_support_source_query,
            max_feature_queries,
            max_support_queries,
        ),
    )
    if not all_queries:
        raise ValueError("no queries were supplied or generated")
    resolved_queries = [
        resolve_support_query(recognized, query, len(faces))
        for query in all_queries
    ]
    protected_faces_by_query = [
        np.asarray(resolved["no_support_face_indices"], dtype=np.int64)
        for resolved in resolved_queries
    ]
    query_surface_area_mm2 = np.asarray(
        [
            float(mesh_areas[selected_faces].sum())
            for selected_faces in protected_faces_by_query
        ],
        dtype=np.float64,
    )
    query_tolerance_mm2 = np.maximum(1.0, 0.01 * query_surface_area_mm2)

    index_chunks = [
        chunk.astype(np.int64)
        for chunk in np.array_split(
            np.arange(len(directions), dtype=np.int64),
            min(workers, len(directions)),
        )
        if len(chunk)
    ]
    shard_payload = {
        "job": {"mesh_path": str(mesh_path)},
        "directions": directions.astype(np.float64),
        "limits": limits,
        "protected_by_query": protected_faces_by_query,
        "projection_grid_mm": projection_grid_mm,
        "layer_gap_mm": layer_gap_mm,
    }
    started = time.monotonic()
    if len(index_chunks) == 1:
        shards = [_direction_shard({**shard_payload, "indices": index_chunks[0]})]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=len(index_chunks)
        ) as executor:
            futures = [
                executor.submit(
                    _direction_shard, {**shard_payload, "indices": chunk}
                )
                for chunk in index_chunks
            ]
            shards = [future.result() for future in futures]
    shards.sort(key=lambda shard: int(shard["indices"][0]))
    indices = np.concatenate([shard["indices"] for shard in shards])
    if not np.array_equal(indices, np.arange(len(directions))):
        raise RuntimeError("direction shards overlap or miss candidates")

    layered_area = np.concatenate([s["layered_area_mm2"] for s in shards])
    union_area = np.concatenate([s["union_area_mm2"] for s in shards])
    protected_area = np.concatenate(
        [s["protected_area_mm2"] for s in shards], axis=1
    )

    # Query point masks, same construction as the sampling-count labels.
    from scipy.spatial import cKDTree

    query_count = len(all_queries)
    query_point_counts = np.zeros(query_count, dtype=np.int32)
    query_exact_point_counts = np.zeros(query_count, dtype=np.int32)
    query_face_offsets = np.zeros(query_count + 1, dtype=np.int64)
    query_face_parts = []
    query_point_indices = []
    point_tree = cKDTree(points)
    point_face_ids = np.asarray(point_face_indices, dtype=np.int32)
    for query_index, selected_faces in enumerate(protected_faces_by_query):
        query_face_parts.append(selected_faces)
        query_face_offsets[query_index + 1] = (
            query_face_offsets[query_index] + len(selected_faces)
        )
        exact_indices = np.flatnonzero(
            np.isin(point_face_ids, selected_faces)
        ).astype(np.int64)
        target_count = min(
            len(points), max(int(minimum_query_points), len(exact_indices))
        )
        selected_indices = set(int(index) for index in exact_indices)
        if selected_faces.size and len(selected_indices) < target_count:
            centers = np.asarray(
                vertices[faces[selected_faces]].mean(axis=1), dtype=np.float64
            )
            _, nearest = point_tree.query(
                centers, k=min(target_count, len(points))
            )
            selected_indices.update(int(index) for index in np.ravel(nearest))
        point_indices = np.asarray(sorted(selected_indices), dtype=np.int32)
        query_point_indices.append(point_indices)
        query_point_counts[query_index] = len(point_indices)
        query_exact_point_counts[query_index] = len(exact_indices)

    feasible = protected_area <= query_tolerance_mm2[:, None]
    payload = {
        "directions": directions,
        "points": points,
        "normals": normals,
        "point_face_indices": point_face_ids,
        "layered_area_mm2": layered_area.astype(np.float32),
        "union_area_mm2": union_area.astype(np.float32),
        "protected_area_mm2": protected_area.astype(np.float32),
        "query_surface_area_mm2": query_surface_area_mm2.astype(np.float32),
        "query_tolerance_mm2": query_tolerance_mm2.astype(np.float32),
        "query_ids": np.asarray(
            [str(query["query_id"]) for query in all_queries], dtype="U128"
        ),
        "query_face_offsets": query_face_offsets.astype(np.int64),
        "query_face_indices": np.concatenate(query_face_parts).astype(np.int32),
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
        "feasible": feasible,
    }
    metadata = {
        "schema_version": 2,
        "label_mode": "layered_area",
        "label_file": str(label_file.resolve()),
        "mesh_path": str(mesh_path.resolve()),
        "query_count": query_count,
        "direction_count": len(directions),
        "point_count": len(points),
        "face_count": len(faces),
        "projection_grid_mm": projection_grid_mm,
        "layer_gap_mm": layer_gap_mm,
        "queries": [summarize_query_metadata(query) for query in all_queries],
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
        "query_surface_area_mm2": query_surface_area_mm2.tolist(),
        "query_tolerance_mm2": query_tolerance_mm2.tolist(),
        "elapsed_seconds": time.monotonic() - started,
    }
    return payload, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-file", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--include-feature-queries", action="store_true")
    parser.add_argument("--include-support-region-queries", action="store_true")
    parser.add_argument("--include-all-support-source-query", action="store_true")
    parser.add_argument("--max-feature-queries", type=int, default=8)
    parser.add_argument("--max-support-queries", type=int, default=2)
    parser.add_argument("--material", choices=["316L", "AlSi10Mg", "TC4"], default="AlSi10Mg")
    parser.add_argument("--mode", choices=["standard", "am_build"], default="standard")
    parser.add_argument("--rules", type=Path, default=Path("configs/support_rules_v0.json"))
    parser.add_argument("--minimum-query-points", type=int, default=16)
    parser.add_argument("--direction-limit", type=int)
    parser.add_argument("--resample-point-count", type=int)
    parser.add_argument("--resample-seed", type=int, default=0)
    parser.add_argument("--projection-grid-mm", type=float, default=0.5)
    parser.add_argument("--layer-gap-mm", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=32)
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
        parser.error("provide --queries or enable automatic queries")
    queries = load_query_specs(args.queries) if args.queries else []
    payload, metadata = build_layered_query_labels(
        args.label_file,
        args.mesh,
        queries,
        limits,
        minimum_query_points=args.minimum_query_points,
        include_feature_queries=args.include_feature_queries,
        include_support_region_queries=args.include_support_region_queries,
        include_all_support_source_query=args.include_all_support_source_query,
        max_feature_queries=args.max_feature_queries,
        max_support_queries=args.max_support_queries,
        direction_limit=args.direction_limit,
        resample_point_count=args.resample_point_count,
        resample_seed=args.resample_seed,
        projection_grid_mm=args.projection_grid_mm,
        layer_gap_mm=args.layer_gap_mm,
        workers=args.workers,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "output": str(args.output),
        "queries": metadata["query_count"],
        "elapsed_seconds": round(metadata["elapsed_seconds"], 2),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
