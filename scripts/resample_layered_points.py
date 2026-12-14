#!/usr/bin/env python3
"""Resample point clouds in layered query labels to a different point count.

Geometry labels (layered/protected areas) do not depend on the point count, so
only ``points``, ``normals``, ``point_face_indices`` and the query point masks
are rebuilt. Protected faces are stored per query, so masks come directly from
face membership instead of a nearest-neighbour search.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from tools.generate_simplified_supports import read_mesh, triangle_geometry
except ModuleNotFoundError:
    from generate_simplified_supports import read_mesh, triangle_geometry


def resample_one(
    source: Path,
    output: Path,
    mesh_path: Path,
    point_count: int,
    seed: int,
    minimum_query_points: int,
) -> dict:
    with np.load(source) as data:
        payload = {key: np.asarray(data[key]) for key in data.files}
    vertices, faces = read_mesh(mesh_path)
    _, mesh_normals, mesh_areas = triangle_geometry(vertices, faces)
    total_area = float(mesh_areas.sum())
    if total_area <= 0:
        raise ValueError(f"mesh has zero area: {mesh_path}")
    rng = np.random.default_rng(seed)
    face_ids = rng.choice(
        len(faces), size=point_count, p=mesh_areas / total_area
    )
    triangles = vertices[faces[face_ids]]
    a, b = rng.random((2, point_count, 1))
    a = np.sqrt(a)
    points = (
        (1 - a) * triangles[:, 0]
        + a * (1 - b) * triangles[:, 1]
        + a * b * triangles[:, 2]
    ).astype(np.float32)
    normals = mesh_normals[face_ids].astype(np.float32)

    query_offsets = payload["query_face_offsets"].astype(np.int64)
    query_faces = payload["query_face_indices"].astype(np.int64)
    query_count = len(query_offsets) - 1
    point_face_ids = face_ids.astype(np.int32)
    point_indices = []
    counts = np.zeros(query_count, dtype=np.int32)
    exact_counts = np.zeros(query_count, dtype=np.int32)
    for query_index in range(query_count):
        selected_faces = query_faces[
            query_offsets[query_index]:query_offsets[query_index + 1]
        ]
        exact = np.flatnonzero(np.isin(point_face_ids, selected_faces))
        exact_counts[query_index] = len(exact)
        chosen = set(int(index) for index in exact)
        target = min(point_count, max(minimum_query_points, len(exact)))
        if len(chosen) < target:
            # Top up with points closest to the selected face centroids.
            centers = vertices[faces[selected_faces]].mean(axis=1)
            from scipy.spatial import cKDTree

            tree = cKDTree(points)
            _, nearest = tree.query(centers, k=min(target, point_count))
            chosen.update(int(index) for index in np.ravel(nearest))
            while len(chosen) < target:
                extra = int(rng.integers(0, point_count))
                chosen.add(extra)
        indices = np.asarray(sorted(chosen), dtype=np.int32)
        point_indices.append(indices)
        counts[query_index] = len(indices)

    payload["points"] = points
    payload["normals"] = normals
    payload["point_face_indices"] = point_face_ids
    payload["query_point_offsets"] = np.concatenate([
        np.zeros(1, dtype=np.int64),
        np.cumsum(counts, dtype=np.int64),
    ])
    payload["query_point_indices"] = np.concatenate(point_indices).astype(np.int32)
    payload["query_exact_point_counts"] = exact_counts
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(temporary, output)
    return {"point_count": point_count, "query_counts": counts.tolist()}


def _resample_record(
    record: dict,
    output_dir: Path,
    point_count: int,
    minimum_query_points: int,
    force: bool,
) -> dict:
    source = Path(record["label_file"])
    split = source.parent.name
    output = output_dir / split / source.name
    if output.exists() and not force:
        return {"job_id": record["job_id"], "reused": True}
    resample_one(
        source,
        output,
        Path(record["mesh_path"]),
        point_count,
        int(record.get("resample_seed", 0)),
        minimum_query_points,
    )
    return {"job_id": record["job_id"], "reused": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["fit", "dev", "test"], required=True)
    parser.add_argument("--point-count", type=int, default=32768)
    parser.add_argument("--minimum-query-points", type=int, default=16)
    parser.add_argument("--workers", type=int, default=44)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source_split = args.source_dir / args.split
    layered_manifest = json.loads(
        (args.source_dir / "manifest.json").read_text()
    )
    by_job = {r["job_id"]: r for r in layered_manifest["records"]}
    records = []
    for label_path in sorted(source_split.glob("*.npz")):
        record = by_job.get(label_path.stem)
        if record is None:
            raise ValueError(f"no manifest record for {label_path}")
        records.append({**record, "label_file": str(label_path)})
    print(f"{args.split}: {len(records)} parts -> {args.point_count} points")

    import concurrent.futures

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers
    ) as executor:
        results = list(executor.map(
            _resample_record,
            records,
            [args.output_dir] * len(records),
            [args.point_count] * len(records),
            [args.minimum_query_points] * len(records),
            [args.force] * len(records),
        ))
    print(json.dumps({
        "split": args.split,
        "parts": len(results),
        "resampled": sum(1 for item in results if not item["reused"]),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
