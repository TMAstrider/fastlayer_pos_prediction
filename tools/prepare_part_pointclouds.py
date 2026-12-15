"""Sample point clouds and candidate directions for a manifest of meshes.

Reads the manifest written by tools/export_unique_parts.py (one npz with
vertices/faces per unique part) and writes, per part, an npz containing:
  points   (N, 3) float32, area-weighted surface samples
  normals  (N, 3) float32, triangle normals of the sampled faces
  directions (256, 3) float32, fibonacci sphere
  point_face_indices (N,) int32, sampled face index per point
This is the input format expected by tools/build_layered_query_labels.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def fibonacci_directions(count: int) -> np.ndarray:
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    index = np.arange(count, dtype=np.float64)
    z = 1.0 - 2.0 * (index + 0.5) / count
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = golden_angle * index
    return np.stack(
        [radius * np.cos(theta), radius * np.sin(theta), z], axis=1
    ).astype(np.float32)


def sample_one(record: dict, point_count: int, seed: int, out_dir: Path) -> dict:
    started = time.monotonic()
    part_id = record["part_id"]
    out_path = out_dir / f"{part_id}.npz"
    if out_path.exists():
        return {"part_id": part_id, "reused": True, "seconds": 0.0}
    try:
        with np.load(record["mesh_file"]) as data:
            vertices = np.asarray(data["vertices"], dtype=np.float64)
            faces = np.asarray(data["faces"], dtype=np.int64)
        if not len(faces):
            raise ValueError("mesh has no triangles")
        triangles = vertices[faces]
        cross = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        doubled = np.linalg.norm(cross, axis=1)
        valid = np.isfinite(doubled) & (doubled > 1e-14)
        if not valid.any():
            raise ValueError("mesh has no nondegenerate triangles")
        face_ids = np.flatnonzero(valid)
        weights = doubled[valid] / doubled[valid].sum()
        rng = np.random.default_rng(seed)
        sampled = rng.choice(face_ids, size=point_count, replace=True, p=weights)
        selected = triangles[sampled]
        uv = rng.random((point_count, 2))
        reflected = uv.sum(axis=1) > 1.0
        uv[reflected] = 1.0 - uv[reflected]
        points = (
            selected[:, 0]
            + uv[:, :1] * (selected[:, 1] - selected[:, 0])
            + uv[:, 1:] * (selected[:, 2] - selected[:, 0])
        )
        normals = cross[sampled] / doubled[sampled, None]
        directions = fibonacci_directions(256)
        tmp = out_path.with_suffix(".tmp")
        with tmp.open("wb") as handle:
            np.savez_compressed(
                handle,
                points=points.astype(np.float32),
                normals=normals.astype(np.float32),
                directions=directions,
                point_face_indices=sampled.astype(np.int32),
            )
        os.replace(tmp, out_path)
        return {
            "part_id": part_id,
            "reused": False,
            "seconds": round(time.monotonic() - started, 3),
            "surface_area_mm2": float(doubled.sum() * 0.5),
        }
    except Exception as error:  # noqa: BLE001
        return {"part_id": part_id, "error": str(error)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--point-count", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--max-faces", type=int, default=2_000_000)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = [
        r for r in manifest["records"] if r["face_count"] <= args.max_faces
    ]
    if args.limit:
        records = records[: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"preparing {len(records)} parts "
        f"(skipped {len(manifest['records']) - len(records)} over "
        f"{args.max_faces} faces)",
        flush=True,
    )

    started = time.monotonic()
    failures = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                sample_one, r, args.point_count, args.seed, args.output_dir
            ): r["part_id"]
            for r in records
        }
        for future in as_completed(futures):
            result = future.result()
            done += 1
            if "error" in result:
                failures.append(result)
            if done % 200 == 0:
                elapsed = time.monotonic() - started
                print(
                    f"  {done}/{len(records)}  {elapsed:.0f}s  "
                    f"({done / elapsed:.1f}/s)",
                    flush=True,
                )
    summary = {
        "parts": len(records),
        "failures": len(failures),
        "point_count": args.point_count,
        "seconds": round(time.monotonic() - started, 1),
        "failure_examples": failures[:20],
    }
    (args.output_dir / "prepare_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

