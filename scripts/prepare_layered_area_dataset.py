#!/usr/bin/env python3
"""Add legacy arrays and split.json so the area trainer can read layered labels.

The layered dataset stores ``layered_area_mm2`` and ``union_area_mm2``. The
established area trainer expects ``projected_area_mm2``, ``score`` and
``retained_surface_mm2`` plus a ``split.json`` with train/validation records.
This script writes those without touching the layered geometry.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from tools.support_area_scoring import normalise_projected_areas
except ModuleNotFoundError:
    from support_area_scoring import normalise_projected_areas


def process(path: Path) -> dict:
    with np.load(path) as data:
        payload = {key: np.asarray(data[key]) for key in data.files}
    layered = payload["layered_area_mm2"].astype(np.float32)
    payload["projected_area_mm2"] = layered
    if "score" not in payload:
        payload["score"] = normalise_projected_areas(layered)[0].astype(np.float32)
    if "retained_surface_mm2" not in payload:
        # The union area is the closest available proxy for retained surface;
        # it is only used for reporting in the area trainer.
        payload["retained_surface_mm2"] = payload["union_area_mm2"].astype(np.float32)
    if "candidate_face_count" not in payload:
        payload["candidate_face_count"] = np.zeros(len(layered), dtype=np.int32)
    if "small_hole_exemptions" not in payload:
        payload["small_hole_exemptions"] = np.zeros(len(layered), dtype=np.int16)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(temporary, path)
    return {
        "index": 0,
        "job_id": path.stem,
        "mesh_path": "",
        "label_file": str(path.resolve()),
        "direction_count": int(len(layered)),
        "minimum_area_mm2": float(layered.min()),
        "maximum_area_mm2": float(layered.max()),
        "median_area_mm2": float(np.median(layered)),
    }


def process_with_metadata(payload: tuple[Path, str]) -> dict:
    path, split = payload
    record = process(path)
    record["split"] = split
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    source = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    metadata_by_job = {r["job_id"]: r for r in source["records"]}
    train_records, validation_records = [], []
    jobs = []
    for split in ("fit", "test"):
        for path in sorted((args.dataset_dir / split).glob("*.npz")):
            jobs.append((path, split))
    print(f"processing {len(jobs)} label files", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(process_with_metadata, jobs, chunksize=8))
    for record in records:
        split = record["split"]
        target = train_records if split == "fit" else validation_records
        meta = metadata_by_job.get(record["job_id"], {})
        record.update({
            "mesh_path": meta.get("mesh_path", ""),
            "mesh_hash_sha256": meta.get("mesh_hash_sha256", ""),
            "source_project": meta.get("source_project", ""),
            "source_part_id": meta.get("source_part_id", ""),
            "source_part_name": meta.get("source_part_name", ""),
            "source_record_id": meta.get("source_record_id", ""),
            "shape_group_id": meta.get("shape_group_id", ""),
            "triangle_count": meta.get("triangle_count", 0),
            "pointcloud_path": meta.get("pointcloud_path", ""),
            "split": split,
        })
        record["index"] = len(target)
        target.append(record)
    split = {
        "method": "layered_area_manifest",
        "seed": 30,
        "validation_fraction": 0.1,
        "validation_count": len(validation_records),
        "requested_validation_count": len(validation_records),
        "train_part_indices": [r["index"] for r in train_records],
        "validation_part_indices": [r["index"] for r in validation_records],
        "train_records": train_records,
        "validation_records": validation_records,
        "source_split": {"fit": len(train_records), "test": len(validation_records)},
        "limitation": (
            "retained_surface_mm2 is proxied by union_area_mm2; it is only "
            "used for reporting."
        ),
    }
    output = args.dataset_dir / "split.json"
    output.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "split": str(output),
        "train": len(train_records),
        "validation": len(validation_records),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
