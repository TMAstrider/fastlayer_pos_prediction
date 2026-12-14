#!/usr/bin/env python3
"""Build the layered-area query-conditioned label dataset in batch.

Parts are processed in parallel; each part runs single-process and uses the
native layered rasterizer. Output layout matches the sampling-count dataset
so training scripts can switch by changing the label directory.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from tools.build_layered_query_labels import build_layered_query_labels
    from tools.generate_simplified_supports import process_config
except ModuleNotFoundError:
    from build_layered_query_labels import build_layered_query_labels
    from generate_simplified_supports import process_config

DEFAULT_MANIFEST = Path(
    "labels/query_support_fast_source_only_932_100_ptv3_8192/manifest.json"
)
DEFAULT_OUTPUT = Path("labels/layered_query_support_932_100_v1_256")
SPLIT_DIRS = {"fit": "fit", "dev": "dev", "test": "test"}


def record_split(record: dict[str, Any]) -> str:
    """Infer fit/dev/test from the source label path, falling back to split."""
    parent = Path(record["label_file"]).parent.name
    if parent in SPLIT_DIRS:
        return parent
    raw = str(record.get("split", "fit"))
    return {"train": "fit", "validation": "dev"}.get(raw, raw)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def process_record(
    record: dict[str, Any],
    arguments: argparse.Namespace,
    limits: dict[str, float],
) -> dict[str, Any]:
    started = time.monotonic()
    label_path = (
        arguments.output_dir
        / record_split(record)
        / f"{record['job_id']}.npz"
    )
    metadata_path = label_path.with_suffix(".json")
    if label_path.exists() and metadata_path.exists() and not arguments.force:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["reused"] = True
        return metadata
    label_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_label = label_path.with_name(label_path.name + ".tmp")
    try:
        payload, metadata = build_layered_query_labels(
            Path(record["label_file"]),
            Path(record["mesh_path"]),
            [],
            limits,
            minimum_query_points=arguments.minimum_query_points,
            include_feature_queries=arguments.include_feature_queries,
            include_support_region_queries=(
                arguments.include_support_region_queries
            ),
            include_all_support_source_query=(
                arguments.include_all_support_source_query
            ),
            max_feature_queries=arguments.max_feature_queries,
            max_support_queries=arguments.max_support_queries,
            direction_limit=arguments.direction_limit,
            resample_point_count=arguments.resample_point_count,
            resample_seed=record.get("resample_seed", 0),
            projection_grid_mm=arguments.projection_grid_mm,
            layer_gap_mm=arguments.layer_gap_mm,
            workers=1,
        )
        with temporary_label.open("wb") as handle:
            np.savez_compressed(handle, **payload)
        os.replace(temporary_label, label_path)
        metadata.update({
            "job_id": str(record["job_id"]),
            "split": record_split(record),
            "source_project": record.get("source_project"),
            "mesh_hash_sha256": record.get("mesh_hash_sha256"),
            "triangle_count": record.get("triangle_count"),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "reused": False,
        })
        write_json_atomic(metadata_path, metadata)
        return metadata
    finally:
        if temporary_label.exists():
            temporary_label.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--area-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--material", choices=["316L", "AlSi10Mg", "TC4"], default="AlSi10Mg")
    parser.add_argument("--mode", choices=["standard", "am_build"], default="standard")
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--workers", type=int, default=44)
    parser.add_argument("--job-id", action="append", default=[])
    parser.add_argument(
        "--split", choices=["train", "validation", "dev", "test", "fit"]
    )
    parser.add_argument("--direction-limit", type=int)
    parser.add_argument("--include-feature-queries", action="store_true")
    parser.add_argument("--include-support-region-queries", action="store_true")
    parser.add_argument("--include-all-support-source-query", action="store_true")
    parser.add_argument("--max-feature-queries", type=int, default=8)
    parser.add_argument("--max-support-queries", type=int, default=2)
    parser.add_argument("--minimum-query-points", type=int, default=16)
    parser.add_argument("--resample-point-count", type=int, default=8192)
    parser.add_argument("--projection-grid-mm", type=float, default=0.5)
    parser.add_argument("--layer-gap-mm", type=float, default=0.5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest_path = (args.root / args.area_manifest).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"{manifest_path} has no records")
    if args.job_id:
        records = [r for r in records if r["job_id"] in set(args.job_id)]
    if args.split:
        wanted = {"train": "fit", "validation": "dev"}.get(args.split, args.split)
        records = [r for r in records if record_split(r) == wanted]

    rules_path = (
        args.root / (args.rules or Path("configs/support_rules_v0.json"))
    ).resolve()
    limits = process_config(
        json.loads(rules_path.read_text(encoding="utf-8")),
        args.material,
        args.mode,
    )
    output_dir = (args.root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    completed: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers
    ) as executor:
        futures = {
            executor.submit(process_record, record, args, limits): record
            for record in records
        }
        for finished, future in enumerate(
            concurrent.futures.as_completed(futures), start=1
        ):
            record = futures[future]
            try:
                completed.append(future.result())
            except Exception as error:  # noqa: BLE001 - keep batching
                failures.append({
                    "job_id": record["job_id"],
                    "error": f"{type(error).__name__}: {error}",
                })
                print(f"[FAIL] {record['job_id']}: {error}", flush=True)
            if finished % 20 == 0 or finished == len(records):
                print(
                    f"[{finished}/{len(records)}] ok={len(completed)} "
                    f"fail={len(failures)} "
                    f"elapsed={time.monotonic() - started:.0f}s",
                    flush=True,
                )

    elapsed = time.monotonic() - started
    manifest = {
        "schema_version": 2,
        "label_mode": "layered_area",
        "source_manifest": str(manifest_path),
        "records": sorted(completed, key=lambda item: item["job_id"]),
        "failures": failures,
        "worker_count": args.workers,
        "projection_grid_mm": args.projection_grid_mm,
        "layer_gap_mm": args.layer_gap_mm,
        "resample_point_count": args.resample_point_count,
        "elapsed_seconds": round(elapsed, 1),
    }
    write_json_atomic(output_dir / "manifest.json", manifest)
    print(json.dumps({
        "output_dir": str(output_dir),
        "completed": len(completed),
        "failures": len(failures),
        "elapsed_seconds": round(elapsed, 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
