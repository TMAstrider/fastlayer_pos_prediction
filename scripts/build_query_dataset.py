#!/usr/bin/env python3
"""Build split-preserving query-conditioned support labels in batch."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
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
    from tools.build_query_support_labels import build_query_support_labels
    from tools.generate_simplified_supports import process_config
except ModuleNotFoundError:
    from build_query_support_labels import build_query_support_labels
    from generate_simplified_supports import process_config


DEFAULT_MANIFEST = Path(
    "labels/projection_support_area_expanded_932_100_v0_256/manifest.json"
)
DEFAULT_OUTPUT = Path("labels/query_support_labels_v1")
COMPACT_LABEL_ARRAYS = {
    "source_face_offsets",
    "source_face_indices",
    "landing_face_offsets",
    "landing_face_indices",
    "point_face_indices",
    "query_face_offsets",
    "query_face_indices",
}


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} has no records")
    required = {"job_id", "mesh_path", "label_file", "split"}
    for index, record in enumerate(records):
        missing = required - set(record)
        if missing:
            raise ValueError(
                f"record {index} in {path} is missing {sorted(missing)}"
            )
        if record["split"] not in {"train", "validation"}:
            raise ValueError(
                f"record {record['job_id']} has unsupported split "
                f"{record['split']!r}"
            )
    return payload


def select_records(
    records: list[dict[str, Any]],
    splits: set[str],
    max_parts_per_split: int | None,
    requested_job_ids: set[str],
    selection_strategy: str = "first",
    max_parts_by_split: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    selected = [
        record for record in records
        if record["split"] in splits
        and (
            not requested_job_ids
            or str(record["job_id"]) in requested_job_ids
        )
    ]
    if requested_job_ids:
        found = {str(record["job_id"]) for record in selected}
        missing = sorted(requested_job_ids - found)
        if missing:
            raise ValueError(f"unknown or filtered job ids: {missing}")
    if selection_strategy not in {"first", "triangle_stratified"}:
        raise ValueError(f"unknown selection strategy {selection_strategy!r}")
    selected.sort(key=lambda record: (record["split"], int(record["index"])))
    max_parts_by_split = max_parts_by_split or {}
    if max_parts_per_split is None and not max_parts_by_split:
        return selected
    limited = []
    for split in ("train", "validation"):
        split_records = [
            record for record in selected
            if record["split"] == split
        ]
        if not split_records:
            continue
        split_limit = max_parts_by_split.get(
            split,
            max_parts_per_split,
        )
        if split_limit is None:
            limited.extend(split_records)
            continue
        if selection_strategy == "triangle_stratified":
            split_records.sort(key=lambda record: (
                int(record.get("triangle_count", 0)),
                str(record["job_id"]),
            ))
            count = min(split_limit, len(split_records))
            positions = np.floor(
                (np.arange(count) + 0.5) * len(split_records) / count
            ).astype(np.int64)
            limited.extend(split_records[index] for index in positions)
        else:
            limited.extend(split_records[:split_limit])
    limited.sort(key=lambda record: (record["split"], int(record["index"])))
    return limited


def output_paths(output_dir: Path, record: dict[str, Any]) -> tuple[Path, Path]:
    stem = str(record["job_id"])
    split_dir = output_dir / str(record["split"])
    return split_dir / f"{stem}.npz", split_dir / f"{stem}.json"


def cached_output(
    record: dict[str, Any],
    output_dir: Path,
    direction_count: int | None,
    expected_metadata: dict[str, Any],
) -> dict[str, Any] | None:
    label_path, metadata_path = output_paths(output_dir, record)
    if not label_path.is_file() or not metadata_path.is_file():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key, expected in expected_metadata.items():
            if metadata.get(key) != expected:
                return None
        with np.load(label_path) as data:
            required = {
                "directions",
                "projected_area_mm2",
                "points",
                "normals",
                "query_ids",
                "violation_counts",
                "feasible",
            }
            if expected_metadata.get("persist_support_faces", True):
                required.add("landing_face_offsets")
            if not required.issubset(data.files):
                return None
            current_directions = int(len(data["directions"]))
            if (
                direction_count is not None
                and current_directions != direction_count
            ):
                return None
            if len(data["query_ids"]) != len(data["feasible"]):
                return None
    except Exception:
        return None
    return {
        **metadata,
        "reused": True,
        "triangle_count": record.get("triangle_count"),
        "label_file": str(label_path.resolve()),
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def partition_validation_records(
    records: list[dict[str, Any]],
    dev_count: int,
    test_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split validation parts into size-balanced deterministic partitions."""
    if dev_count < 1 or test_count < 1:
        raise ValueError("development and test counts must be positive")
    expected = dev_count + test_count
    if len(records) != expected:
        raise ValueError(
            f"expected {expected} validation records, found {len(records)}"
        )
    ordered = sorted(
        records,
        key=lambda record: (
            int(record.get("triangle_count", 0)),
            str(record["job_id"]),
        ),
        reverse=True,
    )
    partitions: dict[str, list[dict[str, Any]]] = {
        "dev": [],
        "test": [],
    }
    desired = {"dev": dev_count, "test": test_count}
    for record in ordered:
        name = min(
            ("test", "dev"),
            key=lambda value: (
                len(partitions[value]) / desired[value],
                value != "test",
            ),
        )
        partitions[name].append(record)
    for name in ("dev", "test"):
        partitions[name].sort(
            key=lambda record: str(record["job_id"])
        )
    return partitions["dev"], partitions["test"]


def write_validation_partitions(
    output_dir: Path,
    records: list[dict[str, Any]],
    dev_count: int,
    test_count: int,
) -> None:
    """Create dev/test label views from the validation partition."""
    validation = [
        record for record in records
        if record["split"] == "validation"
    ]
    partitions = dict(zip(
        ("dev", "test"),
        partition_validation_records(
            validation,
            dev_count,
            test_count,
        ),
    ))
    for name, partition_records in partitions.items():
        target_dir = output_dir / name
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True)
        for record in partition_records:
            source_npz = output_dir / "validation" / (
                f"{record['job_id']}.npz"
            )
            source_json = source_npz.with_suffix(".json")
            target_npz = target_dir / source_npz.name
            try:
                os.link(source_npz, target_npz)
            except OSError:
                shutil.copy2(source_npz, target_npz)
            shutil.copy2(source_json, target_npz.with_suffix(".json"))
        write_json_atomic(
            output_dir / f"{name}_split.json",
            {
                "split": name,
                "part_count": len(partition_records),
                "query_count": sum(
                    int(record["query_count"])
                    for record in partition_records
                ),
                "selection": (
                    "size-balanced deterministic partition of validation"
                ),
                "records": partition_records,
            },
        )


def worker(payload: dict[str, Any]) -> dict[str, Any]:
    record = payload["record"]
    output_dir = Path(payload["output_dir"])
    label_path, metadata_path = output_paths(output_dir, record)
    started = time.monotonic()
    temporary_label = label_path.with_suffix(".npz.tmp.npz")
    label_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        arrays, metadata = build_query_support_labels(
            Path(record["label_file"]),
            Path(record["mesh_path"]),
            [],
            payload["limits"],
            lift_mm=payload["lift_mm"],
            sample_spacing_mm=payload["sample_spacing_mm"],
            max_samples=payload["max_samples"],
            support_radius_mm=payload["support_radius_mm"],
            minimum_query_points=payload["minimum_query_points"],
            include_feature_queries=payload["include_feature_queries"],
            include_support_region_queries=payload[
                "include_support_region_queries"
            ],
            include_all_support_source_query=payload[
                "include_all_support_source_query"
            ],
            max_feature_queries=payload["max_feature_queries"],
            max_support_queries=payload["max_support_queries"],
            direction_limit=payload["direction_limit"],
            label_mode=payload["label_mode"],
        )
        persistent_support_faces = bool(
            payload["persist_support_faces"]
        )
        if not persistent_support_faces:
            for key in COMPACT_LABEL_ARRAYS:
                arrays.pop(key, None)
        metadata.update({
            "job_id": str(record["job_id"]),
            "split": str(record["split"]),
            "source_project": record.get("source_project"),
            "mesh_hash_sha256": record.get("mesh_hash_sha256"),
            "triangle_count": record.get("triangle_count"),
            "label_file": str(label_path.resolve()),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "reused": False,
            "direction_limit": payload["direction_limit"],
            "label_mode": payload["label_mode"],
            "persist_support_faces": persistent_support_faces,
            "include_feature_queries": bool(
                payload["include_feature_queries"]
            ),
            "include_support_region_queries": bool(
                payload["include_support_region_queries"]
            ),
            "include_all_support_source_query": bool(
                payload["include_all_support_source_query"]
            ),
            "max_feature_queries": payload["max_feature_queries"],
            "max_support_queries": payload["max_support_queries"],
            "minimum_query_points": payload["minimum_query_points"],
        })
        np.savez_compressed(temporary_label, **arrays)
        os.replace(temporary_label, label_path)
        write_json_atomic(metadata_path, metadata)
        return metadata
    finally:
        if temporary_label.exists():
            temporary_label.unlink()


def write_dataset_manifest(
    output_dir: Path,
    area_manifest: Path,
    completed: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    arguments: argparse.Namespace,
    limits: dict[str, float],
    elapsed_seconds: float,
) -> None:
    completed.sort(key=lambda row: (row["split"], row["job_id"]))
    for split in ("train", "validation"):
        records = [
            record for record in completed
            if record["split"] == split
        ]
        write_json_atomic(
            output_dir / f"{split}_split.json",
            {
                "split": split,
                "part_count": len(records),
                "query_count": sum(
                    int(record["query_count"]) for record in records
                ),
                "records": records,
            },
        )
    manifest = {
        "schema_version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "complete" if not failures else "incomplete",
        "source_area_manifest": str(area_manifest.resolve()),
        "material": arguments.material,
        "mode": arguments.mode,
        "limits": limits,
        "direction_limit": arguments.direction_limit,
        "label_mode": arguments.label_mode,
        "persist_support_faces": bool(arguments.persist_support_faces),
        "include_feature_queries": bool(arguments.include_feature_queries),
        "include_support_region_queries": bool(
            arguments.include_support_region_queries
        ),
        "include_all_support_source_query": bool(
            arguments.include_all_support_source_query
        ),
        "max_feature_queries": arguments.max_feature_queries,
        "max_support_queries": arguments.max_support_queries,
        "minimum_query_points": arguments.minimum_query_points,
        "part_count": len(completed),
        "query_count": sum(
            int(record["query_count"]) for record in completed
        ),
        "train_part_count": sum(
            record["split"] == "train" for record in completed
        ),
        "validation_part_count": sum(
            record["split"] == "validation" for record in completed
        ),
        "dev_part_count": getattr(arguments, "dev_parts", None),
        "test_part_count": getattr(arguments, "test_parts", None),
        "reused_part_count": sum(
            bool(record.get("reused")) for record in completed
        ),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "failures": failures,
        "records": completed,
        "split_policy": (
            "Queries inherit the source part's split; every query for one "
            "part remains in exactly one split."
        ),
        "query_semantics": (
            "No support source on protected faces. Landing-face checks are "
            "disabled in source_only mode. Protected-volume traversal is not "
            "included."
            if arguments.label_mode == "source_only"
            else (
                "No support source on protected faces and no support column "
                "landing on protected faces. Protected-volume traversal is "
                "not included."
            )
        ),
    }
    write_json_atomic(output_dir / "manifest.json", manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--area-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--material", choices=["316L", "AlSi10Mg", "TC4"], default="AlSi10Mg")
    parser.add_argument("--mode", choices=["standard", "am_build"], default="standard")
    parser.add_argument("--rules", type=Path)
    parser.add_argument(
        "--split",
        action="append",
        choices=["train", "validation"],
        default=[],
        help="build only selected splits; default builds both",
    )
    parser.add_argument("--job-id", action="append", default=[])
    parser.add_argument(
        "--max-parts-per-split",
        type=int,
        help="deterministic smoke subset after split selection",
    )
    parser.add_argument(
        "--max-train-parts",
        type=int,
        help="override --max-parts-per-split for the train split",
    )
    parser.add_argument(
        "--max-validation-parts",
        type=int,
        help="override --max-parts-per-split for the validation split",
    )
    parser.add_argument(
        "--dev-parts",
        type=int,
        help="when set with --test-parts, create dev/test views",
    )
    parser.add_argument(
        "--test-parts",
        type=int,
        help="when set with --dev-parts, create dev/test views",
    )
    parser.add_argument(
        "--selection-strategy",
        choices=["first", "triangle_stratified"],
        default="first",
    )
    parser.add_argument("--direction-limit", type=int)
    parser.add_argument(
        "--label-mode",
        choices=["support_contact", "source_only"],
        default="support_contact",
    )
    parser.add_argument(
        "--persist-support-faces",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "store per-direction source/landing face arrays and face-to-point "
            "maps; defaults to false for source_only and true for "
            "support_contact"
        ),
    )
    parser.add_argument("--lift-mm", type=float, default=4.0)
    parser.add_argument("--sample-spacing-mm", type=float, default=2.0)
    parser.add_argument("--max-samples", type=int, default=250_000)
    parser.add_argument("--support-radius-mm", type=float, default=0.4)
    parser.add_argument("--minimum-query-points", type=int, default=16)
    parser.add_argument(
        "--include-feature-queries",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--include-support-region-queries",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--include-all-support-source-query",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--max-feature-queries", type=int, default=8)
    parser.add_argument("--max-support-queries", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.persist_support_faces is None:
        args.persist_support_faces = args.label_mode != "source_only"
    if (args.dev_parts is None) != (args.test_parts is None):
        parser.error("--dev-parts and --test-parts must be provided together")
    if (
        args.jobs < 1
        or args.lift_mm < 0
        or args.sample_spacing_mm <= 0
        or args.max_samples < 1
        or args.support_radius_mm <= 0
        or args.minimum_query_points < 1
        or args.max_feature_queries < 0
        or args.max_support_queries < 0
        or (
            args.max_parts_per_split is not None
            and args.max_parts_per_split < 1
        )
        or (
            args.max_train_parts is not None
            and args.max_train_parts < 1
        )
        or (
            args.max_validation_parts is not None
            and args.max_validation_parts < 1
        )
        or (args.dev_parts is not None and args.dev_parts < 1)
        or (args.test_parts is not None and args.test_parts < 1)
        or (
            args.direction_limit is not None
            and args.direction_limit < 1
        )
    ):
        parser.error("batch dimensions and counts must be positive")
    partition_validation_count = (
        int(args.dev_parts) + int(args.test_parts)
        if args.dev_parts is not None
        else None
    )
    if (
        partition_validation_count is not None
        and args.max_validation_parts is not None
        and args.max_validation_parts != partition_validation_count
    ):
        parser.error(
            "--max-validation-parts must equal "
            "--dev-parts + --test-parts when partitions are requested"
        )
    if (
        not args.include_feature_queries
        and not args.include_support_region_queries
        and not args.include_all_support_source_query
    ):
        parser.error("enable at least one automatic query source")

    root = args.root.resolve()
    area_manifest = (root / args.area_manifest).resolve()
    output_dir = (root / args.output_dir).resolve()
    rules_path = (
        root / (args.rules or Path("configs/support_rules_v0.json"))
    ).resolve()
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    limits = process_config(rules, args.material, args.mode)
    manifest = load_manifest(area_manifest)
    splits = set(args.split or ["train", "validation"])
    if partition_validation_count is not None and "validation" not in splits:
        parser.error(
            "--dev-parts/--test-parts require the validation split"
        )
    max_parts_by_split = {
        split: limit
        for split, limit in (
            ("train", args.max_train_parts),
            (
                "validation",
                (
                    partition_validation_count
                    if partition_validation_count is not None
                    else args.max_validation_parts
                ),
            ),
        )
        if limit is not None
    }
    records = select_records(
        manifest["records"],
        splits,
        args.max_parts_per_split,
        set(args.job_id),
        args.selection_strategy,
        max_parts_by_split,
    )
    if not records:
        parser.error("no records selected")

    started = time.monotonic()
    expected_label_config = {
        "direction_limit": args.direction_limit,
        "label_mode": args.label_mode,
        "persist_support_faces": bool(args.persist_support_faces),
        "include_feature_queries": bool(args.include_feature_queries),
        "include_support_region_queries": bool(
            args.include_support_region_queries
        ),
        "include_all_support_source_query": bool(
            args.include_all_support_source_query
        ),
        "max_feature_queries": args.max_feature_queries,
        "max_support_queries": args.max_support_queries,
        "minimum_query_points": args.minimum_query_points,
    }
    completed: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for record in records:
        cached = (
            None
            if args.force
            else cached_output(
                record,
                output_dir,
                args.direction_limit,
                expected_label_config,
            )
        )
        if cached is not None:
            completed.append(cached)
        else:
            pending.append(record)
    if completed:
        print(f"reused {len(completed)} conditional label files", flush=True)
    failures: list[dict[str, Any]] = []
    payloads = [{
        "record": record,
        "output_dir": str(output_dir),
        "limits": limits,
        "lift_mm": args.lift_mm,
        "sample_spacing_mm": args.sample_spacing_mm,
        "max_samples": args.max_samples,
        "support_radius_mm": args.support_radius_mm,
        "minimum_query_points": args.minimum_query_points,
        "include_feature_queries": args.include_feature_queries,
        "include_support_region_queries": args.include_support_region_queries,
        "include_all_support_source_query": (
            args.include_all_support_source_query
        ),
        "max_feature_queries": args.max_feature_queries,
        "max_support_queries": args.max_support_queries,
        "direction_limit": args.direction_limit,
        "label_mode": args.label_mode,
        "persist_support_faces": bool(args.persist_support_faces),
    } for record in pending]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.jobs
    ) as executor:
        future_to_record = {
            executor.submit(worker, payload): payload["record"]
            for payload in payloads
        }
        for future in concurrent.futures.as_completed(future_to_record):
            record = future_to_record[future]
            try:
                result = future.result()
                completed.append(result)
                print(
                    f"[{len(completed)}/{len(records)}] "
                    f"{record['split']} {record['job_id']} "
                    f"queries={result['query_count']} "
                    f"feasible={result['feasible_counts']}",
                    flush=True,
                )
            except Exception as error:
                failure = {
                    "job_id": record["job_id"],
                    "split": record["split"],
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                failures.append(failure)
                print(
                    f"[failed] {record['split']} {record['job_id']}: "
                    f"{type(error).__name__}: {error}",
                    flush=True,
                )
    if partition_validation_count is not None and not failures:
        write_validation_partitions(
            output_dir,
            completed,
            int(args.dev_parts),
            int(args.test_parts),
        )
    write_dataset_manifest(
        output_dir,
        area_manifest,
        completed,
        failures,
        args,
        limits,
        time.monotonic() - started,
    )
    summary = {
        "output_dir": str(output_dir),
        "part_count": len(completed),
        "query_count": sum(
            int(record["query_count"]) for record in completed
        ),
        "failure_count": len(failures),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
