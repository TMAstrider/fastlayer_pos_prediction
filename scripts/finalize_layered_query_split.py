#!/usr/bin/env python3
"""Apply the original 6348/500 part split to a rebuilt query dataset."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()

    source_split = json.loads(
        arguments.source_split.read_text(encoding="utf-8")
    )
    dataset_dir = arguments.dataset_dir.resolve()
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("records")
    if not isinstance(records, list):
        raise ValueError(f"{manifest_path} has no records")

    train_ids = [
        str(row["job_id"]) for row in source_split["train_records"]
    ]
    test_ids = [
        str(row["job_id"]) for row in source_split["validation_records"]
    ]
    train_set = set(train_ids)
    test_set = set(test_ids)
    if len(train_set) != len(train_ids) or len(test_set) != len(test_ids):
        raise ValueError("source split contains duplicate job IDs")
    if train_set & test_set:
        raise ValueError("source train/test job IDs overlap")

    manifest_ids = {str(row["job_id"]) for row in records}
    expected_ids = train_set | test_set
    if manifest_ids != expected_ids:
        raise ValueError(
            f"rebuilt dataset has {len(manifest_ids)} IDs; "
            f"expected {len(expected_ids)}"
        )

    source_hashes = {
        str(row["job_id"]): str(row.get("mesh_hash_sha256", ""))
        for row in [*source_split["train_records"], *source_split["validation_records"]]
    }
    rebuilt_hashes = {
        str(row["job_id"]): str(row.get("mesh_hash_sha256", ""))
        for row in records
    }
    mismatched = sorted(
        job_id
        for job_id, mesh_hash in source_hashes.items()
        if rebuilt_hashes.get(job_id) != mesh_hash
    )
    if mismatched:
        raise ValueError(
            f"mesh hash changed for {len(mismatched)} parts: {mismatched[:5]}"
        )

    test_dir = dataset_dir / "test"
    fit_dir = dataset_dir / "fit"
    moves = []
    for job_id in test_ids:
        source_npz = fit_dir / f"{job_id}.npz"
        target_npz = test_dir / f"{job_id}.npz"
        if source_npz.exists() and target_npz.exists():
            raise FileExistsError(
                f"both source and target exist for {job_id}"
            )
        if source_npz.exists():
            moves.append((source_npz, target_npz))
            source_json = fit_dir / f"{job_id}.json"
            target_json = test_dir / f"{job_id}.json"
            if source_json.exists():
                moves.append((source_json, target_json))
        elif not target_npz.exists():
            raise FileNotFoundError(
                f"missing rebuilt label for test part {job_id}"
            )

    # The IDs and mesh hashes are checked before any files are moved.
    if arguments.dry_run:
        print(json.dumps({
            "train_parts": len(train_set),
            "test_parts": len(test_set),
            "files_to_move": len(moves),
            "dry_run": True,
        }, ensure_ascii=False))
        return

    test_dir.mkdir(parents=True, exist_ok=True)
    for source, target in moves:
        source.replace(target)
        if target.suffix == ".json":
            metadata = json.loads(target.read_text(encoding="utf-8"))
            metadata["split"] = "test" if target.parent == test_dir else "fit"
            write_json_atomic(target, metadata)

    by_id = {str(row["job_id"]): row for row in records}
    for job_id in train_ids:
        by_id[job_id]["split"] = "fit"
        by_id[job_id]["layered_label_file"] = str(
            fit_dir / f"{job_id}.npz"
        )
    for job_id in test_ids:
        by_id[job_id]["split"] = "test"
        by_id[job_id]["layered_label_file"] = str(
            test_dir / f"{job_id}.npz"
        )
    write_json_atomic(manifest_path, manifest)

    split_payload = {
        "method": "original_layered_area_split",
        "source_split": str(arguments.source_split.resolve()),
        "train_part_count": len(train_set),
        "test_part_count": len(test_set),
        "train_job_ids": sorted(train_ids),
        "test_job_ids": sorted(test_ids),
        "train_mesh_hashes": sorted(
            rebuilt_hashes[job_id] for job_id in train_set
        ),
        "test_mesh_hashes": sorted(
            rebuilt_hashes[job_id] for job_id in test_set
        ),
    }
    write_json_atomic(dataset_dir / "split.json", split_payload)
    print(json.dumps({
        "train_parts": len(train_set),
        "test_parts": len(test_set),
        "files_moved": len(moves),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
