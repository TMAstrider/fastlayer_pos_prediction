"""Write split.json for an area-ranking dataset.

Turns a layered label directory plus its source area manifest into the
train_records / validation_records structure the area trainer expects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area-manifest", type=Path, required=True)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--test-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--exclude-hashes", type=Path)
    args = parser.parse_args()

    source = json.loads(args.area_manifest.read_text(encoding="utf-8"))
    excluded = set()
    if args.exclude_hashes and args.exclude_hashes.exists():
        excluded = set(args.exclude_hashes.read_text().split())

    records = []
    missing = []
    for record in source["records"]:
        if record["mesh_hash_sha256"] in excluded:
            continue
        label = args.label_dir / "fit" / f"{record['job_id']}.npz"
        if not label.exists():
            missing.append(record["job_id"])
            continue
        records.append(
            {
                "job_id": record["job_id"],
                "label_file": str(label.resolve()),
                "mesh_path": record["mesh_path"],
                "mesh_hash_sha256": record["mesh_hash_sha256"],
                "triangle_count": record["triangle_count"],
                "source_project": record["source_project"],
                "split": "train",
            }
        )
    rng = random.Random(args.seed)
    rng.shuffle(records)
    test = records[: args.test_count]
    train = records[args.test_count :]
    for record in test:
        record["split"] = "validation"

    split = {
        "train_records": train,
        "validation_records": test,
    }
    output = args.label_dir / "split.json"
    output.write_text(
        json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "train": len(train),
                "test": len(test),
                "missing_labels": len(missing),
                "output": str(output.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if missing:
        print("missing examples:", missing[:10])


if __name__ == "__main__":
    main()

