"""Export unique root-part meshes from .pjf projects into an npz dataset.

Recursively scans a project tree, keeps root objects that reference a mesh
(the historical part-pose candidates), de-duplicates them by raw mesh
content SHA-256, and writes one compressed npz per unique part together
with a manifest. Also reports overlap against an optional hash list.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.audit_pjf import decode_mesh, decode_name, parse_config  # noqa: E402


def process_project(path_str: str) -> dict:
    path = Path(path_str)
    try:
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
            parts = {
                part_id: parse_config(text)
                for part_id, text in conn.execute(
                    "SELECT id, config FROM PartV220224"
                )
            }
            parents: dict[int, list[int]] = {}
            for part_id, config in parts.items():
                for child in config.get("childs", "").split(","):
                    if child:
                        parents.setdefault(int(child), []).append(part_id)
            rows = []
            for mesh_id, text, data in conn.execute(
                "SELECT id, config, data FROM MeshV220218"
            ):
                vertices, faces, _ = decode_mesh(data)
                rows.append(
                    {
                        "mesh_id": str(mesh_id),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "vertices": vertices,
                        "faces": faces,
                        "mesh_name": decode_name(parse_config(text).get("name", "")),
                    }
                )
            by_mesh_id = {}
            for row in rows:
                by_mesh_id[str(row["mesh_id"])] = row
            exported = []
            for part_id, config in parts.items():
                if parents.get(part_id):
                    continue
                mesh_ref = config.get("mesh")
                if not mesh_ref:
                    continue
                try:
                    mesh = by_mesh_id[mesh_ref]
                except KeyError:
                    continue
                name = decode_name(config.get("name", ""))
                lowered = name.lower()
                if lowered.startswith("box") or name.startswith("s_"):
                    # Box = build-envelope placeholder, s_ = support mesh.
                    continue
                exported.append(
                    {
                        "sha256": mesh["sha256"],
                        "part_name": name,
                        "mesh_name": mesh["mesh_name"],
                        "vertices": mesh["vertices"],
                        "faces": mesh["faces"],
                    }
                )
        return {"file": str(path), "ok": True, "parts": exported}
    except Exception as error:  # noqa: BLE001
        return {"file": str(path), "ok": False, "error": str(error)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlap-hashes", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    files = sorted(args.dataset.rglob("*.pjf"))
    print(f"found {len(files)} .pjf files", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    mesh_dir = args.output / "meshes"
    mesh_dir.mkdir(exist_ok=True)

    seen: dict[str, dict] = {}
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_project, str(p)): p for p in files}
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if not result["ok"]:
                errors.append({"file": result["file"], "error": result["error"]})
                continue
            for part in result["parts"]:
                digest = part["sha256"]
                if digest in seen:
                    seen[digest]["occurrences"] += 1
                    continue
                seen[digest] = {
                    "sha256": digest,
                    "part_name": part["part_name"],
                    "mesh_name": part["mesh_name"],
                    "source_file": result["file"],
                    "vertex_count": len(part["vertices"]),
                    "face_count": len(part["faces"]),
                    "occurrences": 1,
                    "vertices": part["vertices"],
                    "faces": part["faces"],
                }
            if index % 50 == 0:
                print(f"  {index}/{len(files)} projects", flush=True)

    records = []
    for index, (digest, entry) in enumerate(sorted(seen.items())):
        mesh_id = f"part_{index:05d}_{digest[:12]}"
        out = mesh_dir / f"{mesh_id}.npz"
        np.savez_compressed(
            out,
            vertices=entry["vertices"].astype(np.float32),
            faces=entry["faces"].astype(np.int64),
        )
        records.append(
            {
                "part_id": mesh_id,
                "mesh_hash_sha256": digest,
                "part_name": entry["part_name"],
                "mesh_name": entry["mesh_name"],
                "source_file": entry["source_file"],
                "vertex_count": entry["vertex_count"],
                "face_count": entry["face_count"],
                "occurrences": entry["occurrences"],
                "mesh_file": str(out.resolve()),
            }
        )

    overlap = []
    if args.overlap_hashes and args.overlap_hashes.exists():
        old = set(args.overlap_hashes.read_text().split())
        overlap = sorted(old & set(seen))

    summary = {
        "projects_scanned": len(files),
        "project_errors": len(errors),
        "unique_parts": len(records),
        "old_dataset_overlap": len(overlap),
        "face_count_p50": float(np.median([r["face_count"] for r in records])),
        "face_count_p90": float(np.percentile([r["face_count"] for r in records], 90)),
        "face_count_max": max(r["face_count"] for r in records),
        "vertex_count_p50": float(np.median([r["vertex_count"] for r in records])),
        "errors": errors,
        "overlap_hashes": overlap,
    }
    manifest = {
        "summary": summary,
        "records": records,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
