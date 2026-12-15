"""Count unique part geometries across a directory tree of .pjf projects.

Recursively finds .pjf files, parses every project with the existing audit
parser, and de-duplicates meshes by raw content SHA-256 and parts by
(project, mesh) identity. Reports per-directory totals so a new dataset can
be checked before it is fed into the label pipeline.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.audit_pjf import audit_project  # noqa: E402


def audit_one(path_str: str) -> dict:
    path = Path(path_str)
    try:
        project = audit_project(path, None)
        return {
            "file": str(path),
            "ok": True,
            "meshes": project["meshes"],
            "parts": [
                {
                    "name": part["name"],
                    "role_hint": part["role_hint"],
                    "mesh_found": part["mesh_found"],
                    "parent_ids": part["parent_ids"],
                    "mesh_id": part["config_raw"].get("mesh"),
                    "sha256": (
                        next(
                            mesh["sha256"]
                            for mesh in project["meshes"]
                            if str(mesh["id"]) == part["config_raw"].get("mesh")
                        )
                        if part["mesh_found"]
                        else None
                    ),
                }
                for part in project["parts"]
            ],
        }
    except Exception as error:  # noqa: BLE001 - report and continue
        return {"file": str(path), "ok": False, "error": str(error)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/unique_parts_count.json"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    files = sorted(args.dataset.rglob("*.pjf"))
    print(f"found {len(files)} .pjf files", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(audit_one, str(p)): p for p in files}
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 50 == 0:
                print(f"  {index}/{len(files)}", flush=True)

    ok = [r for r in results if r["ok"]]
    errors = [r for r in results if not r["ok"]]
    all_meshes = [m for r in ok for m in r["meshes"]]
    all_parts = [p for r in ok for p in r["parts"]]
    root_parts = [
        p for p in all_parts
        if p["role_hint"] == "historical_part_pose_candidate" and p["mesh_found"]
    ]
    summary = {
        "projects": len(ok),
        "errors": len(errors),
        "mesh_objects": len(all_meshes),
        "unique_raw_mesh_hashes": len({m["sha256"] for m in all_meshes}),
        "part_objects": len(all_parts),
        "root_part_objects_with_mesh": len(root_parts),
        "unique_root_part_meshes": len({p["sha256"] for p in root_parts}),
        "role_hints": dict(Counter(p["role_hint"] for p in all_parts)),
        "vertices_total": sum(m["vertex_count"] for m in all_meshes),
        "faces_total": sum(m["face_count"] for m in all_meshes),
        "vertices_p50": float(
            sorted(m["vertex_count"] for m in all_meshes)[len(all_meshes) // 2]
        ),
        "faces_p50": float(
            sorted(m["face_count"] for m in all_meshes)[len(all_meshes) // 2]
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "errors": errors}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()

