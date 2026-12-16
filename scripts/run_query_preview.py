#!/usr/bin/env python3
"""Run one mesh/query request and optionally render the three-panel preview."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from tools.build_query_mask_comparison_scenes import (
        add_platform,
        add_source_and_highlights,
        oriented_vertices,
    )
    from tools.build_query_support_labels import source_only_source_faces_by_direction
    from tools.extract_pointclouds import sample_surface
    from tools.generate_simplified_supports import process_config, read_mesh, triangle_geometry
    from models.runtime import QueryCheckpointRuntime
    from tools.recognize_part_features import recognize_features
except ModuleNotFoundError:  # direct invocation from tools/
    from build_query_mask_comparison_scenes import add_platform, add_source_and_highlights, oriented_vertices
    from build_query_support_labels import source_only_source_faces_by_direction
    from extract_pointclouds import sample_surface
    from generate_simplified_supports import process_config, read_mesh, triangle_geometry
    from models.runtime import QueryCheckpointRuntime
    from recognize_part_features import recognize_features


def read_query(path: Path, face_count: int) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    query = payload.get("query", payload)
    block = query.get("no_support", query) if isinstance(query, dict) else query
    values = block.get("face_indices", payload.get("protected_face_indices"))
    if values is None:
        raise ValueError("query JSON must provide no_support.face_indices")
    protected = np.unique(np.asarray(values, dtype=np.int64).reshape(-1))
    if not len(protected) or protected.min() < 0 or protected.max() >= face_count:
        raise ValueError("query face index is outside the mesh")
    return {
        "query_id": str(query.get("query_id", "user_query")),
        "query_text": str(query.get("query_text", "Protect selected faces from support.")),
        "face_indices": protected,
    }


def sample_inputs(
    vertices: np.ndarray,
    faces: np.ndarray,
    protected_faces: np.ndarray,
    point_count: int,
    seed: int,
    minimum_query_points: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points, normals, sampled_faces, _ = sample_surface(
        vertices, faces, point_count, np.random.default_rng(seed)
    )
    selected = set(
        int(index)
        for index in np.flatnonzero(np.isin(sampled_faces, protected_faces))
    )
    if len(selected) < minimum_query_points:
        from scipy.spatial import cKDTree

        tree = cKDTree(points.astype(np.float64))
        targets = vertices[faces[protected_faces]].reshape(-1, 3)
        _, nearest = tree.query(
            targets, k=min(point_count, max(minimum_query_points, len(targets)))
        )
        selected.update(int(index) for index in np.ravel(nearest))
    mask = np.zeros(point_count, dtype=np.float32)
    mask[np.asarray(sorted(selected), dtype=np.int64)] = 1.0
    return points, normals, mask


def write_glb(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    protected_faces: np.ndarray,
    build_up: np.ndarray | None = None,
    support_faces: np.ndarray | None = None,
) -> None:
    scene = trimesh.Scene()
    if build_up is None:
        add_source_and_highlights(scene, vertices, faces, protected_faces, None)
        add_platform(scene, vertices)
    else:
        oriented, _ = oriented_vertices(vertices, build_up)
        add_source_and_highlights(scene, oriented, faces, protected_faces, support_faces)
        add_platform(scene, oriented)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("inference_bundle"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rules", type=Path, default=Path("configs/support_rules_v0.json"))
    parser.add_argument("--material", default="AlSi10Mg")
    parser.add_argument("--process-mode", choices=["standard", "am_build"], default="standard")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--blender", type=Path, default=Path("/mnt/panxin/.local/bin/blender"))
    parser.add_argument("--resolution", type=int, default=900)
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()

    vertices, faces = read_mesh(args.mesh.resolve())
    query = read_query(args.query.resolve(), len(faces))
    _, face_normals, face_areas = triangle_geometry(vertices, faces)
    selected_surface_area_mm2 = float(
        face_areas[query["face_indices"]].sum()
    )
    runtime = QueryCheckpointRuntime(args.bundle.resolve())
    points, normals, query_mask = sample_inputs(
        vertices, faces, query["face_indices"], runtime.point_count, args.seed
    )
    conditioned = runtime.predict(
        points,
        normals,
        query_mask,
        args.top_k,
        args.threshold,
        protected_surface_area_mm2=selected_surface_area_mm2,
    )
    no_query = runtime.predict(
        points, normals, np.zeros_like(query_mask), args.top_k, args.threshold,
        allow_empty_query=True,
        protected_surface_area_mm2=selected_surface_area_mm2,
    )

    rules = json.loads(args.rules.resolve().read_text(encoding="utf-8"))
    limits = process_config(rules, args.material, args.process_mode)
    recognized = recognize_features(
        vertices, faces, np.asarray([0.0, 0.0, 1.0]),
        limits["horizontal_hole_diameter_threshold_mm"],
    )
    source_faces = source_only_source_faces_by_direction(
        runtime.directions, face_normals, face_areas, recognized, limits
    )
    protected = np.zeros(len(faces), dtype=bool)
    protected[query["face_indices"]] = True

    def enrich(result: dict[str, Any]) -> dict[str, Any]:
        index = int(result["direction_indices"][0])
        support = np.asarray(source_faces[index], dtype=np.int64)
        result.update({
            "top1_direction_index": index,
            "top1_build_up": runtime.directions[index].tolist(),
            "top1_violation_count": int(protected[support].sum()),
            "top1_actual_feasible": bool(not protected[support].any()),
            "support_source_face_count": int(len(support)),
            "support_faces": support.tolist(),
        })
        return result

    conditioned = enrich(conditioned)
    no_query = enrich(no_query)
    output_dir = args.output_dir.resolve()
    scene_dir = output_dir / "scene"
    write_glb(scene_dir / "query.glb", vertices, faces, query["face_indices"])
    write_glb(
        scene_dir / "conditioned.glb", vertices, faces, query["face_indices"],
        runtime.directions[conditioned["top1_direction_index"]],
        np.asarray(conditioned["support_faces"], dtype=np.int64),
    )
    write_glb(
        scene_dir / "no_condition.glb", vertices, faces, query["face_indices"],
        runtime.directions[no_query["top1_direction_index"]],
        np.asarray(no_query["support_faces"], dtype=np.int64),
    )
    case = {
        "case_id": f"{args.mesh.stem}__{query['query_id']}",
        "job_id": args.mesh.stem,
        "query_id": query["query_id"],
        "query_text": query["query_text"],
        "mesh_path": str(args.mesh.resolve()),
        "triangle_count": int(len(faces)),
        "selected_face_count": int(len(query["face_indices"])),
        "selected_area_mm2": selected_surface_area_mm2,
        "query_mask_point_count": int(query_mask.sum()),
        "feature_text": "user-selected protected faces",
        "condition_oracle_area_mm2": None,
        "query": {"glb": "scene/query.glb"},
        "panels": {
            "conditioned": {**conditioned, "glb": "scene/conditioned.glb"},
            "no_condition": {**no_query, "glb": "scene/no_condition.glb"},
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scenes.json").write_text(json.dumps({
        "definition": {
            "conditioned": "User query mask is passed to the checkpoint.",
            "no_condition": "The same sampled input uses an all-zero mask.",
            "shared": "Same points, directions and area backbone.",
            "semantics": "source_only deterministic support-source verification.",
        },
        "cases": [case],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(
        output_dir / "input.npz", points=points, normals=normals, query_mask=query_mask
    )
    (output_dir / "query.json").write_text(
        json.dumps({
            "query_id": query["query_id"],
            "query_text": query["query_text"],
            "no_support": {"face_indices": query["face_indices"].tolist()},
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "result.json").write_text(
        json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.render:
        subprocess.run([
            str(args.blender.resolve()), "--background", "--factory-startup",
            "--python", "tools/render_query_mask_comparison_blender.py", "--",
            "--scene-root", str(output_dir), "--output-dir", str(output_dir),
            "--resolution", str(args.resolution), "--samples", str(args.samples),
        ], check=True)
        subprocess.run([
            "python", "tools/build_query_mask_preview_sheet.py",
            "--output-dir", str(output_dir),
        ], check=True)
    print(json.dumps({
        "output_dir": str(output_dir),
        "conditioned_direction_index": conditioned["top1_direction_index"],
        "conditioned_top1_feasible": conditioned["top1_actual_feasible"],
        "no_query_direction_index": no_query["top1_direction_index"],
        "no_query_top1_feasible": no_query["top1_actual_feasible"],
        "rendered": bool(args.render),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
