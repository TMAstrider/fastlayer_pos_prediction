#!/usr/bin/env python3
"""Reproduce the fixed-input query inference for shape_0223."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.runtime import QueryCheckpointRuntime
from tools.build_query_support_labels import source_only_source_faces_by_direction
from tools.generate_simplified_supports import (
    process_config,
    read_mesh,
    triangle_geometry,
)
from tools.recognize_part_features import recognize_features


def verify_and_summarize(
    result: dict[str, Any],
    source_faces: list[np.ndarray],
    protected_faces: np.ndarray,
    face_count: int,
) -> dict[str, Any]:
    direction_index = int(result["direction_indices"][0])
    support_faces = np.asarray(source_faces[direction_index], dtype=np.int64)
    protected = np.zeros(face_count, dtype=bool)
    protected[protected_faces] = True
    return {
        "direction_index": direction_index,
        "query_violation_probability": float(
            result["predicted_violation_probability"][0]
        ),
        "protection_violation_count": int(protected[support_faces].sum()),
        "source_only_feasible": bool(not protected[support_faces].any()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path(
            "runs/query_head_fast_source_only_932_all_100_test_v2_2026-11-25/"
            "inference_bundle"
        ),
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=Path("configs/support_rules_v0.json"),
    )
    args = parser.parse_args()

    example_dir = Path(__file__).resolve().parent
    with np.load(example_dir / "fixed_input.npz") as data:
        points = np.asarray(data["points"], dtype=np.float32)
        normals = np.asarray(data["normals"], dtype=np.float32)
        query_mask = np.asarray(data["query_mask"], dtype=np.float32)
        protected_faces = np.asarray(
            data["query_face_indices"],
            dtype=np.int64,
        )

    runtime = QueryCheckpointRuntime((ROOT / args.bundle).resolve())
    conditioned = runtime.predict(
        points,
        normals,
        query_mask,
        top_k=10,
        threshold=0.5,
    )
    no_condition = runtime.predict(
        points,
        normals,
        np.zeros_like(query_mask),
        top_k=10,
        threshold=0.5,
        allow_empty_query=True,
    )

    rules = json.loads((ROOT / args.rules).read_text(encoding="utf-8"))
    limits = process_config(rules, "AlSi10Mg", "standard")
    vertices, faces = read_mesh(example_dir / "part.stl")
    _, face_normals, face_areas = triangle_geometry(vertices, faces)
    recognized = recognize_features(
        vertices,
        faces,
        np.asarray([0.0, 0.0, 1.0]),
        limits["horizontal_hole_diameter_threshold_mm"],
    )
    source_faces = source_only_source_faces_by_direction(
        runtime.directions,
        face_normals,
        face_areas,
        recognized,
        limits,
    )

    conditioned_summary = verify_and_summarize(
        conditioned,
        source_faces,
        protected_faces,
        len(faces),
    )
    no_condition_summary = verify_and_summarize(
        no_condition,
        source_faces,
        protected_faces,
        len(faces),
    )
    summary = {
        "job_id": "shape_0223__442a4ddd085a",
        "query_id": "feature_internal_cylinder_0002",
        "point_count": int(len(points)),
        "query_mask_point_count": int(query_mask.sum()),
        "protected_face_count": int(len(protected_faces)),
        "conditioned": conditioned_summary,
        "no_condition": no_condition_summary,
    }

    expected = json.loads(
        (example_dir / "expected_result.json").read_text(encoding="utf-8")
    )
    for name in ("conditioned", "no_condition"):
        if (
            summary[name]["direction_index"]
            != expected[name]["direction_index"]
            or summary[name]["protection_violation_count"]
            != expected[name]["protection_violation_count"]
            or summary[name]["source_only_feasible"]
            != expected[name]["source_only_feasible"]
        ):
            raise SystemExit(
                f"{name} result does not match expected_result.json\n"
                + json.dumps(summary, ensure_ascii=False, indent=2)
            )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
