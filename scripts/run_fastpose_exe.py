#!/usr/bin/env python3
"""Packaged FastPose command-line entry point for Windows software integration."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.onnx_runtime import OnnxPoseRuntime, sample_query_inputs
from tools.build_query_support_labels import (
    source_only_source_faces_by_direction,
)
from tools.generate_simplified_supports import (
    process_config,
    read_mesh,
    triangle_geometry,
)
from tools.recognize_part_features import recognize_features
from tools.support_area_scoring import evaluate_support_projection


def resource_path(relative: str) -> Path:
    base = Path(
        getattr(sys, "_MEIPASS", ROOT)
    )
    return (base / relative).resolve()


def read_query(path: Path, face_count: int) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    query = payload.get("query", payload)
    block = query.get("no_support", query) if isinstance(query, dict) else query
    values = (
        block.get("face_indices", payload.get("protected_face_indices"))
        if isinstance(block, dict)
        else None
    )
    if values is None:
        raise ValueError(
            "query JSON must provide no_support.face_indices"
        )
    protected = np.unique(
        np.asarray(values, dtype=np.int64).reshape(-1)
    )
    if (
        len(protected)
        and (
            int(protected.min()) < 0
            or int(protected.max()) >= face_count
        )
    ):
        raise ValueError("query face index is outside the mesh")
    return {
        "query_id": str(
            query.get("query_id", "user_query")
        ),
        "query_text": str(
            query.get(
                "query_text",
                "Protect selected faces from support.",
            )
        ),
        "face_indices": protected,
    }


def rotation_to_build_up(build_up: np.ndarray) -> np.ndarray:
    """Return the row-vector rotation used by the preview pipeline."""
    source = np.asarray(build_up, dtype=np.float64)
    source /= np.linalg.norm(source)
    target = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    cross = np.cross(source, target)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.dot(source, target))
    if sine < 1e-10:
        if cosine > 0:
            return np.eye(3, dtype=np.float64)
        return np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
    skew = np.asarray(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return (
        np.eye(3, dtype=np.float64)
        + skew
        + skew @ skew * ((1.0 - cosine) / (sine * sine))
    )


def candidate_result(
    rank: int,
    direction_index: int,
    build_up: np.ndarray,
    probabilities: np.ndarray,
    area_scores: np.ndarray,
    support_faces: np.ndarray,
    protected: np.ndarray,
    face_areas: np.ndarray,
) -> dict[str, Any]:
    violation_count = int(protected[support_faces].sum())
    return {
        "rank": int(rank),
        "direction_index": int(direction_index),
        "build_up": build_up.astype(float).tolist(),
        "predicted_violation_probability": float(
            probabilities[direction_index]
        ),
        "predicted_area_score": float(
            area_scores[direction_index]
        ),
        "support_source_surface_area_mm2": float(
            face_areas[support_faces].sum()
        ),
        "support_source_face_count": int(len(support_faces)),
        "query_violation_count": violation_count,
        "actual_feasible": bool(violation_count == 0),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    mesh_path = args.mesh.resolve()
    query_path = args.query.resolve()
    output_dir = args.output_dir.resolve()
    model_path = args.model.resolve()
    vertices, faces = read_mesh(mesh_path)
    query = read_query(query_path, len(faces))
    runtime = OnnxPoseRuntime(model_path)
    points, normals, query_mask, sampled_faces = sample_query_inputs(
        vertices,
        faces,
        query["face_indices"],
        runtime.point_count,
        args.seed,
    )
    prediction = runtime.predict(
        points,
        normals,
        query_mask,
        top_k=256,
        threshold=args.threshold,
        allow_empty_query=not len(query["face_indices"]),
    )
    rules_path = (
        args.rules.resolve()
        if args.rules
        else resource_path("configs/support_rules_v0.json")
    )
    rules = json.loads(
        rules_path.read_text(encoding="utf-8-sig")
    )
    limits = process_config(
        rules, args.material, args.process_mode
    )
    _, face_normals, face_areas = triangle_geometry(vertices, faces)
    recognized = recognize_features(
        vertices,
        faces,
        np.asarray([0.0, 0.0, 1.0]),
        limits["horizontal_hole_diameter_threshold_mm"],
    )
    source_faces = source_only_source_faces_by_direction(
        prediction["directions"],
        face_normals,
        face_areas,
        recognized,
        limits,
    )
    protected = np.zeros(len(faces), dtype=bool)
    protected[query["face_indices"]] = True
    probabilities = np.asarray(
        prediction["predicted_violation_probability"],
        dtype=np.float64,
    )
    area_scores = np.asarray(
        prediction["area_score"], dtype=np.float64
    )
    all_ranked = [
        int(index)
        for index in prediction["all_direction_indices"]
    ]
    verified = [
        candidate_result(
            rank,
            direction_index,
            prediction["directions"][direction_index],
            probabilities,
            area_scores,
            np.asarray(
                source_faces[direction_index], dtype=np.int64
            ),
            protected,
            face_areas,
        )
        for rank, direction_index in enumerate(all_ranked, start=1)
    ]
    recommended = next(
        (item for item in verified if item["actual_feasible"]),
        None,
    )
    top_k = max(1, int(args.top_k))
    top_candidates = verified[:top_k]
    projected_indices = [
        int(item["direction_index"])
        for item in top_candidates[:5]
    ]
    if recommended is not None:
        projected_indices.append(
            int(recommended["direction_index"])
        )
    projected_areas: dict[int, float] = {}
    for direction_index in dict.fromkeys(projected_indices):
        projection = evaluate_support_projection(
            vertices,
            faces,
            limits,
            recognized_features=recognized,
            up=prediction["directions"][direction_index],
        )
        projected_areas[direction_index] = float(
            projection["report"]["projection"]["union_area_mm2"]
        )
    for item in top_candidates:
        item["support_area_mm2"] = projected_areas.get(
            int(item["direction_index"])
        )
    if recommended is not None:
        recommended = {
            **recommended,
            "support_area_mm2": projected_areas[
                int(recommended["direction_index"])
            ],
            "rotation_input_to_build": rotation_to_build_up(
                np.asarray(recommended["build_up"])
            ).tolist(),
        }
    top1 = verified[0]
    model_metadata = runtime.metadata
    result = {
        "schema_version": 1,
        "status": "ok" if recommended is not None else "no_solution",
        "case_id": f"{mesh_path.stem}__{query['query_id']}",
        "job_id": mesh_path.stem,
        "query_id": query["query_id"],
        "query_text": query["query_text"],
        "input": {
            "mesh": str(mesh_path),
            "query": str(query_path),
            "triangle_count": int(len(faces)),
            "selected_face_count": int(len(query["face_indices"])),
            "selected_area_mm2": float(
                face_areas[query["face_indices"]].sum()
            ),
            "point_count": int(runtime.point_count),
            "query_mask_point_count": int(query_mask.sum()),
            "seed": int(args.seed),
        },
        "model": {
            "path": str(model_path),
            "sha256": runtime.model_sha256,
            "version": model_metadata.get(
                "model_version", "weights-v1"
            ),
            "checkpoint_config_name": model_metadata.get(
                "checkpoint_config_name", ""
            ),
            "checkpoint_sha256": model_metadata.get(
                "checkpoint_sha256", ""
            ),
            "metadata": model_metadata,
        },
        "direction_set": {
            "version": model_metadata.get(
                "direction_set_version", "directions-v1"
            ),
            "count": int(
                model_metadata.get(
                    "direction_count", runtime.direction_count
                )
            ),
            "sha256": model_metadata.get(
                "direction_set_sha256", ""
            ),
        },
        "process": {
            "material": args.material,
            "mode": args.process_mode,
            "self_support_angle_threshold_deg": limits[
                "self_support_angle_threshold_deg"
            ],
            "verification": "source_only",
        },
        "conditioned": {
            "threshold": float(prediction["threshold"]),
            "has_predicted_feasible": bool(
                prediction["has_predicted_feasible"]
            ),
            "predicted_feasible_direction_count": int(
                prediction["predicted_feasible_direction_count"]
            ),
            "top1_direction_index": int(
                top1["direction_index"]
            ),
            "top1_build_up": top1["build_up"],
            "top1_actual_feasible": bool(
                top1["actual_feasible"]
            ),
            "top1_violation_count": int(
                top1["query_violation_count"]
            ),
            "direction_indices": [
                int(item["direction_index"])
                for item in top_candidates
            ],
            "directions": [
                item["build_up"] for item in top_candidates
            ],
            "score": [
                float(item["predicted_area_score"])
                for item in top_candidates
            ],
            "predicted_violation_probability": [
                float(item["predicted_violation_probability"])
                for item in top_candidates
            ],
            "top_k": top_candidates,
        },
        "recommended": recommended,
        "limitations": [
            (
                "source_only verification rejects protected faces used as "
                "support sources; FastLayer still must verify landing, "
                "collision, slicing and process constraints"
            ),
            (
                "candidate directions are discrete; the output is not a "
                "continuous orientation regression"
            ),
        ],
    }
    result["panels"] = {
        "conditioned": result["conditioned"],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "query.json").write_text(
        json.dumps(
            {
                "query_id": query["query_id"],
                "query_text": query["query_text"],
                "no_support": {
                    "face_indices": query[
                        "face_indices"
                    ].tolist()
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        output_dir / "input.npz",
        points=points,
        normals=normals,
        query_mask=query_mask,
        sampled_face_indices=sampled_faces,
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument(
        "--threshold",
        type=float,
        help="override the threshold stored in the ONNX model",
    )
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--material", default="AlSi10Mg")
    parser.add_argument(
        "--process-mode",
        choices=["standard", "am_build"],
        default="standard",
    )
    parser.add_argument("--rules", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        result = run(args)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "output": str(
                        args.output_dir.resolve()
                        / "result.json"
                    ),
                    "top1_direction_index": result[
                        "conditioned"
                    ]["top1_direction_index"],
                    "recommended_direction_index": (
                        result["recommended"]["direction_index"]
                        if result["recommended"]
                        else None
                    ),
                },
                ensure_ascii=True,
            )
        )
        return 0
    except Exception as exc:
        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        error = {
            "schema_version": 1,
            "status": "error",
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        }
        (output_dir / "result.json").write_text(
            json.dumps(error, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            json.dumps(error, ensure_ascii=True),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
