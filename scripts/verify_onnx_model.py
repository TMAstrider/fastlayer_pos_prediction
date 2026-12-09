#!/usr/bin/env python3
"""Verify ONNX outputs and ranking against the PyTorch inference runtime."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.onnx_runtime import OnnxPoseRuntime
from models.runtime import QueryCheckpointRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            "artifacts/fastpose_windows/Models/FastPose_Type1.onnx"
        ),
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("inference_bundle"),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "examples/shape_0223_minimal/fixed_input.npz"
        ),
    )
    parser.add_argument("--atol", type=float, default=5e-4)
    args = parser.parse_args()

    model_path = (ROOT / args.model).resolve()
    bundle_path = (ROOT / args.bundle).resolve()
    input_path = (ROOT / args.input).resolve()
    with np.load(input_path) as data:
        points = np.asarray(data["points"], dtype=np.float32)
        normals = np.asarray(data["normals"], dtype=np.float32)
        query_mask = np.asarray(
            data["query_mask"], dtype=np.float32
        )

    pytorch_runtime = QueryCheckpointRuntime(bundle_path)
    torch_result = pytorch_runtime.predict(
        points,
        normals,
        query_mask,
        top_k=256,
        threshold=0.5,
    )
    onnx_runtime = OnnxPoseRuntime(model_path)
    onnx_result = onnx_runtime.predict(
        points,
        normals,
        query_mask,
        top_k=256,
        threshold=0.5,
    )
    torch_directions = np.asarray(
        torch_result["direction_indices"], dtype=np.int64
    )
    onnx_directions = np.asarray(
        onnx_result["direction_indices"], dtype=np.int64
    )
    torch_probabilities = np.asarray(
        torch_result["predicted_violation_probability"],
        dtype=np.float64,
    )
    onnx_probabilities = np.asarray(
        onnx_result["predicted_violation_probability"],
        dtype=np.float64,
    )[onnx_directions]
    torch_scores = np.asarray(
        torch_result["score"], dtype=np.float64
    )
    onnx_scores = np.asarray(
        onnx_result["area_score"], dtype=np.float64
    )[onnx_directions]
    torch_probability_by_direction = np.empty(
        onnx_runtime.direction_count, dtype=np.float64
    )
    torch_score_by_direction = np.empty_like(
        torch_probability_by_direction
    )
    torch_probability_by_direction[torch_directions] = (
        torch_probabilities
    )
    torch_score_by_direction[torch_directions] = torch_scores
    maximum_probability_difference = float(
        np.max(
            np.abs(
                torch_probability_by_direction
                - np.asarray(onnx_result[
                    "predicted_violation_probability"
                ])
            )
        )
    )
    maximum_score_difference = float(
        np.max(
            np.abs(
                torch_score_by_direction
                - np.asarray(onnx_result["area_score"])
            )
        )
    )
    same_ranking = np.array_equal(
        torch_directions, onnx_directions
    )
    summary = {
        "model": str(model_path),
        "point_count": int(onnx_runtime.point_count),
        "direction_count": int(onnx_runtime.direction_count),
        "torch_top1_direction_index": int(torch_directions[0]),
        "onnx_top1_direction_index": int(onnx_directions[0]),
        "same_full_ranking": bool(same_ranking),
        "maximum_probability_difference": (
            maximum_probability_difference
        ),
        "maximum_area_score_difference": (
            maximum_score_difference
        ),
        "tolerance": float(args.atol),
    }
    if (
        not same_ranking
        or maximum_probability_difference > args.atol
        or maximum_score_difference > args.atol
    ):
        raise SystemExit(
            "ONNX verification failed\n"
            + json.dumps(summary, ensure_ascii=False, indent=2)
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
