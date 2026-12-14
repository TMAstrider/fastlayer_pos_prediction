#!/usr/bin/env python3
"""Export the query-conditioned PyTorch checkpoint to a portable ONNX model."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.runtime import load_query_model


class QueryOnnxWrapper(nn.Module):
    """Expose the complete inference contract without Python-side preprocessing."""

    def __init__(
        self,
        model: nn.Module,
        directions: torch.Tensor,
    ) -> None:
        super().__init__()
        self.model = model
        self.register_buffer(
            "directions",
            directions.to(dtype=torch.float32)[None, :, :],
        )

    def forward(
        self,
        points: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coordinates = points[:, :, :3]
        normals = points[:, :, 3:6]
        center = coordinates.mean(dim=1, keepdim=True)
        centered = coordinates - center
        radius = torch.linalg.vector_norm(
            centered, dim=-1
        ).amax(dim=1, keepdim=True).clamp_min(1e-6)
        normalized_coordinates = centered / radius[:, :, None]
        normal_length = torch.linalg.vector_norm(
            normals, dim=-1, keepdim=True
        ).clamp_min(1e-9)
        normalized_normals = normals / normal_length
        normalized_points = torch.cat(
            [normalized_coordinates, normalized_normals],
            dim=-1,
        )
        area_scores, violation_logits = self.model.forward_conditioned(
            normalized_points,
            self.directions.expand(points.shape[0], -1, -1),
            query_mask,
        )
        return (
            area_scores,
            torch.sigmoid(violation_logits),
            self.directions.expand(points.shape[0], -1, -1),
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_onnx(
    bundle_dir: Path,
    output: Path,
    opset: int = 17,
    force: bool = False,
    model_version: str = "weights-v1",
    direction_set_version: str = "directions-v1",
) -> Path:
    bundle_dir = bundle_dir.resolve()
    output = output.resolve()
    if output.exists() and not force:
        raise FileExistsError(f"{output} exists; pass --force")
    manifest = json.loads(
        (bundle_dir / "manifest.json").read_text(encoding="utf-8")
    )
    checkpoint_path = bundle_dir / manifest["files"]["checkpoint"]
    directions_path = bundle_dir / manifest["files"]["directions"]
    model, config = load_query_model(
        checkpoint_path,
        torch.device("cpu"),
    )
    wrapper = QueryOnnxWrapper(
        model,
        torch.from_numpy(
            np.load(directions_path).astype(np.float32)
        ),
    ).eval()
    point_count = int(manifest["input"]["point_count"])
    direction_count = int(manifest["input"]["direction_count"])
    generator = torch.Generator().manual_seed(20261209)
    dummy_points = torch.randn(
        1, point_count, 6, generator=generator, dtype=torch.float32
    )
    dummy_mask = torch.zeros(
        1, point_count, 1, dtype=torch.float32
    )
    dummy_mask[:, :32, 0] = 1.0
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_points, dummy_mask),
        str(output),
        export_params=True,
        opset_version=int(opset),
        do_constant_folding=True,
        input_names=["points", "query_mask"],
        output_names=[
            "area_scores",
            "violation_probabilities",
            "directions",
        ],
        dynamic_axes=None,
        dynamo=False,
    )
    import onnx

    exported = onnx.load(str(output))
    onnx.checker.check_model(exported)
    metadata = {
        "schema_version": "1",
        "bundle_type": "fastlayer_query_conditioned_pose_scorer",
        "model_name": "FastPose_Type1",
        "model_version": model_version,
        "checkpoint_config_name": str(
            config.get("name", "")
        ),
        "checkpoint_sha256": sha256(checkpoint_path),
        "export_payload_sha256": sha256(output),
        "direction_set_version": direction_set_version,
        "direction_set_sha256": sha256(directions_path),
        "point_count": str(point_count),
        "point_channels": "6",
        "direction_count": str(direction_count),
        "threshold": str(manifest["inference"]["threshold"]),
        "input_normalization": (
            "in_graph: center XYZ by mean, divide by max point radius, "
            "normalize normals"
        ),
        "query_mask": "1 for protected-face sample points, else 0",
        "ranking": (
            "predicted query-feasible first, then descending area score"
        ),
        "final_acceptance": (
            "deterministic protected-face support-source verification"
        ),
        "opset": str(opset),
    }
    for key, value in metadata.items():
        entry = exported.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save(exported, str(output))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("inference_bundle"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/fastpose_windows/Models/FastPose_Type1.onnx"
        ),
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--model-version",
        default="weights-v1",
    )
    parser.add_argument(
        "--direction-set-version",
        default="directions-v1",
    )
    args = parser.parse_args()
    print(
        export_onnx(
            (ROOT / args.bundle).resolve(),
            (ROOT / args.output).resolve(),
            args.opset,
            args.force,
            args.model_version,
            args.direction_set_version,
        )
    )


if __name__ == "__main__":
    main()
