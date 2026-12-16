#!/usr/bin/env python3
"""Export a self-describing query checkpoint bundle for software integration."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from tools.score_support_directions import fibonacci_directions
except ModuleNotFoundError:  # pragma: no cover - direct script imports
    from score_support_directions import fibonacci_directions


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_bundle(checkpoint: Path, output_dir: Path, force: bool = False) -> Path:
    checkpoint = checkpoint.resolve()
    output_dir = output_dir.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise FileExistsError(f"{output_dir} is not empty; pass --force")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_out = output_dir / "query_head_model.pt"
    shutil.copy2(checkpoint, checkpoint_out)
    checkpoint_payload = torch.load(
        checkpoint, map_location="cpu", weights_only=False
    )
    config = checkpoint_payload.get("config", {})
    state_dict = checkpoint_payload["model_state_dict"]
    continuous_violation = any(
        key.startswith("violation_area_head.") for key in state_dict
    )
    violation_ranking = any(
        key.startswith("violation_ranking_head.") for key in state_dict
    )
    point_count = int(config.get("point_count", 4096))
    direction_count = int(config.get("direction_count", 256))
    architecture = str(config.get("architecture", "point_direction"))
    architecture_name = (
        "LocalPointTransformerQueryScorer"
        if architecture == "point_transformer"
        else "PointDirectionInteractionScorer"
    )
    directions = np.asarray(
        [row["direction"] for row in fibonacci_directions(direction_count)],
        dtype=np.float32,
    )
    directions_out = output_dir / "directions.npy"
    np.save(directions_out, directions)
    manifest = {
        "schema_version": 1,
        "bundle_type": "fastlayer_query_conditioned_pose_scorer",
        "model": {
            "checkpoint_config_name": config.get("name"),
            "architecture": architecture_name,
            "architecture_id": architecture,
            "checkpoint_sha256": sha256(checkpoint_out),
        },
        "input": {
            "point_count": point_count,
            "point_channels": 6,
            "channels": ["x", "y", "z", "normal_x", "normal_y", "normal_z"],
            "normalization": "center XYZ by mean, divide XYZ by max point radius; normalize each normal",
            "query_mask": "1 for sampled points belonging to protected no-support faces, else 0",
            "direction_count": direction_count,
            "direction_order": "fibonacci_sphere_v1; use directions.npy exactly",
        },
        "inference": {
            **(
                {
                    "protocol": "query_bce_violation_ranking",
                    "threshold": float(config.get("threshold", 0.5)),
                    "violation_output": (
                        "relative ranking score only; not physical area"
                    ),
                    "ranking": (
                        "BCE-predicted feasible first by descending "
                        "support-area score; predicted infeasible candidates "
                        "by descending violation-ranking score, then "
                        "descending support-area score"
                    ),
                    "numeric_violation_area_output": False,
                    "final_acceptance": (
                        "deterministic support/query geometry verification "
                        "is mandatory"
                    ),
                    "label_mode": "layered_area_ranking",
                }
                if violation_ranking
                else (
                {
                    "violation_area_unit": "mm^2",
                    "violation_feasibility_rule": (
                        "predicted area <= max(1 mm^2, "
                        "0.01 * protected_surface_area_mm2)"
                    ),
                    "protected_surface_area_required": True,
                    "ranking": (
                        "predicted query-feasible first by descending "
                        "support-area score, then infeasible directions by "
                        "ascending predicted violation area"
                    ),
                    "final_acceptance": (
                        "deterministic support/query geometry verification "
                        "is mandatory"
                    ),
                    "label_mode": "layered_area",
                }
                if continuous_violation
                else {
                    "threshold": float(config.get("threshold", 0.5)),
                    "ranking": (
                        "predicted query-feasible first, then descending "
                        "model area score"
                    ),
                    "final_acceptance": (
                        "deterministic support/query geometry verification "
                        "is mandatory"
                    ),
                    "label_mode": "source_only",
                }
                )
            ),
        },
        "files": {
            "checkpoint": checkpoint_out.name,
            "directions": directions_out.name,
        },
        "limitations": [
            "source_only checks protected faces as support sources only",
            "does not model support landing, protected volume traversal, or clearance",
            "direction candidates are discrete; output is not a continuous rotation",
        ],
    }
    if continuous_violation and not violation_ranking:
        manifest["input"]["protected_surface_area_mm2"] = (
            "sum of triangle surface areas selected by the protected-face query"
        )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if violation_ranking:
        inference_note = (
            "The model predicts query feasibility and relative violation "
            "severity.\nIt does not predict violation area in mm^2.\n"
        )
    elif continuous_violation:
        inference_note = (
            "Provide protected_surface_area_mm2 with the query mask. The model\n"
            "predicts violation area in mm^2 and applies max(1, 1% * area).\n"
        )
    else:
        inference_note = "The model predicts a query feasibility probability.\n"
    (output_dir / "README.txt").write_text(
        "Load manifest.json, query_head_model.pt, and directions.npy together.\n"
        + inference_note
        + "The model output is a ranked candidate list. Always run deterministic\n"
        "geometry verification before accepting a pose. See\n"
        "docs/QUERY_CHECKPOINT_HANDOFF.md in the source repository.\n",
        encoding="utf-8",
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(export_bundle(args.checkpoint, args.output_dir, args.force))


if __name__ == "__main__":
    main()
