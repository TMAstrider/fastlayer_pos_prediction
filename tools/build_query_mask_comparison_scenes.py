#!/usr/bin/env python3
"""Build query-only, conditioned, and zero-mask Blender comparison scenes."""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

try:
    from tools.render_query_face_examples import build_query_payload
except ModuleNotFoundError:
    from render_query_face_examples import build_query_payload


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "labels/query_support_fast_source_only_932_100_v2"
DEFAULT_RULES = ROOT / "configs/support_rules_v0.json"
DEFAULT_ABLATION = ROOT / "reports/query_mask_ablation_2026-11-27.json"
DEFAULT_OUTPUT = ROOT / "reports/query_mask_comparison_scenes_2026-11-27"
DEFAULT_CASES = [
    ("shape_0044__468446cf9855", "all_recognized_internal_cylinders"),
    ("shape_0713__02a6234aad4c", "feature_internal_cylinder_0001"),
    ("shape_0088__98e30ca5df06", "all_recognized_internal_cylinders"),
    # Deliberately retained to show a current conditional-model failure.
    ("shape_0185__532dad4caf6e", "all_recognized_internal_cylinders"),
    ("shape_0206__da7fddf2e06b", "support_minimum_area_source_faces"),
    ("shape_0223__442a4ddd085a", "feature_internal_cylinder_0002"),
    ("shape_0767__40b4cb9a04ce", "all_recognized_internal_cylinders"),
    ("shape_0773__7a5c80b595a4", "support_minimum_area_source_faces"),
]


def find_label(dataset: Path, job_id: str) -> Path:
    for split in ("test", "dev", "fit"):
        path = dataset / split / f"{job_id}.json"
        if path.is_file():
            return path
    raise FileNotFoundError(f"{job_id} is absent from {dataset}")


def ablation_case(
    report: dict[str, Any],
    job_id: str,
    query_id: str,
) -> dict[str, Any]:
    return next(
        item
        for item in report["details"]
        if item["job_id"] == job_id and item["query_id"] == query_id
    )


def rotation_to_build_up(build_up: np.ndarray) -> np.ndarray:
    """Return a row-vector rotation that maps ``build_up`` to +Z."""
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


def oriented_vertices(
    vertices: np.ndarray,
    build_up: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Orient the part for printing and place its lowest point at Z=0."""
    rotation = rotation_to_build_up(build_up)
    transformed = np.asarray(vertices, dtype=np.float64) @ rotation.T
    transformed[:, 2] -= transformed[:, 2].min()
    return transformed, rotation


def highlight_geometry(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_indices: np.ndarray,
    node_name: str,
    offset_scale: float = 0.0025,
) -> tuple[trimesh.Trimesh, list[int]] | None:
    indices = np.unique(np.asarray(face_indices, dtype=np.int64))
    if not len(indices):
        return None
    triangles = np.asarray(vertices, dtype=np.float64)[faces[indices]]
    triangle_normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    triangle_normals /= np.maximum(
        np.linalg.norm(triangle_normals, axis=1, keepdims=True),
        1e-12,
    )
    scene_scale = float(
        np.linalg.norm(
            np.asarray(vertices).max(axis=0)
            - np.asarray(vertices).min(axis=0)
        )
    )
    triangles += (
        triangle_normals[:, None, :] * scene_scale * offset_scale
    )
    geometry = trimesh.Trimesh(
        vertices=triangles.reshape(-1, 3),
        faces=np.arange(len(indices) * 3, dtype=np.int64).reshape(-1, 3),
        process=False,
    )
    return geometry, indices.tolist()


def add_source_and_highlights(
    scene: trimesh.Scene,
    vertices: np.ndarray,
    faces: np.ndarray,
    protected_faces: np.ndarray,
    support_faces: np.ndarray | None,
) -> None:
    source = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    scene.add_geometry(source, node_name="source_mesh", geom_name="source_mesh")

    if support_faces is None:
        regular_protected = np.unique(protected_faces)
    else:
        protected = np.zeros(len(faces), dtype=bool)
        protected[np.unique(protected_faces)] = True
        support = np.zeros(len(faces), dtype=bool)
        support[np.unique(support_faces)] = True
        regular_protected = np.flatnonzero(protected & ~support)
    query = highlight_geometry(
        vertices,
        faces,
        regular_protected,
        "protected_query_faces",
        offset_scale=0.0030,
    )
    if query is not None:
        scene.add_geometry(
            query[0],
            node_name="protected_query_faces",
            geom_name="protected_query_faces",
        )
    if support_faces is None:
        return

    regular_support = np.flatnonzero(support & ~protected)
    violating_support = np.flatnonzero(support & protected)
    regular = highlight_geometry(
        vertices,
        faces,
        regular_support,
        "support_source_faces",
        offset_scale=0.0018,
    )
    if regular is not None:
        scene.add_geometry(
            regular[0],
            node_name="support_source_faces",
            geom_name="support_source_faces",
        )
    violating = highlight_geometry(
        vertices,
        faces,
        violating_support,
        "violating_support_faces",
        offset_scale=0.0042,
    )
    if violating is not None:
        scene.add_geometry(
            violating[0],
            node_name="violating_support_faces",
            geom_name="violating_support_faces",
        )


def add_platform(scene: trimesh.Scene, vertices: np.ndarray) -> None:
    low = vertices.min(axis=0)
    high = vertices.max(axis=0)
    extent = float(max(high[0] - low[0], high[1] - low[1], 1.0))
    thickness = max(0.015 * extent, 0.15)
    platform = trimesh.creation.cylinder(
        radius=0.54 * extent,
        height=thickness,
        sections=64,
    )
    platform.apply_translation([
        (low[0] + high[0]) / 2.0,
        (low[1] + high[1]) / 2.0,
        -thickness / 2.0,
    ])
    scene.add_geometry(
        platform,
        node_name="platform",
        geom_name="platform",
    )


def export_scene(scene: trimesh.Scene, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(path)


def query_feature_text(payload: dict[str, Any], query_id: str) -> str:
    query = next(
        item for item in payload["queries"]
        if item["query_id"] == query_id
    )
    feature = query.get("feature")
    if feature:
        return (
            f"Single recognized hole: D{float(feature['diameter_mm']):.2f} mm; "
            f"axis {float(feature['axis_to_build_axis_deg']):.1f} deg"
        )
    if query_id == "support_minimum_area_source_faces":
        return (
            "Automatic query: source faces at the minimum-support-area pose"
        )
    features = [
        item.get("feature")
        for item in payload["queries"]
        if item["query_id"].startswith("feature_")
        and item.get("feature")
    ]
    diameters = sorted({
        round(float(item["diameter_mm"]), 2)
        for item in features
    })
    if not diameters:
        return "recognized protected surfaces"
    shown = ", ".join(f"{value:.2f}" for value in diameters[:5])
    suffix = " mm" if len(diameters) <= 5 else " mm (first five)"
    return (
        f"Recognized holes/channels: {len(diameters)} diameters; "
        f"{shown}{suffix}"
    )


def build_case(
    item: dict[str, Any],
    dataset: Path,
    rules: Path,
    material: str,
    process_mode: str,
    output_dir: Path,
) -> dict[str, Any]:
    job_id = str(item["job_id"])
    query_id = str(item["query_id"])
    label_json = find_label(dataset, job_id)
    payload = build_query_payload(
        label_json,
        rules,
        material,
        process_mode,
    )
    vertices = np.asarray(payload["_vertices"], dtype=np.float64)
    faces = np.asarray(payload["_faces"], dtype=np.int64)
    protected_faces = np.asarray(
        payload["query_face_indices"][query_id],
        dtype=np.int64,
    )
    source_parts = payload["_source_parts_by_direction"]
    case_id = f"{job_id}__{query_id}"
    scene_dir = output_dir / "scene"

    query_scene = trimesh.Scene()
    add_source_and_highlights(
        query_scene,
        vertices,
        faces,
        protected_faces,
        None,
    )
    query_glb = scene_dir / f"{case_id}__query.glb"
    export_scene(query_scene, query_glb)

    panels = {}
    for mode in ("conditioned", "no_condition"):
        mode_item = item[mode]
        direction_index = int(mode_item["top1_direction_index"])
        build_up = np.asarray(mode_item["top1_build_up"], dtype=np.float64)
        support_faces = np.asarray(
            source_parts[direction_index],
            dtype=np.int64,
        )
        transformed, rotation = oriented_vertices(vertices, build_up)
        scene = trimesh.Scene()
        add_source_and_highlights(
            scene,
            transformed,
            faces,
            protected_faces,
            support_faces,
        )
        add_platform(scene, transformed)
        glb_path = scene_dir / f"{case_id}__{mode}.glb"
        export_scene(scene, glb_path)
        panels[mode] = {
            **mode_item,
            "glb": str(glb_path.relative_to(output_dir)),
            "rotation_input_to_build": rotation.tolist(),
        }

    query = next(
        value for value in payload["queries"]
        if value["query_id"] == query_id
    )
    return {
        "case_id": case_id,
        "job_id": job_id,
        "query_id": query_id,
        "query_text": item["query_text"],
        "mesh_path": payload["mesh_path"],
        "triangle_count": int(payload["triangle_count"]),
        "selected_face_count": int(query["selected_face_count"]),
        "selected_area_mm2": float(query["selected_area_mm2"]),
        "query_mask_point_count": int(query["query_mask_point_count"]),
        "feature_text": query_feature_text(payload, query_id),
        "condition_oracle_area_mm2": item["condition_oracle_area_mm2"],
        "query": {
            "glb": str(query_glb.relative_to(output_dir)),
        },
        "panels": panels,
    }


def write_readme(
    cases: list[dict[str, Any]],
    report: dict[str, Any],
    output_dir: Path,
) -> None:
    summary = report["paired_summary"]
    rows = []
    for case in cases:
        conditioned = case["panels"]["conditioned"]
        no_condition = case["panels"]["no_condition"]
        rows.append(
            "| `{}` | `{}` | {} | {} | {} | {} | {} |".format(
                case["job_id"],
                case["query_id"],
                "yes" if conditioned["top1_actual_feasible"] else "no",
                conditioned["top1_violation_count"],
                "yes" if no_condition["top1_actual_feasible"] else "no",
                no_condition["top1_violation_count"],
                (
                    "conditioned"
                    if conditioned["top1_actual_feasible"]
                    and not no_condition["top1_actual_feasible"]
                    else "zero-mask"
                    if no_condition["top1_actual_feasible"]
                    and not conditioned["top1_actual_feasible"]
                    else "same verdict"
                ),
            )
        )
    text = f"""# Query mask ablation: concrete parts

本次对比使用同一个 checkpoint、同一组 256 个候选方向、同一套预测面积排序。
唯一变化是 query head 的输入：

- **conditioned**：输入用户保护面的真实 query point mask。
- **no condition**：同一模型，但把 query point mask 全部置零。
- 最终标签只检查 `source_only`：保护面自己成为支撑源面即视为违规。

## 100 件 held-out 汇总

| 指标 | Conditioned | Zero mask |
|---|---:|---:|
| Top-1 真实可行 | {100 * report['conditioned_metrics']['top1_exact_verified_feasible_rate']:.1f}% | {100 * report['no_condition_metrics']['top1_exact_verified_feasible_rate']:.1f}% |
| Top-5 条件 oracle 覆盖 | {100 * report['conditioned_metrics']['top5_condition_oracle_coverage_rate']:.1f}% | {100 * report['no_condition_metrics']['top5_condition_oracle_coverage_rate']:.1f}% |
| 无解 query 识别 | {100 * report['conditioned_metrics']['no_feasible_detection_rate']:.1f}% | {100 * report['no_condition_metrics']['no_feasible_detection_rate']:.1f}% |

495 个有解 query 的配对结果：

- Conditioned 正确而 zero mask 错误的 Top-1：{summary['top1_conditioned_only']}
- Zero mask 正确而 conditioned 错误的 Top-1：{summary['top1_zero_only']}
- 两者都正确的 Top-1：{summary['top1_both']}
- Conditioned 正确而 zero mask 错误的 Top-5 覆盖：{summary['top5_conditioned_only']}

## 具体零件

| Part | Query | Cond. feasible | Cond. violating source faces | no-query feasible | no-query violating source faces | Top-1 advantage |
|---|---|---:|---:|---:|---:|---|
{chr(10).join(rows)}

`shape_0185__532dad4caf6e` 被有意保留为失败案例：条件模型选择了 protected
faces 自己需要支撑的方向，而 zero-mask 的 Top-1 在该 query 上反而可行。

红/橙面是用户保护区域，青色是普通支撑源面，洋红色是“支撑源面与保护面重叠”
的实际违规区域。条件与无条件面板都已经被旋转到各自推荐的构建方向，平台为
世界坐标 Z=0。

GLB 和 `.blend` 文件都保留，可在 Blender 中继续旋转、换材质或单独检查面。

## 固定流水线

完整流程使用：

```bash
tools/run_query_mask_comparison_pipeline.sh
```

默认生成当前 8 个案例；`--reevaluate` 会重算配对指标，重复传入
`--case JOB_ID QUERY_ID` 可以替换默认案例。
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def make_archive(output_dir: Path) -> Path:
    archive_path = output_dir.with_suffix(".zip")
    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(output_dir.parent))
    return archive_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--ablation", type=Path, default=DEFAULT_ABLATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--case",
        nargs=2,
        action="append",
        metavar=("JOB_ID", "QUERY_ID"),
    )
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    report = json.loads(args.ablation.resolve().read_text(encoding="utf-8"))
    manifest = json.loads(
        (dataset / "manifest.json").read_text(encoding="utf-8")
    )
    selected_cases = args.case or DEFAULT_CASES
    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "scene").mkdir(parents=True)

    cases = []
    for job_id, query_id in selected_cases:
        print(f"Building {job_id} / {query_id}")
        item = ablation_case(report, job_id, query_id)
        cases.append(build_case(
            item,
            dataset,
            args.rules.resolve(),
            str(manifest["material"]),
            str(manifest["mode"]),
            output_dir,
        ))

    scene_manifest = {
        "definition": report["definition"],
        "comparison_report": str(args.ablation.resolve()),
        "cases": cases,
    }
    (output_dir / "scenes.json").write_text(
        json.dumps(scene_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_readme(cases, report, output_dir)
    archive_path = make_archive(output_dir)
    print(json.dumps({
        "output_dir": str(output_dir),
        "archive": str(archive_path),
        "cases": len(cases),
        "scenes": len(cases) * 3,
    }, indent=2))


if __name__ == "__main__":
    main()
