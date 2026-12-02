#!/usr/bin/env python3
"""Render automatically generated query regions on their source meshes.

The fast query dataset intentionally omits bulky per-direction face arrays.
This diagnostic rebuilds the deterministic query definitions from the source
mesh and renders the actual triangles selected by each query.
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

try:
    from tools.build_query_support_labels import (
        source_only_source_faces_by_direction,
    )
    from tools.generate_simplified_supports import (
        process_config,
        read_mesh,
        triangle_geometry,
    )
    from tools.recognize_part_features import recognize_features
except ModuleNotFoundError:
    from build_query_support_labels import source_only_source_faces_by_direction
    from generate_simplified_supports import (
        process_config,
        read_mesh,
        triangle_geometry,
    )
    from recognize_part_features import recognize_features


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABEL = (
    ROOT
    / "labels/query_support_fast_source_only_932_100_v2/test"
    / "shape_0100__7795faa71d1e.json"
)
DEFAULT_RULES = ROOT / "configs/support_rules_v0.json"
DEFAULT_OUTPUT = ROOT / "reports/query_face_examples_2026-11-26"


def _query_face_indices(
    query: dict[str, Any],
    recognized: dict[str, Any],
    source_parts: list[np.ndarray],
    minimum_area_index: int,
) -> tuple[np.ndarray, str]:
    query_id = str(query["query_id"])
    features = {
        str(feature["feature_id"]): np.asarray(
            feature["face_indices"],
            dtype=np.int64,
        )
        for feature in recognized.get("features", [])
    }
    if query_id.startswith("feature_"):
        feature_id = query_id.removeprefix("feature_")
        return features[feature_id], f"recognized cylinder {feature_id}"
    if query_id == "all_recognized_internal_cylinders":
        parts = [faces for faces in features.values() if len(faces)]
        return np.unique(np.concatenate(parts)), "union of recognized cylinders"
    if query_id == "support_minimum_area_source_faces":
        return source_parts[minimum_area_index], "support sources at minimum-area pose"
    if query_id == "all_support_source_faces":
        return np.unique(np.concatenate(source_parts)), "union over all sampled poses"
    explicit = query.get("no_support", {}).get("face_indices")
    if explicit is not None:
        return np.asarray(explicit, dtype=np.int64), "explicit face selection"
    raise ValueError(f"cannot reconstruct query {query_id!r}")


def build_query_payload(
    label_json: Path,
    rules_path: Path,
    material: str,
    process_mode: str,
) -> dict[str, Any]:
    metadata = json.loads(label_json.read_text(encoding="utf-8"))
    mesh_path = Path(metadata["mesh_path"])
    vertices, faces = read_mesh(mesh_path)
    face_normals, face_areas = triangle_geometry(vertices, faces)[1:]
    with np.load(Path(metadata["label_file"])) as label_data:
        directions = np.asarray(label_data["directions"], dtype=np.float64)
        projected_area = np.asarray(
            label_data["projected_area_mm2"],
            dtype=np.float64,
        )
        points = np.asarray(label_data["points"], dtype=np.float64)
        query_point_offsets = np.asarray(
            label_data["query_point_offsets"],
            dtype=np.int64,
        )
        packed_query_points = np.asarray(
            label_data["query_point_indices"],
            dtype=np.int64,
        )

    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    limits = process_config(rules, material, process_mode)
    recognized = recognize_features(
        vertices,
        faces,
        build_up=np.asarray([0.0, 0.0, 1.0]),
        small_hole_diameter_mm=limits[
            "horizontal_hole_diameter_threshold_mm"
        ],
    )
    source_parts = source_only_source_faces_by_direction(
        directions,
        face_normals,
        face_areas,
        recognized,
        limits,
    )
    minimum_area_index = int(np.argmin(projected_area))

    features_by_id = {
        str(feature["feature_id"]): feature
        for feature in recognized.get("features", [])
    }
    queries = []
    for query_index, query in enumerate(metadata["queries"]):
        selected_faces, definition = _query_face_indices(
            query,
            recognized,
            source_parts,
            minimum_area_index,
        )
        selected_faces = np.unique(selected_faces.astype(np.int64))
        expected = int(
            query.get("no_support", {}).get("direct_face_count", -1)
        )
        if expected >= 0 and expected != len(selected_faces):
            raise ValueError(
                f"{query['query_id']} reconstructed {len(selected_faces)} "
                f"faces; expected {expected}"
            )
        selected_vertices = vertices[faces[selected_faces]].reshape(-1, 3)
        feature = features_by_id.get(
            str(query.get("feature_id", ""))
        )
        query_summary = {
            "query_index": query_index,
            "query_id": str(query["query_id"]),
            "definition": definition,
            "query_text": str(query.get("query_text", "")),
            "selected_face_count": int(len(selected_faces)),
            "selected_face_fraction": float(len(selected_faces) / len(faces)),
            "selected_area_mm2": float(face_areas[selected_faces].sum()),
            "selected_bbox_min_mm": selected_vertices.min(axis=0).tolist(),
            "selected_bbox_max_mm": selected_vertices.max(axis=0).tolist(),
            "selected_centroid_mm": selected_vertices.mean(axis=0).tolist(),
            "feasible_direction_count": int(
                metadata["feasible_counts"][query_index]
            ),
            "candidate_direction_count": int(len(directions)),
            "query_mask_point_count": int(
                query_point_offsets[query_index + 1]
                - query_point_offsets[query_index]
            ),
            "feature": (
                {
                    key: feature[key]
                    for key in (
                        "diameter_mm",
                        "axis_length_mm",
                        "axis_input",
                        "axis_to_build_axis_deg",
                        "confidence",
                    )
                }
                if feature
                else None
            ),
        }
        queries.append(query_summary)

    return {
        "label_json": str(label_json.resolve()),
        "label_file": str(Path(metadata["label_file"]).resolve()),
        "mesh_path": str(mesh_path.resolve()),
        "job_id": str(metadata["job_id"]),
        "material": material,
        "process_mode": process_mode,
        "limits": limits,
        "triangle_count": int(len(faces)),
        "vertex_count": int(len(vertices)),
        "minimum_area_direction": directions[minimum_area_index].tolist(),
        "minimum_projected_area_mm2": float(projected_area[minimum_area_index]),
        "queries": queries,
        "_vertices": vertices,
        "_faces": faces,
        "_face_areas": face_areas,
        "_points": points,
        "_source_parts_by_direction": source_parts,
        "_query_point_indices": {
            str(metadata["queries"][query_index]["query_id"]): packed_query_points[
                query_point_offsets[query_index]:
                query_point_offsets[query_index + 1]
            ]
            for query_index in range(len(metadata["queries"]))
        },
        "query_face_indices": {
            query_summary["query_id"]: _query_face_indices(
                metadata["queries"][query_summary["query_index"]],
                recognized,
                source_parts,
                minimum_area_index,
            )[0]
            for query_summary in queries
        },
    }


def _view_for_query(
    query: dict[str, Any],
    fallback_elevation: float,
    fallback_azimuth: float,
) -> tuple[float, float]:
    feature = query.get("feature")
    if feature:
        axis = np.asarray(feature["axis_input"], dtype=np.float64)
        axis /= np.linalg.norm(axis)
        return (
            float(np.degrees(np.arcsin(np.clip(axis[2], -1.0, 1.0)))),
            float(np.degrees(np.arctan2(axis[1], axis[0]))),
        )
    return fallback_elevation, fallback_azimuth


def _display_vertices(vertices: np.ndarray) -> np.ndarray:
    center = (
        np.asarray(vertices, dtype=np.float64).min(axis=0)
        + np.asarray(vertices, dtype=np.float64).max(axis=0)
    ) / 2.0
    return np.asarray(vertices, dtype=np.float64) - center


def _style_axis(
    axis: Any,
    displayed_vertices: np.ndarray,
    elevation: float,
    azimuth: float,
) -> None:
    low = displayed_vertices.min(axis=0)
    high = displayed_vertices.max(axis=0)
    pad = max(float((high - low).max()) * 0.08, 0.5)
    axis.set_xlim(low[0] - pad, high[0] + pad)
    axis.set_ylim(low[1] - pad, high[1] + pad)
    axis.set_zlim(low[2] - pad, high[2] + pad)
    axis.set_box_aspect(np.maximum(high - low, 1e-6))
    axis.set_proj_type("ortho")
    axis.view_init(elev=elevation, azim=azimuth)
    axis.set_axis_off()


def _draw_panel(
    axis: Any,
    triangles: np.ndarray,
    selected_triangles: np.ndarray,
    displayed_vertices: np.ndarray,
    elevation: float,
    azimuth: float,
    isolate: bool,
    query_points: np.ndarray,
) -> None:
    base_alpha = 0.025 if isolate else 0.11
    axis.add_collection3d(Poly3DCollection(
        triangles,
        facecolors=(0.48, 0.57, 0.64, base_alpha),
        edgecolors=(0.30, 0.38, 0.44, 0.05 if isolate else 0.12),
        linewidths=0.08,
    ))
    axis.add_collection3d(Poly3DCollection(
        selected_triangles,
        facecolors=(0.94, 0.28, 0.12, 0.88),
        edgecolors=(0.58, 0.06, 0.03, 0.45),
        linewidths=0.16,
    ))
    centers = selected_triangles.mean(axis=1)
    axis.scatter(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],
        color="#f04b2d",
        s=0.45 if len(centers) > 2000 else 1.4,
        alpha=0.65,
        depthshade=False,
    )
    if not isolate and len(query_points):
        axis.scatter(
            query_points[:, 0],
            query_points[:, 1],
            query_points[:, 2],
            color="#1467d8",
            edgecolors="#f7fbfd",
            linewidths=0.35,
            s=13 if len(query_points) < 500 else 2,
            alpha=0.95,
            depthshade=False,
        )
    _style_axis(axis, displayed_vertices, elevation, azimuth)


def render_png(
    payload: dict[str, Any],
    output_path: Path,
) -> None:
    vertices = np.asarray(payload["_vertices"])
    faces = np.asarray(payload["_faces"])
    displayed = _display_vertices(vertices)
    triangles = displayed[faces]
    queries = payload["queries"]
    fallback_views = {
        "all_recognized_internal_cylinders": (25.0, -52.0),
        "support_minimum_area_source_faces": (-30.0, -55.0),
        "all_support_source_faces": (24.0, -48.0),
    }

    figure = plt.figure(figsize=(13.5, 3.15 * len(queries) + 1.25))
    figure.patch.set_facecolor("#f5f7f8")
    figure.suptitle(
        f"Automatic query locations on the source mesh | {payload['job_id']}",
        fontsize=16,
        fontweight="medium",
        y=0.995,
    )
    for row, query in enumerate(queries, start=1):
        elevation, azimuth = _view_for_query(
            query,
            *fallback_views.get(
                query["query_id"],
                (24.0, -52.0),
            ),
        )
        selected_faces = np.asarray(
            payload["query_face_indices"][query["query_id"]],
            dtype=np.int64,
        )
        selected_triangles = triangles[selected_faces]
        displayed_points = (
            np.asarray(payload["_points"], dtype=np.float64)
            - (
                vertices.min(axis=0) + vertices.max(axis=0)
            ) / 2.0
        )
        query_points = displayed_points[
            np.asarray(
                payload["_query_point_indices"][query["query_id"]],
                dtype=np.int64,
            )
        ]
        fraction = 100.0 * float(query["selected_face_fraction"])
        title = (
            f"{query['query_id']}\n"
            f"{query['selected_face_count']:,} / "
            f"{payload['triangle_count']:,} faces "
            f"({fraction:.1f}%) | "
            f"{query['feasible_direction_count']} / "
            f"{query['candidate_direction_count']} feasible | "
            f"{query['query_mask_point_count']} mask points"
        )
        for column, isolate in enumerate((False, True)):
            axis = figure.add_subplot(
                len(queries),
                2,
                (row - 1) * 2 + column + 1,
                projection="3d",
            )
            _draw_panel(
                axis,
                triangles,
                selected_triangles,
                displayed,
                elevation,
                azimuth,
                isolate,
                query_points,
            )
            if column == 0:
                axis.set_title(
                    f"mesh context\n{title}",
                    fontsize=11,
                    pad=5,
                )
            else:
                axis.set_title(
                    "query faces isolated",
                    fontsize=11,
                    pad=5,
                )
    figure.text(
        0.5,
        0.006,
        (
            "Orange = protected faces; blue = query-mask points seen by the "
            "network. The second column suppresses most surrounding surface. "
            "Feasible count uses the current source-only label semantics."
        ),
        ha="center",
        fontsize=9,
        color="#4b5a63",
    )
    figure.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.905,
        bottom=0.025,
        hspace=0.10,
        wspace=0.01,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=180,
        facecolor=figure.get_facecolor(),
        bbox_inches="tight",
    )
    plt.close(figure)


def render_individual_png(
    payload: dict[str, Any],
    query: dict[str, Any],
    output_path: Path,
) -> None:
    vertices = np.asarray(payload["_vertices"])
    faces = np.asarray(payload["_faces"])
    displayed = _display_vertices(vertices)
    triangles = displayed[faces]
    selected_faces = np.asarray(
        payload["query_face_indices"][query["query_id"]],
        dtype=np.int64,
    )
    selected_triangles = triangles[selected_faces]
    displayed_points = (
        np.asarray(payload["_points"], dtype=np.float64)
        - (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0
    )
    query_points = displayed_points[
        np.asarray(
            payload["_query_point_indices"][query["query_id"]],
            dtype=np.int64,
        )
    ]
    elevation, azimuth = _view_for_query(
        query,
        18.0 if "support" not in query["query_id"] else -28.0,
        -52.0,
    )
    figure = plt.figure(figsize=(12, 5.6), facecolor="#f5f7f8")
    for index, isolate in enumerate((False, True), start=1):
        axis = figure.add_subplot(1, 2, index, projection="3d")
        _draw_panel(
            axis,
            triangles,
            selected_triangles,
            displayed,
            elevation,
            azimuth,
            isolate,
            query_points,
        )
        axis.set_title(
            "mesh context" if not isolate else "query faces isolated",
            fontsize=12,
        )
    figure.suptitle(
        f"{query['query_id']} | "
        f"{query['selected_face_count']:,} faces | "
        f"{query['feasible_direction_count']} feasible directions",
        fontsize=14,
    )
    figure.tight_layout(rect=(0.01, 0.04, 0.99, 0.93), w_pad=0.1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=200,
        facecolor=figure.get_facecolor(),
        bbox_inches="tight",
    )
    plt.close(figure)


def export_glb(
    payload: dict[str, Any],
    query: dict[str, Any],
    output_path: Path,
) -> None:
    vertices = np.asarray(payload["_vertices"], dtype=np.float64)
    faces = np.asarray(payload["_faces"], dtype=np.int64)
    selected_faces = np.asarray(
        payload["query_face_indices"][query["query_id"]],
        dtype=np.int64,
    )
    base = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    base.visual.face_colors = np.tile(
        np.asarray([135, 151, 163, 80], dtype=np.uint8),
        (len(faces), 1),
    )
    highlight = trimesh.Trimesh(
        vertices=vertices,
        faces=faces[selected_faces],
        process=False,
    )
    highlight.visual.face_colors = np.tile(
        np.asarray([240, 75, 45, 255], dtype=np.uint8),
        (len(selected_faces), 1),
    )
    scene = trimesh.Scene()
    scene.add_geometry(base, node_name="source_mesh", geom_name="source_mesh")
    scene.add_geometry(
        highlight,
        node_name="protected_query_faces",
        geom_name="protected_query_faces",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(output_path)


def write_summary(
    payload: dict[str, Any],
    output_dir: Path,
) -> Path:
    summary = {
        key: value
        for key, value in payload.items()
        if not key.startswith("_") and key != "query_face_indices"
    }
    for query in summary["queries"]:
        query["png"] = f"images/{query['query_id']}.png"
        query["glb"] = f"scene/{query['query_id']}.glb"
    path = output_dir / "query_locations.json"
    path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def write_readme(payload: dict[str, Any], output_dir: Path) -> None:
    rows = []
    for query in payload["queries"]:
        rows.append(
            "| `{}` | {:,} | {:.1f}% | {} / {} |".format(
                query["query_id"],
                query["selected_face_count"],
                100.0 * query["selected_face_fraction"],
                query["feasible_direction_count"],
                query["candidate_direction_count"],
            )
        )
    text = f"""# Query face examples

Source mesh:

- Job: `{payload['job_id']}`
- Mesh: `{payload['mesh_path']}`
- Triangles: {payload['triangle_count']:,}
- Vertices: {payload['vertex_count']:,}

Orange faces are the exact protected-face selections encoded by the query.
Blue points are the sampled network-input points that receive the query mask.
The PNG files show the original source mesh in its input coordinate frame.
The GLB files can be opened directly in Blender for orbiting or material edits.

| Query | Protected faces | Share | Source-only feasible |
|---|---:|---:|---:|
{chr(10).join(rows)}

`all_support_source_faces` is a deliberately impossible stress query: its
union contains every face used as a support source by at least one sampled
direction, so no direction can avoid all selected faces.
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
    parser.add_argument("--label-json", type=Path, default=DEFAULT_LABEL)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--material")
    parser.add_argument("--process-mode")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "images").mkdir(parents=True)
    (output_dir / "scene").mkdir(parents=True)

    manifest_path = args.label_json.resolve().parent.parent / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    material = args.material or manifest.get("material") or "AlSi10Mg"
    process_mode = (
        args.process_mode
        or manifest.get("mode")
        or "standard"
    )
    payload = build_query_payload(
        args.label_json.resolve(),
        args.rules.resolve(),
        material,
        process_mode,
    )
    render_png(payload, output_dir / "images/00_query_location_montage.png")
    for query in payload["queries"]:
        render_individual_png(
            payload,
            query,
            output_dir / "images" / f"{query['query_id']}.png",
        )
        export_glb(
            payload,
            query,
            output_dir / "scene" / f"{query['query_id']}.glb",
        )
    write_summary(payload, output_dir)
    write_readme(payload, output_dir)
    archive_path = make_archive(output_dir)
    print(json.dumps({
        "output_dir": str(output_dir),
        "archive": str(archive_path),
        "queries": len(payload["queries"]),
        "mesh_triangles": payload["triangle_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
