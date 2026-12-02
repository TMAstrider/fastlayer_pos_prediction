#!/usr/bin/env python3
"""Render condition/no-condition scenes with TMAstrider/BlenderToolbox."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


DEFAULT_TOOLBOX = Path("/mnt/panxin/.local/opt/BlenderToolbox")


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--toolbox-root", type=Path, default=DEFAULT_TOOLBOX)
    parser.add_argument("--resolution", type=int, default=900)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--limit", type=int)
    return parser.parse_args(argv)


def import_toolbox(root: Path):
    root = root.resolve()
    if not (root / "blendertoolbox").is_dir():
        raise FileNotFoundError(
            f"BlenderToolbox not found at {root}; clone "
            "https://github.com/TMAstrider/BlenderToolbox"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import blendertoolbox as bt

    return bt


def clear_materials(obj: bpy.types.Object) -> None:
    obj.data.materials.clear()


def set_transparency(obj: bpy.types.Object, alpha: float) -> None:
    material = obj.active_material
    if material is None or not material.use_nodes:
        return
    material.diffuse_color[3] = alpha
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Alpha"].default_value = alpha
    material.surface_render_method = "BLENDED"


def object_bounds(
    objects: list[bpy.types.Object],
) -> tuple[Vector, Vector, float]:
    points = []
    for obj in objects:
        points.extend(
            obj.matrix_world @ Vector(corner)
            for corner in obj.bound_box
        )
    low = Vector((
        min(point.x for point in points),
        min(point.y for point in points),
        min(point.z for point in points),
    ))
    high = Vector((
        max(point.x for point in points),
        max(point.y for point in points),
        max(point.z for point in points),
    ))
    return low, high, max(high - low)


def apply_materials(objects: dict[str, bpy.types.Object], bt) -> None:
    source = objects.get("source_mesh")
    if source is None:
        raise RuntimeError("scene has no source_mesh")
    source_color = bt.colorObj(
        [0.25, 0.43, 0.55, 0.14],
        H=0.50,
        S=0.56,
        V=0.95,
        B=0.0,
        C=0.0,
    )
    clear_materials(source)
    bt.setMat_transparent(
        source,
        source_color,
        alpha=0.18,
        transmission=0.06,
        roughness=0.52,
        visible_shadow=False,
    )
    set_transparency(source, 0.18)

    colors = {
        "protected_query_faces": bt.colorObj(
            [1.0, 0.12, 0.035, 1.0],
            H=0.50,
            S=0.96,
            V=1.0,
            B=0.02,
            C=0.08,
        ),
        "support_source_faces": bt.colorObj(
            [0.02, 0.63, 0.92, 1.0],
            H=0.50,
            S=0.93,
            V=1.0,
            B=0.02,
            C=0.08,
        ),
        "violating_support_faces": bt.colorObj(
            [1.0, 0.02, 0.55, 1.0],
            H=0.50,
            S=0.98,
            V=1.0,
            B=0.06,
            C=0.14,
        ),
    }
    strengths = {
        "protected_query_faces": 0.55,
        "support_source_faces": 0.40,
        "violating_support_faces": 1.10,
    }
    for name, color in colors.items():
        obj = objects.get(name)
        if obj is None:
            continue
        clear_materials(obj)
        bt.setMat_emission(obj, color, emission_strength=strengths[name])

    platform = objects.get("platform")
    if platform is not None:
        platform_color = bt.colorObj(
            [0.82, 0.88, 0.91, 0.10],
            H=0.50,
            S=0.18,
            V=0.92,
            B=0.0,
            C=0.0,
        )
        clear_materials(platform)
        bt.setMat_transparent(
            platform,
            platform_color,
            alpha=0.10,
            transmission=0.0,
            roughness=0.75,
            visible_shadow=False,
        )
        set_transparency(platform, 0.10)


def add_build_arrow(
    objects: dict[str, bpy.types.Object],
    bt,
) -> None:
    if "platform" not in objects and "source_mesh" not in objects:
        return
    source = objects["source_mesh"]
    low, high, size = object_bounds([source])
    x = high.x + 0.24 * size
    y = (low.y + high.y) / 2.0
    shaft_bottom = low.z + 0.08 * size
    shaft_top = low.z + 0.78 * size
    shaft_height = shaft_top - shaft_bottom
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=24,
        radius=0.006 * size,
        depth=shaft_height,
        location=(x, y, (shaft_bottom + shaft_top) / 2.0),
    )
    shaft = bpy.context.object
    shaft.name = "BuildUpArrowShaft"
    bpy.ops.mesh.primitive_cone_add(
        vertices=24,
        radius1=0.019 * size,
        radius2=0.0,
        depth=0.11 * size,
        location=(x, y, shaft_top + 0.055 * size),
    )
    tip = bpy.context.object
    tip.name = "BuildUpArrowTip"
    arrow_color = bt.colorObj(
        [0.93, 0.98, 1.0, 1.0],
        H=0.50,
        S=0.12,
        V=1.0,
        B=0.0,
        C=0.0,
    )
    for obj in (shaft, tip):
        clear_materials(obj)
        bt.setMat_emission(obj, arrow_color, emission_strength=0.35)


def setup_scene(glb_path: Path, bt, resolution: int, samples: int):
    bt.blenderInit(
        resolution,
        resolution,
        numSamples=samples,
        exposure=0.9,
        use_gpu=False,
    )
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    objects = {
        obj.name: obj
        for obj in bpy.context.scene.objects
        if obj.type == "MESH"
    }
    # Trimesh writes GLB in glTF's Y-up convention. Blender imports that
    # coordinate frame directly, so the intended XY platform becomes XZ.
    # Rotate the imported mesh objects back to the Z-up frame used here.
    for obj in objects.values():
        obj.rotation_mode = "XYZ"
        obj.rotation_euler.x -= math.pi / 2.0
    bpy.context.view_layer.update()
    apply_materials(objects, bt)
    add_build_arrow(objects, bt)

    part_objects = [
        obj for name, obj in objects.items()
        if name in {
            "source_mesh",
            "protected_query_faces",
            "support_source_faces",
            "violating_support_faces",
        }
    ]
    low, high, size = object_bounds(part_objects)
    center = (low + high) / 2.0
    camera_location = (
        center
        + Vector((1.25, -1.58, 1.45)).normalized() * size * 2.45
    )
    camera = bt.setCamera(
        tuple(camera_location),
        lookAtLocation=tuple(center),
        focalLength=58,
    )
    bt.setLight_sun(
        rotation_euler=(7.0, -28.0, -145.0),
        strength=2.7,
        shadow_soft_size=0.45,
    )
    bt.setLight_sun(
        rotation_euler=(-8.0, 22.0, 35.0),
        strength=0.8,
        shadow_soft_size=0.6,
    )
    bt.setLight_ambient(color=(0.075, 0.095, 0.12, 1.0))

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.view_settings.look = "AgX - Medium High Contrast"
    return camera


def render_scene(
    glb_path: Path,
    scene_root: Path,
    output_dir: Path,
    bt,
    resolution: int,
    samples: int,
) -> Path:
    camera = setup_scene(glb_path, bt, resolution, samples)
    image_path = output_dir / "images" / f"{glb_path.stem}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    blend_path = output_dir / "blends" / f"{glb_path.stem}.blend"
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    bt.renderImage(str(image_path), camera)
    print(f"saved_image={image_path}")
    print(f"saved_blend={blend_path}")
    return image_path


def main() -> None:
    args = parse_args()
    bt = import_toolbox(args.toolbox_root)
    scene_root = args.scene_root.resolve()
    output_dir = args.output_dir.resolve()
    manifest = json.loads(
        (scene_root / "scenes.json").read_text(encoding="utf-8")
    )
    cases = manifest["cases"]
    if args.limit is not None:
        cases = cases[:args.limit]
    jobs = [
        (case["case_id"], "query", case["query"]["glb"])
        for case in cases
    ]
    jobs.extend(
        (
            case["case_id"],
            mode,
            case["panels"][mode]["glb"],
        )
        for case in cases
        for mode in ("conditioned", "no_condition")
    )
    for index, (case_id, mode, relative_path) in enumerate(jobs, start=1):
        print(
            f"[{index}/{len(jobs)}] Rendering "
            f"{case_id} / {mode}"
        )
        render_scene(
            scene_root / relative_path,
            scene_root,
            output_dir,
            bt,
            args.resolution,
            args.samples,
        )
    print(f"Rendered {len(jobs)} BlenderToolbox images")


if __name__ == "__main__":
    main()
