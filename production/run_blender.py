"""Runs inside Blender (`blender -b -P production/run_blender.py -- <scene dir> <out.blend> [--preview]`).

Starts from factory settings with an empty scene, builds an `InputCamera` from
`camera.json` (OpenCV -> Blender, exact principal point via shift_x/shift_y),
creates the `scene` and `inferred` collections, imports the scene program and
calls `build(ctx)`, packs textures, saves the .blend, and optionally renders a
small CPU preview.

Never import this outside Blender: it needs `bpy`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix

# OpenCV camera (x right, y down, z forward) -> Blender camera (x right, y up, z back).
MAIN = Path(__file__).resolve().parents[1]  # models/materials is not in git: scripts/fetch_materials.py
CV_TO_BLENDER_CAM = np.diag([1.0, -1.0, -1.0, 1.0])


def input_camera(scene_dir: Path):
    """Create the InputCamera object from camera.json and set render resolution."""
    cam_json = json.loads((scene_dir / "camera.json").read_text())
    K = cam_json["K"]
    W, H = cam_json["width"], cam_json["height"]
    fx, fy = K[0][0], K[1][1]
    cx, cy = K[0][2], K[1][2]

    cd = bpy.data.cameras.new("InputCamera")
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.lens = fx / W * 36.0
    # Principal point offset, in square-pixel sensor units (fraction of the wide side).
    cd.shift_x = -(cx - W / 2.0) / W
    cd.shift_y = (cy - H / 2.0) / W * fx / fy
    cd.clip_start, cd.clip_end = 0.01, 10000.0

    cam = bpy.data.objects.new("InputCamera", cd)
    c2w = np.array(cam_json["cam_to_world"], dtype=np.float64) @ CV_TO_BLENDER_CAM
    cam.matrix_world = Matrix(c2w.tolist())
    bpy.context.scene.collection.objects.link(cam)

    sc = bpy.context.scene
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.resolution_percentage = 100
    # Non-square pixels: keep the wider intrinsic axis at scale 1.
    sc.render.pixel_aspect_y = fx / fy if fx > fy else 1.0
    sc.render.pixel_aspect_x = fy / fx if fy > fx else 1.0
    return cam, cam_json


def load_build(scene_dir: Path):
    spec = importlib.util.spec_from_file_location("_scene_build", scene_dir / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build"):
        raise AttributeError("build.py does not define build(ctx)")
    return module.build


def pack_textures():
    for image in bpy.data.images:
        if image.source == "FILE" and not image.packed_file:
            try:
                image.pack()
            except RuntimeError:
                pass


def preview(out_blend: Path):
    import os

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = int(os.environ.get("PRODUCTION_PREVIEW_SAMPLES", "16"))
    sc.cycles.use_denoising = True
    W = int(os.environ.get("PRODUCTION_PREVIEW_WIDTH", "320"))
    sc.render.resolution_y = max(1, round(W * sc.render.resolution_y / sc.render.resolution_x))
    sc.render.resolution_x = W
    sc.render.resolution_percentage = 100
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 6
    sc.render.image_settings.file_format = "PNG"
    out_png = out_blend.with_name(out_blend.stem + "_preview.png")
    sc.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    return out_png


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:]
    scene_dir = Path(argv[0]).resolve()
    out_blend = Path(argv[1]).resolve()
    do_preview = "--preview" in argv[2:]
    project_root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else scene_dir.parents[1]

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene

    for name in ("scene", "inferred"):
        col = bpy.data.collections.new(name)
        sc.collection.children.link(col)

    cam, cam_json = input_camera(scene_dir)

    scene_json_path = scene_dir / "scene.json"
    scene_data = json.loads(scene_json_path.read_text()) if scene_json_path.exists() else {}

    if scene_data.get("photo"):
        scene_data["photo"] = str((scene_dir / scene_data["photo"]).resolve())

    ctx = SimpleNamespace(
        dir=scene_dir,
        assets_dir=scene_dir / "assets",
        textures_dir=scene_dir / "textures",
        materials_dir=MAIN / "models/materials",
        camera=cam_json,
        scene=scene_data,
        collections={"scene": bpy.data.collections["scene"], "inferred": bpy.data.collections["inferred"]},
        input_camera=cam,
    )

    build = load_build(scene_dir)
    build(ctx)

    pack_textures()
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print("RUN_OK")

    if do_preview:
        png = preview(out_blend)
        print("PREVIEW_OK", png)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
