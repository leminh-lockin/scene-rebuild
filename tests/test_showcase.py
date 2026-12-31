"""End-to-end showcase on a tiny generated room, CPU only."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest

from production import render, showcase

BLENDER = os.environ.get("BLENDER") or str(Path.home() / ".local/opt/blender-5.3.1-linux-x64/blender")
pytestmark = pytest.mark.skipif(not (Path(BLENDER).exists() and Path(render.FFMPEG).exists()),
                                reason="needs Blender and ffmpeg")

# A 6 x 6 m room with three pieces of furniture; argv: folder. new.blend has an unpacked file texture,
# old.blend is the same room at another scale with its own differently named camera.
BUILD = '''
import bpy, sys, math
from mathutils import Vector
out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
image = bpy.data.images.new("tex", 8, 8)
image.filepath_raw, image.file_format = out + "/tex.png", "PNG"
image.save()
bpy.data.images.remove(image)
mat = bpy.data.materials.new("textured"); mat.use_nodes = True
node = mat.node_tree.nodes.new("ShaderNodeTexImage")
node.image = bpy.data.images.load(out + "/tex.png")
mat.node_tree.links.new(node.outputs[0], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])

def box(name, kind, at, size):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    o = bpy.context.object
    o.scale, o.name = size, name
    o["sr_id"], o["sr_kind"] = name, kind
    o.data.materials.append(mat)

box("floor", "architecture", (0, 0, -.05), (6, 6, .1))
for i, (x, y, w, d) in enumerate(((0, 3, 6, .2), (0, -3, 6, .2), (3, 0, .2, 6), (-3, 0, .2, 6))):
    box(f"wall{i}", "architecture", (x, y, 1.5), (w, d, 3))
box("sofa", "furniture", (-.9, 1.0, .4), (1.4, .6, .8))
box("chair", "furniture", (.9, .8, .4), (.6, .6, .8))
box("table", "furniture", (0, -.1, .25), (.8, .5, .5))
box("cup", "prop", (0, -.1, .55), (.1, .1, .1))
lamp = bpy.data.lights.new("lamp", "POINT"); lamp.energy, lamp.color = 80, (1, .9, .8)
ob = bpy.data.objects.new("lamp", lamp); sc.collection.objects.link(ob); ob.location = (0, 0, 2.6)
sc.world = bpy.data.worlds.new("sky"); sc.world.use_nodes = True

def camera(name, scale):
    cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    sc.collection.objects.link(cam)
    cam.data.lens = 22
    cam.location = Vector((0, -2.7, 1.7)) * scale
    cam.rotation_euler = (math.radians(72), 0, 0)
    sc.camera = cam
    return cam

sc.render.resolution_x, sc.render.resolution_y = 64, 48
cam = camera("InputCamera", 1)
bpy.ops.wm.save_as_mainfile(filepath=out + "/new.blend")
bpy.data.objects.remove(cam)
bpy.context.view_layer.update()
for o in list(sc.collection.all_objects):
    o.location *= .5
    if o.type == "MESH": o.scale *= .5
camera("SourceCamera", .5)
bpy.ops.wm.save_as_mainfile(filepath=out + "/old.blend")
print("BUILT")
'''


def test_showcase_end_to_end_and_resume(tmp_path):
    (tmp_path / "build.py").write_text(BUILD)
    built = subprocess.run([BLENDER, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1", "-P",
                            str(tmp_path / "build.py"), "--", str(tmp_path)],
                           capture_output=True, text=True, timeout=30)
    assert "BUILT" in built.stdout, built.stdout + built.stderr
    Image.new("RGB", (64, 48), (90, 80, 70)).save(tmp_path / "photo.png")
    (tmp_path / "scene.json").write_text(json.dumps({"photo": str(tmp_path / "photo.png")}))
    (tmp_path / "camera.json").write_text("{}")   # no walk: the path is built automatically
    out = tmp_path / "out"
    args = [str(tmp_path / "new.blend"), str(tmp_path), "--old", str(tmp_path / "old.blend"), "-o", str(out),
            "--width", "64", "--samples", "1", "--walk-frames", "4", "--walk-width", "64"]
    assert showcase.main(args) == 0

    report = json.loads((out / "showcase.json").read_text())
    files = report["files"]
    for name in ("scene.blend", "before_after.png", "before_after_45.png", "still_input.png", "still_wide_1.png",
                 "still_wide_2.png", "still_evening.png", "still_rearranged.png", "walk.mp4"):
        assert (out / name).stat().st_size > 0 and "seconds" in files[name], name
    assert files["scene.blend"]["images"] == 1 and files["scene.blend"]["missing"] == []
    assert files["views/old_input.png"]["median_depth"] == pytest.approx(
        files["views/new_input.png"]["median_depth"] / 2, rel=.02)
    for name in ("still_wide_1.png", "still_wide_2.png"):
        eye = np.array(files[name]["camera"]["cam_to_world"])[:3, 3]
        assert abs(eye[0]) < 2.9 and abs(eye[1]) < 2.9 and eye[2] == pytest.approx(1.6)
    a, b = (np.array(files[f"still_wide_{i}.png"]["camera"]["cam_to_world"])[:2, 3] for i in (1, 2))
    assert a @ b < 0   # opposite corners
    moved = files["still_rearranged.png"]["moved"]
    assert moved and {m["id"] for m in moved} <= {"sofa", "chair", "table"}
    assert all(m["with"] == ["cup"] for m in moved if m["id"] == "table")
    assert files["walk.mp4"]["camera"]["source"] == "automatic" and files["walk.mp4"]["camera"]["frames"] == 4
    assert not list(out.glob("_*"))

    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file() and p.name != "showcase.json"}
    assert showcase.main(args) == 0
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in stamps.items())
    assert json.loads((out / "showcase.json").read_text())["files"] == files

    # A run that died after rendering: the picture is skipped, its record is recovered from the journal.
    record = report["files"].pop("still_input.png")
    report["files"]["scene.blend"].pop("images")
    (out / "showcase.json").write_text(json.dumps(report))
    (out / "_records_new.jsonl").write_text(json.dumps({"file": "still_input.png", **record}) + "\n")
    assert showcase.main(args) == 0
    again = json.loads((out / "showcase.json").read_text())["files"]
    assert again["still_input.png"] == record and again["scene.blend"]["images"] == 1
    assert not list(out.glob("_*"))
