"""Tests for the multi-view renderer, walk encoder and compare sheet.

All CPU, a tiny scene, no GPU. A real headless Blender render is exercised when
Blender is present (it takes ~2 s on the 64x48 scene); otherwise that one test
skips and the Blender subprocess is stubbed instead. The pure parts (pose
resolution, walk smoothing, the contact sheet) run without Blender.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from production import compare, orbit, render


# --------------------------------------------------------------------------- helpers
TINY_CAMERA = {
    "width": 64, "height": 48,
    "K": [[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]],
    # OpenCV cam_to_world: camera at (0,-4,1.5) looking +Y, Z up.
    "cam_to_world": [[1, 0, 0, 0], [0, 0, 1, -4.0], [0, -1, 0, 1.5], [0, 0, 0, 1]],
    "metres_per_unit": 1.0,
    "median_depth": 4.0,
}

BLENDER = os.environ.get("BLENDER") or str(Path.home() / ".local/opt/blender-5.3.1-linux-x64/blender")
HAS_BLENDER = Path(BLENDER).exists()
HAS_FFMPEG = Path(render.FFMPEG).exists()

TINY_BUILD = '''
import bpy, sys
import numpy as np
from mathutils import Matrix
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
# An architecture wall between the camera (y=-4) and the pivot (y=0), at y=-1.5.
bpy.ops.mesh.primitive_plane_add(size=10, location=(0, -1.5, 1.5), rotation=(1.5708, 0, 0))
wall = bpy.context.active_object
wall["sr_kind"] = "architecture"; wall["sr_id"] = "wall"
sc.collection.objects.link(bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN")))
cd = bpy.data.cameras.new("InputCamera")
cam = bpy.data.objects.new("InputCamera", cd)
sc.collection.objects.link(cam)
m = np.eye(4); m[:3,0]=[1,0,0]; m[:3,1]=[0,0,-1]; m[:3,2]=[0,1,0]; m[:3,3]=[0,-4,1.5]
cam.matrix_world = Matrix((m @ np.diag([1,-1,-1,1.0])).tolist())
sc.camera = cam
sc.render.resolution_x = 64; sc.render.resolution_y = 48
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--")+1:][0], compress=True)
print("TINY_OK")
'''


def _make_tiny_blend(tmp_path: Path) -> Path:
    script = tmp_path / "tiny_build.py"
    script.write_text(TINY_BUILD)
    blend = tmp_path / "tiny.blend"
    r = subprocess.run(
        [BLENDER, "-b", "--python-exit-code", "1", "-P", str(script), "--", str(blend)],
        capture_output=True, text=True, timeout=40,
    )
    assert "TINY_OK" in r.stdout, r.stdout + r.stderr
    return blend


def _write_camera(tmp_path: Path, extra=None) -> Path:
    data = dict(TINY_CAMERA)
    if extra:
        data.update(extra)
    p = tmp_path / "camera.json"
    p.write_text(json.dumps(data))
    return p


def _tiny_png(path: Path, color=(120, 60, 30), size=(64, 48)):
    Image.new("RGB", size, color).save(path)


# --------------------------------------------------------------------------- pose resolution (pure)
def test_resolve_views_orbit_matches_orbit_module():
    views = render.resolve_views(["input", "yaw-15", "yaw15"], TINY_CAMERA, [])
    names = [v["name"] for v in views]
    assert names == ["input", "yaw-15", "yaw15"]
    assert views[0]["kind"] == "input"
    c2w = np.asarray(TINY_CAMERA["cam_to_world"], dtype=float)
    pivot = orbit.pivot_from_depth(c2w, TINY_CAMERA["median_depth"])
    expect = orbit.orbit_pose(c2w, -15.0, pivot=pivot)
    assert np.allclose(np.asarray(views[1]["cam_to_world"]), expect)


def test_resolve_views_defers_when_no_median_depth():
    cam = {k: v for k, v in TINY_CAMERA.items() if k != "median_depth"}
    views = render.resolve_views(["yaw30"], cam, [])
    assert views[0]["kind"] == "orbit"
    assert views[0]["cam_to_world"] is None  # Blender resolves it from a centre ray-cast
    assert views[0]["yaw"] == 30.0


def test_resolve_views_wide_from_extra_json():
    extra = [{"name": "wide1", "location": [3, -3, 2], "look_at": [0, 2, 0.5], "lens": 20}]
    views = render.resolve_views(["wide1"], TINY_CAMERA, extra)
    assert views[0]["kind"] == "wide" and views[0]["lens"] == 20
    pose = np.asarray(views[0]["cam_to_world"])
    # Camera sits at the requested location.
    assert np.allclose(pose[:3, 3], [3, -3, 2])


def test_resolve_views_rejects_unknown():
    with pytest.raises(ValueError):
        render.resolve_views(["sideways"], TINY_CAMERA, [])


# --------------------------------------------------------------------------- walk resolution (pure)
def test_resolve_walk_builds_poses():
    cam = dict(TINY_CAMERA, walk=[[0, -4, 1.5, 90, 0], [1, -3, 1.5, 90, 0], [2, -2, 1.5, 80, 0]])
    walk = render.resolve_walk(cam, seconds=1.0, fps=6)
    assert walk is not None
    assert len(walk["poses"]) == 6
    first = np.asarray(walk["poses"][0])
    assert np.allclose(first[:3, 3], [0, -4, 1.5], atol=1e-3)


def test_resolve_walk_none_without_key():
    assert render.resolve_walk(TINY_CAMERA, 1.0, 6) is None


# --------------------------------------------------------------------------- CLI plumbing
def test_render_missing_blend(tmp_path, capsys):
    rc = render.main(["/no/such.blend", "-o", str(tmp_path / "out"),
                      "--views", "input"])
    assert rc == 2
    assert "no such .blend" in capsys.readouterr().err


def test_render_stubbed_blender_writes_job(tmp_path, monkeypatch):
    blend = tmp_path / "x.blend"
    blend.write_text("")
    cam = _write_camera(tmp_path)
    captured = {}

    class FakeResult:
        returncode = 0
        stdout = "RENDER_OK\n"
        stderr = ""

    def fake_run_blender(job_path, blend_path):
        captured["job"] = json.loads(Path(job_path).read_text())
        return FakeResult()

    monkeypatch.setattr(render, "run_blender", fake_run_blender)
    rc = render.main([str(blend), "-o", str(tmp_path / "out"),
                      "--views", "input,yaw-15,yaw15", "--camera", str(cam),
                      "--device", "CPU", "--width", "640", "--samples", "16",
                      "--look", "filmic"])
    assert rc == 0
    job = captured["job"]
    assert job["device"] == "CPU" and job["look"] == "filmic"
    assert job["width"] == 640 and job["samples"] == 16
    assert [v["name"] for v in job["views"]] == ["input", "yaw-15", "yaw15"]


# --------------------------------------------------------------------------- end to end (needs Blender)
@pytest.mark.skipif(not HAS_BLENDER, reason="Blender not installed")
def test_end_to_end_cpu_render(tmp_path, monkeypatch):
    monkeypatch.setenv("BLENDER", BLENDER)
    blend = _make_tiny_blend(tmp_path)
    cam = _write_camera(tmp_path)
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps(
        [{"name": "wide1", "location": [3, -3, 2], "look_at": [0, 2, 0.5], "lens": 20}]))
    out = tmp_path / "out"

    rc = render.main([
        str(blend), "-o", str(out),
        "--views", "input,yaw0,yaw-15,yaw15,wide1",
        "--camera", str(cam),
        "--width", "64", "--samples", "4", "--device", "CPU",
        "--view-json", str(extra),
    ])
    assert rc == 0, "render returned non-zero"

    for name in ("input", "yaw0", "yaw-15", "yaw15", "wide1"):
        assert (out / f"{name}.png").exists(), f"missing {name}.png"

    report = json.loads((out / "render.json").read_text())
    assert report["device"] == "CPU"
    assert report["look"] == "standard"
    assert report["triangles"] > 0
    assert len(report["views"]) == 5
    for v in report["views"]:
        assert v["seconds"] >= 0 and v["pose"] is not None

    # The wall's inner face is 1.5 m from the pivot: the eye must end up INSIDE it, at 95%.
    yaw0 = next(v for v in report["views"] if v["view"] == "yaw0")
    eye = np.asarray(yaw0["pose"])[:3, 3]
    pivot = np.array([0.0, 0.0, 1.5])
    assert np.isclose(np.linalg.norm(eye - pivot), 1.425, atol=1e-2)


@pytest.mark.skipif(not (HAS_BLENDER and HAS_FFMPEG), reason="needs Blender and ffmpeg")
def test_end_to_end_walk(tmp_path, monkeypatch):
    monkeypatch.setenv("BLENDER", BLENDER)
    blend = _make_tiny_blend(tmp_path)
    cam = _write_camera(tmp_path, extra={
        "walk": [[0, -4, 1.5, 90, 0], [1, -3, 1.5, 90, 0], [2, -2, 1.5, 80, 0]]})
    out = tmp_path / "out"
    rc = render.main([
        str(blend), "-o", str(out), "--views", "input",
        "--camera", str(cam), "--width", "64", "--samples", "4", "--device", "CPU",
        "--walk", "walk.mp4", "--seconds", "1", "--fps", "6",
        "--walk-width", "48", "--walk-samples", "4",
    ])
    assert rc == 0
    mp4 = out / "walk.mp4"
    assert mp4.exists() and mp4.stat().st_size > 0
    # Temp frame folder is removed after a successful encode.
    assert not (out / "walk_frames").exists()


# --------------------------------------------------------------------------- compare sheet (pure)
def test_compare_builds_sheet(tmp_path):
    photo = tmp_path / "photo.jpg"
    _tiny_png(photo, (10, 20, 30))
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir(); new_dir.mkdir()
    for name in ("input", "yaw-15", "yaw15"):
        _tiny_png(old_dir / f"{name}.png", (200, 100, 50))
        _tiny_png(new_dir / f"{name}.png", (50, 100, 200))

    out = tmp_path / "before_after.png"
    result = compare.build(photo, old_dir, new_dir, ["input", "yaw-15", "yaw15"], out)
    assert result.exists()
    img = Image.open(out)
    # 4 columns (photo + 3 views), 2 rows, equal cells + padding.
    cell_w, cell_h = compare._cell_size(photo)
    full_h = cell_h + compare.LABEL_H
    assert img.width == 4 * cell_w + 5 * compare.PAD
    assert img.height == 2 * full_h + 3 * compare.PAD


def test_compare_handles_missing_render(tmp_path):
    photo = tmp_path / "photo.jpg"
    _tiny_png(photo)
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir(); new_dir.mkdir()
    # Only one side has the render; the other must become a placeholder, not crash.
    _tiny_png(old_dir / "input.png")
    out = tmp_path / "ba.png"
    compare.build(photo, old_dir, new_dir, ["input"], out)
    assert out.exists()


def test_compare_cli(tmp_path):
    photo = tmp_path / "p.jpg"
    _tiny_png(photo)
    old_dir = tmp_path / "old"; old_dir.mkdir()
    new_dir = tmp_path / "new"; new_dir.mkdir()
    _tiny_png(old_dir / "input.png")
    _tiny_png(new_dir / "input.png")
    out = tmp_path / "out.png"
    rc = compare.main(["--photo", str(photo), "--old", str(old_dir),
                       "--new", str(new_dir), "--views", "input", "-o", str(out)])
    assert rc == 0 and out.exists()
