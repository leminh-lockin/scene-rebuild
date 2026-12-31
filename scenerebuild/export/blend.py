"""Calls Blender as an external process."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def blender_path():
    b = os.environ.get("BLENDER") or str(Path.home() / ".local/opt/blender-5.3.1-linux-x64/blender")
    if not Path(b).exists():
        raise FileNotFoundError(f"Blender not found at {b}; set BLENDER")
    return b


def run(args, ok, gpu=False, timeout=900):
    cmd = [blender_path(), "-b", *map(str, args)]
    if gpu:
        (ROOT / "runs").mkdir(exist_ok=True)
        cmd = ["flock", str(ROOT / "runs/.gpu.lock"), *cmd]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if r.returncode or ok not in r.stdout:
        said = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("EDIT_ERROR")]
        if said:
            raise ValueError(said[0][11:])
        raise RuntimeError(f"Blender failed ({r.returncode}):\n{(r.stdout + r.stderr)[-2500:]}")
    return r.stdout


def build(run_dir, blend):
    run(["--python-exit-code", 1, "-P", ROOT / "blender/build_scene.py", "--", run_dir, blend], "BUILD_OK")


def views(blend, out, views, geometry=False, render=True, samples=8):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    job = out / ("job_geometry.json" if geometry else "job.json")
    job.write_text(json.dumps({"out": str(out), "views": views, "geometry": geometry, "render": render,
                               "samples": samples, "gpu": render}))
    run([Path(blend).resolve(), "--python-exit-code", 1, "-P", ROOT / "blender/render_views.py", "--", job],
        "VIEWS_OK", gpu=render)
    return json.loads((out / "report.json").read_text()) if render else None


def points(blend, out):
    run([Path(blend).resolve(), "--python-exit-code", 1, "-P", ROOT / "blender/export_points.py", "--", Path(out).resolve()], "POINTS_OK")
