"""Render a built scene from several views (and an optional walk) in one Blender run.

    python -m production.render scene.blend -o outdir \
        --views input,yaw-45,yaw-30,yaw-15,yaw15,yaw30,yaw45,wide1,wide2 \
        [--camera camera.json] [--width 1920] [--samples 256] \
        [--device OPTIX|CPU] [--look standard|filmic] \
        [--walk walk.mp4 --seconds 12 --fps 24 --walk-width 1280 --walk-samples 48] \
        [--view-json extra.json]

Blender is launched exactly once. GPU use must go through ``production.queue``;
the tests here drive the CPU path and never launch the real Blender.

View poses are resolved by the pure functions in ``production.orbit`` so the
measuring harness can reproduce the same poses. The orbit pivot is the point on
the central ray at ``median_depth`` from ``camera.json``; when that is missing,
the Blender side ray-casts scene depth at the image centre to find it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from production import orbit

ROOT = Path(__file__).resolve().parents[1]
BLENDER_TIMEOUT = 3600  # one Blender run may render many views
FFMPEG = "/usr/bin/ffmpeg"

YAW_RE = re.compile(r"^yaw(-?\d+(?:\.\d+)?)$")


def blender_path() -> str:
    b = os.environ.get("BLENDER") or str(Path.home() / ".local/opt/blender-5.3.1-linux-x64/blender")
    if not Path(b).exists():
        raise FileNotFoundError(f"Blender not found at {b}; set BLENDER")
    return b


def find_camera_json(blend: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    # Scene folders keep camera.json next to build.py; the .blend often sits in
    # the scene dir or one level down. Probe a few plausible places.
    for cand in (blend.parent / "camera.json", blend.with_suffix("").parent / "camera.json"):
        if cand.exists():
            return cand
    return None


def resolve_views(names: list[str], cam_json: dict | None, extra_views: list[dict]) -> list[dict]:
    """Turn view names into job entries with resolved poses where possible.

    Orbit poses are computed here when ``median_depth`` is available. When it is
    not, the orbit entry carries ``yaw`` and ``pivot: null`` so the Blender side
    can ray-cast the centre depth and build the pose with the same orbit code.
    """
    c2w = None
    median_depth = None
    if cam_json is not None:
        c2w = np.asarray(cam_json["cam_to_world"], dtype=np.float64)
        median_depth = cam_json.get("median_depth")

    extra_by_name = {v["name"]: v for v in extra_views}
    views: list[dict] = []

    for name in names:
        if name == "input":
            views.append({"name": "input", "kind": "input", "cam_to_world": None})
            continue

        m = YAW_RE.match(name)
        if m:
            yaw = float(m.group(1))
            entry = {"name": name, "kind": "orbit", "yaw": yaw}
            if c2w is not None and median_depth is not None:
                pivot = orbit.pivot_from_depth(c2w, median_depth)
                pose = orbit.orbit_pose(c2w, yaw, pivot=pivot)
                entry["pivot"] = pivot.tolist()
                entry["cam_to_world"] = pose.tolist()
            else:
                # Blender resolves the pivot from a centre ray-cast.
                entry["pivot"] = None
                entry["cam_to_world"] = None
            views.append(entry)
            continue

        # Wide / named view from extra.json.
        if name in extra_by_name:
            v = extra_by_name[name]
            pose = orbit.look_at(v["location"], v["look_at"])
            views.append({
                "name": name, "kind": "wide",
                "lens": v.get("lens", 24.0),
                "cam_to_world": pose.tolist(),
            })
            continue

        raise ValueError(f"unknown view '{name}': not input, not yawN, and not in --view-json")

    return views


def resolve_walk(cam_json: dict | None, seconds: float, fps: int) -> dict | None:
    if cam_json is None or "walk" not in cam_json:
        return None
    keys = cam_json["walk"]
    n_frames = max(1, round(seconds * fps))
    smoothed = orbit.catmull_rom_walk(keys, n_frames)  # (N,5) x,y,z,yaw,pitch

    poses = []
    for x, y, z, yaw_deg, pitch_deg in smoothed:
        yaw = np.radians(yaw_deg)
        pitch = np.radians(pitch_deg)
        # Forward from yaw (about world Z) and pitch (up positive). yaw 0 -> +X.
        fwd = np.array([
            np.cos(pitch) * np.cos(yaw),
            np.cos(pitch) * np.sin(yaw),
            np.sin(pitch),
        ])
        eye = np.array([x, y, z])
        pose = orbit.look_at(eye, eye + fwd)
        poses.append(pose.tolist())
    return {"poses": poses, "fps": fps}


def encode_walk(frames_dir: Path, out_path: Path, fps: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG, "-y",
        "-framerate", str(fps),
        "-i", str(frames_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def build_job(args, cam_json, views, walk) -> dict:
    job = {
        "blend": str(args.blend.resolve()),
        "out_dir": str(args.out.resolve()),
        "width": int(args.width),
        "samples": int(args.samples),
        "device": args.device,
        "look": args.look,
        "cpu_threads": 6,
        "views": views,
        "camera": cam_json,
    }
    if walk is not None:
        job["walk"] = {
            "poses": walk["poses"],
            "width": int(args.walk_width),
            "samples": int(args.walk_samples),
        }
    return job


def run_blender(job_path: Path, blend: Path) -> subprocess.CompletedProcess:
    runner = Path(__file__).resolve().parent / "render_blender.py"
    cmd = [
        blender_path(), "-b", str(blend),
        "--python-exit-code", "1",
        "-P", str(runner),
        "--", str(job_path),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          timeout=BLENDER_TIMEOUT, env=env)


def render(args) -> int:
    if not args.blend.exists():
        print(f"error: no such .blend: {args.blend}", file=sys.stderr)
        return 2

    cam_path = find_camera_json(args.blend, args.camera)
    cam_json = json.loads(cam_path.read_text()) if cam_path and cam_path.exists() else None

    extra_views = []
    if args.view_json:
        extra_views = json.loads(Path(args.view_json).read_text())

    names = [n.strip() for n in args.views.split(",") if n.strip()]
    try:
        views = resolve_views(names, cam_json, extra_views)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    walk = None
    if args.walk:
        walk = resolve_walk(cam_json, args.seconds, args.fps)
        if walk is None:
            print("warning: --walk given but camera.json has no 'walk' key; skipping walk",
                  file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)
    job = build_job(args, cam_json, views, walk)
    job_path = args.out / "job.json"
    job_path.write_text(json.dumps(job, indent=2))

    r = run_blender(job_path, args.blend)
    if r.returncode != 0 or "RENDER_OK" not in r.stdout:
        sys.stderr.write(r.stdout)
        sys.stderr.write(r.stderr)
        print(f"error: Blender render failed ({r.returncode})", file=sys.stderr)
        return r.returncode or 1
    sys.stdout.write(r.stdout)

    # Encode the walk from the PNG frames, then remove the temp frame folder.
    if walk is not None:
        frames_dir = args.out / "walk_frames"
        if frames_dir.exists() and any(frames_dir.glob("frame_*.png")):
            out_mp4 = Path(args.walk)
            if not out_mp4.is_absolute():
                out_mp4 = args.out / out_mp4
            try:
                encode_walk(frames_dir, out_mp4, args.fps)
            except subprocess.CalledProcessError as e:
                sys.stderr.write(e.stderr or "")
                print("error: ffmpeg failed to encode the walk", file=sys.stderr)
                return 1
            # Remove frames only after a successful encode (so an interrupted
            # run can reuse them next time).
            shutil.rmtree(frames_dir, ignore_errors=True)
            print(f"WALK_ENCODED {out_mp4}")

    job_path.unlink(missing_ok=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="production.render")
    p.add_argument("blend", type=Path, help="the built .blend to render")
    p.add_argument("-o", "--out", required=True, type=Path, help="output directory")
    p.add_argument("--views", required=True, help="comma-separated view names")
    p.add_argument("--camera", type=Path, default=None, help="camera.json (default: next to the .blend)")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--device", choices=["OPTIX", "CPU"], default="OPTIX")
    p.add_argument("--look", choices=["standard", "filmic"], default="standard")
    p.add_argument("--view-json", type=Path, default=None, help="extra.json with wide views")
    p.add_argument("--walk", type=str, default=None, help="output walk mp4 path")
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--walk-width", type=int, default=1280)
    p.add_argument("--walk-samples", type=int, default=48)
    return p


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--snaps"]:
        from study import render_snaps
        return render_snaps.main(argv[1:])
    if argv[:1] == ["--showcase"]:   # lets the GPU queue run a showcase as a render job
        from production import showcase
        return showcase.main(argv[1:])
    return render(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
