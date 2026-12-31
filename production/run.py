"""`python -m production.run build <scene dir> -o out.blend [--preview]`.

Runs the guardrail first and refuses to build if it reports anything, then
launches headless Blender (via `production.run_blender`) with a 10-minute
timeout. On failure it prints Blender's traceback and exits non-zero.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from production import guardrail

ROOT = Path(__file__).resolve().parents[1]
BLENDER_TIMEOUT = 600  # 10 minutes


def blender_path() -> str:
    import os

    b = os.environ.get("BLENDER") or str(Path.home() / ".local/opt/blender-5.3.1-linux-x64/blender")
    if not Path(b).exists():
        raise FileNotFoundError(f"Blender not found at {b}; set BLENDER")
    return b


def build(scene_dir: Path, out: Path, do_preview: bool) -> int:
    scene_dir = scene_dir.resolve()
    build_py = scene_dir / "build.py"
    if not build_py.exists():
        print(f"error: no build.py in {scene_dir}", file=sys.stderr)
        return 2

    findings = guardrail.check(build_py)
    kits = sorted((ROOT / "production").glob("kit*.py"))
    for kit in [*kits, ROOT / "production" / "street_kit.py"]:
        findings += [f"{kit.name}: {f}" for f in guardrail.check(kit)]
    if findings:
        print("guardrail refused the scene program:", file=sys.stderr)
        for f in findings:
            print(f"  {f}", file=sys.stderr)
        return 3

    runner = Path(__file__).resolve().parent / "run_blender.py"
    args = [
        blender_path(), "-b",
        "--python-exit-code", "1",
        "-P", str(runner),
        "--", str(scene_dir), str(out), "--root", str(ROOT),
    ]
    if do_preview:
        args.append("--preview")

    try:
        r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=BLENDER_TIMEOUT)
    except subprocess.TimeoutExpired:
        print(f"error: Blender timed out after {BLENDER_TIMEOUT}s", file=sys.stderr)
        return 124

    if r.returncode != 0 or "RUN_OK" not in r.stdout:
        sys.stderr.write(r.stdout)
        sys.stderr.write(r.stderr)
        print(f"error: Blender build failed ({r.returncode})", file=sys.stderr)
        return r.returncode or 1

    sys.stdout.write(r.stdout)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="production.run")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="guardrail, build in Blender, save")
    b.add_argument("scene_dir", type=Path)
    b.add_argument("-o", "--out", required=True, type=Path)
    b.add_argument("--preview", action="store_true")
    ns = parser.parse_args(argv)
    if ns.cmd == "build":
        return build(ns.scene_dir, ns.out, ns.preview)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
