"""Deliverables for one finished scene: packed .blend, before/after sheets, stills, walk video.

    python -m production.showcase NEW.blend SCENE_DIR --old OLD.blend -o showcase/NAME \
        [--parts scene,sheets,stills,evening,rearranged,walk] [--width 1920] [--samples N] [--device CPU|GPU]

Existing outputs are skipped unless --force; walk frames resume. GPU runs go through ``production.queue``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

from production import compare, render

PARTS = ("scene", "sheets", "stills", "evening", "rearranged", "walk")
SHEETS = {"before_after": [("input view", "input"), ("left, yaw -15", "yaw-15"), ("right, yaw +15", "yaw15")],
          "before_after_45": [("yaw -45", "yaw-45"), ("yaw 0", "input"), ("yaw +45", "yaw45")],
          "before_after_30": [("yaw -30", "yaw-30"), ("yaw 0", "input"), ("yaw +30", "yaw30")]}
STILLS = {"stills": ["still_input", "still_wide_1", "still_wide_2"],
          "evening": ["still_evening"], "rearranged": ["still_rearranged"]}
WORKER = Path(__file__).with_name("showcase_blender.py")
FPS = 24


def blender(job: dict, blend: Path, cwd: Path) -> list[dict]:
    """Run one worker; return the records it printed, raising if it did not finish."""
    with tempfile.TemporaryDirectory() as tmp:
        request = Path(tmp) / "job.json"
        request.write_text(json.dumps({**job, "blend": str(blend)}))
        cmd = [render.blender_path(), "-b", "--factory-startup", "-t", str(job["threads"]), str(blend),
               "--python-exit-code", "1", "-P", str(WORKER), "--", str(request)]
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode or "SHOWCASE_OK" not in r.stdout:
        raise RuntimeError(f"Blender failed on {blend} ({r.returncode})\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return [json.loads(line[5:]) for line in r.stdout.splitlines() if line.startswith("SHOW ")]


def sheet(photo: Path, views: Path, columns: list, out: Path, cell_w: int) -> None:
    """Old method on top, new below; a column header strip and a row label strip."""
    size = max(13, cell_w // 28)   # still readable when the whole sheet is scaled to a screen
    font, side, head, pad = compare._font().font_variant(size=size), size * 7 // 4, size * 5 // 3, 4
    with Image.open(photo) as image:
        cell_h = round(cell_w * image.height / image.width)
    heads = ["photo"] + [label for label, _ in columns]
    page = Image.new("RGB", (side + len(heads) * (cell_w + pad), head + 2 * (cell_h + pad)), compare.BG)
    draw = ImageDraw.Draw(page)
    for col, label in enumerate(heads):
        draw.text((side + col * (cell_w + pad) + 6, size // 5), label, fill=compare.LABEL_FG, font=font)
    for row, (which, title) in enumerate((("old", "old method"), ("new", "new"))):
        y = head + row * (cell_h + pad)
        strip = Image.new("RGB", (cell_h, side), compare.BG)
        ImageDraw.Draw(strip).text((max(0, cell_h // 2 - size * 3), size // 5), title, fill=compare.LABEL_FG, font=font)
        page.paste(strip.rotate(90, expand=True), (0, y))
        paths = [photo] + [views / f"{which}_{name}.png" for _, name in columns]
        for col, path in enumerate(paths):
            page.paste(compare._load(path, cell_w, cell_h), (side + col * (cell_w + pad), y))
    page.save(out)
    page.resize((2400, round(2400 * page.height / page.width)), Image.LANCZOS).save(out.with_suffix(".jpg"), quality=90)


def run(args) -> dict:
    out = args.out.resolve()
    (out / "views").mkdir(parents=True, exist_ok=True)
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    if unknown := set(parts) - set(PARTS):
        raise SystemExit(f"unknown parts: {sorted(unknown)}")
    if "sheets" in parts and not args.old:
        raise SystemExit("the sheets part needs --old")
    for path in (args.blend, *([args.old] if "sheets" in parts else [])):
        if not path.is_file():
            raise SystemExit(f"no such .blend: {path}")
    scene = json.loads((args.scene_dir / "scene.json").read_text())
    camera = json.loads((args.scene_dir / "camera.json").read_text())
    photo = (args.scene_dir / scene["photo"]).resolve()
    report_path = out / "showcase.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {"files": {}}
    for journal in out.glob("_records_*.jsonl"):   # left by an interrupted run
        for record in map(json.loads, journal.read_text().splitlines()):
            report["files"][record.pop("file")] = record
    want = lambda path: args.force or not path.exists()
    start = time.monotonic()
    base = {"mode": "render", "width": args.width, "samples": args.samples or 256, "device": args.device,
            "threads": args.threads, "out": str(out)}

    views = {w: [] for w in ("old", "new")}
    sheets = [name for name in SHEETS if "sheets" in parts and want(out / f"{name}.png")]
    for name in sheets:
        for _, view in SHEETS[name]:
            for which in views:
                if view not in views[which] and want(out / "views" / f"{which}_{view}.png"):
                    views[which].append(view)
    stills = [s for part, names in STILLS.items() if part in parts for s in names if want(out / f"{s}.png")]
    pack = "scene" in parts and want(out / "scene.blend")
    walk, frames = None, args.walk_frames or 12 * FPS
    samples = args.samples or 48
    walk_dir = out / f"_walk_{args.walk_width}_{samples}_{frames}"
    if "walk" in parts and want(out / "walk.mp4"):
        if args.force:
            shutil.rmtree(walk_dir, ignore_errors=True)
        walk = {"dir": str(walk_dir), "width": args.walk_width, "samples": samples, "fps": FPS,
                "frames": frames, "camera": camera}

    jobs = []
    if pack or views["new"] or stills or walk:
        jobs.append(({**base, "prefix": "new", "pack": pack, "views": views["new"], "stills": stills,
                      "walk": walk, "layout": camera.get("layout"), "wide": camera.get("wide")}, args.blend.resolve()))
    if views["old"]:
        jobs.append(({**base, "prefix": "old", "views": views["old"]}, args.old.resolve()))
    parallel = 2 if args.device == "CPU" and len(jobs) == 2 else 1
    for job, _ in jobs:
        job["threads"] = max(1, args.threads // parallel)
    with ThreadPoolExecutor(parallel) as pool:
        for records in pool.map(lambda j: blender(*j, cwd=render.ROOT), jobs):
            for record in records:
                report["files"][record.pop("file")] = record

    if "scene" in parts and (pack or "images" not in report["files"].get("scene.blend", {})):   # reopen the copy from an unrelated folder to prove it is self-contained
        with tempfile.TemporaryDirectory() as elsewhere:
            moved = Path(shutil.copy(out / "scene.blend", elsewhere))
            check = blender({"mode": "check", "threads": args.threads}, moved, Path(elsewhere))[0]
        report["files"].setdefault("scene.blend", {"seconds": None, "camera": None}).update(images=check["images"], missing=check["missing"])
        if check["missing"]:
            (out / "scene.blend").rename(out / "scene.incomplete.blend")
            raise SystemExit(f"scene.blend has missing images: {check['missing']}")
    for name in sheets:
        t = time.monotonic()
        sheet(photo, out / "views", SHEETS[name], out / f"{name}.png", args.width)
        report["files"][f"{name}.png"] = {
            "seconds": round(time.monotonic() - t, 3),
            "camera": {f"{w}_{v}": report["files"].get(f"views/{w}_{v}.png", {}).get("camera")
                       for w in views for _, v in SHEETS[name]}}
    if walk:
        t = time.monotonic()
        render.encode_walk(walk_dir / "walk_frames", walk_dir / "walk.mp4", FPS)
        (walk_dir / "walk.mp4").replace(out / "walk.mp4")
        shutil.rmtree(walk_dir)
        report["files"]["walk.mp4"]["encode_seconds"] = round(time.monotonic() - t, 3)
    shutil.rmtree(out / "_tmp_new", ignore_errors=True)
    shutil.rmtree(out / "_tmp_old", ignore_errors=True)
    report.update(blend=str(args.blend.resolve()), old=str(args.old.resolve()) if args.old else None,
                  scene_dir=str(args.scene_dir.resolve()), width=args.width, device=args.device,
                  last_run_seconds=round(time.monotonic() - start, 2))
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    for journal in out.glob("_records_*.jsonl"):
        journal.unlink()
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="production.showcase")
    p.add_argument("blend", type=Path)
    p.add_argument("scene_dir", type=Path)
    p.add_argument("--old", type=Path)
    p.add_argument("-o", "--out", required=True, type=Path)
    p.add_argument("--parts", default=",".join(PARTS))
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--samples", type=int, help="default: 256 for stills, 48 for the walk")
    p.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    p.add_argument("--threads", type=int, default=4, help="CPU threads in total")
    p.add_argument("--force", action="store_true")
    p.add_argument("--walk-frames", type=int, help=argparse.SUPPRESS)
    p.add_argument("--walk-width", type=int, default=1280, help=argparse.SUPPRESS)
    report = run(p.parse_args(argv))
    moved = report["files"].get("still_rearranged.png", {}).get("moved")
    if moved:
        print("moved: " + ", ".join(m["id"] for m in moved))
    print(f"SHOWCASE {len(report['files'])} files in {report['last_run_seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
