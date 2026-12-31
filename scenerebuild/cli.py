"""Command line: python -m scenerebuild {image,edit,relight,inspect,export,game} ..."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .export import blend

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {"interactive": dict(completion="mirror", inpaint_backend="telea"),
            "production": dict(completion="generate", inpaint_backend="lama")}


def perceive(image, relative=False):
    """Cached by image content and perception code, so a rerun or resume skips the GPU stage."""
    from .perception import run
    h = hashlib.sha256(Path(image).read_bytes())
    h.update(Path(run.__file__).read_bytes())
    if relative:
        h.update(b"relative" + Path(run.__file__).with_name("relative.py").read_bytes())
    cache = ROOT / "runs/cache" / f"{h.hexdigest()[:20]}.npz"
    if not cache.exists():
        run.load_image(image)          # fail early on bad input, before touching the GPU
        cache.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "-m", "scenerebuild.perception.run", *(["--relative"] if relative else []), str(Path(image).resolve()), str(cache)],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"perception failed:\n{r.stderr[-2000:]}")
    return run.load(cache), cache


def cmd_image(a):
    from .pipeline import build
    if not Path(a.image).is_file():
        raise FileNotFoundError(f"no such image: {a.image}")
    out = Path(a.output).resolve()
    if out.suffix != ".blend":
        raise ValueError("output must end in .blend")
    if out.exists() and not a.force:
        raise FileExistsError(f"{out} exists; use --force to replace it")
    t0 = time.time()
    perc, cache = perceive(a.image, a.geometry == "depth-anything")
    t1 = time.time()
    work = out.parent / f"{out.stem}_files"
    scene = build(perc, work, out.stem, a.image, extend=a.extend, seed=a.seed, **PROFILES[a.profile])
    t2 = time.time()
    blend.build(work, out)
    views = [{"name": "source"}, {"name": "left", "translate": [-0.12 * _depth(perc), 0, 0]},
             {"name": "right", "translate": [0.12 * _depth(perc), 0, 0]}]
    rep = blend.views(out, work / "preview", views)     # fresh process: proves the file reopens
    rep.update(profile=a.profile, seconds={"perception": round(t1 - t0, 1), "assembly": round(t2 - t1, 1),
                                           "blender": round(time.time() - t2, 1)},
               objects=sum(n.kind == "object" for n in scene.nodes), perception_cache=str(cache),
               perception=perc["info"], file_mb=round(out.stat().st_size / 1e6, 2))
    (work / "run.json").write_text(json.dumps(rep, indent=1))
    if a.extend and not scene.provenance["style"]:
        print("note: no two-sided street found, nothing was extended", file=sys.stderr)
    print(f"{out}\n  {rep['objects']} objects, {rep['triangles']} triangles, {rep['file_mb']} MB, seconds {rep['seconds']}"
          f"\n  previews: {work / 'preview'}")


def _depth(perc):
    import numpy as np
    return float(np.median(perc["depth"][perc["valid"]])) if perc["valid"].any() else 1.0


def _job(blend_file, ok="EDIT_OK", **job):
    if not Path(blend_file).is_file():
        raise FileNotFoundError(f"no such file: {blend_file}")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "job.json"
        p.write_text(json.dumps(job))
        return blend.run([Path(blend_file).resolve(), "--python-exit-code", 1, "-P", ROOT / "blender/edit_scene.py", "--", p], ok)


def cmd_edit(a):
    if not (a.delete or a.move or a.rotate or a.scale or a.color):
        raise ValueError("nothing to do: give --move, --rotate, --scale, --color or --delete")
    out = Path(a.output or Path(a.blend).with_name(Path(a.blend).stem + "_edit.blend")).resolve()
    if out == Path(a.blend).resolve():
        raise ValueError("refusing to overwrite the input file")
    _job(a.blend, out=str(out), object=a.object, move=a.move, rotate_z=a.rotate, scale=a.scale,
         delete=a.delete, color=a.color)
    print(out)


def cmd_relight(a):
    out = Path(a.output).resolve()
    if out == Path(a.blend).resolve():
        raise ValueError("refusing to overwrite the input file")
    _job(a.blend, out=str(out), relight={k: getattr(a, k) for k in ("azimuth", "elevation", "sun", "ambient", "color")})
    print(out)


def cmd_inspect(a):
    s = _job(a.blend, "INSPECT_JSON", inspect=True)
    d = json.loads(next(l for l in s.splitlines() if l.startswith("INSPECT_JSON"))[13:])
    if a.json:
        print(json.dumps(d, indent=1))
        return
    print(f"units: {d['units']}, Blender {d['blender']}")
    for n in d["nodes"]:
        print(f"  {n['id']:12s} {n['kind']:10s} at {n['location']} size {n['size']} on {n['support'] or '-'} triangles {n['triangles']}")


def cmd_export(a):
    out = Path(a.output).resolve()
    if out.suffix != ".glb":
        raise ValueError("only .glb export is implemented")
    _job(a.blend, glb=str(out))
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")


def cmd_game(a):
    from .optimization.game import optimize
    if not Path(a.blend).is_file():
        raise FileNotFoundError(f"no such file: {a.blend}")
    r = optimize(a.blend, a.output, a.triangles, lods=(1.0, 0.4))
    for e in r["lods"]:
        t = e["total"]
        print(f"{Path(a.output).resolve() / e['file']}  {t['triangles_before']} -> {t['triangles_after']} triangles, texture drift p95 {t['texture_drift_px_p95'] or 0:.2f} px"
              f"{'' if e['within_budget'] else ' (OVER BUDGET)'}, {t['file_size_bytes'] / 1e6:.1f} MB")
    print(f"{Path(a.output).resolve() / 'colliders.glb'}\n{Path(a.output).resolve() / 'report.json'}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="scenerebuild", description="One image to an editable Blender scene.")
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("image", help="reconstruct a scene from one image")
    q.add_argument("image")
    q.add_argument("-o", "--output", required=True)
    q.add_argument("--profile", choices=PROFILES, default="production")
    q.add_argument("--geometry", choices=("moge", "depth-anything"), default="moge",
                   help="moge: best, but weights may be non-commercial; depth-anything: Apache-2.0, weaker")
    q.add_argument("--extend", type=float, default=0, metavar="N",
                   help="if the photo shows a two-sided street, invent N street widths of it behind the camera")
    q.add_argument("--seed", type=int, default=0, help="for --extend")
    q.add_argument("--force", action="store_true")
    q.set_defaults(fn=cmd_image)
    q = s.add_parser("edit", help="move, rotate, scale, recolour or delete one object; writes a new file")
    q.add_argument("blend")
    q.add_argument("--object", required=True)
    q.add_argument("--move", type=float, nargs=3, metavar=("X", "Y", "Z"))
    q.add_argument("--rotate", type=float, metavar="DEGREES")
    q.add_argument("--scale", type=float)
    q.add_argument("--color", type=float, nargs=3, metavar=("R", "G", "B"), help="linear multiplier")
    q.add_argument("--delete", action="store_true")
    q.add_argument("-o", "--output")
    q.set_defaults(fn=cmd_edit)
    q = s.add_parser("relight", help="switch to approximate PBR with an estimated or chosen sun")
    q.add_argument("blend")
    q.add_argument("-o", "--output", required=True)
    q.add_argument("--azimuth", type=float, help="degrees, 0 = away from the camera, 90 = right")
    q.add_argument("--elevation", type=float)
    q.add_argument("--sun", type=float)
    q.add_argument("--ambient", type=float)
    q.add_argument("--color", type=float, nargs=3, metavar=("R", "G", "B"))
    q.set_defaults(fn=cmd_relight)
    q = s.add_parser("inspect", help="list objects with provenance")
    q.add_argument("blend")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=cmd_inspect)
    q = s.add_parser("export", help="write a .glb")
    q.add_argument("blend")
    q.add_argument("-o", "--output", required=True)
    q.set_defaults(fn=cmd_export)
    q = s.add_parser("game", help="write reduced LOD .glb files and box colliders")
    q.add_argument("blend")
    q.add_argument("-o", "--output", required=True, metavar="DIR")
    q.add_argument("--triangles", type=int, default=60000, help="budget of the finest level")
    q.set_defaults(fn=cmd_game)
    a = p.parse_args(argv)
    try:
        a.fn(a)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
