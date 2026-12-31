"""Write outputs/vote/pairs.json for production.vote: 24 pairs, old against new, same angle on both sides.

    python -m production.make_pairs
    python -m production.vote outputs/vote/pairs.json -o outputs/vote/vote.html

There are only five angles per scene, so 24 pairs repeat some of them; a repeat always shows the two sides the other
way round. The input view appears at most twice per scene. pairs.json and the vote page's key.json hold the answer."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCENES = ("livingroom", "classroom", "barbershop", "oldtown")
ANGLES = ("yaw-45", "yaw-30", "yaw-15", "yaw15", "yaw30", "yaw45", "input")
PAIRS, WIDTH, SEED, INPUT_MAX = 24, 960, 20261229, 1
MAX_HTML = 15_000_000
BUDGET = 14_500_000   # leaves room for the page itself


def available(root):
    """{scene: [angles]} for which both views and the input picture exist."""
    found = {}
    for scene in SCENES:
        views = root / "showcase" / scene / "views"
        angles = [a for a in ANGLES if all((views / f"{w}_{a}.png").exists() for w in ("old", "new"))]
        if angles and (root / "inputs" / f"{scene}.jpg").exists():
            found[scene] = angles
    return found


def plan(found, total=PAIRS):
    """(scene, angle) list: always the least used scene, then its least used angle."""
    used = {s: {a: 0 for a in angles} for s, angles in found.items()}
    chosen = []
    while len(chosen) < total:
        open_ = {s: [a for a in u if a != "input" or u[a] < INPUT_MAX] for s, u in used.items()}
        scenes = [s for s in used if open_[s]]
        if not scenes:
            break
        scene = min(scenes, key=lambda s: sum(used[s].values()))
        angle = min(open_[scene], key=lambda a: (used[scene][a], sum(u.get(a, 0) for u in used.values())))
        used[scene][angle] += 1
        chosen.append((scene, angle))
    return chosen


def swaps(seed):
    """Whether production.vote puts `new` on the left for this seed."""
    return random.Random(seed).random() < 0.5


def seeds(chosen):
    """One fixed seed per pair: repeats alternate sides, and each side gets about half overall."""
    rng, first, count, out, left = random.Random(SEED), {}, {}, [], 0
    for key in chosen:
        want = (not first[key]) if count.get(key, 0) % 2 else (first[key] if key in first else left * 2 <= len(out))
        seed = rng.randrange(1, 2**31)
        while swaps(seed) != want:
            seed = rng.randrange(1, 2**31)
        first.setdefault(key, want)
        count[key] = count.get(key, 0) + 1
        left += want
        out.append(seed)
    return out


def shrink(source, out_dir, quality):
    with Image.open(source) as im:
        im = im.convert("RGBA")
        flat = Image.new("RGB", im.size, "black")
        flat.paste(im, mask=im.getchannel("A"))
    if flat.width > WIDTH:
        flat = flat.resize((WIDTH, round(flat.height * WIDTH / flat.width)), Image.Resampling.LANCZOS)
    # A name from a hash says nothing about which method made the picture.
    name = "img_" + hashlib.sha256(f"{SEED}:{source.resolve()}".encode()).hexdigest()[:16] + ".jpg"
    flat.save(out_dir / name, "JPEG", quality=quality, optimize=True)
    return name


def build(root=ROOT, out_dir=None):
    root = Path(root)
    out_dir = Path(out_dir) if out_dir else root / "outputs" / "vote"
    out_dir.mkdir(parents=True, exist_ok=True)
    found = available(root)
    chosen = plan(found)
    if not chosen:
        raise SystemExit("no scene has both old and new views")
    for stale in out_dir.glob("img_*.jpg"):
        stale.unlink()
    for quality in (90, 85, 80, 72, 64, 55, 45):
        names, pairs = {}, []

        def copy(path):
            if path not in names:
                names[path] = shrink(path, out_dir, quality)
            return names[path]

        order = list(zip(chosen, seeds(chosen)))
        for i, ((scene, angle), seed) in enumerate(order):
            views = root / "showcase" / scene / "views"
            pairs.append({"id": f"pair{i + 1:02d}", "original": copy(root / "inputs" / f"{scene}.jpg"),
                          "old": copy(views / f"old_{angle}.png"), "new": copy(views / f"new_{angle}.png"), "seed": seed})
        # vote.py inlines every use of an image, repeats included, as base64.
        size = sum((out_dir / p[k]).stat().st_size * 4 // 3 for p in pairs for k in ("original", "old", "new"))
        if size < BUDGET:
            break
    else:
        raise SystemExit(f"cannot keep the page under {MAX_HTML} bytes")
    (out_dir / "pairs.json").write_text(json.dumps(pairs, indent=1) + "\n")
    return {"pairs": len(pairs), "distinct": len(set(chosen)), "scenes": found, "quality": quality,
            "inlined_bytes": size}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="production.make_pairs")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    r = build(a.root, a.out)
    print(f"{r['pairs']} of {PAIRS} pairs, {r['distinct']} distinct comparisons, scenes: {', '.join(r['scenes'])}; "
          f"JPEG quality {r['quality']}, inlined images {r['inlined_bytes'] / 1e6:.1f} MB")
    for s in SCENES:
        if s not in r["scenes"]:
            print(f"absent: {s} (no old/new views)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
