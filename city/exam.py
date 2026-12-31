"""The exam of SCENE-NIGHT-004 section 8. Every step skips what is finished and may be stopped at any time.

    python -m city.exam make|paint|read|fit|build|marks|drop [--n 100] [--dir data/exam] [--reader R] [--clean]
    python -m city.exam all [--dir data/exam] [--until 11:30]      (the whole run in the order of the schedule)

After --until, and as soon as .night/STOP_NEW_JOBS exists, no new scene is started (checked between scenes).

DIR/000/: meta.json form.yaml truth.yaml render/ ref/ paint.png paint.json read/R.yaml fit/R/ build/R/
`drop STEP` deletes what STEP and the steps after it made (with --reader: only that reader's).
"""
import argparse
import datetime
import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from city import form as F
from city.things import LOCK, box_of

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path.home() / ".local/opt/blender-5.3.1-linux-x64/blender"
SIZE = (960, 540)
# The edit model sees its reference scaled to 1 megapixel. Asked for another size, it paints everything 1 to 2 %
# off. So the render goes in, and comes out, at this size (multiples of 16) and is scaled back.
PAINT_SIZE = (1360, 768)
SEEN = 0.0015
FRONTIER_SCENES = FIT_SCENES = 40
CLEAN_SCENES = 20
LAYOUT_SEED = 0
STOP = Path(__file__).resolve().parents[1] / ".night/STOP_NEW_JOBS"
PAINT_CHUNK = 10     # pictures per ComfyUI session and per hold of the GPU lock
# Fits never touch the GPU, so they can run beside a reader: no lock, no GPU memory, the same search for both
# readers. One beside a reader, FITS in a fit step. SAM and Depth Anything get no GPU to see. city.fit searches
# the look on the GPU only when it gets the lock file, so it is given one that cannot be opened (hiding the GPU
# from it would crash its Blender renders).
NO_GPU = {"CUDA_VISIBLE_DEVICES": ""}
NO_LOCK = {"CITY_GPU_LOCK": "/nonexistent/no-gpu-for-fits"}
FITS = 2
KINDS = {"landmarks": "landmark", "links": "link", "near": "near", "signs": "sign"}
# See paint_scores(). Aligned paintings: 0.48 to 0.93 (busier renders score lower); moved by 2 %, zoomed 6 % or
# of another scene: at most 0.19; moved by 1 %: up to 0.34.
RADIUS = 5
THRESHOLD = 0.3
KEEP = ("Keep every building, sign, bridge, road, person and the horizon exactly where it is, with the same size, "
        "outline and perspective. Do not add, remove or move any large object. Keep the time of day, the colours of "
        "the sky and of the haze, and how bright the picture is. Only add surface detail. ")
PROMPTS = [
    KEEP + "Repaint as highly detailed concept art of a futuristic East Asian city at {time}: windows, balconies, "
           "facade structure, neon, wet reflections.",
    KEEP + "Turn this 3D render into a cinematic matte painting of a neon megacity at {time} with rich architectural "
           "detail and glowing signs.",
    KEEP + "Make it a polished digital illustration of a solarpunk city at {time}: glass and stone facades with fine "
           "detail, hanging greenery, lanterns, glowing decks and water reflections.",
]
RULER = ("scene", "outline", "position", "depth_order", "colour", "brightness", "style")


# --- files, processes, the GPU ----------------------------------------------

def read_json(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    temp.replace(path)


def folders(root, n=None, start=0):
    """Finished scenes as (index, folder)."""
    found = sorted((int(p.name), p) for p in Path(root).glob("[0-9][0-9][0-9]") if (p / "meta.json").exists())
    return [(i, p) for i, p in found if i >= start and (n is None or i < n)]


def log(line):
    print(f"{time.strftime('%H:%M:%S')} {line}", flush=True)


@contextmanager
def gpu_lock():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def run(command, log, env=None, timeout=1800):
    env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1"} | (env or {})
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (str(Path.home() / ".cache/sr-nosound"), env.get("LD_LIBRARY_PATH"))))
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as out:
        done = subprocess.run([str(c) for c in command], cwd=ROOT, env=env, stdout=out,
                              stderr=subprocess.STDOUT, timeout=timeout)
    if done.returncode:
        tail = "\n".join(Path(log).read_text(errors="replace").splitlines()[-8:])
        raise RuntimeError(f"{command[0]} ... failed with {done.returncode}, see {log}\n{tail}")


def index_roles(scene):
    """job.py writes {id: role}; things.py and ruler.py read a list, one role per landmark, link, near, sign.

    layout() adds those in the order of the form, so the k-th lowest id of a role is item k.
    """
    if isinstance(scene, list):
        return scene
    seen, out = {}, []
    for key, role in sorted(scene.items(), key=lambda kv: int(kv[0])):
        if role in KINDS.values():
            seen[role] = seen.get(role, -1) + 1
            role = f"{role}:{seen[role]}"
        out.append({"id": int(key), "role": role})
    return out


def render_form(form_path, out, samples):
    """form.yaml -> out/beauty.png, passes.npz, scene.json. Returns (build seconds, render seconds)."""
    out = Path(out)
    blend = out / "scene.blend"
    out.mkdir(parents=True, exist_ok=True)
    build_blend(form_path, out)
    built = read_json(out / "build_seconds.json", 0)
    with gpu_lock():
        locked = time.time()
        run([sys.executable, "-m", "city.job", "render", blend, out, "--width", SIZE[0], "--samples", samples,
             "--passes"], out / "render.log")
        rendered = time.time()
    blend.unlink(missing_ok=True)
    write_json(out / "scene.json", index_roles(read_json(out / "scene.json")))
    return built, round(rendered - locked, 1)


class Stop(BaseException):
    """No new work: not an error of a scene, so no `except Exception` may swallow it."""


def deadline_of(text, now=None):
    """"11:30" -> the time.time() of the 11:30 that is at most 6 hours past or 18 hours ahead."""
    now = now or datetime.datetime.now()
    hour, minute = map(int, text.split(":"))
    for days in (-1, 0, 1):
        at = now.replace(hour=hour, minute=minute, second=0, microsecond=0) + datetime.timedelta(days=days)
        if datetime.timedelta(hours=-6) <= at - now < datetime.timedelta(hours=18):
            return at.timestamp()


def check_stop(a, gpu=True):
    if STOP.exists():
        raise Stop(f"{STOP} exists")
    if gpu and a.deadline and time.time() >= a.deadline:
        raise Stop(f"it is past --until {a.until}")


# --- builds ahead of their turn ----------------------------------------------

LOCKS = {}       # one per folder, so a step never builds what a background job is building
CLAIMED = set()  # seeds that `make` has taken over


def lock_of(folder):
    return LOCKS.setdefault(str(folder), threading.Lock())


def build_blend(form_path, out):
    """out/scene.blend from a form. CPU only, so it may run beside a GPU step."""
    out = Path(out)
    with lock_of(out):
        if not (out / "scene.blend").exists():
            _build(form_path, out)


def _build(form_path, out):
    start = time.time()
    run([BLENDER, "-b", "-t", "5", "--factory-startup", "--python-exit-code", "1", "-P", ROOT / "city/build.py",
         "--", form_path, out / "scene.tmp.blend", "--seed", LAYOUT_SEED], out / "build.log")
    write_json(out / "build_seconds.json", round(time.time() - start, 1))
    (out / "scene.tmp.blend").replace(out / "scene.blend")


class Ahead:
    """At most two Blender builds in the background. A failed one is tried again, and reported, by its step."""

    def __init__(self):
        self.pool, self.jobs = ThreadPoolExecutor(2), {}

    def submit(self, out, job):
        if out not in self.jobs:
            self.jobs[out] = self.pool.submit(job)

    def forms(self, a):
        """Every form that has been read or fitted and not built yet."""
        for _, p in folders(a.dir, a.n):
            for name, (form, _, _) in forms_of(p).items():
                out = p / f"build/{name}"
                if not name.endswith("-clean") and not (out / "ruler.json").exists():
                    out.mkdir(parents=True, exist_ok=True)

                    def job(form=form, out=out):
                        if not STOP.exists() and not (out / "beauty.png").exists():
                            build_blend(form, out)

                    self.submit(out, job)

    def seeds(self, a, count):
        """The renders that `make` will want next."""
        first = next_seed(a)
        for seed in range(first, first + count):
            out = a.dir / f"pre/{seed}"

            def job(seed=seed, out=out):
                with lock_of(out):
                    if not STOP.exists() and seed not in CLAIMED:
                        out.mkdir(parents=True, exist_ok=True)
                        F.save(F.sample(seed), out / "form.yaml")
                        _build(out / "form.yaml", out)

            self.submit(out, job)

    def cancel(self):
        self.pool.shutdown(cancel_futures=True)


# --- make -------------------------------------------------------------------

def clip_link(link, box, width=SIZE[0], height=SIZE[1]):
    """The part of a link inside the visible box, with the distances of its new ends."""
    points = np.asarray(link["points"], float)
    steps = np.linalg.norm(np.diff(points, axis=0) * (width / height, 1), axis=1)
    along = np.r_[0, np.cumsum(steps)] / max(steps.sum(), 1e-9)
    dense = np.linspace(0, 1, 400)
    xy = np.stack([np.interp(dense, along, points[:, k]) for k in (0, 1)], 1)
    inside = np.nonzero(((xy >= np.array(box[:2]) - 10) & (xy <= np.array(box[2:]) + 10)).all(1))[0]
    if len(inside) < 2:
        return link
    a, b = dense[inside[0]], dense[inside[-1]]
    at = np.r_[a, along[(along > a) & (along < b)], b]
    d = 1 / ((1 - at) / link["d0"] + at / link["d1"])
    keep = [[int(round(float(np.interp(t, along, points[:, k])))) for k in (0, 1)] for t in at]
    return dict(link, points=keep, d0=round(float(d[0]), 1), d1=round(float(d[-1]), 1))


def visible_truth(form, ids, scene):
    """The form without the things the picture does not show; boxes cut to what shows."""
    of_role = {}
    for o in scene:
        of_role.setdefault(o["role"], []).append(o["id"])
    truth = json.loads(json.dumps(form))
    for key, role in KINDS.items():
        kept = []
        for k, item in enumerate(truth[key]):
            mask = np.isin(ids, of_role.get(f"{role}:{k}", []))
            if mask.mean() < SEEN:
                continue
            seen = box_of(mask)
            if key == "links":
                item = clip_link(item, seen)
            else:
                b = item["box"]
                cut = [max(b[0], seen[0]), max(b[1], seen[1]), min(b[2], seen[2]), min(b[3], seen[3])]
                item["box"] = cut if cut[0] < cut[2] and cut[1] < cut[3] else seen
            kept.append(item)
        truth[key] = kept
    return truth


def useless(picture, ids, scene, truth):
    """Why a render cannot be used in the exam, or None."""
    luma = np.asarray(picture, float) @ [0.2126, 0.7152, 0.0722]
    if np.percentile(luma, 95) < 30:
        return "nearly black"
    things = {}
    for o in scene:
        role = o["role"]
        if role not in ("ground", "sky"):
            things.setdefault(role if ":" in role else o["id"], []).append(o["id"])
    counts = np.bincount(ids.ravel())
    share = max((sum(counts[i] for i in members if i < len(counts)) for members in things.values()), default=0)
    if share > 0.7 * ids.size:
        return "one thing covers over 70 % of the picture"
    if len(truth["landmarks"]) < 2:
        return "fewer than 2 landmarks visible"
    return None


def make_scene(work, seed, samples):
    """Fill the folder `work` for one seed. Returns (reason to reject, seconds)."""
    form = F.sample(seed)
    F.save(form, work / "form.yaml")
    ahead = work.parent / f"pre/{seed}"
    CLAIMED.add(seed)
    with lock_of(ahead):
        if (ahead / "scene.blend").exists():
            ahead.rename(work / "render")
    build_s, render_s = render_form(work / "form.yaml", work / "render", samples)
    with np.load(work / "render/passes.npz") as d:
        ids = d["ids"]
    scene = read_json(work / "render/scene.json")
    truth = visible_truth(form, ids, scene)
    reason = useless(Image.open(work / "render/beauty.png").convert("RGB"), ids, scene, truth)
    if not reason:
        F.save(truth, work / "truth.yaml")
        run([sys.executable, "-m", "city.things", work / "render/beauty.png", "--ids", work / "render/passes.npz",
             "--scene", work / "render/scene.json", "-o", work / "ref"], work / "ref.log")
    return reason, dict(build=build_s, render=render_s)


def next_seed(a):
    used = [r["seed"] for r in read_json(a.dir / "rejected.json", [])]
    used += [read_json(p / "meta.json")["seed"] for _, p in folders(a.dir)]
    return max(used, default=a.first_seed - 1) + 1


def make(a):
    a.dir.mkdir(parents=True, exist_ok=True)
    rejected = read_json(a.dir / "rejected.json", [])
    seed, crashes = next_seed(a), 0
    for i in range(a.start, a.n):
        folder = a.dir / f"{i:03d}"
        while not (folder / "meta.json").exists():
            check_stop(a)
            start, work = time.time(), a.dir / "tmp-make"
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(folder, ignore_errors=True)
            work.mkdir()
            try:
                reason, seconds = make_scene(work, seed, a.samples)
                crashes = 0
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
                reason, crashes = f"failed: {error}", crashes + 1
                shutil.copytree(work, a.dir / f"failed-{seed}", dirs_exist_ok=True)
                if crashes == 3:
                    raise SystemExit(f"three seeds in a row failed, stopping\n{error}")
            seconds = dict(seconds if reason is None else {}, total=round(time.time() - start, 1))
            if reason:
                rejected.append({"seed": seed, "reason": reason})
                write_json(a.dir / "rejected.json", rejected)
                log(f"make {i:03d} seed {seed} rejected: {reason.splitlines()[0]} ({seconds['total']} s)")
            else:
                write_json(work / "meta.json", {"seed": seed, "seconds": seconds})
                work.rename(folder)
                log(f"make {i:03d} seed {seed} ok {seconds}")
            seed += 1
    print(f"make: {len(folders(a.dir, a.n))} scenes, {len(rejected)} seeds thrown out", flush=True)


# --- paint ------------------------------------------------------------------

def edges(picture, strong):
    """Thin edges (mask) and their gradient direction in 4 bins; `strong` is the share of pixels kept."""
    import cv2
    gray = cv2.GaussianBlur(np.asarray(picture.convert("L").resize(SIZE)), (0, 0), 1.2)
    gx, gy = (cv2.Sobel(gray, cv2.CV_16S, *d) for d in ((1, 0), (0, 1)))
    high = float(np.quantile(np.hypot(gx, gy), 1 - strong))
    thin = cv2.Canny(gx, gy, high * 0.5, high, L2gradient=True) > 0
    direction = np.floor((np.arctan2(gy, gx) % np.pi) / np.pi * 4 + 0.5).astype(int) % 4
    return thin, direction


def edge_share(render_edges, painting_edges):
    """Share of the render's strong edges with a painted edge of like direction within RADIUS pixels."""
    from scipy.ndimage import distance_transform_edt
    (a, a_dir), (b, b_dir) = render_edges, painting_edges
    found = total = 0
    for k in range(4):
        mine = a & (a_dir == k)
        near = distance_transform_edt(~(b & (b_dir == k)))
        found += int((near[mine] <= RADIUS).sum())
        total += int(mine.sum())
    return found / max(total, 1)


def paint_scores(render, painting):
    """score: how far the edges agree better in place than with the same painting shifted 2.5 %.

    Busy paintings have an edge near everything, so chance is measured on the painting itself.
    About 0 for a painting that moved by 2 % or shows something else; half as much at 0.5 %.
    """
    mine, (thin, direction) = edges(render, 0.06), edges(painting, 0.14)
    own = edge_share(mine, (thin, direction))
    chance = float(np.mean([edge_share(mine, (np.roll(thin, shift, (0, 1)), np.roll(direction, shift, (0, 1))))
                            for shift in ((0, 24), (0, -24), (24, 0), (-24, 0))]))
    return dict(own=round(own, 4), chance=round(chance, 4), score=round((own - chance) / max(1 - chance, 1e-6), 4))


def usable(folder, threshold):
    check = read_json(folder / "paint.json")
    return bool(check) and check["score"] >= threshold


def paint_batch(jobs, folder):
    """jobs: (beauty, prompt, seed, out). One ComfyUI server, so the model is loaded once."""
    args = []
    for beauty, prompt, seed, out in jobs:
        reference = out.with_name("paint_in.png")
        Image.open(beauty).convert("RGB").resize(PAINT_SIZE, Image.LANCZOS).save(reference)
        args.append(["--image", str(reference), "--prompt", prompt, "--seed", str(seed),
                     "--size", "%dx%d" % PAINT_SIZE, "-o", str(out)])
    write_json(folder / "paint_jobs.json", args)
    with gpu_lock():
        start = time.time()
        try:
            run([sys.executable, "-m", "production.edit_image", "--batch", folder / "paint_jobs.json"],
                folder / "paint.log", env={"SR_COMFY_CACHE": "1"}, timeout=600 + 120 * len(jobs))
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            print(f"paint: {error}", flush=True)
        return time.time() - start


def prompt_of(folder):
    seed = read_json(folder / "meta.json")["seed"]
    return PROMPTS[seed % len(PROMPTS)].format(time=F.load(folder / "truth.yaml")["look"]["time"])


def paint(a):
    scenes = folders(a.dir, a.n, a.start)
    # Same prompts side by side: the text model is loaded for a new prompt only (50 s, against 10 s without).
    todo = sorted((scene for scene in scenes if not (scene[1] / "paint.png").exists()),
                  key=lambda scene: prompt_of(scene[1]))
    size = a.batch or PAINT_CHUNK
    for chunk in (todo[k:k + size] for k in range(0, len(todo), size)):
        check_stop(a)
        jobs = []
        for _, p in chunk:
            seed = read_json(p / "meta.json")["seed"]
            jobs.append((p / "render/beauty.png", prompt_of(p), seed, p / "paint_raw.png"))
        each = round(paint_batch(jobs, a.dir) / len(chunk), 1)
        for _, p in chunk:
            (p / "paint_in.png").unlink(missing_ok=True)
        for (i, p), (_, _, seed, raw) in zip(chunk, jobs):
            if raw.exists():
                Image.open(raw).convert("RGB").resize(SIZE, Image.LANCZOS).save(p / "paint_small.png")
                (p / "paint_small.png").replace(p / "paint.png")
                raw.unlink()
                write_json(p / "paint_cost.json", {"seconds": each, "prompt": seed % len(PROMPTS)})
                log(f"paint {i:03d} done ({each} s)")
            else:
                log(f"paint {i:03d} FAILED, see {a.dir / 'paint.log'}")
    painted = [(i, p) for i, p in scenes if (p / "paint.png").exists()]
    for _, p in painted:
        if not (p / "paint.json").exists():
            write_json(p / "paint.json", paint_scores(Image.open(p / "render/beauty.png"), Image.open(p / "paint.png")))
    bad = 0
    for i, p in painted:
        check = read_json(p / "paint.json")
        ok = usable(p, a.threshold)
        bad += not ok
        log(f"paint {i:03d} own {check['own']:.2f} chance {check['chance']:.2f} score {check['score']:.2f} "
              f"{'ok' if ok else 'MOVED, thrown out'}")
    print(f"paint: {bad} of {len(painted)} paintings thrown out at threshold {a.threshold}", flush=True)


# --- read, fit, build -------------------------------------------------------

def read_one(reader, picture, out):
    from city import read
    read.read(reader, picture, out)


def unload(reader):
    """Ollama keeps a model on the GPU after a call; free it before the lock goes to someone else."""
    from city.read import LOCAL
    body = json.dumps({"model": LOCAL[reader], "keep_alive": 0}).encode()
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate", body), timeout=60).read()


def read(a):
    reader = a.reader
    if reader not in ("l1", "l2", "f"):
        raise SystemExit("read needs --reader l1, l2 or f")
    limit = a.n
    if reader == "f":
        limit = min(limit, FRONTIER_SCENES)
    if a.clean:
        limit, name = min(limit, CLEAN_SCENES), f"{reader}-clean"
        todo = [(i, p, p / "render/beauty.png") for i, p in folders(a.dir, limit, a.start)]
    else:
        name = reader
        todo = [(i, p, p / "paint.png") for i, p in folders(a.dir, limit, a.start) if usable(p, a.threshold)]
    todo = [(i, p, pic) for i, p, pic in todo if not (p / f"read/{name}.cost.json").exists()]
    size, failed = a.batch or 4, 0
    for chunk in (todo[k:k + size] for k in range(0, len(todo), size)):
        def go():
            nonlocal failed
            for i, p, picture in chunk:
                check_stop(a, gpu=reader != "f")
                try:
                    start = time.time()
                    read_one(reader, picture, p / f"read/{name}.yaml")
                    log(f"read {i:03d} {name} done ({time.time() - start:.0f} s)")
                    if a.on_read and not a.clean:
                        a.on_read(i, p)
                except Exception as error:   # one bad answer must not stop a night run
                    failed += 1
                    log(f"read {i:03d} {name} FAILED: {type(error).__name__}: {str(error)[:200]}")
        if reader == "f":
            go()
            continue
        check_stop(a)
        with gpu_lock():
            try:
                go()
            finally:
                try:
                    unload(reader)
                except OSError as error:
                    print(f"read: could not unload the model: {error}", flush=True)
    if failed:
        raise SystemExit(f"read: {failed} scenes failed; run the step again")


def fit_boxes(form):
    """At most ten boxes from the reader's own landmarks, near frames and signs."""
    out = []
    for key, role in (("landmarks", "landmark"), ("near", "near"), ("signs", "sign")):
        found = []
        for k, item in enumerate(form[key]):
            b = item.get("box")
            if b and len(b) == 4 and b[0] < b[2] and b[1] < b[3]:
                label = item.get("text") if key == "signs" else item.get("kind")
                found.append({"name": str(label or role), "role": f"{role}:{k}", "box": b})
        out += sorted(found, key=lambda t: -(t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]))
    return out[:10]


def fit_one(picture, things, form, out, log, minutes, samples):
    extra = [] if samples is None else ["--samples", samples]   # else city.fit's own choice
    run([sys.executable, "-m", "city.fit", picture, things, form, out, "--minutes", minutes, *extra], log,
        env=NO_LOCK, timeout=600 + 90 * minutes)


def fit_scene(a, reader, i, p):
    """Fit one scene's form, unless that is done or cannot be done yet. False if it failed."""
    source, out = p / f"read/{reader}.yaml", p / f"fit/{reader}"
    with lock_of(out):
        if not (p / f"read/{reader}.cost.json").exists() or not usable(p, a.threshold) or (out / "fit.json").exists():
            return True
        check_stop(a)
        start = time.time()
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        try:
            form = F.load(source)
            boxes = fit_boxes(form)
            reason = "the form has no boxes" if not boxes else "the form does not pass check" if F.check(form) else ""
            if reason:
                # nothing to fit: the search result is the reader's form
                shutil.copyfile(source, out / "form.yaml")
                write_json(out / "fit.json", {"skipped": reason, "seconds": 0})
                log(f"fit {i:03d} {reader} kept as read: {reason}")
                return True
            write_json(out / "boxes.json", boxes)
            run([sys.executable, "-m", "city.things", p / "paint.png", out / "boxes.json", "-o", out / "things"],
                out / "things.log", env=NO_GPU)
            fit_one(p / "paint.png", out / "things", source, out, out / "fit.log", a.minutes, a.fit_samples)
            if not (out / "form.yaml").exists():
                raise RuntimeError("city.fit wrote no form.yaml")
            seconds = round(time.time() - start, 1)
            write_json(out / "fit.json", {"seconds": seconds})
            log(f"fit {i:03d} {reader} done ({seconds} s)")
            return True
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            log(f"fit {i:03d} {reader} FAILED: {str(error)[:400]}")
            return False


def fit(a):
    if a.reader not in ("l1", "l2", "f"):
        raise SystemExit("fit needs --reader l2 or f")
    scenes = folders(a.dir, min(a.n, FIT_SCENES), a.start)
    pool = ThreadPoolExecutor(FITS)
    try:
        done = list(pool.map(lambda scene: fit_scene(a, a.reader, *scene), scenes))
    finally:
        pool.shutdown(cancel_futures=True)
    if not all(done):
        raise SystemExit(f"fit: {done.count(False)} scenes failed; run the step again")


def forms_of(folder):
    """reader -> (form file, seconds, paid tokens) of everything read or fitted in a scene."""
    out = {}
    for cost in sorted(folder.glob("read/*.cost.json")):
        name = cost.name[:-len(".cost.json")]
        info = read_json(cost)
        paid = sum(c.get("paid", 0) for c in info["calls"])
        out[name] = (folder / f"read/{name}.yaml", info["seconds"], paid)
    for done in sorted(folder.glob("fit/*/fit.json")):
        name = done.parent.name
        if (done.parent / "form.yaml").exists() and name in out:
            out[f"{name}+fit"] = (done.parent / "form.yaml", out[name][1] + read_json(done)["seconds"], out[name][2])
    return out


def rule(folder, picture, build_dir, out, horizon):
    temp = Path(out).with_name("ruler.tmp.json")
    run([sys.executable, "-m", "city.ruler", folder / "ref", picture, build_dir, "-o", temp,
         "--horizon", horizon], Path(out).with_suffix(".log"))
    temp.replace(out)


def rule_both(folder, build_dir, out, horizon):
    """Two marks of one built scene, both with the true masks and depth (docs/LOG.md, 30 Dec 22:35).

    A, ruler_true.json: against the true unpainted render, where the true form has error 0; the verdict uses it.
    B, ruler.json: against the painting, which is all that readers and search ever see.
    """
    rule(folder, folder / "paint.png", build_dir, out / "ruler.json", horizon)
    rule(folder, folder / "render/beauty.png", build_dir, out / "ruler_true.json", horizon)


def build(a):
    failed = 0
    for i, p in folders(a.dir, a.n, a.start):
        if not usable(p, a.threshold):
            continue
        horizon = F.load(p / "truth.yaml")["camera"]["horizon"]
        todo = {k: v for k, v in forms_of(p).items() if not k.endswith("-clean")}
        # "truth": the true render against its painting, the best any form can reach
        todo["truth"] = (None, 0, 0)
        for name, (form, seconds, paid) in todo.items():
            out = p / f"build/{name}"
            if (out / "ruler_true.json").exists() or (a.reader and name.split("+")[0] not in (a.reader, "truth")):
                continue
            check_stop(a, gpu=form is not None)
            start = time.time()
            out.mkdir(parents=True, exist_ok=True)
            try:
                if form is None:
                    rule_both(p, p / "render", out, horizon)
                else:
                    times = render_form(form, out, a.samples)
                    write_json(out / "cost.json", {"seconds": round(seconds + sum(times), 1), "paid_tokens": paid})
                    rule_both(p, out, out, horizon)
                log(f"build {i:03d} {name} done ({time.time() - start:.0f} s)")
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
                if form is not None and F.check(F.load(form)):
                    # the reader's own broken form cannot be built: the worst scene
                    for file in ("ruler.json", "ruler_true.json"):
                        write_json(out / file, dict({k: 1.0 for k in RULER}, failed=str(error)[:300]))
                    log(f"build {i:03d} {name} the form cannot be built, errors set to 1")
                else:
                    failed += 1
                    log(f"build {i:03d} {name} FAILED: {str(error)[:400]}")
    if failed:
        raise SystemExit(f"build: {failed} builds failed; run the step again")


# --- marks ------------------------------------------------------------------

def flat_marks(truth, form):
    m = F.mark(truth, form)
    out = {"form": m["error"], "choices": m["choices"], "numbers": m["numbers"]}
    out.update({f"block {k}": v for k, v in m["blocks"].items()})
    out.update({f"{k} {s}": v for k, stats in m["lists"].items() for s, v in stats.items()})
    return out


def bootstrap(values, rounds=4000):
    """Mean and 90 % interval over scenes."""
    v = np.asarray(values, float)
    means = v[np.random.default_rng(0).integers(0, len(v), (rounds, len(v)))].mean(1)
    low, high = np.quantile(means, [0.05, 0.95])
    return {"mean": round(float(v.mean()), 4), "low": round(float(low), 4), "high": round(float(high), 4),
            "n": len(v)}


def compare(rows, readers):
    """Every metric of every reader, over the scenes that all of `readers` have."""
    out = {"readers": {}}
    for kind in ("form", "ruler"):
        have = [r for r in readers if any(kind in row for row in rows.get(r, {}).values())]
        if not have:
            continue
        shared = sorted(set.intersection(*({i for i, row in rows[r].items() if kind in row} for r in have)))
        out[f"{kind}_scenes"] = shared
        for r in have:
            values = {}
            for i in shared:
                for k, v in rows[r][i][kind].items():
                    values.setdefault(k, []).append(v)
            out["readers"].setdefault(r, {}).update({k: bootstrap(v) for k, v in values.items()})
    return out


def collect(a):
    """reader -> scene -> {"form": marks, "ruler": marks, "cost": ...}"""
    rows = {}
    for i, p in folders(a.dir, a.n):
        if not (p / "truth.yaml").exists():
            continue
        truth, ok = F.load(p / "truth.yaml"), usable(p, a.threshold)
        for name, (form, seconds, paid) in forms_of(p).items():
            if ok or name.endswith("-clean"):
                rows.setdefault(name, {})[i] = {"form": flat_marks(truth, F.load(form)),
                                                "cost": {"seconds": seconds, "paid tokens": paid}}
        for done in p.glob("build/*/ruler_true.json"):
            name = done.parent.name
            if ok:
                row = rows.setdefault(name, {}).setdefault(i, {})
                row["ruler"] = {f"{mark} {k}": v for mark, file in (("A", done), ("B", done.with_name("ruler.json")))
                                for k, v in read_json(file).items() if k in RULER and v is not None}
    for scenes in rows.values():
        for row in scenes.values():
            # cost travels with the form marks
            if "cost" in row:
                row["form"].update(row.pop("cost"))
    return rows


ORDER = ["l1", "l2", "l1+fit", "l2+fit", "f", "f+fit"]     # local readers first: they are the numerators
RATIOS = {"A": ("ruler", "A scene"), "B": ("ruler", "B scene"), "form": ("form", "form")}


def ratio(x, y, rounds=4000):
    """mean(x) / mean(y) over paired scenes, with a 90 % bootstrap interval."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not len(x) or y.mean() <= 1e-9:
        return None
    at = np.random.default_rng(0).integers(0, len(x), (rounds, len(x)))
    low, high = np.quantile(x[at].mean(1) / np.maximum(y[at].mean(1), 1e-9), [0.05, 0.95])
    return {"mean": round(float(x.mean() / y.mean()), 4), "low": round(float(low), 4),
            "high": round(float(high), 4), "n": len(x)}


def ratios(rows):
    """For every pair of readers, over the scenes both have."""
    have = [r for r in ORDER if r in rows]
    out = {}
    for k, a in enumerate(have):
        for b in have[k + 1:]:
            found = {}
            for name, (kind, key) in RATIOS.items():
                shared = sorted(i for i in rows[a].keys() & rows[b].keys()
                                if key in rows[a][i].get(kind, {}) and key in rows[b][i].get(kind, {}))
                found[name] = ratio(*([rows[r][i][kind][key] for i in shared] for r in (a, b)))
            out[f"{a} / {b}"] = found
    return out


def ratio_table(found):
    if not found:
        return []
    lines = ["## Ratios", "",
             "Mean error of the first reader over that of the second, [90 % interval], on the scenes both have "
             "(number in brackets). A: scene error against the true unpainted render, which the verdict uses "
             "(at most 1.25, reader + search). B: scene error against the painting. form: form error.", "",
             "| readers | A | B | form |", "|---|---|---|---|"]
    for pair, marks in found.items():
        cells = ["-" if r is None else f"{r['mean']:.3f} [{r['low']:.3f}, {r['high']:.3f}] ({r['n']})"
                 for r in (marks[name] for name in RATIOS)]
        lines.append(f"| {pair} | " + " | ".join(cells) + " |")
    return lines + [""]


def table(title, result):
    readers = list(result["readers"])
    if not readers:
        return []
    lines = [f"## {title}", "",
             f"Mean [90 % interval]. Form marks on {len(result.get('form_scenes', []))} shared scenes, "
             f"ruler marks on {len(result.get('ruler_scenes', []))}. Errors: lower is better; "
             "choices, recall, precision, overlap: higher is better.", "",
             "| metric | " + " | ".join(readers) + " |", "|---" * (len(readers) + 1) + "|"]
    for key in dict.fromkeys(k for r in readers for k in result["readers"][r]):
        cells = []
        for r in readers:
            s = result["readers"][r].get(key)
            digits = 0 if key in ("seconds", "paid tokens") else 3
            cells.append("-" if s is None else f"{s['mean']:.{digits}f} [{s['low']:.{digits}f}, {s['high']:.{digits}f}]")
        name = f"ruler {key}" if key[:2] in ("A ", "B ") else key
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines + [""]


def plan(first=40, total=100):
    """The steps of `all`: (step, reader, start, end). What matters most comes first."""
    def built(end, *steps):
        return [*steps, ("marks", None, 0, end)]

    out = built(first, ("make", None, 0, first), ("paint", None, 0, first), ("read", "l2", 0, first),
                ("read", "f", 0, first), ("fit", "l2", 0, first), ("fit", "f", 0, first),
                ("build", "l2", 0, first), ("build", "f", 0, first))
    out += built(first, ("read", "l1", 0, first), ("build", "l1", 0, first))
    out += built(total, ("make", None, first, total), ("paint", None, first, total), ("read", "l2", first, total),
                 ("build", "l2", first, total))
    out += built(total, ("read", "l1", first, total), ("build", "l1", first, total))
    return [step for step in out if step[2] < step[3]]


def everything(a):
    """Run the plan, with builds of what comes next beside each GPU step and one fit beside each reader.

    A step that fails for some scenes does not stop the steps after it; run `all` again. At --until or
    STOP_NEW_JOBS the marks of what exists are written and the run ends.
    """
    failed, ahead, first = [], Ahead(), min(40, a.n)
    beside = ThreadPoolExecutor(1)
    fits = []

    def fit_beside(reader, scene):
        if reader in ("l2", "f") and scene[0] < FIT_SCENES:
            fits.append(beside.submit(fit_scene, a, reader, *scene))
    try:
        for step, reader, start, end in plan(first, a.n):
            what = f"{step} {reader or ''} {start}-{end - 1}"
            args = argparse.Namespace(**dict(vars(a), reader=reader, start=start, n=end, clean=False))
            log(f"=== {what}")
            if step == "read":
                args.on_read = lambda i, p, reader=reader: fit_beside(reader, (i, p))
                # forms of an earlier run or step that are still waiting for their fit
                for other in ("l2", "f"):
                    for scene in folders(a.dir, min(end, FIT_SCENES), start):
                        fit_beside(other, scene)
            if step == "fit":
                # the fit step takes over with FITS workers; the one running beside is waited for by its lock
                for job in fits:
                    job.cancel()
            if step in ("read", "fit"):
                ahead.forms(args)
                # the last GPU step before the second batch of scenes is made
                if (step, reader, start) == ("read", "l1", 0) and a.n > first:
                    ahead.seeds(args, a.n - len(folders(a.dir)))
            began = time.time()
            try:
                STEPS[step](args)
            except (Exception, SystemExit) as error:
                if step == "make":
                    raise
                failed.append(what)
                log(f"=== {what} FAILED: {str(error)[:300]}")
            log(f"=== {what} took {time.time() - began:.0f} s")
    except Stop as reason:
        log(f"stopped: {reason}")
        marks(argparse.Namespace(**vars(a)))
        return
    finally:
        beside.shutdown(cancel_futures=True)
        ahead.cancel()
    if failed:
        raise SystemExit("all: run again for " + "; ".join(failed))


def marks(a):
    rows = collect(a)
    groups = {"Readers": ["l1", "l2", "f", "truth"], "With search": ["l2", "f", "l2+fit", "f+fit"]}
    for r in ("l1", "l2", "f"):
        if f"{r}-clean" in rows:
            groups[f"Painted against clean render, {r}"] = [r, f"{r}-clean"]
    if not any(r.endswith("+fit") for r in rows):
        del groups["With search"]
    result = {title: compare(rows, readers) for title, readers in groups.items()}
    per_reader = {r: {"forms": sum("form" in row for row in scenes.values()),
                      "built": sum("ruler" in row for row in scenes.values())} for r, scenes in sorted(rows.items())}
    painted = [p for _, p in folders(a.dir, a.n) if (p / "paint.json").exists()]
    counts = {"scenes": len(folders(a.dir, a.n)), "seeds_thrown_out": len(read_json(a.dir / "rejected.json", [])),
              "paintings": len(painted), "paintings_thrown_out": sum(not usable(p, a.threshold) for p in painted),
              "threshold": a.threshold,
              "paid_tokens_total": sum(row["form"].get("paid tokens", 0) for scenes in rows.values()
                                       for name, row in scenes.items() if "form" in row)}
    found = ratios(rows)
    write_json(a.dir / "marks.json", {"counts": counts, "per_reader": per_reader, "ratios": found, "tables": result,
                                      "scenes": rows})
    text = ["# Exam marks", "", ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in counts.items()), "",
            "Scenes per reader: " + "; ".join(f"{r} {n['forms']} forms, {n['built']} built"
                                              for r, n in per_reader.items()), ""]
    text += ratio_table(found)
    for title, r in result.items():
        text += table(title, r)
    (a.dir / "marks.md").write_text("\n".join(text))
    print("\n".join(text))


def drop(a):
    order = ["make", "paint", "read", "fit", "build"]
    if a.what not in order:
        raise SystemExit("drop needs one of " + ", ".join(order))
    after = order[order.index(a.what):]
    if a.what == "make":
        for p in [p for _, p in folders(a.dir)] + list(a.dir.glob("failed-*")) + list(a.dir.glob("pre")):
            shutil.rmtree(p)
        (a.dir / "rejected.json").unlink(missing_ok=True)
        return
    r = a.reader or "*"
    patterns = {"paint": ["paint*"], "read": [f"read/{r}.*", f"read/{r}-clean.*"], "fit": [f"fit/{r}"],
                "build": [f"build/{r}", f"build/{r}+fit"]}
    if a.what == "fit":
        patterns["build"] = [f"build/{r}+fit"]
    if not a.reader:
        patterns.update(read=["read"], fit=["fit"])
        patterns["build"] = ["build"] if a.what != "fit" else patterns["build"]
    for _, p in folders(a.dir):
        for step in after:
            for pattern in patterns.get(step, []):
                for path in list(p.glob(pattern)):
                    shutil.rmtree(path) if path.is_dir() else path.unlink()


STEPS = dict(make=make, paint=paint, read=read, fit=fit, build=build, marks=marks, drop=drop, all=everything)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m city.exam")
    ap.add_argument("step", choices=STEPS)
    ap.add_argument("what", nargs="?", help="drop: the step to delete from")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--from", dest="start", type=int, default=0, help="first scene")
    ap.add_argument("--dir", type=Path, default=Path("data/exam"))
    ap.add_argument("--reader")
    ap.add_argument("--clean", action="store_true", help="read the unpainted renders of the first 20 scenes")
    ap.add_argument("--batch", type=int, help=f"scenes per hold of the GPU lock (paint {PAINT_CHUNK}, read 4)")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=3, help="search time of city.fit per scene; 80 fits in 5 h")
    ap.add_argument("--fit-samples", type=int)
    ap.add_argument("--until", help="HH:MM; no new GPU work starts after it")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help="lowest edge score of a usable painting")
    a = ap.parse_args(argv)
    a.dir = a.dir.resolve()
    a.deadline = deadline_of(a.until) if a.until else None
    a.on_read = None
    try:
        STEPS[a.step](a)
    except Stop as reason:
        log(f"stopped: {reason}")


if __name__ == "__main__":
    main()
