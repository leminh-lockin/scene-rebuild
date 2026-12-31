"""city.exam with stand-ins for Blender, ComfyUI, the readers, SAM and city.fit; things --ids and the ruler are real."""
import argparse
import datetime
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from city import exam as E
from city import form as F
from city import ruler

W, H = E.SIZE


def fake_render(form_path, out, samples):
    """Flat shapes where the form puts its things, with the id map job.py would write."""
    form = F.load(form_path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids, picture = Image.new("I", E.SIZE, 0), Image.new("RGB", E.SIZE, (20, 30, 60))
    a, b, roles = ImageDraw.Draw(ids), ImageDraw.Draw(picture), {}
    rng = np.random.default_rng(len(form["landmarks"]) * 100 + form["camera"]["fov"])

    def add(role, draw):
        number = len(roles) + 1
        roles[str(number)] = role
        colour = tuple(int(v) for v in rng.integers(60, 255, 3))
        draw(a, number)
        draw(b, colour)

    def rect(box):
        xy = [box[0] * W / 1000, box[1] * H / 1000, box[2] * W / 1000, box[3] * H / 1000]
        return lambda d, c: d.rectangle(xy, fill=c)

    add("ground", rect([0, 700, 1000, 1000]))
    for key, role in E.KINDS.items():
        for item in form[key]:
            if key == "links":
                line = [(x * W / 1000, y * H / 1000) for x, y in item["points"]]
                add(role, lambda d, c: d.line(line, fill=c, width=9))
            else:
                add(role, rect(item["box"]))
    for x in range(0, 1000, 90):
        add("tower", rect([x + 10, int(rng.integers(560, 700)), x + 60, 760]))
    picture.save(out / "beauty.png")
    ids = np.array(ids, np.int32)
    depth = np.where(ids > 0, 50 + ids * 5.0, 1e10).astype(np.float32)
    np.savez_compressed(out / "passes.npz", ids=ids, depth=depth)
    E.write_json(out / "scene.json", E.index_roles(roles))
    return 1.0, 2.0


def fake_paint(jobs, folder):
    for beauty, _, seed, out in jobs:
        a = np.asarray(Image.open(beauty), float)
        a += np.random.default_rng(seed).normal(0, 4, a.shape)
        Image.fromarray(a.clip(0, 255).astype(np.uint8)).resize(E.PAINT_SIZE).save(out)
    return 3.0


@pytest.fixture
def stand_ins(monkeypatch, tmp_path):
    calls = []

    def read_one(reader, picture, out):
        calls.append((reader, Path(picture)))
        form = F.load(Path(out).parents[1] / "truth.yaml")
        if reader != "f":
            form["landmarks"] = form["landmarks"][:1]
        Path(out).parent.mkdir(exist_ok=True)
        F.save(form, out)
        paid = 1000 if reader == "f" else 0
        Path(out).with_suffix(".cost.json").write_text(json.dumps(
            {"reader": reader, "seconds": 5.0, "calls": [{"paid": paid}], "errors": []}))

    real_run, real_build = E.run, E.build_blend
    monkeypatch.setattr(E, "STOP", tmp_path / "STOP_NEW_JOBS")

    def build_blend(form_path, out):
        calls.append(("blend", Path(out)))

    def run(command, log, env=None, timeout=1800):
        command = [str(c) for c in command]
        if "city.things" in command and command[-3].endswith("boxes.json"):
            Path(command[-1]).mkdir(parents=True)
            return
        real_run(command, log, env, timeout)

    def fit_one(picture, things, form, out, log, minutes, samples):
        calls.append(("fit", things))
        F.save(F.load(form), out / "form.yaml")

    @contextmanager
    def lock():
        with open(tmp_path / "lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def rule(folder, picture, build_dir, out, horizon):
        # in process: one AlexNet load for the whole test
        ruler.main([str(folder / "ref"), str(picture), str(build_dir), "-o", str(out),
                    "--horizon", str(horizon)])

    for name, value in dict(rule=rule, build_blend=build_blend, render_form=fake_render, paint_batch=fake_paint, read_one=read_one, run=run,
                            fit_one=fit_one, unload=lambda r: None, gpu_lock=lock).items():
        monkeypatch.setattr(E, name, value)
    return calls


def test_index_roles():
    out = E.index_roles({"10": "landmark", "2": "landmark", "3": "tower", "4": "sign", "11": "sign_host"})
    assert [o["role"] for o in out] == ["landmark:0", "tower", "sign:0", "landmark:1", "sign_host"]
    assert E.index_roles(out) == out


def test_visible_truth_drops_hidden_and_cuts_boxes():
    form = F.defaults({"landmarks": [{"box": [100, 100, 400, 800]}, {"box": [500, 100, 600, 400]}],
                       "links": [{"points": [[0, 900], [1000, 900]], "d0": 100, "d1": 300}]})
    ids = np.zeros((H, W), np.int32)
    ids[54:216, 96:384] = 1                       # landmark 0 shows only down to y = 400
    ids[54:55, 480:500] = 2                       # landmark 1: a few pixels
    ids[480:495, 0:480] = 3                       # the link shows only on the left half
    scene = [{"id": 1, "role": "landmark:0"}, {"id": 2, "role": "landmark:1"}, {"id": 3, "role": "link:0"}]
    truth = E.visible_truth(form, ids, scene)
    assert [m["box"] for m in truth["landmarks"]] == [[100, 100, 400, 400]]
    link = truth["links"][0]
    assert link["points"][0] == [0, 900] and 490 <= link["points"][-1][0] <= 520
    assert link["d0"] == 100 and 100 < link["d1"] < 200
    assert F.check(truth) == []


def test_useless():
    bright = np.full((H, W, 3), 100, np.uint8)
    ids = np.zeros((H, W), np.int32)
    scene = [{"id": 1, "role": "landmark:0"}]
    two = {"landmarks": [1, 2]}
    assert E.useless(bright // 10, ids, scene, two) == "nearly black"
    assert E.useless(bright, ids, scene, two) is None
    assert E.useless(bright, ids, scene, {"landmarks": [1]}).startswith("fewer")
    ids[:, :800] = 1
    assert E.useless(bright, ids, scene, two).startswith("one thing")


def test_edge_check_tells_a_moved_painting():
    rng = np.random.default_rng(1)
    picture = Image.new("RGB", E.SIZE, (20, 20, 40))
    draw = ImageDraw.Draw(picture)
    for _ in range(120):
        x, y = rng.integers(0, W), rng.integers(0, H)
        draw.rectangle([x, y, x + rng.integers(20, 90), y + rng.integers(20, 90)],
                       fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    painted = Image.fromarray((np.asarray(picture) + rng.normal(0, 8, (H, W, 3))).clip(0, 255).astype(np.uint8))
    moved = Image.fromarray(np.roll(np.asarray(painted), 25, axis=1))
    assert E.paint_scores(picture, painted)["score"] > 0.9 > E.THRESHOLD
    assert E.paint_scores(picture, moved)["score"] < E.THRESHOLD


def test_bootstrap_and_paired_scenes():
    s = E.bootstrap([0.1, 0.2, 0.3, 0.4])
    assert s["low"] < s["mean"] == 0.25 < s["high"] and s["n"] == 4
    rows = {"l1": {0: {"form": {"form": 0.5}}, 1: {"form": {"form": 0.9}}}, "f": {0: {"form": {"form": 0.1}}}}
    out = E.compare(rows, ["l1", "f", "l2"])
    assert out["form_scenes"] == [0] and out["readers"]["l1"]["form"]["mean"] == 0.5


def test_fit_boxes():
    form = F.defaults({"landmarks": [{"box": [0, 0, 10, 10]}, {"box": [0, 0, 500, 500]}],
                       "signs": [{"box": [0, 0, 5, 5], "text": "市"}] * 16})
    boxes = E.fit_boxes(form)
    assert len(boxes) == 10 and [b["role"] for b in boxes[:2]] == ["landmark:1", "landmark:0"]


def test_whole_chain(stand_ins, tmp_path, capsys):
    calls, root = stand_ins, tmp_path / "exam"
    go = lambda *args: E.main([*args, "--dir", str(root), "--n", "2"])

    go("make")
    go("paint")
    go("read", "--reader", "l1")
    go("read", "--reader", "l1", "--clean")
    go("read", "--reader", "f")
    go("fit", "--reader", "f")
    go("build")
    go("marks")
    assert [p.name for _, p in E.folders(root)] == ["000", "001"]
    scene = root / "000"
    for name in ("meta.json", "truth.yaml", "render/beauty.png", "ref/masks.npz", "paint.png", "paint.json",
                 "read/l1.yaml", "read/l1-clean.yaml", "fit/f/form.yaml", "build/l1/ruler.json",
                 "build/f+fit/ruler.json", "build/truth/ruler.json"):
        assert (scene / name).exists(), name
    assert ("l1", scene / "paint.png") in calls and ("l1", scene / "render/beauty.png") in calls

    marks = json.loads((root / "marks.json").read_text())
    readers = marks["tables"]["Readers"]["readers"]
    assert readers["f"]["form"]["mean"] == 0 < readers["l1"]["form"]["mean"]
    assert readers["f"]["paid tokens"]["mean"] == 1000 and readers["l1"]["seconds"]["mean"] == 5
    # the true form scores 0 against the true render, not against the painting
    assert readers["truth"]["A scene"]["mean"] < 1e-6 < readers["truth"]["B scene"]["mean"]
    assert readers["l1"]["A scene"]["mean"] > 0.05
    assert marks["ratios"]["l1 / f"]["form"] is None          # f is perfect here: nothing to divide by
    assert marks["ratios"]["l1 / f+fit"]["B"]["n"] == 2 and "## Ratios" in (root / "marks.md").read_text()
    assert set(marks["tables"]["With search"]["readers"]) == {"f", "f+fit"}
    assert "Painted against clean render, l1" in marks["tables"]
    assert marks["counts"]["paintings_thrown_out"] == 0 and marks["counts"]["paid_tokens_total"] >= 2000
    assert "| form |" in (root / "marks.md").read_text()

    before = len(calls)
    for step in (["make"], ["paint"], ["read", "--reader", "l1"], ["fit", "--reader", "f"], ["build"]):
        go(*step)
    assert len(calls) == before

    go("drop", "build")
    assert not (scene / "build").exists() and (scene / "read/f.yaml").exists()
    go("drop", "read", "--reader", "l1")
    assert not (scene / "read/l1.yaml").exists() and (scene / "read/f.yaml").exists()
    go("drop", "make")
    assert E.folders(root) == []


def test_thrown_seeds_and_thrown_paintings(stand_ins, tmp_path, monkeypatch):
    root = tmp_path / "exam"
    real = E.useless
    monkeypatch.setattr(E, "useless", lambda *a: "nearly black" if not (root / "rejected.json").exists() else real(*a))
    E.main(["make", "--dir", str(root), "--n", "1"])
    assert [r["seed"] for r in json.loads((root / "rejected.json").read_text())][0] == 0
    assert json.loads((root / "000/meta.json").read_text())["seed"] >= 1
    E.main(["paint", "--dir", str(root), "--n", "1", "--threshold", "2"])
    E.main(["read", "--reader", "l1", "--dir", str(root), "--n", "1", "--threshold", "2"])
    assert stand_ins == []


def test_plan_order():
    steps = E.plan()
    names = [f"{s} {r or ''} {a}-{b}" for s, r, a, b in steps if s != "marks"]
    assert names == ["make  0-40", "paint  0-40", "read l2 0-40", "read f 0-40", "fit l2 0-40", "fit f 0-40",
                     "build l2 0-40", "build f 0-40", "read l1 0-40", "build l1 0-40", "make  40-100",
                     "paint  40-100", "read l2 40-100", "build l2 40-100", "read l1 40-100", "build l1 40-100"]
    assert steps[8] == ("marks", None, 0, 40) and steps[-1] == ("marks", None, 0, 100)
    assert all(start < end for _, _, start, end in E.plan(2, 2))


def test_until_and_stop_file(stand_ins, tmp_path, capsys):
    now = datetime.datetime(2026, 12, 30, 22, 0)
    assert E.deadline_of("11:30", now) == datetime.datetime(2026, 12, 31, 11, 30).timestamp()
    later = datetime.datetime(2026, 12, 31, 11, 40)
    assert E.deadline_of("11:30", later) < later.timestamp()
    root = tmp_path / "exam"
    E.main(["all", "--dir", str(root), "--n", "2", "--until", f"{datetime.datetime.now():%H:%M}"])
    assert E.folders(root) == [] and "stopped: it is past --until" in capsys.readouterr().out
    assert (root / "marks.md").exists()
    E.STOP.touch()
    E.main(["make", "--dir", str(root), "--n", "2"])
    assert E.folders(root) == [] and "stopped" in capsys.readouterr().out


def test_all_runs_the_chain_and_resumes(stand_ins, tmp_path):
    root = tmp_path / "exam"
    E.main(["all", "--dir", str(root), "--n", "2"])
    for name in ("build/l2/ruler.json", "build/f+fit/ruler.json", "build/l2+fit/ruler.json", "build/l1/ruler.json"):
        assert (root / "001" / name).exists(), name
    assert "Scenes per reader: f 2 forms, 2 built" in (root / "marks.md").read_text()
    before = len(stand_ins)
    E.main(["all", "--dir", str(root), "--n", "2"])
    assert len(stand_ins) == before


def test_builds_ahead(tmp_path, monkeypatch):
    built = []

    def run(command, log, env=None, timeout=1800):
        target = Path(command[command.index("--") + 2])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("blend")
        built.append(target.parent.name)

    monkeypatch.setattr(E, "run", run)
    monkeypatch.setattr(E, "STOP", tmp_path / "no-stop")
    monkeypatch.setattr(E, "CLAIMED", set())
    (tmp_path / "rejected.json").write_text('[{"seed": 4, "reason": "x"}]')
    ahead = E.Ahead()
    a = argparse.Namespace(dir=tmp_path, n=2, first_seed=0)
    ahead.seeds(a, 2)
    for job in ahead.jobs.values():
        job.result()
    assert sorted(built) == ["5", "6"] and (tmp_path / "pre/5/scene.blend").exists()
    E.build_blend(tmp_path / "pre/5/form.yaml", tmp_path / "pre/5")
    assert len(built) == 2
    ahead.cancel()


def test_fit_never_touches_the_gpu(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(E, "run", lambda command, log, env=None, timeout=1800: seen.append((command, env)))
    E.fit_one("p.png", "things", "form.yaml", tmp_path, tmp_path / "log", 3, None)
    command, env = seen[0]
    assert env == E.NO_LOCK and not Path(env["CITY_GPU_LOCK"]).exists() and "--samples" not in command


def test_ratios_pair_the_shared_scenes():
    def row(a, form):
        return {"ruler": {"A scene": a, "B scene": a + 0.2}, "form": {"form": form}}

    rows = {"l2+fit": {0: row(0.3, 0.5), 1: row(0.5, 0.5), 2: row(0.9, 0.9)},
            "f+fit": {0: row(0.2, 0.4), 1: row(0.4, 0.4)}, "truth": {0: row(0.0, 0.0)}}
    found = E.ratios(rows)
    assert list(found) == ["l2+fit / f+fit"]
    pair = found["l2+fit / f+fit"]
    assert pair["A"]["mean"] == pytest.approx(4 / 3, abs=1e-4) and pair["A"]["n"] == 2
    assert pair["B"]["mean"] == 1.2 and pair["form"]["mean"] == 1.25
    assert pair["A"]["low"] <= pair["A"]["mean"] <= pair["A"]["high"]
