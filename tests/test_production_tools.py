"""Tests for the production tools: guardrail, run driver, GPU queue, vote page.

No GPU is ever touched: queue tests replace the command table with a harmless
local Python command. Blender is never launched; run.py is exercised through
its guardrail-refusal path and by stubbing the subprocess call.
"""
from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path

import pytest

from production import guardrail, queue, run, vote


# --------------------------------------------------------------------------- guardrail
def write(tmp_path, body):
    p = tmp_path / "build.py"
    p.write_text(body)
    return p


def test_guardrail_allows_permitted(tmp_path):
    p = write(tmp_path, (
        "import bpy\n"
        "import mathutils\n"
        "import math, random\n"
        "import numpy as np\n"
        "import json\n"
        "import bmesh\n"
        "import production.kit\n"
        "import production.street_kit as street\n"
        "from production.kit import shapes\n"
        "from math import pi\n"
        "def build(ctx):\n"
        "    x = np.array([1, 2, 3])\n"
        "    f = open('read.txt')\n"            # read is fine
        "    g = open('r2.txt', 'r')\n"
        "    return x\n"
    ))
    assert guardrail.check(p) == []


@pytest.mark.parametrize("body,needle", [
    ("import os\n", "os"),
    ("import sys\n", "sys"),
    ("import subprocess\n", "subprocess"),
    ("import socket\n", "socket"),
    ("from os import path\n", "os"),
    ("import importlib\n", "importlib"),
    ("from . import kit\n", "relative"),
])
def test_guardrail_rejects_imports(tmp_path, body, needle):
    findings = guardrail.check(write(tmp_path, body))
    assert findings, body
    assert any(needle in f for f in findings), (body, findings)


@pytest.mark.parametrize("body,needle", [
    ("x = __import__('os')\n", "__import__"),
    ("eval('1+1')\n", "eval"),
    ("exec('x=1')\n", "exec"),
    ("compile('1', 'f', 'eval')\n", "compile"),
    ("import importlib\nimportlib.import_module('os')\n", "importlib"),
    ("f = open('x.txt', 'w')\n", "writing"),
    ("f = open('x.txt', 'a')\n", "writing"),
    ("f = open('x.txt', mode='w+')\n", "writing"),
    ("x = getattr(o, '__globals__')\n", "getattr"),
    ("x = o.__class__\n", "dunder"),
    ("import os\nos.system('x')\n", "os"),
    ("import sys\nprint(sys.argv)\n", "sys"),
])
def test_guardrail_rejects_dynamic(tmp_path, body, needle):
    findings = guardrail.check(write(tmp_path, body))
    assert findings, body
    assert any(needle in f for f in findings), (body, findings)


@pytest.mark.parametrize("body,needle", [
    ("import bpy\nbpy.app.handlers.render_post.append(None)\n", "handlers"),
    ("import bpy\nt = bpy.data.texts.new('x')\n", "texts"),
    ("import bpy\nbpy.utils.execfile('x.py')\n", "execfile"),
    ("import bpy\nbpy.ops.script.reload()\n", "script"),
    ("import bpy\nbpy.ops.wm.open_mainfile(filepath='x')\n", "wm.open_mainfile"),
    ("import bpy\nbpy.ops.wm.save_as_mainfile(filepath='x')\n", "wm.save_as_mainfile"),
])
def test_guardrail_rejects_bpy(tmp_path, body, needle):
    findings = guardrail.check(write(tmp_path, body))
    assert findings, body
    assert any(needle in f for f in findings), (body, findings)


def test_guardrail_allows_bpy_ops_wm_plain(tmp_path):
    # bpy.ops.wm itself (no attribute beyond) is allowed; only wm.* subcalls banned.
    p = write(tmp_path, "import bpy\nx = bpy.ops.wm\n")
    assert guardrail.check(p) == []


@pytest.mark.parametrize("body,needle", [
    ("import numpy as np\nnp.save('x', a)\n", "save"),
    ("import numpy as np\nnp.savez('x', a)\n", "savez"),
    ("import numpy as np\nnp.memmap('x')\n", "memmap"),
    ("import numpy\nnumpy.tofile('x')\n", "tofile"),
    ("import numpy as np\nnp.fromfile('x')\n", "fromfile"),
])
def test_guardrail_rejects_numpy_writers(tmp_path, body, needle):
    findings = guardrail.check(write(tmp_path, body))
    assert findings, body
    assert any(needle in f for f in findings), (body, findings)


def test_guardrail_syntax_error(tmp_path):
    findings = guardrail.check(write(tmp_path, "def build(:\n"))
    assert findings and "syntax error" in findings[0]


# --------------------------------------------------------------------------- run driver
def test_run_refuses_on_findings(tmp_path, capsys):
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "build.py").write_text("import os\ndef build(ctx):\n    pass\n")
    rc = run.build(scene, tmp_path / "out.blend", do_preview=False)
    assert rc == 3
    err = capsys.readouterr().err
    assert "guardrail refused" in err


def test_run_missing_build(tmp_path):
    scene = tmp_path / "empty"
    scene.mkdir()
    assert run.build(scene, tmp_path / "out.blend", do_preview=False) == 2


def test_run_checks_street_kit_source(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    write(tmp_path, "import production.street_kit as street\n")
    library = tmp_path / "production"
    library.mkdir()
    (library / "street_kit.py").write_text("import subprocess\n")
    assert run.build(tmp_path, tmp_path / "out.blend", do_preview=False) == 3
    assert "street_kit.py: line 1: disallowed import" in capsys.readouterr().err


def test_run_invokes_blender_after_guardrail(tmp_path, monkeypatch):
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "build.py").write_text("import bpy\ndef build(ctx):\n    pass\n")

    captured = {}

    class FakeResult:
        returncode = 0
        stdout = "RUN_OK\n"
        stderr = ""

    def fake_run(args, **kwargs):
        captured["args"] = args
        return FakeResult()

    monkeypatch.setattr(run, "blender_path", lambda: "/fake/blender")
    monkeypatch.setattr(run.subprocess, "run", fake_run)
    rc = run.build(scene, tmp_path / "out.blend", do_preview=True)
    assert rc == 0
    args = captured["args"]
    assert args[0] == "/fake/blender" and "-b" in args
    assert any("run_blender.py" in str(a) for a in args)
    assert "--preview" in args
    assert str(scene.resolve()) in args


def test_run_reports_blender_failure(tmp_path, monkeypatch, capsys):
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "build.py").write_text("import bpy\ndef build(ctx):\n    pass\n")

    class FakeResult:
        returncode = 1
        stdout = "Traceback (most recent call last):\n  boom\n"
        stderr = "error details\n"

    monkeypatch.setattr(run, "blender_path", lambda: "/fake/blender")
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **k: FakeResult())
    rc = run.build(scene, tmp_path / "out.blend", do_preview=False)
    assert rc == 1
    out = capsys.readouterr().err
    assert "Traceback" in out and "error details" in out


# --------------------------------------------------------------------------- queue
@pytest.fixture
def harmless_queue(tmp_path, monkeypatch):
    """Point the queue at a temp root and replace every command with harmless Python."""
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    table = {
        t: [sys.executable, "-c", "import sys; print('ran', sys.argv[1:])"]
        for t in queue.JOB_TYPES
    }
    monkeypatch.setattr(queue, "COMMANDS", table)
    # No real GPU polling.
    monkeypatch.setattr(queue, "_sample_gpu_mb", lambda: 123)
    return tmp_path


def test_queue_add_only_known_types(harmless_queue):
    with pytest.raises(ValueError):
        queue.add("hack", "n", 1, [])
    p = queue.add("render", "myjob", 5, ["a", "b"])
    data = json.loads(p.read_text())
    assert data["type"] == "render" and data["name"] == "myjob"
    assert data["args"] == ["a", "b"] and data["state"] == "queued"


def test_queue_args_are_a_list_never_shell(harmless_queue):
    # An argument that would be dangerous in a shell is stored verbatim as a list element.
    p = queue.add("asset", "n", 1, ["; rm -rf /", "$(whoami)"])
    data = json.loads(p.read_text())
    assert data["args"] == ["; rm -rf /", "$(whoami)"]


def test_queue_run_processes_in_order(harmless_queue):
    queue.add("render", "first", 1, ["1"])
    time.sleep(0.01)
    queue.add("asset", "second", 1, ["2"])
    rc = queue.run(idle_min=0.0, root=harmless_queue)
    assert rc == 0
    jobs = queue._load_jobs(harmless_queue / "runs" / "queue")
    jobs = [j for j in jobs if j["type"] in queue.JOB_TYPES]
    jobs.sort(key=lambda j: j["started"])
    assert [j["name"] for j in jobs] == ["first", "second"]
    for j in jobs:
        assert j["state"] == "done" and j["exit_code"] == 0
        assert j["peak_gpu_mb"] == 123


def test_queue_run_records_logs(harmless_queue):
    queue.add("perceive", "logme", 1, ["hello"])
    queue.run(idle_min=0.0, root=harmless_queue)
    logs = list((harmless_queue / "runs" / "queue" / "logs").glob("*.log"))
    assert logs
    text = logs[0].read_text()
    assert "started:" in text and "ended:" in text


def test_queue_run_timeout_marks_and_kills(harmless_queue, monkeypatch):
    # A command that sleeps far longer than its timeout must be killed.
    monkeypatch.setitem(
        queue.COMMANDS, "render",
        [sys.executable, "-c", "import time; time.sleep(30)"],
    )
    queue.add("render", "slow", 0.02, [])  # ~1.2s timeout
    start = time.monotonic()
    queue.run(idle_min=0.0, root=harmless_queue)
    assert time.monotonic() - start < 15
    jobs = [j for j in queue._load_jobs(harmless_queue / "runs" / "queue") if j["name"] == "slow"]
    assert jobs and jobs[0]["state"] == "timeout" and jobs[0]["killed"]


def test_queue_stop_new_jobs_blocks_start(harmless_queue):
    (harmless_queue / ".night").mkdir(parents=True, exist_ok=True)
    (harmless_queue / ".night" / "STOP_NEW_JOBS").touch()
    queue.add("render", "blocked", 1, [])
    queue.run(idle_min=0.0, root=harmless_queue)
    jobs = [j for j in queue._load_jobs(harmless_queue / "runs" / "queue") if j["name"] == "blocked"]
    assert jobs and jobs[0]["state"] == "queued"


def test_queue_stop_exits(harmless_queue):
    (harmless_queue / ".night").mkdir(parents=True, exist_ok=True)
    (harmless_queue / ".night" / "STOP").touch()
    queue.add("render", "neverruns", 1, [])
    assert queue.run(idle_min=5.0, root=harmless_queue) == 0
    jobs = [j for j in queue._load_jobs(harmless_queue / "runs" / "queue") if j["name"] == "neverruns"]
    assert jobs and jobs[0]["state"] == "queued"


def test_queue_run_holds_gpu_lock(harmless_queue):
    import fcntl
    # While the worker holds the lock we cannot; after it exits the lock is free.
    queue.run(idle_min=0.0, root=harmless_queue)
    lock_path = harmless_queue / "runs" / ".gpu.lock"
    assert lock_path.exists()
    with open(lock_path, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # free now; would raise if held
        fcntl.flock(f, fcntl.LOCK_UN)


def test_queue_status_runs(harmless_queue, capsys):
    queue.add("render", "s1", 1, [])
    assert queue.status(root=harmless_queue) == 0
    out = capsys.readouterr().out
    assert "state" in out and "s1" in out


def test_queue_add_cli_spec_ordering(harmless_queue, capsys):
    # The documented form: add TYPE --name N --timeout MIN -- args...
    rc = queue.main(["add", "render", "--name", "job", "--timeout", "5",
                     "--", "scene_a", "--flag", "x"])
    assert rc == 0
    jobs = [j for j in queue._load_jobs(harmless_queue / "runs" / "queue") if j["name"] == "job"]
    assert jobs and jobs[0]["args"] == ["scene_a", "--flag", "x"]


# --------------------------------------------------------------------------- vote
def _png_bytes():
    # Minimal valid 1x1 PNG.
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M8AAAMCAQAY2mG1AAAAAElFTkSuQmCC"
    )


@pytest.fixture
def pairs_dir(tmp_path):
    for n in ("orig.png", "old.png", "new.png", "orig2.png", "old2.png", "new2.png"):
        (tmp_path / n).write_bytes(_png_bytes())
    pairs = [
        {"id": "p1", "original": "orig.png", "old": "old.png", "new": "new.png", "seed": 1},
        {"id": "p2", "original": "orig2.png", "old": "old2.png", "new": "new2.png", "seed": 2},
    ]
    pp = tmp_path / "pairs.json"
    pp.write_text(json.dumps(pairs))
    return tmp_path, pp


def test_vote_builds_self_contained_html(pairs_dir):
    tmp_path, pp = pairs_dir
    out = vote.build(pp, tmp_path / "vote.html")
    html = out.read_text()
    assert "data:image/png;base64," in html
    assert "http://" not in html and "https://" not in html
    assert vote.Q_PREFER in html and vote.Q_LIKENESS in html


def test_vote_html_hides_old_new(pairs_dir):
    tmp_path, pp = pairs_dir
    out = vote.build(pp, tmp_path / "vote.html")
    html = out.read_text()
    # The readable HTML must not label sides as old/new.
    assert '"old"' not in html and '"new"' not in html
    assert ">old<" not in html.lower() and ">new<" not in html.lower()


def test_vote_writes_key_separately(pairs_dir):
    tmp_path, pp = pairs_dir
    out = vote.build(pp, tmp_path / "vote.html")
    key_path = out.with_name("key.json")
    assert key_path.exists()
    key = json.loads(key_path.read_text())
    assert len(key) == 2
    for k in key:
        assert {k["left"], k["right"]} == {"old", "new"}


def test_vote_score_counts_correctly(pairs_dir):
    tmp_path, pp = pairs_dir
    out = vote.build(pp, tmp_path / "vote.html")
    key = json.loads(out.with_name("key.json").read_text())

    # Vote "new" for prefer, "old" for likeness, on every pair, using the key mapping.
    votes = []
    for k in key:
        prefer_side = "left" if k["left"] == "new" else "right"
        likeness_side = "left" if k["left"] == "old" else "right"
        votes.append({"index": k["index"], "id": k["id"],
                      "prefer": prefer_side, "likeness": likeness_side})
    votes_path = tmp_path / "votes.json"
    votes_path.write_text(json.dumps(votes))

    counts = vote.score(votes_path, out.with_name("key.json"))
    assert counts["prefer"]["new"] == 2 and counts["prefer"]["old"] == 0
    assert counts["likeness"]["old"] == 2 and counts["likeness"]["new"] == 0


def test_vote_score_handles_equal_and_missing(pairs_dir):
    tmp_path, pp = pairs_dir
    out = vote.build(pp, tmp_path / "vote.html")
    key = json.loads(out.with_name("key.json").read_text())
    votes = [
        {"index": key[0]["index"], "id": key[0]["id"], "prefer": "equal", "likeness": None},
        {"index": key[1]["index"], "id": key[1]["id"], "prefer": None, "likeness": "equal"},
    ]
    vp = tmp_path / "votes.json"
    vp.write_text(json.dumps(votes))
    counts = vote.score(vp, out.with_name("key.json"))
    assert counts["prefer"]["equal"] == 1 and counts["prefer"]["missing"] == 1
    assert counts["likeness"]["equal"] == 1 and counts["likeness"]["missing"] == 1


def test_vote_sides_shuffled_by_seed_deterministic(tmp_path):
    for n in ("o.png", "a.png", "b.png"):
        (tmp_path / n).write_bytes(_png_bytes())
    pairs = [{"id": "p", "original": "o.png", "old": "a.png", "new": "b.png", "seed": 7}]
    pp = tmp_path / "pairs.json"
    pp.write_text(json.dumps(pairs))
    out1 = vote.build(pp, tmp_path / "a" / "vote.html")
    out2 = vote.build(pp, tmp_path / "b" / "vote.html")
    k1 = json.loads(out1.with_name("key.json").read_text())
    k2 = json.loads(out2.with_name("key.json").read_text())
    assert k1[0]["left"] == k2[0]["left"]  # same seed -> same side assignment
