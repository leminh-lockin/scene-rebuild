"""File-based GPU job queue: the only door to the GPU.

Jobs live as JSON files in ``runs/queue/``. A single worker (``run``) holds the
shared GPU lock (``runs/.gpu.lock``, the same file the rest of SceneRebuild uses
through ``fcntl.flock``), runs jobs in submission order, and logs each run to
``runs/queue/logs/``.

Only four job types exist, each mapped to a fixed command prefix. Job arguments
are passed to the process as a list, never through a shell.

    python -m production.queue add TYPE --name N --timeout MIN -- args...
    python -m production.queue run [--idle MIN]
    python -m production.queue status
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .comfy import comfy_install

ROOT = Path(__file__).resolve().parents[1]

COMFY_PYTHON = str(comfy_install()[1])

# The one place that maps a job type to the command it runs. No shell, ever.
# Tests monkeypatch this table with a harmless command so the real GPU is never touched.
COMMANDS: dict[str, list[str]] = {
    "render": [sys.executable, "-m", "production.render"],
    "asset": [COMFY_PYTHON, "-m", "production.asset"],
    "edit_image": [COMFY_PYTHON, "-m", "production.edit_image"],
    "perceive": [sys.executable, "-m", "production.perceive"],
    "city": [sys.executable, "-m", "city.job"],
}

JOB_TYPES = tuple(COMMANDS)


def _dirs(root: Path | None = None):
    root = ROOT if root is None else root
    queue = root / "runs" / "queue"
    logs = queue / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    return queue, logs


def _night(root: Path | None = None) -> Path:
    return (ROOT if root is None else root) / ".night"


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- add
def add(job_type: str, name: str, timeout_min: float, args: list[str], root: Path | None = None) -> Path:
    if job_type not in COMMANDS:
        raise ValueError(f"unknown job type '{job_type}'; choose from {', '.join(JOB_TYPES)}")
    queue, _ = _dirs(root)
    # Monotonic, sortable id: timestamp + short random suffix.
    seq = f"{time.time():015.4f}".replace(".", "") + "-" + uuid.uuid4().hex[:6]
    job = {
        "id": seq,
        "type": job_type,
        "name": name,
        "timeout_min": timeout_min,
        "args": list(args),
        "state": "queued",
        "added": _now(),
    }
    path = queue / f"{seq}.json"
    path.write_text(json.dumps(job, indent=2))
    return path


def _load_jobs(queue: Path) -> list[dict]:
    jobs = []
    for p in sorted(queue.glob("*.json")):
        try:
            data = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        data["_path"] = p
        jobs.append(data)
    return jobs


def _save(job: dict) -> None:
    path = job["_path"]
    data = {k: v for k, v in job.items() if k != "_path"}
    path.write_text(json.dumps(data, indent=2))


# --------------------------------------------------------------------------- gpu memory
def _peak_gpu_mb(samples: list[int]) -> int | None:
    return max(samples) if samples else None


def _sample_gpu_mb() -> int | None:
    """Return GPU memory currently in use, in MiB, or None if nvidia-smi is unavailable."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    try:
        return max(int(line.strip()) for line in r.stdout.splitlines() if line.strip())
    except ValueError:
        return None


# --------------------------------------------------------------------------- run one job
def _run_job(job: dict, logs: Path) -> dict:
    cmd = COMMANDS[job["type"]] + list(job["args"])
    log_path = logs / f"{job['id']}.log"
    timeout_s = float(job["timeout_min"]) * 60.0

    peak_samples: list[int] = []
    start = _now()
    job["state"] = "running"
    job["started"] = start
    _save(job)

    with open(log_path, "w") as log:
        log.write(f"# job {job['id']} type={job['type']} name={job['name']}\n")
        log.write(f"# cmd: {cmd}\n")
        log.write(f"# started: {start}\n")
        log.flush()
        # New process group so a timeout kills only this job's children.
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        exit_code = None
        killed = False
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                exit_code = proc.wait(timeout=1.0)
                break
            except subprocess.TimeoutExpired:
                sample = _sample_gpu_mb()
                if sample is not None:
                    peak_samples.append(sample)
                if time.monotonic() >= deadline:
                    killed = True
                    _kill_group(proc)
                    try:
                        exit_code = proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        exit_code = -signal.SIGKILL
                    break
        # one last sample
        sample = _sample_gpu_mb()
        if sample is not None:
            peak_samples.append(sample)
        end = _now()
        log.write(f"# ended: {end} exit={exit_code} killed={killed}\n")

    job["state"] = "timeout" if killed else ("done" if exit_code == 0 else "failed")
    job["ended"] = end
    job["exit_code"] = exit_code
    job["peak_gpu_mb"] = _peak_gpu_mb(peak_samples)
    job["killed"] = killed
    _save(job)
    return job


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill only this job's own process group."""
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    time.sleep(2)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


# --------------------------------------------------------------------------- worker
def run(idle_min: float = 30.0, root: Path | None = None) -> int:
    root = ROOT if root is None else root
    queue, logs = _dirs(root)
    night = _night(root)
    lock_path = root / "runs" / ".gpu.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    idle_deadline = time.monotonic() + idle_min * 60.0
    # The lock is held per job, so other SceneRebuild tools can use the GPU between jobs.
    # `perceive` takes the same lock itself and would wait for us forever.
    with open(lock_path, "w") as lock:
        while True:
            if (night / "STOP").exists():
                print("STOP seen; worker exiting")
                return 0
            if (night / "STOP_NEW_JOBS").exists():
                # Do not start anything; idle-wait for STOP or timeout.
                if time.monotonic() >= idle_deadline:
                    print("idle timeout; worker exiting")
                    return 0
                time.sleep(1.0)
                continue

            queued = [j for j in _load_jobs(queue) if j.get("state") == "queued"]
            if not queued:
                if time.monotonic() >= idle_deadline:
                    print("idle timeout; worker exiting")
                    return 0
                time.sleep(1.0)
                continue

            job = queued[0]
            print(f"running {job['id']} ({job['type']}: {job['name']})")
            if job["type"] != "perceive":
                fcntl.flock(lock, fcntl.LOCK_EX)
            _run_job(job, logs)
            fcntl.flock(lock, fcntl.LOCK_UN)
            idle_deadline = time.monotonic() + idle_min * 60.0


# --------------------------------------------------------------------------- status
def status(root: Path | None = None) -> int:
    queue, _ = _dirs(root)
    jobs = _load_jobs(queue)
    cols = ["id", "type", "name", "state", "exit", "peak_mb", "started", "ended"]
    widths = {c: len(c) for c in cols}
    rows = []
    for j in jobs:
        row = {
            "id": j.get("id", "")[:20],
            "type": j.get("type", ""),
            "name": (j.get("name") or "")[:20],
            "state": j.get("state", ""),
            "exit": "" if j.get("exit_code") is None else str(j.get("exit_code")),
            "peak_mb": "" if j.get("peak_gpu_mb") is None else str(j.get("peak_gpu_mb")),
            "started": j.get("started", ""),
            "ended": j.get("ended", ""),
        }
        rows.append(row)
        for c in cols:
            widths[c] = max(widths[c], len(row[c]))
    line = "  ".join(c.ljust(widths[c]) for c in cols)
    print(line)
    print("  ".join("-" * widths[c] for c in cols))
    for row in rows:
        print("  ".join(row[c].ljust(widths[c]) for c in cols))
    return 0


# --------------------------------------------------------------------------- cli
def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    parser = argparse.ArgumentParser(prog="production.queue")
    sub = parser.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="queue a GPU job")
    a.add_argument("type", choices=JOB_TYPES)
    a.add_argument("--name", required=True)
    a.add_argument("--timeout", type=float, required=True, help="timeout in minutes")

    r = sub.add_parser("run", help="run queued jobs (holds the GPU lock)")
    r.add_argument("--idle", type=float, default=30.0, help="exit after this many idle minutes")

    sub.add_parser("status", help="print the queue table")

    # Everything after the first bare `--` is the job's verbatim argument list,
    # kept out of argparse so TYPE and --name/--timeout can appear in any order.
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]

    ns = parser.parse_args(argv)
    if ns.cmd == "add":
        path = add(ns.type, ns.name, ns.timeout, extra)
        print(f"queued {path.name}")
        return 0
    if ns.cmd == "run":
        return run(ns.idle)
    if ns.cmd == "status":
        return status()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
