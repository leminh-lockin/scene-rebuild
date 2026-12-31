"""Run ComfyUI API prompts in an isolated, loopback-only server."""

import argparse
import asyncio
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "comfy"
INSTALL = ROOT
HOST = "127.0.0.1"


class ComfyError(RuntimeError):
    pass


@dataclass
class Result:
    run_dir: Path
    files: dict[str, list[Path]]
    node_seconds: dict[str, float]

    def single_file(self, node_id, suffix):
        files = self.files.get(node_id, [])
        if len(files) != 1 or files[0].suffix.lower() != suffix:
            raise ComfyError(f"Expected one {suffix} from node {node_id}, got {files}. See {self.run_dir}")
        return files[0]


def comfy_install():
    source = Path(os.environ.get("SR_COMFY_ROOT", INSTALL / "third_party" / "ComfyUI")).absolute()
    python = Path(os.environ.get("SR_COMFY_PYTHON", INSTALL / ".venv-comfy" / "bin" / "python")).absolute()
    return source, python


def comfy_env():
    return os.environ | {
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "6",
        "OPENBLAS_NUM_THREADS": "6",
        "MKL_NUM_THREADS": "6",
        "NUMEXPR_NUM_THREADS": "6",
    }


def ensure_client(module):
    """Use ComfyUI's aiohttp installation when the calling Python lacks it."""
    if importlib.util.find_spec("aiohttp") is None:
        _, python = comfy_install()
        if Path(sys.executable).absolute() == python:
            raise ComfyError(f"aiohttp is missing from {python}")
        os.execve(python, [str(python), "-m", module, *sys.argv[1:]], comfy_env())


def node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def publish_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def seed_arg(value):
    seed = int(value)
    if not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    return seed


def _server_command(source, python, run_dir, port, cpu):
    command = [
        str(python), "-B", str(source / "main.py"),
        "--listen", HOST, "--port", str(port),
        "--base-directory", str(run_dir),
        "--models-directory", str(source / "models"),
        "--disable-auto-launch", "--offline", "--disable-all-custom-nodes",
        "--preview-method", "none",
    ]
    # SR_COMFY_CACHE=1 keeps the loaded models between the jobs of a batch; off by default.
    if not os.environ.get("SR_COMFY_CACHE"):
        command.append("--cache-none")
    if cpu:
        return command + ["--cpu"]
    return command + ["--lowvram", "--disable-dynamic-vram", "--reserve-vram", "1"]


def _node_errors(payload, graph):
    error = payload.get("error") or {}
    heading = error.get("message") or "ComfyUI rejected the prompt"
    lines = [f"{heading} ({error['details']})" if error.get("details") else heading]
    for node_id, failure in (payload.get("node_errors") or {}).items():
        kind = failure.get("class_type") or graph.get(node_id, {}).get("class_type", "?")
        for detail in failure.get("errors", []):
            message = " ".join(detail.get(key, "") for key in ("message", "details")).strip()
            lines.append(f"  {node_id} ({kind}): {message}")
    return "\n".join(lines)


def _execution_error(event, data):
    location = f"{data.get('node_id', '?')} ({data.get('node_type', '?')})"
    if event == "execution_interrupted":
        return ComfyError(f"ComfyUI interrupted node {location}")
    error = data.get("exception_type", "Error")
    return ComfyError(f"ComfyUI node {location} failed with {error}: {data.get('exception_message', '')}")


def _check_process(process, log):
    if process.poll() is not None:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 8192))
            tail = "\n".join(stream.read().decode(errors="replace").splitlines()[-18:])
        raise ComfyError(f"ComfyUI exited with code {process.returncode}\n{tail}")


async def _wait_ready(session, process, log, port, timeout):
    from aiohttp import ClientError

    deadline = time.monotonic() + timeout
    ready = f"To see the GUI go to: http://{HOST}:{port}".encode()
    with log.open("rb") as stream:
        while time.monotonic() < deadline:
            _check_process(process, log)
            # Wait for this child to bind before contacting the port.
            if any(ready in line for line in stream.readlines()):
                break
            await asyncio.sleep(0.2)
        else:
            raise ComfyError(f"ComfyUI startup timed out after {timeout:g} seconds")
    try:
        async with session.get("/system_stats") as response:
            response.raise_for_status()
    except (ClientError, TimeoutError) as exc:
        raise ComfyError(f"ComfyUI did not respond on its port {port}: {exc}") from exc


async def _read_history(session, prompt_id):
    async with session.get(f"/history/{prompt_id}") as response:
        response.raise_for_status()
        return (await response.json()).get(prompt_id)


async def _execute(session, process, log, graph, timeout):
    from aiohttp import ClientError, WSMsgType

    client_id = uuid.uuid4().hex
    deadline = time.monotonic() + timeout
    node_times = {}
    current = None
    started = None

    def next_node(node_id):
        nonlocal current, started
        now = time.monotonic()
        if current is not None:
            node_times[current] = node_times.get(current, 0.0) + now - started
        current, started = node_id, now

    async with session.ws_connect("/ws", params={"clientId": client_id}) as ws:
        # The greeting confirms that ComfyUI registered this client for node events.
        await ws.receive_json(timeout=10)
        async with session.post("/prompt", json={"prompt": graph, "client_id": client_id}) as response:
            payload = await response.json()
            if not response.ok or payload.get("node_errors"):
                raise ComfyError(_node_errors(payload, graph))
            prompt_id = payload["prompt_id"]

        while time.monotonic() < deadline:
            _check_process(process, log)
            try:
                message = await ws.receive(timeout=min(2, max(0.001, deadline - time.monotonic())))
            except TimeoutError:
                continue
            if message.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR):
                raise ComfyError("ComfyUI closed the workflow event stream")
            if message.type != WSMsgType.TEXT:
                continue
            event = message.json()
            data = event.get("data", {})
            if data.get("prompt_id") != prompt_id:
                continue
            kind = event.get("type")
            if kind in ("execution_error", "execution_interrupted"):
                raise _execution_error(kind, data)
            if kind == "executing":
                next_node(data.get("node"))
            elif kind == "execution_success":
                next_node(None)
                break
        else:
            # A later job in this session should not have to wait for this prompt.
            try:
                async with session.post("/queue", json={"delete": [prompt_id]}) as response:
                    response.raise_for_status()
                async with session.post("/interrupt", json={"prompt_id": prompt_id}) as response:
                    response.raise_for_status()
            except (ClientError, TimeoutError) as exc:
                raise ComfyError(f"ComfyUI prompt timed out and could not be cancelled: {exc}") from exc
            raise ComfyError(f"ComfyUI prompt timed out after {timeout:g} seconds")

    # The success event is sent before the prompt worker publishes history.
    while time.monotonic() < deadline:
        _check_process(process, log)
        history = await _read_history(session, prompt_id)
        if history is not None:
            if history.get("status", {}).get("status_str") != "success":
                raise ComfyError(f"ComfyUI did not complete prompt {prompt_id} successfully")
            return history.get("outputs", {}), node_times
        await asyncio.sleep(0.1)
    raise ComfyError(f"ComfyUI did not publish history for prompt {prompt_id}")


def _collect(outputs, run_dir):
    files = {}
    for node_id, data in outputs.items():
        for entries in data.values():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict) or "filename" not in entry:
                    continue
                kind = entry.get("type")
                if kind not in ("output", "temp"):
                    continue
                base = run_dir / kind
                path = (base / entry.get("subfolder", "") / entry["filename"]).resolve()
                if not path.is_relative_to(base) or not path.is_file():
                    raise ComfyError(f"Node {node_id} reported an invalid {kind} file: {path}")
                files.setdefault(node_id, []).append(path)
    return files


@asynccontextmanager
async def _server(source, python, run_dir, cpu, startup_timeout):
    import aiohttp

    with socket.socket() as reserved:
        reserved.bind((HOST, 0))
        port = reserved.getsockname()[1]
    log = run_dir / "server.log"
    with log.open("wb") as stream:
        process = subprocess.Popen(
            _server_command(source, python, run_dir, port, cpu), cwd=run_dir,
            env=comfy_env(), stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        )
    try:
        async with aiohttp.ClientSession(
            base_url=f"http://{HOST}:{port}", timeout=aiohttp.ClientTimeout(total=15),
        ) as session:
            await _wait_ready(session, process, log, port, startup_timeout)
            yield session, process, log
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _stage(graph, inputs, input_dir, job_name):
    names = {}
    for name, content in (inputs or {}).items():
        if Path(name).name != name or name in ("", ".", ".."):
            raise ComfyError(f"Expected an input basename, got {name!r}")
        staged_name = f"{job_name}-{name}" if job_name else name
        names[name] = staged_name
        destination = input_dir / staged_name
        if isinstance(content, bytes):
            destination.write_bytes(content)
        else:
            shutil.copyfile(content, destination)
    if job_name is None:
        return graph
    staged = {}
    for node_id, spec in graph.items():
        values = spec["inputs"].copy()
        if spec["class_type"] in ("LoadImage", "LoadImageMask") and values["image"] in names:
            values["image"] = names[values["image"]]
        if spec["class_type"] in ("SaveImage", "SaveGLB"):
            values["filename_prefix"] = f"{job_name}/{values['filename_prefix']}"
        staged[node_id] = spec | {"inputs": values}
    return staged


@contextmanager
def _comfy_session(*, batch=False, cpu=False, startup_timeout=120, timeout=3600):
    """Yield a synchronous executor with one lazily started server."""
    run_dir = None
    server = None
    startup_error = None

    with asyncio.Runner() as runner, ExitStack() as cleanup:
        def execute(graph, inputs=None):
            nonlocal run_dir, server, startup_error
            try:
                if startup_error is not None:
                    raise startup_error
                if run_dir is None:
                    RUNS.mkdir(parents=True, exist_ok=True)
                    prefix = "batch-" if batch else "job-"
                    run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=RUNS)).resolve()
                    for name in ("input", "output", "temp", "user"):
                        (run_dir / name).mkdir()
                job_dir = Path(tempfile.mkdtemp(prefix="job-", dir=run_dir)) if batch else run_dir
                job_name = job_dir.name if batch else None
                graph = _stage(graph, inputs, run_dir / "input", job_name)
                (job_dir / "prompt.json").write_text(json.dumps(graph, indent=2) + "\n")
                if server is None:
                    try:
                        source, python = comfy_install()
                        if not (source / "main.py").is_file() or not python.is_file():
                            raise ComfyError(f"ComfyUI installation missing. Expected {source / 'main.py'} and {python}")
                        context = _server(source, python, run_dir, cpu, startup_timeout)
                        server = runner.run(context.__aenter__())
                        cleanup.callback(runner.run, context.__aexit__(None, None, None))
                    except Exception as exc:
                        startup_error = exc
                        raise
                session, process, log = server
                _check_process(process, log)
                outputs, timings = runner.run(_execute(session, process, log, graph, timeout))
                return Result(job_dir, _collect(outputs, run_dir), timings)
            except Exception as exc:
                if run_dir is None:
                    raise ComfyError(str(exc)) from exc
                log = run_dir / "server.log"
                location = f"ComfyUI log: {log}" if log.exists() else f"ComfyUI run directory: {run_dir}"
                raise ComfyError(f"{exc}\n{location}") from exc

        def interrupt(_signum, _frame):
            raise KeyboardInterrupt

        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGTERM, interrupt)
            cleanup.callback(signal.signal, signal.SIGTERM, previous)
        yield execute


def run_graph(graph, inputs=None, *, cpu=False, startup_timeout=120, timeout=3600):
    """Stage input paths or encoded bytes by basename and run one API graph."""
    with _comfy_session(cpu=cpu, startup_timeout=startup_timeout, timeout=timeout) as execute:
        return execute(graph, inputs)


def run_cli(parser, argv, module, run_job):
    """Dispatch either one argument list or a JSON array of CLI argument lists."""
    batch_parser = argparse.ArgumentParser(add_help=False)
    batch_parser.add_argument("--batch", type=Path)
    parser.add_argument("--batch", type=Path, help="JSON list of argument lists, one per job")
    mode, rest = batch_parser.parse_known_args(argv)
    if mode.batch is None:
        args = parser.parse_args(argv)
        try:
            ensure_client(module)
            run_job(args, run_graph)
        except (OSError, ValueError, ComfyError) as exc:
            parser.exit(1, f"{exc}\n")
        return 0

    if rest:
        parser.error("--batch must be used by itself")
    try:
        jobs = json.loads(mode.batch.read_text())
        if not isinstance(jobs, list):
            raise ValueError("expected a JSON list of argument lists")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{mode.batch}: {exc}\n")

    failed = False
    with _comfy_session(batch=True) as execute:
        for index, job in enumerate(jobs, start=1):
            try:
                if not isinstance(job, list) or not all(isinstance(arg, str) for arg in job):
                    raise ValueError("expected a list of command-line argument strings")
                args = parser.parse_args(job)
                if args.batch is not None:
                    raise ValueError("nested --batch is invalid")
                ensure_client(module)
                run_job(args, execute)
            except SystemExit as exc:
                print(f"Batch job {index}: argument parsing ended with status {exc.code}", file=sys.stderr)
                failed = True
            except (OSError, ValueError, ComfyError) as exc:
                print(f"Batch job {index}: {exc}", file=sys.stderr)
                failed = True
    return int(failed)
