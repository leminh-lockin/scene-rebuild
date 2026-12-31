"""Validate API prompt JSON against the locally installed ComfyUI on CPU."""

import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from .comfy import ComfyError, ROOT, RUNS, comfy_env, comfy_install


def validate_graphs(graphs, input_dir, *, models_dir=None):
    """Validate a mapping of labels to API graphs without loading weights or starting a server."""
    source, python = comfy_install()
    if not (source / "nodes.py").is_file() or not python.is_file():
        raise ComfyError(f"ComfyUI installation missing. Expected {source / 'nodes.py'} and {python}")
    input_dir = Path(input_dir).resolve()
    models_dir = Path(models_dir or source / "models").resolve()
    if not input_dir.is_dir() or not models_dir.is_dir():
        raise ComfyError(f"Expected existing input and model directories, got {input_dir} and {models_dir}")

    RUNS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="check-", dir=RUNS) as scratch:
        result = subprocess.run(
            [str(python), "-B", "-m", "production.check_graph", "--worker", str(source),
             "--cpu", "--offline", "--disable-all-custom-nodes", "--base-directory", scratch,
             "--models-directory", str(models_dir), "--input-directory", str(input_dir)],
            input=json.dumps(graphs), text=True, capture_output=True, cwd=ROOT,
            env=comfy_env() | {"CUDA_VISIBLE_DEVICES": ""}, timeout=120,
        )
    if result.returncode:
        raise ComfyError(result.stdout.strip() or result.stderr.strip() or "ComfyUI validator exited unexpectedly")


async def _validate(graph, nodes):
    from comfy_api.internal import _ComfyNodeInternal
    from comfy_api.latest import _io
    from comfy_execution.validation import validate_node_input
    from execution import validate_inputs

    errors = []
    classes = {}
    if not isinstance(graph, dict) or not graph:
        return ["Expected a nonempty API prompt object keyed by node ID"]
    for node_id, data in graph.items():
        kind = data.get("class_type") if isinstance(data, dict) else None
        cls = nodes.get(kind) if isinstance(kind, str) else None
        if cls is None:
            errors.append(f"{node_id}: unknown class_type {kind!r}")
        elif not isinstance(data.get("inputs"), dict):
            errors.append(f"{node_id} ({kind}): expected an inputs object")
        else:
            classes[node_id] = cls
    if errors:
        return errors

    for node_id, cls in classes.items():
        data = graph[node_id]
        inputs = data["inputs"]
        label = f"{node_id} ({data['class_type']})"
        schema = cls.INPUT_TYPES()
        for group in ("required", "optional"):
            for name, definition in schema.get(group, {}).items():
                if definition[0] != _io.DynamicCombo.io_type:
                    continue
                if name not in inputs:
                    if group == "required":
                        errors.append(f"{label}.{name}: required input missing")
                    continue
                options = [option["key"] for option in definition[1]["options"]]
                if inputs[name] not in options:
                    errors.append(f"{label}.{name}: {inputs[name]!r} is outside combo options {options!r}")
        if issubclass(cls, _ComfyNodeInternal):
            try:
                schema, _, _ = _io.get_finalized_class_inputs(schema, inputs)
            except _io.DynamicInputError as exc:
                errors.append(f"{label}: {exc}")
                continue
        required = schema.get("required", {})
        accepted = required | schema.get("optional", {})
        for name in sorted(required.keys() - inputs.keys()):
            errors.append(f"{label}.{name}: required input missing")
        for name, value in inputs.items():
            if name not in accepted:
                errors.append(f"{label}.{name}: unknown input")
                continue
            kind, *details = accepted[name]
            options = kind if isinstance(kind, list) else None
            if kind == _io.Combo.io_type and details:
                options = details[0].get("options")

            if isinstance(value, list):
                if (len(value) != 2 or not isinstance(value[0], str) or type(value[1]) is not int):
                    errors.append(f"{label}.{name}: invalid link {value!r}")
                    continue
                upstream, slot = value
                if upstream not in classes or not 0 <= slot < len(classes[upstream].RETURN_TYPES):
                    errors.append(f"{label}.{name}: link references missing output {value!r}")
                    continue
                output = classes[upstream].RETURN_TYPES[slot]
                if not validate_node_input(output, kind):
                    errors.append(f"{label}.{name}: link type {output!r} does not match {kind!r}")
            elif options is not None and value not in options:
                errors.append(f"{label}.{name}: {value!r} is outside combo options ({len(options)} available)")

    if not any(getattr(cls, "OUTPUT_NODE", False) for cls in classes.values()):
        errors.append("Graph has no output node")
    if errors:
        return errors

    # Use ComfyUI's native validation too, including value ranges, node-specific
    # validators and dependency cycles. Check all nodes, even disconnected nodes.
    checked = {}
    for node_id in graph:
        await validate_inputs("offline-validation", graph, node_id, checked)
    for node_id, (_, reasons, _) in checked.items():
        for reason in reasons:
            errors.append(f"{node_id} ({graph[node_id]['class_type']}): "
                          f"{reason['message']} {reason.get('details', '')}".strip())
    return errors


async def _worker():
    sys.path.insert(0, sys.argv.pop(2))
    sys.argv.pop(1)
    import comfy.options

    comfy.options.enable_args_parsing()
    import folder_paths
    import nodes
    from comfy.cli_args import args

    folder_paths.set_input_directory(args.input_directory)
    await nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)
    graphs = json.load(sys.stdin)
    failed = False
    for label, graph in graphs.items():
        errors = await _validate(graph, nodes.NODE_CLASS_MAPPINGS)
        for error in errors:
            print(f"{label}: {error}")
        failed |= bool(errors)
    return int(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", nargs="+", type=Path, help="API-format JSON file(s)")
    parser.add_argument("--input-dir", type=Path, help="Directory containing the graph's staged input files")
    parser.add_argument("--models-dir", type=Path, help="Override the default ComfyUI model inventory")
    args = parser.parse_args(argv)
    try:
        input_dir = args.input_dir or args.graph[0].resolve().parent / "input"
        validate_graphs({str(path): json.loads(path.read_text()) for path in args.graph},
                        input_dir, models_dir=args.models_dir)
    except (OSError, ValueError, ComfyError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"{exc}\n")
    for path in args.graph:
        print(f"Validated {path}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        raise SystemExit(asyncio.run(_worker()))
    main()
