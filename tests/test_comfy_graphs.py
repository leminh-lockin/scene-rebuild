from contextlib import asynccontextmanager
from copy import deepcopy
import json
from pathlib import Path
import struct
from unittest.mock import Mock

import pytest
from PIL import Image

from production import asset, comfy, edit_image, multiview
from production.check_graph import validate_graphs
from production.comfy import ComfyError, comfy_install


COMFY_SOURCE, COMFY_PYTHON = comfy_install()
pytestmark = pytest.mark.skipif(
    not (COMFY_SOURCE / "nodes.py").is_file() or not COMFY_PYTHON.is_file(),
    reason="ComfyUI and its Python environment are required",
)


@pytest.fixture(scope="module")
def inventory(tmp_path_factory):
    root = tmp_path_factory.mktemp("comfy-inventory")
    inputs, models = root / "input", root / "models"
    inputs.mkdir()
    view_names = [f"{view}.png" for view in asset.VIEW_ORDER]
    for name in ("a.png", "b.png", "c.png", "crop.png", "mask.png", *view_names):
        Image.new("RGB", (16, 16), "white").save(inputs / name)

    # ComfyUI enumerates local filenames to populate loader combos. The fixtures
    # model the expected filesystem inventory without requiring weights to be loaded.
    for folder, names in {
        "diffusion_models": ("trellis_2_int8_convrot", "pixal3d_int8_convrot", "flux-2-klein-4b-fp8",
                             "pixal3d_multiview_int8_convrot", "flux-3-image-klein-INT8-ConvRot"),
        "clip_vision": ("dino_v3_vit_l", "dino_v3_L_naf_fp32"),
        "vae": ("trellis_2_shape_vae_bf16", "trellis_2_texture_vae_bf16", "flux2-vae"),
        "text_encoders": ("qwen_3_4b_fp4_flux2", "flux-3-image-klein-text_encoder-INT8-ConvRot"),
    }.items():
        directory = models / folder
        directory.mkdir(parents=True)
        for name in names:
            (directory / f"{name}.safetensors").touch()
    return inputs, models


def test_production_graphs(inventory):
    inputs, models = inventory
    graphs = {
        f"{generator}-{resolution}": asset.build_graph("crop.png", "mask.png", generator, resolution, 42, 60000)
        for generator in ("trellis2", "pixal3d")
        for resolution in (512, 1024)
    }
    for resolution in (512, 1024):
        views = [f"{view}.png" for view in asset.VIEW_ORDER]
        graph = asset.build_graph(None, None, "pixal3d-mv", resolution, 42, 60000, views=views)
        assert graph["condition"]["class_type"] == "Pixal3DMultiViewConditioning"
        assert all(graph["condition"]["inputs"][view] == [view, 0] for view in asset.VIEW_ORDER)
        graphs[f"pixal3d-mv-{resolution}"] = graph
    for model, counts in (("flux2", (1, 2)), ("flux3", (0, 1, 2, 3))):
        for count in counts:
            for size in ((512, 512), (637, 453)):
                name = f"{model}-{count}-references-{size}"
                graph = edit_image.build_graph(
                    ["a.png", "b.png", "c.png"][:count], "A blue object", 42, size, model)
                if model == "flux3" and count:
                    assert graph["references"]["class_type"] == "ReferenceMultiLatent"
                    assert graph["sample"]["inputs"]["negative"] == ["references", 1]
                    for index in range(count):
                        link = graph["references"]["inputs"][f"images.image{index}"]
                        assert graph[link[0]]["inputs"]["image"] == ("a.png", "b.png", "c.png")[index]
                graphs[name] = graph
    validate_graphs(graphs, inputs, models_dir=models)


def test_checker_rejects_invalid_graphs(inventory):
    inputs, models = inventory
    base = asset.build_graph("crop.png", "mask.png", "trellis2", 512, 42, 60000)
    graphs = {name: deepcopy(base) for name in ("class", "required", "name", "combo", "link", "dynamic", "missing-mode")}
    graphs["class"]["save"]["class_type"] = "ImaginarySaveGLB"
    del graphs["required"]["save"]["inputs"]["mesh"]
    graphs["name"]["save"]["inputs"]["path"] = "asset.glb"
    graphs["combo"]["model"]["inputs"]["unet_name"] = "missing.safetensors"
    graphs["link"]["save"]["inputs"]["mesh"] = ["image", 0]
    graphs["dynamic"]["remesh"]["inputs"]["sign_mode"] = "invalid"
    del graphs["missing-mode"]["decimate"]["inputs"]["placement_mode"]
    with pytest.raises(ComfyError) as error:
        validate_graphs(graphs, inputs, models_dir=models)
    message = str(error.value)
    assert "class: save: unknown class_type" in message
    assert "required: save (SaveGLB).mesh: required input missing" in message
    assert "name: save (SaveGLB).path: unknown input" in message
    assert "combo: model (UNETLoader).unet_name: 'missing.safetensors' is outside combo options" in message
    assert "link: save (SaveGLB).mesh: link type 'IMAGE' does not match" in message
    assert "dynamic: remesh (RemeshMesh).sign_mode: 'invalid' is outside combo options" in message
    assert "missing-mode: decimate (DecimateMesh).placement_mode: required input missing" in message


def _write_fixture_glb(path):
    data = json.dumps({
        "meshes": [{"primitives": [{"attributes": {"TEXCOORD_0": 0}, "material": 0, "indices": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                               "metallicRoughnessTexture": {"index": 0}}}],
        "textures": [{"source": 0}],
        "images": [{"bufferView": 0}],
        "accessors": [{"count": 3}],
    }).encode()
    data += b" " * (-len(data) % 4)
    path.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 20 + len(data), len(data), 0x4E4F534A) + data)


@pytest.mark.parametrize("tool", [edit_image, asset], ids=["edit_image", "asset"])
def test_batch_saves_each_job_and_continues(tool, tmp_path, monkeypatch, capsys):
    crop = tmp_path / "crop.png"
    Image.new("RGB", (16, 16), "white").save(crop)
    batch = tmp_path / "jobs.json"
    if tool is edit_image:
        multiview.main(["--asset", "sofa", "--image", str(crop), "--describe", "leather sofa",
                        "--model", "flux3", "-o", str(tmp_path)])
        jobs = json.loads(batch.read_text())
        for job, side in zip(jobs, asset.VIEW_ORDER, strict=True):
            assert Path(job[-1]).name == f"{side}.png"
            assert multiview.CAMERA[side] in job[job.index("--prompt") + 1]
        suffix, load_node = ".png", "load_1"
        jobs = jobs[:3]
    else:
        jobs = [["--generator", "pixal3d-mv", "--views", *([str(crop)] * 4),
                 "--seed", str(index), "--resolution", "512", "-o", str(tmp_path / f"{index}.glb")]
                for index in range(3)]
        suffix, load_node = ".glb", "front"
    batch.write_text(json.dumps([jobs[0], jobs[1], ["--unknown-option"], jobs[2]]))
    outputs = [Path(job[-1]) for job in jobs]
    lifecycle, staged_inputs = [], []
    monkeypatch.setattr(comfy, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(comfy, "ensure_client", lambda module: None)

    @asynccontextmanager
    async def fake_server(source, python, run_dir, cpu, startup_timeout):
        lifecycle.append("start")
        process = Mock()
        process.poll.return_value = None
        yield run_dir, process, run_dir / "server.log"
        lifecycle.append("stop")

    async def fake_execute(run_dir, process, log, graph, timeout):
        staged = run_dir / "input" / graph[load_node]["inputs"]["image"]
        assert staged.is_file()
        staged_inputs.append(staged)
        if len(staged_inputs) > 1:
            assert outputs[0].is_file()
            if tool is asset:
                assert outputs[0].with_suffix(".json").is_file()
        if len(staged_inputs) == 2:
            raise ComfyError("simulated execution failure")

        prefix = Path(graph["save"]["inputs"]["filename_prefix"])
        directory = run_dir / "output" / prefix.parent
        directory.mkdir()
        file = directory / f"{prefix.name}{suffix}"
        if tool is edit_image:
            Image.new("RGB", (1024, 1024)).save(file)
        else:
            _write_fixture_glb(file)
        return {"save": {"files": [{"filename": file.name, "type": "output",
                                    "subfolder": str(prefix.parent)}]}}, dict.fromkeys(graph, 0.25)

    monkeypatch.setattr(comfy, "_server", fake_server)
    monkeypatch.setattr(comfy, "_execute", fake_execute)
    assert tool.main(["--batch", str(batch)]) == 1
    assert lifecycle == ["start", "stop"]
    assert len(set(staged_inputs)) == 3
    assert [path.is_file() for path in outputs] == [True, False, True]
    if tool is asset:
        settings = json.loads(outputs[2].with_suffix(".json").read_text())["settings"]
        assert list(settings["views"]) == list(asset.VIEW_ORDER)
    stderr = capsys.readouterr().err
    assert "Batch job 2: simulated execution failure" in stderr
    assert "Batch job 3: argument parsing ended with status 2" in stderr
