"""QA for scenerebuild.scene.schema.

Checks JSON save/load round trip and that validate() rejects duplicate node ids,
unknown node/material references, bad provenance values and parent cycles.
"""
import json

import pytest

from scenerebuild.scene import schema as S


def _material(name="mat"):
    return S.Material(name=name, provenance="observed")


def _part(material="mat", provenance="observed"):
    return S.Part(mesh="mesh.npz", material=material, provenance=provenance)


def _camera():
    return S.Camera(
        K=[[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1.0]],
        width=640,
        height=480,
        cam_to_world=[[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]],
    )


def _node(nid, parent=None, support=None, parts=None):
    return S.Node(
        id=nid,
        name=nid,
        kind="object",
        parts=parts if parts is not None else [_part()],
        parent=parent,
        support=support,
    )


def _scene(nodes, materials=None):
    return S.Scene(
        name="t",
        camera=_camera(),
        nodes=nodes,
        materials=materials if materials is not None else [_material()],
    )


def _valid_scene():
    nodes = [
        _node("ground", parent=None),
        _node("table", parent="ground", support="ground"),
        _node("cup", parent="table", support="table"),
    ]
    return _scene(nodes)


# --------------------------------------------------------- happy path

def test_validate_accepts_valid_scene():
    assert _valid_scene().validate() is not None


def test_save_load_round_trip(tmp_path):
    scene = _valid_scene()
    path = tmp_path / "scene.json"
    scene.save(str(path))
    back = S.Scene.load(str(path))
    assert back.name == scene.name
    assert back.version == S.SCHEMA_VERSION
    assert [n.id for n in back.nodes] == [n.id for n in scene.nodes]
    assert [n.parent for n in back.nodes] == [n.parent for n in scene.nodes]
    assert {m.name for m in back.materials} == {m.name for m in scene.materials}
    assert back.camera.width == scene.camera.width
    assert back.nodes[1].parts[0].material == "mat"
    # dataclass fields survive the JSON trip
    assert back.camera.K == scene.camera.K


def test_load_rejects_wrong_version(tmp_path):
    scene = _valid_scene()
    path = tmp_path / "scene.json"
    scene.save(str(path))
    d = json.loads(path.read_text())
    d["version"] = "9.9"
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="version"):
        S.Scene.load(str(path))


# --------------------------------------------------------- rejections

def test_rejects_duplicate_ids():
    scene = _scene([_node("a"), _node("a")])
    with pytest.raises(ValueError, match="duplicate node ids"):
        scene.validate()


def test_rejects_unknown_parent():
    scene = _scene([_node("a", parent="ghost")])
    with pytest.raises(ValueError, match="unknown node reference"):
        scene.validate()


def test_rejects_unknown_support():
    scene = _scene([_node("a", support="ghost")])
    with pytest.raises(ValueError, match="unknown node reference"):
        scene.validate()


def test_rejects_unknown_material():
    scene = _scene([_node("a", parts=[_part(material="nope")])])
    with pytest.raises(ValueError, match="unknown material"):
        scene.validate()


def test_rejects_bad_provenance():
    assert "banana" not in S.PROVENANCE
    scene = _scene([_node("a", parts=[_part(provenance="banana")])])
    with pytest.raises(ValueError, match="bad provenance"):
        scene.validate()


def test_rejects_self_parent_cycle():
    scene = _scene([_node("a", parent="a")])
    with pytest.raises(ValueError, match="cycle"):
        scene.validate()


def test_rejects_two_node_cycle():
    scene = _scene([_node("a", parent="b"), _node("b", parent="a")])
    with pytest.raises(ValueError, match="cycle"):
        scene.validate()


def test_rejects_three_node_cycle():
    scene = _scene([
        _node("a", parent="b"),
        _node("b", parent="c"),
        _node("c", parent="a"),
    ])
    with pytest.raises(ValueError, match="cycle"):
        scene.validate()


def test_save_refuses_invalid_scene(tmp_path):
    """save() calls validate() first, so an invalid scene is never written."""
    path = tmp_path / "bad.json"
    scene = _scene([_node("a"), _node("a")])
    with pytest.raises(ValueError):
        scene.save(str(path))
    assert not path.exists()
    assert not (tmp_path / "bad.json.tmp").exists()
