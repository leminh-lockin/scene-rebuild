import copy
import json
import random
import subprocess
import sys

import pytest

from city import form as F

SEEDS = range(500)


def conforms(schema, v, exact=False):
    """The few JSON schema words that json_schema() uses. Unless `exact`, a number or colour
    between the reader's choices passes too."""
    if "anyOf" in schema:
        return any(conforms(s, v, exact) for s in schema["anyOf"])
    if "enum" in schema:
        choices = schema["enum"]
        if not exact and choices == F.PALETTE:
            return isinstance(v, str) and len(v) == 7 and v.startswith("#")
        if not exact and isinstance(choices[0], (int, float)):
            return isinstance(v, (int, float)) and choices[0] <= v <= choices[-1]
        return v in choices
    t = schema["type"]
    if t == "null":
        return v is None
    if t == "boolean":
        return isinstance(v, bool)
    if t in ("number", "integer"):
        ok = isinstance(v, int if t == "integer" else (int, float)) and not isinstance(v, bool)
        return ok and schema["minimum"] <= v <= schema["maximum"]
    if t == "string":
        return isinstance(v, str) and schema.get("minLength", 0) <= len(v) <= schema["maxLength"]
    if t == "array":
        if not (isinstance(v, list) and schema["minItems"] <= len(v) <= schema["maxItems"]):
            return False
        each = schema.get("prefixItems") or [schema["items"]] * len(v)
        return all(conforms(s, x, exact) for s, x in zip(each, v))
    return set(v) == set(schema["required"]) and all(conforms(s, v[k], exact) for k, s in schema["properties"].items())


@pytest.fixture(scope="module")
def cities():
    return [F.sample(s) for s in SEEDS]


def test_samples_pass_check_and_reader_schema(cities):
    schema = F.json_schema()
    for seed, city in zip(SEEDS, cities):
        assert F.check(city) == [], seed
        assert conforms(schema, city), seed


def test_sample_is_seeded_and_varied(cities):
    assert F.sample(7) == cities[7] != cities[8]
    assert {f["side"] for c in cities for f in c["near"]} == {"left", "right", "bottom"}
    assert any({"left", "right"} <= {f["side"] for f in c["near"]} for c in cities)
    words = "".join(s["text"] for c in cities for s in c["signs"])
    for letter in "ợ市ラ한S":
        assert letter in words
    assert {m["kind"] for c in cities for m in c["landmarks"]} == set(F.LANDMARKS)


def test_sample_geometry(cities):
    for c in cities:
        boxes = [m["box"] for m in c["landmarks"]]
        assert all(F._iou(a, b) == 0 for k, a in enumerate(boxes) for b in boxes[k + 1:])
        cam = c["camera"]
        for link in c["links"]:
            # further away means closer to the horizon
            gaps = [abs(p[1] - cam["horizon"]) for p in (link["points"][0], link["points"][-1])]
            if link["d1"] > 1.3 * link["d0"]:
                assert gaps[1] <= gaps[0] + 1


def test_defaults():
    empty = F.defaults({})
    assert F.check(empty) == [] and F.check({}) == []
    assert conforms(F.json_schema(), empty, exact=True)
    part = F.defaults({"signs": [{"text": "夜市"}], "camera": {"fov": 50}})
    assert part["signs"][0]["dir"] == "vertical" and part["camera"] == {"height": 120, "fov": 50, "horizon": 400}


@pytest.mark.parametrize("patch, message", [
    ({"districts": [{"lit": 1.4}]}, "districts[0].lit is 1.4; it must be 0 to 1"),
    ({"districts": []}, "districts is []"),
    ({"landmarks": [{"kind": "castle"}]}, "landmarks[0].kind is 'castle'"),
    ({"landmarks": [{"box": [500, 10, 400, 90]}]}, "landmarks[0].box"),
    ({"signs": [{"color": "red"}]}, "signs[0].color"),
    ({"signs": [{"text": "x" * 41}]}, "signs[0].text"),
    ({"life": {"people": 2.5}}, "life.people"),
    ({"camera": {"height": True}}, "camera.height"),
    ({"camera": {"height": float("nan")}}, "camera.height"),
    ({"look": {"key_dir": [0, 100]}}, "look.key_dir[1] is 100"),
    ({"layers": {"mid_end": 1500, "far_end": 1200}}, "layers.far_end"),
    ({"roof": 1}, "roof is not a field"),
    ({"near": 3}, "near is 3"),
])
def test_check_errors(patch, message):
    errors = F.check(patch)
    assert any(message in e for e in errors), errors
    assert all("\n" not in e for e in errors)


def random_value(s, r):
    if "anyOf" in s:
        return random_value(r.choice(s["anyOf"]), r)
    if "enum" in s:
        return r.choice(s["enum"])
    t = s["type"]
    if t == "null":
        return None
    if t == "boolean":
        return r.random() < 0.5
    if t == "integer":
        return r.randint(s["minimum"], s["maximum"])
    if t == "number":
        raise AssertionError("llama.cpp ignores these bounds: give choices instead")
    if t == "string":
        return "word"
    if t == "array":
        if "prefixItems" in s:
            return [random_value(x, r) for x in s["prefixItems"]]
        return [random_value(s["items"], r) for _ in range(r.randint(s["minItems"], s["maxItems"]))]
    return {k: random_value(x, r) for k, x in s["properties"].items()}


def test_reader_schema_and_check_agree_on_ranges():
    """Whatever the schema allows, check() accepts, apart from value order which a grammar cannot say."""
    r = random.Random(0)
    for _ in range(50):
        for e in F.check(random_value(F.json_schema(), r)):
            assert "in order" in e or "more than mid_end" in e, e


def test_reader_schema_shape(cities):
    schema = F.json_schema()
    text = json.dumps(schema)
    assert "$ref" not in text and "pattern" not in text
    assert schema["required"] == list(F.SCHEMA["fields"])
    part = F.json_schema(parts=["look", "camera"])
    assert part["required"] == ["camera", "look"] == list(part["properties"])
    with pytest.raises(ValueError):
        F.json_schema(parts=["sky"])
    # compact answers measured 0.47 tokens per character with the Qwen 3.5 tokenizer
    sizes = sorted(0.47 * len(json.dumps(c, ensure_ascii=False, separators=(",", ":"))) for c in cities)
    print(f"answer tokens (estimate): median {sizes[250]:.0f}, max {sizes[-1]:.0f}")
    assert sizes[250] < 1550


def test_save_load(tmp_path, cities):
    F.save(cities[3], tmp_path / "c.yaml")
    assert F.load(tmp_path / "c.yaml") == cities[3]


def shuffled(city, seed):
    out, r = copy.deepcopy(city), random.Random(seed)
    for part in (out["landmarks"], out["links"], out["near"], out["signs"], out["districts"],
                 out["ground"]["water"], out["ground"]["park"]):
        r.shuffle(part)
    return out


def noisy(value, r, node=F.SCHEMA):
    """About 2% noise on every number."""
    t = node["t"]
    if t == "obj":
        return {k: noisy(v, r, node["fields"][k]) for k, v in value.items()}
    if t in ("list", "arr"):
        return [noisy(v, r, node["item"]) for v in value]
    if t == "tup":
        return [noisy(v, r, n) for v, n in zip(value, node["items"])]
    if t == "opt" and value is not None:
        return noisy(value, r, node["node"])
    if t == "num" and not node["integer"]:
        step = value * r.uniform(-0.02, 0.02) if node["log"] else (node["hi"] - node["lo"]) * r.uniform(-0.01, 0.01)
        return min(node["hi"], max(node["lo"], value + step))
    return value


def test_mark_perfect_and_shuffled(cities):
    for seed, city in zip(SEEDS, cities[:100]):
        for guess in (city, shuffled(city, seed)):
            m = F.mark(city, guess)
            assert m["error"] == pytest.approx(0) and m["choices"] == 1 and m["numbers"] == pytest.approx(0)
            assert all(v["recall"] == v["precision"] == v["overlap"] == 1 for v in m["lists"].values()), seed


def test_mark_order(cities):
    for seed, city in zip(SEEDS, cities[:60]):
        near = F.mark(city, noisy(city, random.Random(seed)))
        far = F.mark(city, {})
        assert near["error"] < 0.1, (seed, near["blocks"])
        assert far["error"] > max(0.3, 4 * near["error"]), (seed, far["error"], near["error"])


def test_mark_missed_invented_and_junk(cities):
    city = cities[1]
    none = F.mark(city, dict(city, landmarks=[]))
    assert none["blocks"]["landmarks"] == 1 and none["lists"]["landmarks"]["recall"] == 0
    extra = dict(city, landmarks=city["landmarks"] + [dict(city["landmarks"][0], box=[0, 990, 5, 1000])])
    m = F.mark(city, extra)
    assert m["blocks"]["landmarks"] == pytest.approx(0.5 / len(city["landmarks"]))
    assert m["lists"]["landmarks"]["precision"] < 1
    # inventing things never pays
    half = dict(city, landmarks=city["landmarks"][:1])
    padded = dict(city, landmarks=half["landmarks"] + [{"box": [0, 990, 5, 1000]}] * 7)
    assert F.mark(city, padded)["blocks"]["landmarks"] >= F.mark(city, half)["blocks"]["landmarks"]
    for junk in (None, {"camera": 3, "signs": "no", "links": [{"points": []}], "landmarks": [7]}):
        assert 0 <= F.mark(city, junk)["error"] <= 1


def test_mark_link_drawn_backwards(cities):
    city = next(c for c in cities if c["links"])
    back = copy.deepcopy(city)
    for link in back["links"]:
        link.update(points=link["points"][::-1], d0=link["d1"], d1=link["d0"])
    assert F.mark(city, back)["blocks"]["links"] == pytest.approx(0, abs=1e-9)


def test_look_defaults_are_those_of_the_look_module():
    look = pytest.importorskip("city.look")
    assert F.defaults({})["look"] == look.DEFAULT
    for name, field in F.SCHEMA["fields"]["look"]["fields"].items():
        limits = look.RANGES[name]
        if field["t"] == "num":
            assert (field["lo"], field["hi"]) == limits[:2], name


def test_old_look_loads(tmp_path):
    (tmp_path / "old.yaml").write_text("look: {gain_windows: 2.5, shadow_tint: '#1c2440'}\n")
    look = F.load(tmp_path / "old.yaml")["look"]
    assert look["gain_windows"] == 2.5 and look["shadow_tint"] == "#1c2440"
    assert (look["mist"], look["mist_height"], look["canyon"], look["canyon_color"]) == (1.7, 55, 0.12, "#ff7438")
    assert F.check(F.load(tmp_path / "old.yaml")) == []


def test_form_needs_no_torch():
    subprocess.run([sys.executable, "-c", "import sys, city.form; assert 'torch' not in sys.modules"], check=True)
