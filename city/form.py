"""The form (docs/FORM.md, sections 2, 3 and 7). SCHEMA drives defaults, check, json_schema and mark."""
import copy
import difflib
import math
import random

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

FAMILIES = "slab glass deco stepped twist spire block podium old_roof".split()
LANDMARKS = ("tower twist_tower frame_tower split_tower spire_tower cantilever leaf_tower ring disc dome "
             "shell_hall pagoda waterfall_deck orbital").split()
WINDOWS = "warm cool white teal pink mixed".split()
BODIES = "dark concrete glass white wood green".split()
HEX_DIGITS = set("0123456789abcdefABCDEF")
# The colours the reader can pick: a free 7-letter string lets a small model write junk. check() takes any hex.
_LEVELS = "00 30 60 90 c8 ff".split()
PALETTE = sorted({f"#{r}{g}{b}" for r in _LEVELS for g in _LEVELS for b in _LEVELS} | set(
    "#070b1a #080c1c #0c1226 #131b36 #1c2440 #27355c #2b3a5e #3a4a80 #1c2250 #8a5a78 #c08a80 "
    "#ffd9a8 #ffbe7a #ffe6c4 #b4c8ff #7fd8ff #ffc27a #ff5a6e #ff4d5e #ffffff #ffd27a #5ff0e0 "
    "#ff7ad9 #6fb8ff #ffb04a "
    "#e4eeff #ffe2c4 #9cbcff #ff7438 #4e647e #1b2739 #34465e #0a111c #b8c8e4 #f8f6ff #d8f4ff #fff0e0 "
    "#c07a6a #2a3468 #8a6a7c #3a3c66 #ffb47a #d8a890 #4a628c #96889a #4a5a7c #ffd0a8".split()))


def num(lo, hi, default, log=False, whole=False, integer=False, wrap=False, step=None, choices=None):
    """`whole` asks the reader for integers; `integer` also makes check() insist on them.
    llama.cpp ignores the bounds of non-integers, so those give the reader `choices` (or a `step` grid)."""
    if step:
        choices = [round(lo + k * step, 4) for k in range(round((hi - lo) / step) + 1)]
    return dict(t="num", lo=lo, hi=hi, default=default, log=log, whole=whole or integer, integer=integer,
                wrap=wrap, choices=choices)


def enum(choices, default=None):
    choices = choices.split() if isinstance(choices, str) else choices
    return dict(t="enum", choices=choices, default=default or choices[0])


def flag(default):
    return dict(t="bool", default=default)


def color(default):
    return dict(t="hex", default=default)


def text(limit, default=""):
    return dict(t="text", limit=limit, default=default)


def tup(items, default, rising=()):
    """Fixed-length array. `rising` lists index pairs (i, j) with value[i] < value[j]."""
    return dict(t="tup", items=items, default=default, rising=rising)


def arr(item, lo, hi, default):
    return dict(t="arr", item=item, lo=lo, hi=hi, default=default)


def opt(node, default=None):
    return dict(t="opt", node=node, default=default)


def obj(**fields):
    return dict(t="obj", fields=fields)


def items(hi, lo=0, **fields):
    default = [{k: v["default"] for k, v in fields.items()} for _ in range(lo)]
    return dict(t="list", item=obj(**fields), lo=lo, hi=hi, default=default)


coord = num(0, 1000, 500, whole=True)
point = tup([coord, coord], [500, 500])


def box(default):
    return tup([coord] * 4, default, rising=((0, 2), (1, 3)))


def dist(default, lo=3, hi=8000):
    return num(lo, hi, default, log=True, whole=True)


def unit(default):
    return num(0, 1, default, step=0.05)


def count(hi, default):
    return num(0, hi, default, integer=True)


def gain(default):
    return num(0.05, 20, default, log=True,
               choices=[0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0,
                        7.0, 10.0, 20.0])


polygons = arr(arr(point, 3, 8, [[300, 700], [700, 700], [500, 900]]), 0, 3, [])

SCHEMA = obj(
    camera=obj(height=num(2, 500, 120, log=True, whole=True), fov=num(30, 100, 70, whole=True), horizon=num(-300, 1300, 400, whole=True)),
    layers=obj(near_end=dist(60, 15, 150), mid_end=dist(600, 200, 1500), far_end=dist(3000, 1000, 8000)),
    ground=obj(kind=enum("street water park mixed"), water=polygons, park=polygons),
    districts=items(
        6, 1,
        x=tup([coord, coord], [0, 1000], rising=((0, 1),)),
        d=tup([dist(100), dist(900)], [100, 900], rising=((0, 1),)),
        tops=tup([coord, coord], [200, 550], rising=((0, 1),)),
        family=enum(FAMILIES), family2=enum(FAMILIES, "glass"),
        density=unit(0.7), lit=unit(0.4), window=enum(WINDOWS), body=enum(BODIES), neon=unit(0.3)),
    landmarks=items(
        8, kind=enum(LANDMARKS), box=box([420, 150, 580, 650]), d=dist(600), body=enum(BODIES),
        window=enum(WINDOWS), accent=color("#7fd8ff"), lean=num(-30, 30, 0, whole=True),
        variant=count(5, 0), note=text(80)),
    links=items(
        8, kind=enum("road rail footbridge arch_bridge tube"),
        points=arr(point, 2, 6, [[0, 700], [1000, 650]]), d0=dist(150), d1=dist(300),
        width=num(2, 40, 8, whole=True), glow=color("#ffc27a"), train=flag(False), piers=flag(True)),
    near=items(
        4, kind=enum("terrace facade market railing branches corner"), side=enum("left right bottom"),
        box=box([0, 600, 300, 1000]), d=dist(20, 3, 150), light=enum(WINDOWS), body=enum(BODIES),
        people=count(60, 5)),
    signs=items(
        16, box=box([100, 200, 140, 450]), d=dist(200), text=text(40, "CITY"),
        dir=enum("vertical horizontal"), color=color("#ff5a6e"), plate=enum("none dark red blue"),
        host=enum("tower own near")),
    life=obj(people=count(500, 100), trees=count(400, 60), plants=unit(0.3), flyers=count(40, 6),
             boats=count(30, 0), airships=count(3, 0)),
    # the defaults are city/look.py DEFAULT, copied so that this module needs no torch; a test keeps them equal
    look=obj(
        time=enum("night dusk dawn day"),
        gain_windows=gain(1.6), gain_signs=gain(1.3), gain_street=gain(1.1), gain_accent=gain(2.0),
        gain_key=gain(1.6), gain_sky=gain(1.4),
        tint_windows=color("#e4eeff"), tint_street=color("#ffe2c4"), tint_key=color("#9cbcff"),
        haze_start=num(0, 500, 120, whole=True), haze_dist=num(100, 10000, 1500, log=True, whole=True),
        haze_power=num(0.5, 2, 1.3, step=0.1), haze_gain=num(0, 3, 1.0, step=0.1),
        mist=num(0, 4, 1.7, step=0.1), mist_height=num(10, 400, 55, log=True, whole=True),
        canyon=num(0, 2, 0.12, choices=[0.0, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5, 0.7, 1.0, 1.4, 2.0]),
        canyon_color=color("#ff7438"),
        haze_low=color("#4e647e"), haze_high=color("#1b2739"),
        sky_low=color("#34465e"), sky_high=color("#0a111c"),
        glow=unit(0.4), exposure=num(-4, 4, 0.2, step=0.1), contrast=num(0.5, 2, 1.26, step=0.02),
        saturation=num(0, 2, 0.9, step=0.05),
        shadow_tint=color("#b8c8e4"), highlight_tint=color("#f8f6ff"),
        grain=num(0, 0.1, 0.012, choices=[0.0, 0.005, 0.012, 0.02, 0.03, 0.05, 0.07, 0.1]),
        vignette=unit(0.2), wet=unit(0.7),
        moon=opt(point),
        key_dir=tup([num(-180, 180, -130, whole=True, wrap=True), num(-10, 90, 40, whole=True)], [-130, 40])),
)


# --- files, defaults, check -------------------------------------------------

def load(path):
    with open(path, encoding="utf-8") as f:
        return defaults(yaml.safe_load(f) or {})


def save(form, path):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(form, f, allow_unicode=True, sort_keys=False, default_flow_style=None, width=100)


def defaults(form):
    """A copy of `form` with every gap filled. Wrong values stay, so check() can report them."""
    return _fill(SCHEMA, form if form is not None else {})


def _fill(node, value):
    if node["t"] == "obj" and isinstance(value, dict):
        out = {k: _fill(n, value[k]) if k in value else copy.deepcopy(n["default"]) if "default" in n
               else _fill(n, {}) for k, n in node["fields"].items()}
        out.update({k: copy.deepcopy(v) for k, v in value.items() if k not in node["fields"]})
        return out
    if node["t"] == "list" and isinstance(value, list):
        return [_fill(node["item"], v) for v in value]
    return copy.deepcopy(value)


def check(form):
    errors = []
    _check(SCHEMA, form, "", errors)
    if not errors:
        layers = defaults(form)["layers"]
        if layers["mid_end"] >= layers["far_end"]:
            errors.append(f"layers.far_end is {layers['far_end']}; it must be more than mid_end")
    return errors


def _check(node, v, path, errors):
    def bad(rule):
        errors.append(f"{path or 'form'} is {repr(v)[:60]}; it must be {rule}")

    t = node["t"]
    if t == "num":
        kind = int if node["integer"] else (int, float)
        if isinstance(v, bool) or not isinstance(v, kind) or not node["lo"] <= v <= node["hi"]:
            bad(f"{'a whole number ' if node['integer'] else ''}{node['lo']} to {node['hi']}")
    elif t == "enum":
        if v not in node["choices"]:
            bad("one of " + ", ".join(node["choices"]))
    elif t == "bool":
        if not isinstance(v, bool):
            bad("true or false")
    elif t == "hex":
        if not (isinstance(v, str) and len(v) == 7 and v[0] == "#" and set(v[1:]) <= HEX_DIGITS):
            bad("a colour like #ffaa33")
    elif t == "text":
        if not isinstance(v, str) or len(v) > node["limit"]:
            bad(f"text of at most {node['limit']} letters")
    elif t == "opt":
        if v is not None:
            _check(node["node"], v, path, errors)
    elif t == "tup":
        if not isinstance(v, (list, tuple)) or len(v) != len(node["items"]):
            return bad(f"a list of {len(node['items'])} numbers")
        before = len(errors)
        for i, (n, x) in enumerate(zip(node["items"], v)):
            _check(n, x, f"{path}[{i}]", errors)
        if len(errors) == before:
            for i, j in node["rising"]:
                if v[i] >= v[j]:
                    bad(f"in order: value {i} below value {j}")
    elif t in ("arr", "list"):
        if not isinstance(v, list) or not node["lo"] <= len(v) <= node["hi"]:
            return bad(f"a list of {node['lo']} to {node['hi']} items")
        for i, x in enumerate(v):
            _check(node["item"], x, f"{path}[{i}]", errors)
    elif t == "obj":
        if not isinstance(v, dict):
            return bad("a mapping")
        for k, x in v.items():
            where = f"{path}.{k}" if path else str(k)
            if k in node["fields"]:
                _check(node["fields"][k], x, where, errors)
            else:
                errors.append(f"{where} is not a field of the form")


# --- reader schema ----------------------------------------------------------

def json_schema(parts=None):
    """JSON schema for constrained decoding; `parts` limits it to some top-level blocks."""
    fields = SCHEMA["fields"]
    if parts is not None:
        unknown = set(parts) - set(fields)
        if unknown:
            raise ValueError(f"unknown parts: {sorted(unknown)}")
        fields = {k: v for k, v in fields.items() if k in parts}
    return _json(dict(t="obj", fields=fields))


def _json(node):
    t = node["t"]
    if t == "num" and node["choices"]:
        return {"enum": node["choices"]}
    if t == "num":
        return {"type": "integer" if node["whole"] else "number", "minimum": node["lo"], "maximum": node["hi"]}
    if t == "enum":
        return {"enum": list(node["choices"])}
    if t == "bool":
        return {"type": "boolean"}
    if t == "hex":
        return {"enum": PALETTE}
    if t == "text":
        return {"type": "string", "maxLength": node["limit"]}
    if t == "opt":
        return {"anyOf": [{"type": "null"}, _json(node["node"])]}
    if t == "tup":
        # one item schema for the whole array: the widest bounds, check() holds the exact ones
        first = node["items"][0]
        wide = dict(first, lo=min(n["lo"] for n in node["items"]), hi=max(n["hi"] for n in node["items"]))
        size = len(node["items"])
        if any((n["lo"], n["hi"]) != (first["lo"], first["hi"]) for n in node["items"]):
            # llama.cpp reads prefixItems as a tuple only when there is no `items` key
            return {"type": "array", "prefixItems": [_json(n) for n in node["items"]],
                    "minItems": size, "maxItems": size}
        return {"type": "array", "items": _json(wide), "minItems": size, "maxItems": size}
    if t in ("arr", "list"):
        return {"type": "array", "items": _json(node["item"]), "minItems": node["lo"], "maxItems": node["hi"]}
    return {"type": "object", "properties": {k: _json(n) for k, n in node["fields"].items()},
            "required": list(node["fields"]), "additionalProperties": False}


# --- exam marks -------------------------------------------------------------

IGNORED = {"note"}


def _number_error(node, a, b):
    try:
        a, b, lo, hi = float(a), float(b), node["lo"], node["hi"]
        if node["log"]:
            a, b, lo, hi = (math.log(x) for x in (a, b, lo, hi))
        diff = abs(a - b)
        if node["wrap"]:
            diff = min(diff, abs(hi - lo - diff))
        err = diff / (hi - lo)
    except (TypeError, ValueError):
        return 1.0
    return min(err, 1.0) if math.isfinite(err) else 1.0


def _error(node, a, b):
    """Error 0..1 of the guess `b` for the true value `a`."""
    t = node["t"]
    if a == b:
        return 0.0
    if t == "num":
        return _number_error(node, a, b)
    if t in ("enum", "bool"):
        return 1.0
    if t == "hex":
        try:
            return sum(abs(int(a[i:i + 2], 16) - int(b[i:i + 2], 16)) for i in (1, 3, 5)) / 765
        except (TypeError, ValueError):
            return 1.0
    if t == "text":
        if not isinstance(b, str):
            return 1.0
        return 1 - difflib.SequenceMatcher(None, a.lower(), b.lower(), autojunk=False).ratio()
    if t == "opt":
        return 1.0 if a is None or b is None else _error(node["node"], a, b)
    nodes = node["items"] if t == "tup" else None
    if not isinstance(b, (list, tuple)) or (nodes and len(b) != len(nodes)):
        return 1.0
    nodes = nodes or [node["item"]] * len(a)
    return float(np.mean([_error(n, x, y) for n, x, y in zip(nodes, a, b)]))


def _iou(a, b):
    if a == b:
        return 1.0
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _bounds(points, pad=0):
    p = np.asarray(points, float)
    return [*(p.min(0) - pad).tolist(), *(p.max(0) + pad).tolist()]


def _region(name, item):
    try:
        if name == "districts":
            x, d = item["x"], [1000 * math.log(max(v, 3) / 3) / math.log(8000 / 3) for v in item["d"]]
            return [x[0], d[0], x[1], d[1]]
        if name == "links":
            return _bounds(item["points"], pad=25)
        if name in ("water", "park"):
            return _bounds(item)
        return [float(v) for v in item["box"]]
    except (TypeError, ValueError, KeyError, IndexError):
        return [0, 0, 0, 0]


def _resample(points, n=6):
    p = np.asarray(points, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    at = np.linspace(0, s[-1], n)
    return np.stack([np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])], 1)


def _item_errors(node, a, b):
    """[(field node, error)] for one matched pair."""
    fields = {k: n for k, n in node["fields"].items() if k not in IGNORED}
    out = {k: _error(n, a.get(k), b.get(k)) for k, n in fields.items()}
    if "points" in fields:
        # a link drawn from the other end, with d0 and d1 swapped, is the same link
        try:
            p, q = _resample(a["points"]), _resample(b["points"])
            flipped = dict(b, d0=b["d1"], d1=b["d0"])
            tries = []
            for line, other in ((q, b), (q[::-1], flipped)):
                e = dict(out, points=min(float(np.abs(p - line).mean()) / 1000, 1.0))
                e.update({k: _error(fields[k], a[k], other[k]) for k in ("d0", "d1")})
                tries.append(e)
            out = min(tries, key=lambda e: sum(e.values()))
        except (TypeError, ValueError, KeyError, IndexError):
            out["points"] = 1.0
    return [(fields[k], e) for k, e in out.items()]


class _Tally:
    def __init__(self):
        self.right = self.choices = self.numbers = self.number_count = 0.0

    def add(self, node, err, invented=False):
        if node["t"] in ("enum", "bool"):
            self.choices += 1
            self.right += 1 - err
        elif node["t"] in ("num", "tup"):
            self.numbers += err
            self.number_count += 1


def _match(name, node, true, guess, tally):
    """Block error of a list and its recall, precision and mean overlap."""
    guess = guess if isinstance(guess, list) else []
    if node["t"] == "obj":
        guess = [g if isinstance(g, dict) else {} for g in guess]
    n, m = len(true), len(guess)
    pairs = []
    if n and m:
        overlap = np.array([[_iou(_region(name, a), _region(name, b)) for b in guess] for a in true])
        cost = 1 - overlap
        for i, j in zip(*np.nonzero(overlap > 0)):
            if node["t"] == "obj":
                cost[i, j] += 1e-3 * np.mean([e for _, e in _item_errors(node, true[i], guess[j])])
        cost[overlap <= 0] = 10
        pairs = [(i, j, overlap[i, j]) for i, j in zip(*linear_sum_assignment(cost)) if overlap[i, j] > 0]
    total = 0.0
    for i, j, ov in pairs:
        if node["t"] == "obj":
            errs = _item_errors(node, true[i], guess[j])
            for field, e in errs:
                tally.add(field, e)
            total += float(np.mean([e for _, e in errs]))
        else:
            total += 1 - ov
    missed, invented = n - len(pairs), m - len(pairs)
    if node["t"] == "obj":
        for k, field in node["fields"].items():
            if k not in IGNORED:
                for _ in range(missed):
                    tally.add(field, 1.0)
                for _ in range(invented):
                    tally.add(field, 0.5)
    error = min((total + missed + 0.5 * invented) / max(n, 1), 1.0)
    stats = dict(recall=len(pairs) / n if n else 1.0, precision=len(pairs) / m if m else 1.0,
                 overlap=float(np.mean([p[2] for p in pairs])) if pairs else float(not n and not m))
    return error, stats


def mark(true, guess):
    """Exam marks of `guess` against `true`. All errors are 0 (best) to 1; `choices` is a share right."""
    true, guess = defaults(true), defaults(guess if isinstance(guess, dict) else {})
    tally, blocks, lists = _Tally(), {}, {}
    for name, node in SCHEMA["fields"].items():
        a, b = true[name], guess[name]
        if node["t"] == "list":
            blocks[name], lists[name] = _match(name, node["item"], a, b, tally)
            continue
        b = b if isinstance(b, dict) else {}
        errs = []
        for k, field in node["fields"].items():
            if field["t"] == "arr":
                if a[k] or b.get(k):
                    err, lists[k] = _match(k, field["item"], a[k], b.get(k), tally)
                    errs.append(err)
                continue
            err = _error(field, a[k], b.get(k))
            tally.add(field["node"] if field["t"] == "opt" else field, err)
            errs.append(err)
        blocks[name] = float(np.mean(errs))
    return dict(error=float(np.mean(list(blocks.values()))), blocks=blocks, lists=lists,
                choices=tally.right / tally.choices if tally.choices else 1.0,
                numbers=tally.numbers / tally.number_count if tally.number_count else 0.0)


# --- random night cities ----------------------------------------------------

SIGNS = {
    "vi": ["Chợ Đêm\nSông Hồng", "Cà Phê\nBến Vịnh", "Nhà Hát\nVịnh Đông", "Phở Gia Truyền", "Trà Sen",
           "Thành Phố\nBầu Trời", "Ga Trung Chuyển\nSố 1", "THIÊN HẢI", "Phố Đèn Lồng", "Bánh Mì Nóng"],
    "zh": ["夜市", "蓬莱新城", "华夏新城", "海港坊", "天空海", "深港超级枢纽", "临海新区", "西九龙联合区", "茶楼", "空中换乘站"],
    "ja": ["ラーメン", "寿司", "居酒屋", "東海テックシティ", "南港ターミナル", "喫茶店", "薬局", "スカイトレイン"],
    "ko": ["한강초고층복합지구", "서울야시장", "찻집", "노래방", "약국", "미래도시", "하늘정원"],
    "en": ["SKY STATION", "THE SKY OCEAN", "METRO LINK", "ARTS DISTRICT", "NOODLE BAR", "HOTEL AZURE",
           "ORBITAL ELEVATOR", "AIR TERMINAL", "OPEN 24H"],
}
NEON = ["#ff4d5e", "#ffffff", "#ffd27a", "#5ff0e0", "#ff7ad9", "#6fb8ff", "#ffb04a"]


# per time of day: what differs from the night that look.DEFAULT describes. The sun of city/kit/air.py and
# its sky light are far stronger than the moon, so their gains are lower.
TIMES = {
    "night": dict(sky=("#34465e", "#0a111c"), haze=("#4e647e", "#1b2739"), key="#9cbcff", gain_key=1.6,
                  gain_sky=1.4, exposure=0.2),
    "dusk": dict(sky=("#c07a6a", "#2a3468"), haze=("#8a6a7c", "#3a3c66"), key="#ffb47a", gain_key=0.5,
                 gain_sky=0.7, exposure=0.0),
    "dawn": dict(sky=("#d8a890", "#4a628c"), haze=("#96889a", "#4a5a7c"), key="#ffd0a8", gain_key=0.5,
                 gain_sky=0.6, exposure=0.0),
}


def _sample_look(r, shade, horizon):
    """A look around the schema's defaults."""
    base = {k: f["default"] for k, f in SCHEMA["fields"]["look"]["fields"].items()}
    time = r.choice(["night"] * 8 + ["dusk", "dawn"])
    mood = TIMES[time]

    def u(a, b, digits=2):
        return round(r.uniform(a, b), digits)

    def times(value, factor=1.5):
        return round(value * factor ** r.uniform(-1, 1), 3)

    gains = {k: times(base[k]) for k in ("gain_windows", "gain_signs", "gain_street", "gain_accent")}
    return dict(
        time=time, **gains, gain_key=times(mood["gain_key"]), gain_sky=times(mood["gain_sky"], 1.3),
        tint_windows=shade(r.choice([base["tint_windows"], "#ffe6c4", "#ffd9a8", "#d8f4ff"]), 10),
        tint_street=shade(base["tint_street"]), tint_key=shade(mood["key"]),
        haze_start=r.randint(60, 250), haze_dist=int(times(base["haze_dist"], 2)), haze_power=u(1.0, 1.6),
        haze_gain=u(0.7, 1.3), mist=u(0.5, 2.6), mist_height=int(times(base["mist_height"], 2)),
        canyon=u(0.04, 0.3), canyon_color=shade(r.choice([base["canyon_color"]] * 3 + ["#ff5a8a", "#40c8c0"])),
        haze_low=shade(mood["haze"][0], 12), haze_high=shade(mood["haze"][1], 8),
        sky_low=shade(mood["sky"][0], 12), sky_high=shade(mood["sky"][1], 6),
        glow=u(0.2, 0.6), exposure=round(mood["exposure"] + r.uniform(-0.25, 0.35), 2),
        contrast=u(1.12, 1.35), saturation=u(0.8, 1.15),
        shadow_tint=shade(base["shadow_tint"], 12), highlight_tint=shade(base["highlight_tint"], 7),
        grain=u(0.004, 0.02, 3), vignette=u(0.1, 0.35), wet=u(0.3, 1),
        moon=[r.randint(50, 950), r.randint(30, max(40, horizon - 200))] if r.random() < 0.4 else None,
        key_dir=[r.randint(-170, -90) if r.random() < 0.7 else r.randint(-150, 150), r.randint(20, 55)])


def sample(seed):
    """A believable random night city."""
    r = random.Random(seed)

    def u(a, b, digits=2):
        return round(r.uniform(a, b), digits)

    def i(a, b):
        return r.randint(int(a), int(max(a, b)))

    def logi(a, b):
        return int(round(math.exp(r.uniform(math.log(a), math.log(max(a, b))))))

    def shade(base, amount=18):
        return "#" + "".join(f"{min(255, max(0, int(base[k:k + 2], 16) + r.randint(-amount, amount))):02x}"
                             for k in (1, 3, 5))

    height, fov, horizon = logi(25, 300), i(55, 90), i(280, 560)
    fy = 500 / math.tan(math.radians(fov) / 2) * 16 / 9  # picture-y units per (metre / metre of depth)

    def y_of(z, d):
        return int(round(min(1000, max(0, horizon + fy * (height - z) / d))))

    near_end, mid_end, far_end = i(40, 120), i(400, 1200), i(2000, 6000)
    kind = r.choice(["street", "water", "mixed", "mixed", "park"])
    water, park = [], []
    if kind in ("water", "mixed"):
        top, mid, wide = i(horizon + 40, horizon + 120), i(380, 750), i(180, 380)
        water = [[[mid - 40, top], [mid + 40, top], [min(1000, mid + wide), 1000], [max(0, mid - wide), 1000]]]
    if kind in ("park", "mixed"):
        x, y = i(0, 650), i(horizon + 80, 800)
        park = [[[x, y], [x + i(150, 350), y + i(0, 40)], [x + i(100, 300), y + i(80, 190)], [x, y + i(60, 150)]]]

    family, window = r.sample(FAMILIES, 5), r.choice(["warm", "warm", "mixed", "cool", "white"])
    districts, n = [], r.randint(2, 5)
    edges = [0, *sorted(r.sample(range(2, 9), n - 1)), 10]
    cuts = [int(near_end * (far_end / near_end) ** (e / 10)) for e in edges]
    for k in range(n):
        x0 = r.choice([0, 0, i(0, 450)])
        high = i(max(0, horizon - 320 + 50 * k), horizon - 20)
        districts.append(dict(
            x=[x0, r.choice([1000, 1000, i(x0 + 300, 1000)])], d=[cuts[k], cuts[k + 1]],
            tops=[high, min(1000, high + i(60, 260))], family=r.choice(family), family2=r.choice(family),
            density=u(0.45, 0.95), lit=u(0.2, 0.7), window=r.choice([window, window, r.choice(WINDOWS)]),
            body=r.choice(["dark", "dark", "concrete", "glass", "glass", "white", "green", "wood"]),
            neon=u(0, 0.8)))

    landmarks, n = [], r.randint(2, 7)
    for slot in range(n):
        lo, hi = 1000 * slot // n, 1000 * (slot + 1) // n
        what = r.choice(LANDMARKS)
        d = logi(max(near_end * 1.5, 150), far_end * 0.5)
        share = u(0.45, 0.95)
        if what in ("ring", "disc"):
            y0 = i(30, horizon - 130)
            y1 = y0 + i(70, 190)
        elif what == "orbital":
            share, y0, y1 = 0.15, 0, y_of(0, d)
        else:
            low = what in ("dome", "shell_hall", "pagoda", "waterfall_deck")
            y1 = max(y_of(0, d), horizon + 30)
            y0 = max(0, i(horizon - 130, horizon - 40) if low else i(20, horizon - 120))
            if low:
                y1 = min(y1, y0 + i(120, 300))
        width = max(20, int((hi - lo) * share))
        x0 = i(lo, hi - width)
        landmarks.append(dict(
            kind=what, box=[x0, y0, x0 + width, max(y1, y0 + 60)], d=d, body=r.choice(BODIES),
            window=r.choice(WINDOWS), accent=shade(r.choice(NEON)), lean=r.choice([0, 0, 0, i(-12, 12)]),
            variant=r.randint(0, 5), note=""))

    links = []
    for _ in range(r.randint(1, 5)):
        what = r.choice(["road", "rail", "rail", "footbridge", "arch_bridge", "tube"])
        low, high = dict(road=(0, 20), rail=(10, 60), footbridge=(8, 60), arch_bridge=(5, 20), tube=(30, 140))[what]
        z = u(low, high, 1)
        # the closest distance at which a deck at height z is still inside the picture
        closest = max(20, fy * (height - z) / (980 - horizon), fy * (z - height) / (horizon - 20))
        d0 = logi(closest, closest * 3)
        d1 = logi(max(closest, d0 * 0.6), min(far_end, d0 * 3))
        x0, x1 = r.choice([(0, i(500, 1000)), (i(0, 500), 1000), (0, 1000), (i(100, 400), i(600, 900))])
        steps, bend = r.randint(1, 4), i(-40, 40)
        points = []
        for k in range(steps + 1):
            s = k / steps
            d = 1 / ((1 - s) / d0 + s / d1)
            # a straight world line: picture x and y are both linear in 1/d along it
            w = s if d0 == d1 else (1 / d0 - 1 / d) / (1 / d0 - 1 / d1)
            points.append([int(round(min(1000, max(0, x0 + (x1 - x0) * w + bend * math.sin(math.pi * s))))),
                           y_of(z, d)])
        links.append(dict(kind=what, points=points, d0=d0, d1=d1, width=i(3, 8 if what == "footbridge" else 18),
                          glow=shade(r.choice(NEON)), train=what in ("rail", "tube") and r.random() < 0.7,
                          piers=what != "tube" and r.random() < 0.8))

    near, sides = [], r.choice([["left"], ["right"], ["left", "right"], ["left", "right"], ["left", "bottom"]])
    for side in sides:
        wide, top = i(150, 340), i(0, 550)
        frame = dict(left=[0, top, wide, 1000], right=[1000 - wide, top, 1000, 1000],
                     bottom=[0, i(780, 900), 1000, 1000])[side]
        what = r.choice(["railing", "terrace"] if side == "bottom"
                        else ["terrace", "facade", "market", "corner", "branches"])
        near.append(dict(kind=what, side=side, box=frame, d=i(6, min(60, near_end)),
                         light=r.choice(["warm", "warm", "pink", "teal", window]),
                         body=r.choice(["dark", "wood", "concrete", "white"]), people=i(0, 30)))

    signs, taken, wanted = [], [], r.randint(3, 8)
    for _ in range(40):
        if len(signs) >= wanted:
            break
        lang = r.choice(list(SIGNS))
        words = r.choice(SIGNS[lang])
        upright = lang in ("zh", "ja", "ko") and r.random() < 0.8
        lines = words.split("\n")
        host = r.choice(["tower", "tower", "own", "near"])
        frames = [f for f in near if f["side"] != "bottom"]
        if host == "near" and not frames:
            host = "tower"
        if upright:
            h = i(130, 360)
            w = max(14, int(h / max(2, len(words)) * 0.7))
        else:
            letters = max(len(s) for s in lines)
            w = i(70, 170)
            h = max(20, min(150, int(w / max(2, letters) * 2.4 * len(lines))))
        if host == "near":
            f = r.choice(frames)
            w = min(w, f["box"][2] - f["box"][0] - 10)
            x, y, d = i(f["box"][0], f["box"][2] - w), i(f["box"][1], 900 - h), f["d"]
        else:
            x, y, d = i(10, 990 - w), i(60, max(70, min(760, horizon + 300) - h)), logi(near_end, mid_end)
        frame = [x, max(0, y), x + w, min(1000, max(0, y) + h)]
        if any(_iou(frame, other) > 0 for other in taken):
            continue
        taken.append(frame)
        signs.append(dict(box=frame, d=d, text=words, dir="vertical" if upright else "horizontal",
                          color=r.choice(NEON), plate=r.choice(["none", "dark", "dark", "red", "blue"]), host=host))

    look = _sample_look(r, shade, horizon)
    wet_city = bool(water)
    return dict(
        camera=dict(height=height, fov=fov, horizon=horizon),
        layers=dict(near_end=near_end, mid_end=mid_end, far_end=far_end),
        ground=dict(kind=kind, water=water, park=park),
        districts=districts, landmarks=landmarks, links=links, near=near, signs=signs,
        life=dict(people=i(30, 350), trees=i(150, 350) if park else i(0, 120), plants=u(0, 0.8), flyers=i(0, 20),
                  boats=i(2, 18) if wet_city else 0, airships=r.choice([0, 0, 0, 1, 2])),
        look=look)
