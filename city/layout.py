"""Deterministic placement in metres, independent of Blender."""

from itertools import product
import random

import numpy as np

from city.cam import Cam

ASPECT = 16 / 9
LIGHT_GROUPS = ("windows", "signs", "street", "accent", "key", "sky")
CORNERS = np.array(list(product((-0.5, 0.5), (-0.5, 0.5), (0, 1))))
# district towers: plots (pitch across, pitch in depth) by distance; canyons lie at x = k * pitch
BANDS = ((0, 900, 56, 54), (900, 2000, 56, 66), (2000, 1e9, 78, 100))
CANYON = BANDS[0][2]
MESHES = 50
STREET = 4.5                   # half width of a canyon
WORDS = ("咖啡", "超級市場", "酒店", "書店", "拉麵", "火鍋", "銀行", "藥局", "茶餐廳", "電影城",
         "百貨公司", "夜市", "コーヒー", "ラーメン", "寿司", "居酒屋", "ホテル", "カラオケ", "薬局",
         "커피", "호텔", "노래방", "약국", "치킨", "Cà Phê", "Phở Bò", "Khách Sạn", "Bánh Mì",
         "HOTEL", "BAR", "NOODLES", "MARKET", "24H", "KARAOKE", "SUSHI")
SIGN_COLOURS = ("#ff3b56", "#3fd8ff", "#ffb545", "#7dffb4", "#ff62d2", "#f2efff", "#ffe27a")


def bounds(points):
    points = np.asarray(points)[..., :2]
    return np.r_[points.min(axis=0), points.max(axis=0)]


def fit_box(cam, vertices, box, d):
    """Translate and scale X/Z so the projected extremes hit the four edges."""
    x0, y0, x1, y1 = box
    x, y, z = np.asarray(vertices).T
    y = y + d
    high, low = (
        cam.point(500, y0, y)[:, 2], cam.point(500, y1, y)[:, 2]
    )
    lo, hi = 0.0, 2 * max(1.0, high.max() - low.min()) / max(np.ptp(z), 1e-9)
    for _ in range(25):
        sz = (lo + hi) / 2
        if np.min(high - sz * z) > np.max(low - sz * z):
            lo = sz
        else:
            hi = sz
    tz = np.max(low - sz * z)
    depth = y * cam.c + (z * sz + tz - cam.height) * cam.s
    left = (x0 / 500 - 1) * cam.tan_x * depth
    right = (x1 / 500 - 1) * cam.tan_x * depth
    lo, hi = 0.0, 2 * max(1.0, right.max() - left.min()) / max(np.ptp(x), 1e-9)
    for _ in range(25):
        sx = (lo + hi) / 2
        if np.min(right - sx * x) > np.max(left - sx * x):
            lo = sx
        else:
            hi = sx
    return (float(np.max(left - sx * x)), float(d), float(tz)), (float(sx), 1.0, float(sz))


def footprint(cx, cy, w, depth, h):
    return CORNERS * (w, depth, h) + (cx, cy, 0)


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def polygon_contains(poly, x, y):
    inside = False
    ax, ay = poly[-1]
    for bx, by in poly:
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
        ax, ay = bx, by
    return inside


def polygon_blocks(poly, x, y, w, depth):
    rect = (x - w / 2, y - depth / 2, x + w / 2, y + depth / 2)
    if not overlaps(bounds(poly), rect):
        return False
    if any(polygon_contains(poly, a, b) for a, b in product(rect[::2], rect[1::2])):
        return True
    for a, b in zip(poly, poly[1:] + poly[:1]):
        if rect[0] < a[0] < rect[2] and rect[1] < a[1] < rect[3]:
            return True
        for axis in range(2):
            for edge in rect[axis::2]:
                if min(a[axis], b[axis]) < edge < max(a[axis], b[axis]):
                    v = a[1-axis] + (b[1-axis] - a[1-axis]) * (edge - a[axis]) / (b[axis] - a[axis])
                    if rect[1-axis] < v < rect[3-axis]:
                        return True
    return False


def link_points(cam, spec):
    xy = np.asarray(spec["points"])
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0) * (cam.aspect, 1), axis=1))]
    t = distances / (distances[-1] or 1)
    d0, d1 = spec.get("d0", 100), spec.get("d1", 200)
    d = 1 / ((1 - t) / d0 + t / d1)
    return cam.point(*xy.T, d)


def near_metric(cam, spec, behind=None):
    """Box and d of a near spec -> the part's true size in metres, so that its outline in the picture fills
    the box. It runs out of the picture where the box touches the picture edge. `behind` is the deck part on
    the same side: a facade stands at its far end. Worked out as for the left side; the right is its mirror."""
    kind, side = spec.get("kind", "facade"), spec.get("side", "left")
    x0, y0, x1, y1 = spec["box"]
    if side == "right":
        x0, x1 = 1000 - x1, 1000 - x0
    d, k, horizon = spec["d"], 500 / cam.tan_z, cam.horizon

    def across(x, dist, rows=(0, 1000)):
        """Distance left of the view axis that stays left of picture x in all these rows."""
        values = [-float(cam.point(x, y, dist)[0]) for y in rows]
        return min(values) if x > 500 else max(values)

    def height(y, dist):
        return float(cam.point(500, y, dist)[2])

    more, floor = {}, None
    if kind == "railing" and side == "bottom":
        # one low rail: its top no higher than the lowest tenth of the picture, running from the side of the
        # neighbouring deck out of the picture, along the diagonal when the box is taller than wide
        first = max(y0, 900.0, horizon + 30)
        if x1 >= 990 and x0 <= 10:
            start, end = (-30.0, first), (1030.0, first)
        else:
            start, end = (x0, first), (x1 if x1 - x0 < y1 - y0 else 1030.0, max(1030.0, first + 60))
            if (x0 + x1) / 2 > 500:          # the deck is on the right: from there to the left
                start, end = (x1, first), (x0 if x1 - x0 < y1 - y0 else -30.0, end[1])
        drop = float(min((start[1] - horizon) * d / k, cam.height - 1.1))
        ends = [(float(cam.point(px, py, dist)[0]), float(dist))
                for (px, py), dist in ((p, drop * k / max(p[1] - horizon, 1.0)) for p in (start, end))]
        xs, ds = zip(*ends)
        top = cam.height - drop
        floor = max(0.0, top - 1.1)
        cx, w = (min(xs) + max(xs)) / 2, max(1.0, max(xs) - min(xs))
        y_near, y_far = min(ds) - .1, max(ds) + .1
        middle = (y_near + y_far) / 2
        more = dict(extra=dict(under=False, lane=[v for x, dist in ends for v in (x - cx, dist - middle)]))
    elif kind in ("terrace", "market") and side == "bottom":
        drop = float(np.clip((max(y0 - horizon, 40)) * d / k + 1.1, 1.5, cam.height - .1))
        floor = cam.height - drop
        half = max(across(-100 if x0 <= 10 else x0, d), across(100 if x0 <= 10 else x0, d))
        left, right = -half, across(-100, d) if x1 >= 990 else -across(x1, d)
        cx, w = (left + right) / 2, right - left
        y_near, y_far, top = max(1.0, .5 * drop * k / (1050 - horizon)), d, floor + 1.2
    elif kind in ("terrace", "market", "railing"):
        inner_x, edge = min(x1, 430), min(y1, 965)
        # the rail crosses the box's outer edge at picture row `edge` and ends at picture x1
        a = max(30.0, (edge - horizon) * (500 - inner_x) / (500 - max(x0, 0)))
        b = y0 - horizon                      # how far under eye level the top of the box is
        tall = 3.4 if kind == "market" else 1.7
        buildings = b < 60 or kind == "market"
        if not buildings and a > b:
            drop = tall * a / (a - b)         # the heads at the far end touch the top of the box
        else:
            drop = .5 * d
        drop = float(np.clip(drop, 3, 14))
        if kind == "market":                  # the lane should be seen, not looked over
            drop = float(np.clip(.5 * d, 5, 8))
        drop = max(.5, min(drop, cam.height - .1))
        far = float(np.clip(drop * k / a, 8, 150))
        floor = cam.height - drop
        rows = (min(1000, horizon + drop * k / far), min(y1, 1000))
        spill = min(1.2 * inner_x, 430) if kind == "terrace" else inner_x      # a broad deck, past its box
        inner = max(1.0, across(spill, far, rows))
        outer = across(-80, far) if x0 <= 10 else across(x0, far)
        outer = max(outer, inner + 4.0)
        under = y1 >= 990
        y_near = max(1.0, .6 * drop * k / (1050 - horizon)) if under else float(drop * k / max(40, y1 - horizon))
        y_near = min(y_near, far - 4)
        y_far, bd, rise = far, 0.0, 0.0
        if buildings:
            wall = max(inner + 3.5, across(max(x0, 0) + .45 * (inner_x - max(x0, 0)), far, rows))
            seen = max(y_near, wall / cam.tan_x)          # nearest point of the wall that is in the picture
            roof = min(height(y0, seen), height(y0, far))
            outer = max(outer, wall + 3.0)
            if roof - floor > 3.0:
                bd, rise = outer - wall, roof - floor
        w = outer - inner
        cx, top = -(inner + w / 2), floor + max(rise, 1.2)
        # nothing may stand higher than the top of the box: [allowed height over the deck at the middle, per metre]
        sight = None
        if b > 0:
            mid = (y_near + y_far) / 2
            sight = [float(drop - b * mid / k), float(b / k)]
        more = dict(extra=dict(bd=float(bd), under=under, sight=sight))
        if kind == "market":
            far = float(np.clip(max(far, 3.2 * d), 30, 110))
            y_near, y_far = min(y_near, .7 * d), far
            rows = (min(1000, horizon + drop * k / far), min(y1, 1000))
            span = inner_x - max(x0, 0)          # the lane itself spills a little past the box
            edge_far = max(2.0, across(min(max(x0, 0) + 1.3 * span, 440), far, rows))
            edge_near = max(2.0, across(max(x0, 0) + .9 * span, max(d, y_near)))
            edge_near = min(edge_near, edge_far)
            roof = max(floor + 7.0, height(y0, 1.6 * d))
            lane = 5.5
            left = -(edge_far + lane + 4.0)
            right = -min(edge_near - .1 * (edge_far - edge_near), edge_near)
            w, cx, top = right - left, (left + right) / 2, roof
            slope = (edge_far - edge_near) / max(far - max(d, y_near), 1.0)
            first = edge_near - slope * (max(d, y_near) - y_near)      # the rail at the near end
            more = dict(extra=dict(under=under, lane=[float(-first - cx), float(-edge_far - cx), float(lane)]))
    elif kind in ("facade", "corner"):
        depth = float(np.clip(.12 * d, 3.5, 5) if kind == "facade" else np.clip(.22 * d, 5, 9))
        face = float(d)
        if behind is not None and kind == "facade":
            face = float(np.clip(behind["y1"], d, max(d, 2.2 * d)))
        reach = 1.25 if kind == "facade" else 1.0            # balconies and roof edges stick out this far
        edge_x = min(x1, 470)
        rows = (max(y0, 0), min(y1, 1000))
        inner = max(1.0, across(edge_x, face + depth, rows)) + reach
        inner = max(inner, across(edge_x, face, rows) + reach)
        outer = across(-100, face) if x0 <= 10 else across(x0, face)
        w = float(max(3.0, outer - inner))
        cx = -(inner + w / 2)
        y_near, y_far = face, face + depth
        top = max(3.0, min(height(y0 if y0 > 10 else -60, face), height(y0 if y0 > 10 else -60, face + depth)))
        floor = 0.0
        if y1 < 990:
            floor = max(0., height(y1, face))
            if behind is not None:
                floor = min(floor, behind["floor"])
    else:  # branches: a flat spray at distance d
        left = across(-30 if x0 <= 10 else x0, d)
        right = across(1030 if x1 >= 990 else x1, d)
        bottom = height(1030 if y1 >= 990 else y1, d)
        top = height(-30 if y0 <= 10 else y0, d)
        cx, w = -(left + right) / 2, max(1.0, left - right)
        y_near, y_far = d - min(1.5, .15 * d), d + min(1.5, .15 * d)
        more = dict(base=bottom)
    if side == "right":
        cx = -cx
    base = more.get("base", 0.0)
    return dict(kind=kind, side=side, cx=float(cx), y0=float(y_near), y1=float(y_far), base=float(base),
                width=float(w), height=float(max(1.0, top - base)), floor=None if floor is None else float(floor),
                **more.get("extra", {}))


def near_parts(cam, specs):
    """All near parts of a form. Decks first, so that a facade can stand behind the one on its side."""
    decks = {}
    parts = [None] * len(specs)
    for n, spec in enumerate(specs):
        if spec.get("kind") in ("terrace", "market", "railing"):
            parts[n] = near_metric(cam, spec)
            if spec.get("side", "left") != "bottom":
                decks[spec.get("side", "left")] = parts[n]
    return [p or near_metric(cam, s, decks.get(s.get("side", "left"))) for p, s in zip(parts, specs)]


def beyond_decks(cam, points, specs, parts):
    """A walkway that runs over a near deck is that deck: the link begins where the deck ends."""
    for spec, part in zip(specs, parts):
        if part["kind"] not in ("terrace", "market") or part["side"] == "bottom":
            continue
        px, py, _ = cam.project(points[0])
        x0, y0, x1, y1 = spec["box"]
        end = part["y1"]
        if not (x0 - 60 <= px <= x1 + 90 and py >= y0 and points[0][1] < end < points[-1][1]):
            continue
        n = int(np.argmax(points[:, 1] > end))
        a, b = points[n - 1], points[n]
        cut = a + (b - a) * (end - a[1]) / (b[1] - a[1])
        points = np.vstack([cut, points[n:]])
    return points


def clear_signs(specs):
    """Signs' boxes, cut so that two signs at about one distance never write over each other."""
    boxes = [list(s["box"]) for s in specs]
    order = sorted(range(len(boxes)), key=lambda i: -(boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
    for n, i in enumerate(order):
        for j in order[n + 1:]:
            a, b = boxes[i], boxes[j]
            if not overlaps(a, b) or abs(specs[i]["d"] - specs[j]["d"]) > .2 * specs[i]["d"] + 2:
                continue
            above, below = b[1] - a[1], a[3] - b[3]
            if max(above, below) >= .3 * (a[3] - a[1]):       # the larger keeps the longer free end
                if above >= below:
                    a[3] = b[1] - 4
                else:
                    a[1] = b[3] + 4
            else:                                             # else they meet half way
                upper, lower = (a, b) if a[1] + a[3] <= b[1] + b[3] else (b, a)
                middle = (max(a[1], b[1]) + min(a[3], b[3])) / 2
                upper[3], lower[1] = max(upper[1] + 8, middle - 2), min(lower[3] - 8, middle + 2)
    return boxes


def hang_signs(cam, specs, parts, signs):
    """Signs with host near go on the front wall of a facade or corner (else of a deck's building).
    Returns {sign index: (width, height, x, y, z)} and widens parts so their walls carry the signs."""
    placed = {}
    for i, sign in enumerate(signs):
        if sign.get("host", "tower") != "near":
            continue
        x0, y0, x1, y1 = sign["box"]

        def miss(part, spec):
            a, _, b, _ = spec["box"]
            return max(a - (x0 + x1) / 2, (x0 + x1) / 2 - b, 0)

        walls = [(miss(p, s), n) for n, (p, s) in enumerate(zip(parts, specs)) if p["kind"] in ("facade", "corner")]
        if not walls or min(walls)[0] > 120:
            decks = [(miss(p, s), n) for n, (p, s) in enumerate(zip(parts, specs))
                     if p["kind"] in ("terrace", "market") and p["side"] != "bottom"]
            if decks:           # no wall faces us here: a board on a bracket from the building beside the deck
                part = parts[min(decks)[1]]
                d = float(np.clip(sign["d"], part["y0"], part["y1"]))
                a, b = cam.point(x0, y0, d), cam.point(x1, y1, d)
                u0, u1 = float(a[0]) - part["cx"], float(b[0]) - part["cx"]
                part.setdefault("panels", []).append(
                    [u0, u1, float(b[2]), float(a[2]), d - (part["y0"] + part["y1"]) / 2])
            continue
        part = parts[min(walls)[1]]
        face = part["y0"]
        a, b = cam.point(x0, y0, face - .3), cam.point(x1, y1, face - .3)
        width, high = float(b[0] - a[0]), float(a[2] - b[2])
        x, z = float((a[0] + b[0]) / 2), float(b[2])
        lo, hi = part["cx"] - part["width"] / 2, part["cx"] + part["width"] / 2
        lo, hi = min(lo, x - width / 2 - .4), max(hi, x + width / 2 + .4)
        part["cx"], part["width"] = (lo + hi) / 2, hi - lo
        if part["kind"] == "facade":
            part["floor"] = min(part["floor"], max(0., z - .5))
        else:
            part["floor"] = min(part.get("shops", z - 1.0), z - 1.0)
            part["shops"] = part["floor"]
        part["height"] = max(part["height"], z + high + 1.2)
        placed[i] = (width, high, x, float(face - (.75 if part["kind"] == "corner" else .3)), z, min(walls)[1])
    for i, (width, high, x, _, z, n) in placed.items():
        part = parts[n]
        u = x - part["cx"]
        part.setdefault("panels", []).append([u - width / 2, u + width / 2, z, z + high])
    for part in parts:
        if part["kind"] == "corner" and "panels" not in part and part["floor"] is not None:
            part["floor"] = max(0., part["height"] - 9.0)
    return placed


def train_front(cam, spec):
    """The points of a link from its near end, and where the head of its train stands: 60 % along the drawn line."""
    if spec.get("d0", 100) > spec.get("d1", 200):
        spec = dict(spec, points=spec["points"][::-1], d0=spec["d1"], d1=spec["d0"])
    xy = np.asarray(spec["points"], float)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0) * (cam.aspect, 1), axis=1))]
    along /= along[-1] or 1
    d = 1 / (0.4 / spec.get("d0", 100) + 0.6 / spec.get("d1", 200))
    return link_points(cam, spec), cam.point(*(np.interp(0.6, along, xy[:, i]) for i in (0, 1)), d)


def layout(form, seed=0, aspect=ASPECT):
    cam = Cam(form, aspect)
    rng = np.random.default_rng(seed)
    layers = form.get("layers", {})
    near_end, mid_end, far_end = (layers.get(k, v) for k, v in
                                 (("near_end", 120), ("mid_end", 850), ("far_end", 4500)))
    extent = far_end * max(1.35, 1.4 * cam.tan_x)
    g = form.get("ground", {})
    ground_kind = g.get("kind", "street")
    items, blocked, deck_surfaces, streets, sign_requests = [], [], [], [], []

    def layer(d):
        return 0 if d < near_end else 1 if d < mid_end else 2

    def new_seed():
        return int(rng.integers(2**31))

    def add(part, args, xyz=(0, 0, 0), yaw=0, scale=(1, 1, 1), role=None, lod=None):
        item = dict(id=len(items) + 1, part=part, args=args,
                    xyz=tuple(map(float, xyz)), yaw=float(yaw), scale=tuple(map(float, scale)),
                    layer=layer(xyz[1]) if lod is None else lod, role=role or part)
        items.append(item)
        return item

    def ground_polys(name):
        polygons = []
        for polygon in g.get(name, []):
            points = []
            for x, y in polygon:
                p = cam.ground(x, y)
                if p is None or p[1] > far_end:
                    px = cam.point(x, cam.horizon, far_end)[0]
                    p = (px, far_end, 0)
                points.append((float(p[0]), float(p[1])))
            polygons.append(points)
        return polygons

    water, parks = ground_polys("water"), ground_polys("park")
    r, green, b = (int(str(form.get("look", {}).get("sky_low", "#000000"))[i:i + 2], 16) for i in (1, 3, 5))
    bloom = ["purple", "pink"] if b > green * 1.25 and r > green * 0.95 else ["pink"]     # a violet night
    for part in form.get("near", []):
        if part.get("kind") == "branches":
            light, wood = part.get("light", "warm"), part.get("body", "wood")
            bloom = ["white"] if wood == "green" and light not in ("pink", "mixed") else \
                [{"pink": "pink", "warm": "pink", "mixed": "purple", "teal": "purple", "cool": "purple"}.get(light, "white")]
    add("ground", dict(kind=ground_kind, water_polygons=water, park_polygons=parks, bloom=bloom,
                       extent=extent, seed=new_seed()))
    for part in ("sky", "moon", "key_light"):
        add(part, dict(look=form.get("look", {})), lod=2)

    def framed(part, spec, depth_ratio, args):
        box, d = spec["box"], spec["d"]
        w = cam.width_at(box[0], box[2], d)
        zs = cam.point(500, np.array(box[1::2]), d)[:, 2]
        h = max(0.01, zs[0] - zs[1])
        depth = min(w * depth_ratio, d * 0.32)
        xyz, scale = fit_box(cam, CORNERS * (w, depth, h), box, d)
        item = add(part, dict(width=w, height=h, **args, **({"depth": depth} if part != "sign" else {})),
                   xyz, scale=scale)
        blocked.append((np.asarray(box), d))
        return item, depth

    landmark_fronts = []
    for spec in form.get("landmarks", []):
        item, _ = framed("landmark", spec, 0.36, dict(
            kind=spec.get("kind", "tower"), body=spec.get("body", "dark"),
            window=spec.get("window", "warm"), accent=spec.get("accent", "#8ee6ff"),
            lean=spec.get("lean", 0), variant=spec.get("variant", 0),
            seed=new_seed(), lod=layer(spec["d"])))
        depth = item["args"].get("depth", 0)
        landmark_fronts.append((item["xyz"][1] - depth / 2, depth))

    first_link = len(blocked)
    near_specs = form.get("near", [])
    parts = near_parts(cam, near_specs)
    for spec in form.get("links", []):
        points = link_points(cam, spec)
        kind, w = spec.get("kind", "road"), spec.get("width", 8)
        train, piers = spec.get("train", False), spec.get("piers", False)
        if kind in ("road", "footbridge"):
            points = beyond_decks(cam, points, near_specs, parts)
        add("link", dict(kind=kind, points=points.tolist(), width=w, glow=spec.get("glow", "#a9e6ff"),
                         train=train, piers=piers, floor_z=0.0, seed=new_seed()), lod=layer(points[:, 1].min()))
        if train and (kind == "rail" or kind == "tube" and w >= 7):
            path, front = train_front(cam, spec)
            add("train", dict(points=path.tolist(), front=front.tolist(), glow=spec.get("glow", "#a9e6ff"),
                              seed=items[-1]["args"]["seed"]), lod=layer(front[1]))
        rise = w * (1.25 if kind == "arch_bridge" else 0.65 if train or kind == "tube" else 0.15)
        for a, b in zip(points[:-1], points[1:]):
            length = np.linalg.norm(b - a)
            segments = min(32, max(2, int(length / max(8, w * 1.5))))
            slices = np.linspace(a, b, segments + 1)
            for p, q in zip(slices[:-1], slices[1:]):
                xs = (min(p[0], q[0]) - w / 2, max(p[0], q[0]) + w / 2)
                ds = (max(0.5, min(p[1], q[1]) - w / 2), max(p[1], q[1]) + w / 2)
                zs = (min(p[2], q[2]) - w * .16, max(p[2], q[2]) + rise)
                blocked.append((bounds(cam.project(list(product(xs, ds, zs)))), max(p[1], q[1])))
            if kind in ("road", "footbridge", "arch_bridge"):
                deck_surfaces.append((a, b, w))
            if piers:
                for p in np.linspace(a, b, max(2, int(length / 45) + 1)):
                    if p[2] > 0:
                        xyz = footprint(*p[:2], w * .25, w * .25, p[2])
                        blocked.append((bounds(cam.project(xyz)), p[1]))

    link_boxes = range(first_link, len(blocked))
    boxes = clear_signs(form.get("signs", []))
    on_wall = hang_signs(cam, near_specs, parts,
                         [dict(sign, box=box) for sign, box in zip(form.get("signs", []), boxes)])
    for spec, part in zip(near_specs, parts):
        args = dict(kind=part["kind"], side=part["side"], width=part["width"], height=part["height"],
                    depth=part["y1"] - part["y0"], light=spec.get("light", "warm"), body=spec.get("body", "dark"),
                    people=spec.get("people", 0), seed=new_seed())
        if part["floor"] is not None:
            args["floor"] = part["floor"]
        if "panels" in part:
            args["panels"] = part["panels"]
        args.update({k: part[k] for k in ("bd", "under", "sight", "lane") if k in part})
        item = add("near", args, (part["cx"], (part["y0"] + part["y1"]) / 2, part["base"]))
        item["fixed"] = True
        blocked.append((np.asarray(spec["box"]), spec["d"]))

    for i, spec in enumerate(form.get("signs", [])):
        args = dict(text=spec.get("text", ""), direction=spec.get("dir", "vertical"),
                    color=spec.get("color", "#fff0dd"), plate=spec.get("plate", "dark"), seed=new_seed())
        if i in on_wall:
            width, high, x, y, z, _ = on_wall[i]
            item = add("sign", dict(width=width, height=high, **args), (x, y, z))
            item["fixed"] = True
            blocked.append((np.asarray(spec["box"]), spec["d"]))
        else:
            # a sign is never inside or behind the landmark that carries it: it comes out in front of it
            d, centre = spec["d"], ((boxes[i][0] + boxes[i][2]) / 2, (boxes[i][1] + boxes[i][3]) / 2)
            for mark, (front, depth) in zip(form.get("landmarks", []), landmark_fronts):
                x0, y0, x1, y1 = mark["box"]
                if x0 <= centre[0] <= x1 and y0 <= centre[1] <= y1 and front - 1 < d <= front + depth + 10:
                    d = max(3.0, front - max(1.0, .01 * front))
            if d == spec["d"] and boxes[i] == list(spec["box"]):
                item, _ = framed("sign", spec, 0, args)
            else:
                x0, y0, x1, y1 = boxes[i]
                a, b = cam.point(x0, y0, d), cam.point(x1, y1, d)
                item = add("sign", dict(width=float(b[0] - a[0]), height=float(a[2] - b[2]), **args),
                           (float((a[0] + b[0]) / 2), d, float(b[2])))
                item["fixed"] = True
                blocked.append((np.asarray(boxes[i]), d))
        sign_requests.append((dict(spec, box=boxes[i]), item))

    protected = np.asarray([b for b, _ in blocked]).reshape(-1, 4)
    protection_depths = np.asarray([d for _, d in blocked])

    def hides(x, d, w, dep, h, ignore=()):
        front = d - dep / 2
        ahead = np.flatnonzero(protection_depths > front + 1e-5)
        if not len(ahead):
            return False
        full = bounds(cam.project(footprint(x, d, w, dep, h)))
        boxes = protected[ahead]
        hit = (full[0] < boxes[:, 2]) & (full[2] > boxes[:, 0]) & (full[1] < boxes[:, 3]) & (full[3] > boxes[:, 1])
        for i in ahead[hit]:
            if i in ignore:
                continue
            back = min(d + dep / 2, protection_depths[i])
            clipped = footprint(x, (front + back) / 2, w, back - front, h)
            if overlaps(bounds(cam.project(clipped)), protected[i]):
                return True
        return False

    towers, cells, protos = [], {}, {}
    cell_size = 120

    def cell_keys(x, d, w, dep):
        lo, hi = np.floor((np.array([[x - w/2, d - dep/2], [x + w/2, d + dep/2]]) / cell_size)).astype(int)
        return product(range(lo[0], hi[0] + 1), range(lo[1], hi[1] + 1))

    def occupied(x, d, w, dep):
        rect = (x - w/2, d - dep/2, x + w/2, d + dep/2)
        return any(overlaps(rect, old) for key in cell_keys(x, d, w, dep) for old in cells.get(key, ()))

    def prototype(family, body, window, lit, crown, lod, h, neon, across=0):
        """Arguments of a shared tower mesh; never more than MESHES different ones."""
        floors = (8, 16, 30, 48)[int(np.searchsorted((38, 80, 140), h))]
        key = (family, body, window, round(lit, 1), crown, lod, floors, neon, across)
        if key not in protos and len(protos) >= MESHES and not across:
            key = min((k for k in protos if not k[8]), key=lambda k: (k[5] != lod, k[0] != family, k[1] != body, k[2] != window,
                                             abs(k[6] - floors), k[7] != neon, k[4] != crown,
                                             abs(k[3] - lit)))
        dressed = [k for k in protos if k[8]]
        if across and key not in protos and len(dressed) >= 8:      # eight close-up meshes at most
            key = min(dressed, key=lambda k: (abs(k[8] - across), abs(k[6] - floors)))
        if key not in protos:
            width, depth = (22, 20) if family == "spire" or lod != 1 else (30, 26)
            if across:                              # seen from near: built at its own size
                width, depth = abs(across), max(8, min(abs(across), 20))
            protos[key] = dict(family=family, floors=key[6], width=width, depth=depth, body=body,
                               window=window, lit=key[3], crown=crown, taper=None, twist=None,
                               setbacks=None, seed=seed * 61 + len(protos), lod=lod, neon=neon, dress="host" if across < 0 else across > 0)
        return dict(protos[key])

    def tower(x, d, w, dep, h, style, lod, role="tower", crown="auto", neon=False):
        across = 0
        if role == "sign_host" and d < 450 or d < 200 and style[0] in ("slab", "block"):
            across = int(np.clip(round(w/6)*6, 6, 30)) * (-1 if role == "sign_host" else 1)   # < 0: a sign host
        args = prototype(*style, crown, lod, h, neon, across)
        scale = (w/args["width"], dep/args["depth"], h/(args["floors"]*3.4))
        item = add("tower", args, (x, d, 0), scale=scale, role=role, lod=lod)
        rect = (x - w/2, d - dep/2, x + w/2, d + dep/2)
        for key in cell_keys(x, d, w, dep):
            cells.setdefault(key, []).append(rect)
        towers.append((item, x, d, w, dep, h))
        return item

    covered = [np.zeros((30, 30), bool) for _ in protected]

    def admit(x, d, w, dep, h):
        """Take a tower only if every protected box behind it stays 90 % visible."""
        front, news = d - dep/2, []
        for k in np.flatnonzero(protection_depths > front + 1e-5):
            back = min(d + dep/2, protection_depths[k])
            box = bounds(cam.project(footprint(x, (front + back)/2, w, back - front, h)))
            old = protected[k]
            if not overlaps(box, old):
                continue
            u = old[0] + (old[2] - old[0])*(np.arange(30) + .5)/30
            v = old[1] + (old[3] - old[1])*(np.arange(30) + .5)/30
            mask = covered[k] | (((v > box[1]) & (v < box[3]))[:, None] & ((u > box[0]) & (u < box[2])))
            if mask.mean() > .09:
                return False
            news.append((k, mask))
        for k, mask in news:
            covered[k] = mask
        return True

    first_sign = len(blocked) - len(sign_requests)

    def host_sign(i, spec, item):
        """A dark tower behind the sign, its front just behind the plate and its roof above it."""
        host = spec.get("host", "tower")
        x, d, z = item["xyz"]
        w = item["args"]["width"] * item["scale"][0]
        h = item["args"]["height"] * item["scale"][2]
        if host == "tower" and any(
            0 <= td - dep/2 - d <= max(1, w*.12) and abs(tx-x) + w/2 <= tw/2 and th >= z+h
            for _, tx, td, tw, dep, th in towers
        ):
            return
        x0, y0, x1, y1 = spec["box"]
        if host == "tower" and any(
            m["box"][0] <= (x0+x1)/2 <= m["box"][2] and m["box"][1] <= (y0+y1)/2 <= m["box"][3]
            and 0 <= m["d"] - d <= max(60, d*.3) for m in form.get("landmarks", [])
        ):
            return                                          # a landmark carries it
        # as wide as 1.3 of the widest sign it carries (those hung under this one count too)
        stacked = [s for s in form.get("signs", []) if s.get("host", "tower") != "near"
                   and s["box"][0] < x1 and s["box"][2] > x0 and abs(s["d"] - d) < 8]
        wide = 1.3 * max([w] + [cam.width_at(s["box"][0], s["box"][2], d) for s in stacked])
        # a tower that reaches the ground may have to stand in front of a bridge; only if nothing else will do
        for strict, width, gap in product((True, False), (wide, max(w*1.08, wide*.8)),
                                          (.25, 1.25, 6, 15, 30, 60, 110, 200)):
            dep = max(6, min(width, 20))
            front = d + gap
            td = front + dep/2
            hx = cam.point((x0+x1)/2, (y0+y1)/2, front)[0]
            above = cam.point(500, max(0, y0 - max(12, (y1-y0)*.1)), front)[2]
            width *= front/d
            for roof in (max(above, (z+h)*1.05), (z+h)*1.02):
                if (not occupied(hx, td, width, dep)
                        and not hides(hx, td, width, dep, roof, {first_sign + i, *link_boxes})
                        and (not strict or admit(hx, td, width, dep, roof))):
                    tower(hx, td, width, dep, roof, ("slab", "dark", "cool", .25), layer(td),
                          "sign_host", "flat")
                    return

    for i, (spec, item) in enumerate(sign_requests):
        if spec.get("host", "tower") in ("own", "tower"):
            host_sign(i, spec, item)

    excluded = water + parks
    districts = form.get("districts", [{}])

    words = []
    for k in range(22):
        text = WORDS[int(rng.integers(len(WORDS)))]
        latin = all(ord(c) < 0x2000 for c in text)
        vertical = not latin and rng.random() < .65
        size = float(rng.choice((2.4, 3.2, 4.4, 6.5), p=(.3, .35, .25, .1)))
        width, height = ((size, size*len(text)*1.15) if vertical else
                         (size*max(2.2, len(text)*(.7 if latin else 1.1)), size*1.35))
        words.append(dict(text=text, width=width, height=height,
                          direction="vertical" if vertical else "horizontal",
                          color=SIGN_COLOURS[k % len(SIGN_COLOURS)],
                          plate=("dark", "dark", "none", "red", "blue")[int(rng.integers(5))], seed=k))

    def covers(x, d, w, dep, z, h):
        """Whether a small thing at height z would be drawn over something protected behind it."""
        box = bounds(cam.project(footprint(x, d, w, dep, h) + (0, 0, z)))
        return any(depth > d and overlaps(box, old) for old, depth in zip(protected, protection_depths))

    def shop_fronts(x, d, w, dep, h, neon):
        """Word signs of many sizes on the front and on the side that faces the canyon."""
        inner = -1 if x > 0 else 1
        for _ in range(int(rng.binomial(8, min(1, .25 + neon*.6)))):
            args = words[int(rng.integers(len(words)))]
            sw, sh = args["width"], args["height"]
            top = min(h*.85, 75) - sh
            if top < 4:
                continue
            z = 4 + (top - 4) * rng.random()**1.1
            if rng.random() < .6 and sw < w*.8:
                pos, yaw, size = (x + rng.uniform(-.5, .5)*(w - sw), d - dep/2 - .5, z), 0, (sw, .6)
            elif sw < dep*.8:
                pos = (x + inner*(w/2 + .5), d + rng.uniform(-.5, .5)*(dep - sw), z)
                yaw, size = inner*np.pi/2, (.6, sw)
            else:
                continue
            if not covers(pos[0], pos[1], *size, z, sh):
                add("sign", args, pos, yaw, role="street_sign", lod=layer(d))

    weights = [spec.get("density", .75) for spec in districts]
    taken, plots = set(), []
    for spec, density in zip(districts, weights):
        if density == 0:
            continue
        x0, x1 = spec.get("x", [0, 1000])
        d0, d1 = spec.get("d", [near_end, far_end])
        top, bottom = spec.get("tops", [125, 620])
        x_slope = cam.point(np.array([x0, x1]), cam.horizon, 1)[:, 0]
        body, window, lit = spec.get("body", "dark"), spec.get("window", "mixed"), spec.get("lit", .45)
        families = (spec.get("family", "slab"), spec.get("family2", "spire"))
        for band, (near, far, pitch, row) in enumerate(BANDS):
            for j in range(int(max(d0, near) // row), int(np.ceil(min(d1, far) / row))):
                reach = max(abs(x_slope)) * (j + 1) * row
                for i in range(int(-reach // pitch) - 1, int(reach // pitch) + 1):
                    if (band, i, j) in taken or rng.random() > .7 + .3*density:
                        continue
                    w = min(rng.uniform(*((25, 45), (20, 36), (22, 44))[band]), pitch - 12)
                    dep = min(rng.uniform(22, 40), row - 14)
                    dep = min(dep, (d1 - d0)*.8)
                    family = families[int(rng.random() > .65)]
                    if band and rng.random() < .32:
                        family, w = "spire", w*.5
                    d = (j + .5)*row + rng.uniform(-.5, .5)*max(0, row - dep - 10)
                    d = min(max(d, d0 + dep/2), d1 - dep/2)
                    x = (i + .5)*pitch + rng.uniform(-.5, .5)*max(0, pitch - w - 12)
                    if not (near - row/2 <= d < far + row/2) or abs(d - (j + .5)*row) > row*.6:
                        continue
                    ds = np.array([d - dep/2, d + dep/2])
                    left, right = (x_slope[0]*ds).max() + .01, (x_slope[1]*ds).min() - .01
                    w = min(w, right - left)
                    if w < 11 or abs(min(max(x, left + w/2), right - w/2) - x) > pitch*.45:
                        continue
                    x = min(max(x, left + w/2), right - w/2)
                    if abs(x) < 9 + w/2 and d < 90:
                        continue
                    low = max(5, cam.point(500, bottom, ds)[:, 2].max())
                    high = cam.point(500, top, ds)[:, 2].min()
                    low = max(low, min(16, high*.6))                # no squashed sheds
                    if high < low:
                        continue
                    peak = rng.random() < (.05, .12, .16)[band]
                    h = high - (high - low)*rng.uniform(0, .08) if peak else low + (high - low)*rng.beta(*((1.5, 1.7), (1.3, 2.2), (1.1, 3.0))[band])
                    # slimmer and lower where something protected stands behind the plot
                    # no pancakes: what cannot stand at a fair height is left to the infill
                    fair = max(low, min(30, high))
                    h = max(h, fair)
                    mid = max(fair, (h + fair)/2)
                    for width, height in ((w, h), (.68*w, h), (w, mid), (.68*w, fair), (.4*w, fair)):
                        if (occupied(x, d, width + 6, dep + 6)
                                or any(polygon_blocks(p, x, d, width, dep) for p in excluded)
                                or hides(x, d, width, dep, height)):
                            continue
                        crown = "auto"
                        if family in ("slab", "block", "glass") and height < cam.height*1.1 and band < 2:
                            crown = ("flat", "garden", "helipad", "flat")[int(rng.integers(4))]
                        lod = layer(d)
                        tower(x, d, width, dep, height, (family, body, window, lit), lod, crown=crown,
                              neon=bool(rng.random() < spec.get("neon", 0) - .35))
                        taken.add((band, i, j))
                        streets.append((x - np.sign(x or 1) * (width/2 + 3), d, 0.0))
                        if band == 0:
                            plots.append((i, j, x, d, width, dep, height))
                            shop_fronts(x, d, width, dep, height, spec.get("neon", 0))
                        break

    # infill: mid-rise blocks wherever the view is still open, districts or not
    keep_clear = [(p["cx"] - p["width"]/2 - 3, p["y0"] - 3, p["cx"] + p["width"]/2 + 3, p["y1"] + 3)
                  for p in parts if p["kind"] != "branches"]
    decks = []
    for spec in form.get("links", []):
        points, half = link_points(cam, spec), spec.get("width", 8)/2 + 2
        for p, q in zip(points[:-1], points[1:]):
            for s in np.linspace(0, 1, max(2, int(np.linalg.norm(q - p)/6))):
                decks.append((*(p + (q - p)*s), half))
    decks = np.asarray(decks).reshape(-1, 4)

    def fits(x, d, w, dep, h):
        rect = (x - w/2, d - dep/2, x + w/2, d + dep/2)
        if any(overlaps(rect, k) for k in keep_clear) or (abs(x) < 8 + w/2 and d < 90):
            return False
        near_deck = ((decks[:, 0] > rect[0] - decks[:, 3]) & (decks[:, 0] < rect[2] + decks[:, 3])
                     & (decks[:, 1] > rect[1] - decks[:, 3]) & (decks[:, 1] < rect[3] + decks[:, 3])
                     & (decks[:, 2] - 4 < h))
        return not (near_deck.any() or occupied(x, d, w + 5, dep + 5)
                    or any(polygon_blocks(p, x, d, w, dep) for p in excluded))

    def clear_of_streets(c, size, pitch):
        """Move and shrink [c - size/2, c + size/2] into one block between two streets."""
        low = np.floor(c/pitch)*pitch + STREET
        high = low + pitch - 2*STREET
        size = min(size, high - low)
        return min(max(c, low + size/2), high - size/2), size

    def style_at(x, d):
        px = cam.project((x, d, cam.height))[0]
        for spec in districts:
            x0, x1 = spec.get("x", [0, 1000])
            d0, d1 = spec.get("d", [near_end, far_end])
            if x0 <= px <= x1 and d0 <= d <= d1:
                return spec
        return {}

    if any(weights) and (ground_kind != "water" or water):
        spots = [(x, d) for d in np.arange(50., min(900, far_end), 17)
                 for x in np.arange(-d*cam.tan_x*1.2 - 40, d*cam.tan_x*1.2 + 40, 17)]
        rng.shuffle(spots)
        for x, d in spots:
            x, d = x + rng.uniform(-6, 6), d + rng.uniform(-6, 6)
            x, w = clear_of_streets(x, rng.uniform(17, 30), CANYON)
            d, dep = clear_of_streets(d, rng.uniform(17, 28), BANDS[0][3])
            spec = style_at(x, d)
            floors = 8 + 17*rng.beta(1.5, 1.6)
            h = floors*3.6
            if spec:
                h = min(h, max(20, cam.point(500, spec.get("tops", [125, 620])[0], d)[2]))
            for width, depth, height in ((w, dep, h), (w*.62, dep*.8, h), (w, dep, max(26, h*.7)),
                                         (w*.62, dep*.8, max(24, h*.5)), (max(10, w*.45), dep*.7, 22)):
                if width < 10 or not fits(x, d, width, depth, height) or not admit(x, d, width, depth, height):
                    continue
                family = ("block", "slab", "block", "stepped", "deco", "podium")[int(rng.integers(6))]
                style = (family, spec.get("body", "dark"), spec.get("window", "mixed"), min(.9, spec.get("lit", .4) + .3))
                crown = ("flat", "garden", "helipad", "flat", "flat")[int(rng.integers(5))]
                if family in ("deco", "stepped"):
                    crown = "auto"
                tower(x, d, width, depth, height, style, layer(d), "infill", crown,
                      bool(rng.random() < spec.get("neon", 0) - .35))
                streets.append((float(np.round(x/CANYON)*CANYON), float(d), 0.0))
                if rng.random() < .5:
                    shop_fronts(x, d, width, depth, height, spec.get("neon", .3))
                break

    if plots:
        # footbridges across the canyons
        row_of = {(p[0], p[1]): p for p in plots}
        pairs = [(a, row_of[a[0] + 1, a[1]]) for a in plots if (a[0] + 1, a[1]) in row_of]
        rng.shuffle(pairs)
        built = 0
        for a, b in pairs:
            z = float(min(a[6], b[6]) * rng.uniform(.2, .7))
            p = [float(a[2] + a[4]/2 - 1), float(a[3]), z]
            q = [float(b[2] - b[4]/2 + 1), float(b[3]), z]
            if built >= 16 or z < 8 or covers((p[0] + q[0])/2, (p[1] + q[1])/2, q[0] - p[0],
                                               abs(q[1] - p[1]) + 5, z - 1, 5):
                continue
            add("link", dict(kind="footbridge", points=[p, q], width=4.5,
                             glow=("#ffc27a", "#9fe4ff", "#ffc27a")[built % 3], train=False,
                             piers=False, floor_z=0.0, seed=seed + built), role="bridge", lod=layer(a[3]))
            built += 1

    if any(weights):
        for d in np.arange(-190., min(far_end, 2000), 60):
            spread = max(245, d * (cam.tan_x + .83) + 110)
            step = CANYON if d < 700 else 84
            for k in range(int(-spread // step), int(spread // step) + 1):
                x = (k + .5) * step
                if d >= 0 and abs(x) < max(29, d * cam.tan_x * .62):
                    continue
                if abs(x) < 18 and d > -60:
                    continue
                px, pd = x + rng.uniform(-6, 6), d + rng.uniform(-8, 8)
                w = min(rng.uniform(24, 42), step - 12)
                dep = rng.uniform(22, 36)
                h = rng.uniform(30, 200) * (1 + max(pd, 0)/1050)
                if occupied(px, pd, w + 6, dep + 6) or any(polygon_blocks(p, px, pd, w, dep) for p in excluded):
                    continue
                family = ("block", "slab", "block", "glass")[int(rng.integers(4))]
                if -60 < pd < 200 and abs(px) - w/2 < 34:      # the flight needs room to pass and turn
                    continue
                for height in (h, h*.70, h*.43):
                    if pd <= dep/2 or not hides(px, pd, w, dep, height):
                        tower(px, pd, w, dep, height, (family, "dark", "mixed", .4),
                              1 if pd < mid_end else 2, "extension")
                        break

    def scatter_polygon(polygons, i):
        p = polygons[i % len(polygons)]
        lo = np.min(p, axis=0)
        hi = np.max(p, axis=0)
        for _ in range(100):
            xy = rng.uniform(lo, hi)
            if polygon_contains(p, *xy):
                return (*xy, 0.0)
        return None

    def boat_spot(taken):
        """On the water, not right in front of the camera, apart from the other boats; heading along it."""
        least = max(70.0, 6 * cam.height ** .5 + cam.height)
        best, score = None, -1e9
        for _ in range(40):
            if water:
                p = water[int(rng.integers(len(water)))]
                xy = rng.uniform(np.min(p, axis=0), np.max(p, axis=0))
                seen = xy * cam.height / (cam.height + 1.2)      # where the picture's polygon shows it
                if not (polygon_contains(p, *xy) and polygon_contains(p, *seen)):
                    continue
                centred = np.asarray(p) - np.mean(p, axis=0)
                axis = np.linalg.eigh(centred.T @ centred)[1][:, -1]
            else:
                q = cam.ground(rng.uniform(30, 970), rng.uniform(min(1000, max(0, cam.horizon + 10)), 1000))
                if q is None:
                    continue
                p, xy, axis = None, q[:2], np.array([1.0, 0.0])
            px, py, _ = cam.project((*xy, -1.2))
            apart = min((np.hypot(*(xy - t)) for t in taken), default=1e9)
            value = min(xy[1] - least, 0) * 10 + min(apart - 45, 0) * 3 - max(xy[1] - 700, 0) \
                - (1e4 if not (0 < px < 1000 and 0 < py < 1000) else 0) + rng.uniform(0, 60)
            if value > score:
                best, score = (xy, axis), value
        if best is None:
            return None, 0.0
        xy, axis = best
        axis = axis * (1 if rng.random() < .5 else -1)
        taken.append(xy)
        return np.array([*xy, -1.2]), float(np.arctan2(axis[0], -axis[1]) + rng.uniform(-.12, .12))

    look = form.get("look", {})
    # what a thing in the sky must not be drawn over: landmarks, signs, near parts and the moon
    taken_sky = [m["box"] for key in ("landmarks", "signs", "near") for m in form.get(key, [])]
    if look.get("moon"):
        mx, my = look["moon"]
        taken_sky.append([mx - 35, my - 60, mx + 35, my + 60])

    def free_sky(half_w, half_h, low, high_up=False):
        """A picture point whose box of that half size overlaps nothing above; None if the sky is full.
        high_up takes the highest of several, where no tower reaches."""
        x = rng.uniform(half_w + 5, 995 - half_w, 200)
        y = rng.uniform(half_h + 10, max(half_h + 20, low), 200)
        free = [(float(px), float(py)) for px, py in zip(x, y)
                if not any(px + half_w > x0 and px - half_w < x1 and py + half_h > y0 and py - half_h < y1
                           for x0, y0, x1, y1 in taken_sky)]
        if not free:
            return None
        return min(free[:12], key=lambda p: p[1]) if high_up else free[0]

    life = form.get("life", {})
    def in_near_frame(xyz):
        """Loose figures and bushes this close would stand in front of the near frame."""
        px, py, depth = cam.project(xyz)
        return depth < 25 or any(
            n["box"][0] <= px <= n["box"][2] and n["box"][1] <= py <= n["box"][3] + 100
            and depth < 2.5 * n["d"] + 10 for n in near_specs if n.get("kind") != "branches")

    boats = []
    for part, count in (("person", life.get("people", 0)), ("tree", life.get("trees", 0)),
                        ("plant", round(life.get("plants", 0)*180)), ("flyer", life.get("flyers", 0)),
                        ("boat", life.get("boats", 0)), ("airship", life.get("airships", 0))):
        for i in range(count):
            heading, grow = None, 1.0
            if part == "flyer":
                d = rng.uniform(near_end, max(near_end, mid_end))
                grow = float(np.clip(d / 130, 1.2, 3.2))
                # a car is about 5.5 m long: its size in the picture, in thousandths of the width
                half = 5.5 * grow * 1.2 / (2 * d * cam.tan_x) * 500
                spot = free_sky(half + 4, half + 4, min(610, cam.horizon + 40))
                if spot is None:
                    continue
                xyz = cam.point(*spot, d)
                heading = rng.choice((-1, 1)) * np.pi / 2 + rng.uniform(-.5, .5)
            elif part == "airship":
                # broadside, small and far: 60 to 100 thousandths of the picture long, in free sky
                length = random.Random((seed + i % 4) % 2**31).uniform(40, 75)   # as life.airship draws it
                wide = rng.uniform(60, 100)
                spot = None
                for wide in (wide, wide * .7, 36):
                    spot = free_sky(wide / 2 + 8, wide * .3 + 8, min(cam.horizon - 60, 450), high_up=True)
                    if spot:
                        break
                if spot is None:
                    continue
                d = length / (wide / 1000 * 2 * cam.tan_x)
                grow = 1.0
                xyz = cam.point(spot[0], spot[1] + wide * .25, d)
                heading = rng.choice((-1, 1)) * np.pi / 2 + rng.uniform(-.2, .2)
                taken_sky.append([spot[0] - wide / 2, spot[1] - wide * .3, spot[0] + wide / 2, spot[1] + wide * .3])
            elif part == "boat":
                if not water and ground_kind != "water":
                    continue
                xyz, heading = boat_spot(boats)
                if xyz is None:
                    continue
            elif part in ("person", "plant") and deck_surfaces and i % 4 != 3:
                a, b, w = deck_surfaces[i % len(deck_surfaces)]
                xyz = a + (b-a)*rng.uniform(.05, .95)
                cross = np.array([a[1]-b[1], b[0]-a[0], 0])
                xyz += cross / max(1, np.linalg.norm(cross)) * w * rng.uniform(-.36, .36)
            elif parks and part in ("tree", "plant"):
                xyz = scatter_polygon(parks, i)
            elif streets:
                xyz = streets[int(rng.integers(len(streets)))]
            else:
                xyz = cam.ground(rng.uniform(30, 970), rng.uniform(min(1000, max(0, cam.horizon + 10)), 1000))
            if part in ("person", "plant", "tree") and xyz is not None and in_near_frame(xyz):
                continue
            if part in ("person", "plant", "tree", "boat") and xyz is not None \
                    and np.hypot(xyz[0], xyz[1]) < 25 and 100 < cam.project(xyz)[0] < 900:
                continue                                  # nothing right before the camera
            if xyz is not None and np.isfinite(xyz).all() and xyz[2] >= (-2 if part == "boat" else 0):
                size = 1.0 if part == "airship" else rng.uniform(*((.95, 1.05) if part == "person" else (.82, 1.21))) * grow
                lod = layer(xyz[1])
                args = dict(seed=(seed + i % 4) % 2**31, lod=lod)
                if part == "tree":
                    args["color"] = ("green", "green", "green", "green", bloom[0])[i % 5]
                yaw = rng.uniform(-np.pi, np.pi) if heading is None else heading
                add(part, args, xyz, yaw, (size, size, size), lod=lod)
    return items
