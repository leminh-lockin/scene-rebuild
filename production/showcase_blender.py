"""Blender side of ``production.showcase``. The source .blend is never saved over."""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from collections import deque
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from production import orbit, render, render_blender as rb  # noqa: E402

STEP, EYE = 0.1, 1.6
INPUT = {"name": "input", "kind": "input", "cam_to_world": None}
SKY = re.compile(r"\bsky\b|stratus|cloud", re.I)
LAMP = re.compile(r"lamp|pendant|bulb|glow|sconce|lantern|candle|diffuser", re.I)


JOURNAL = None   # records survive a run that dies before showcase.json is written


def show(file, **record):
    line = json.dumps({"file": file, **record})
    print("SHOW " + line, flush=True)
    if JOURNAL:
        with JOURNAL.open("a") as out:
            out.write(line + "\n")


def depsgraph():
    bpy.context.view_layer.update()
    return bpy.context.evaluated_depsgraph_get()


def median_depth(cam):
    """Median forward depth of this scene's own geometry, in this scene's own units."""
    sc, dg = bpy.context.scene, depsgraph()
    tr, br, bl, tl = cam.data.view_frame(scene=sc)
    m = cam.matrix_world
    forward = -(m.to_3x3() @ Vector((0, 0, 1))).normalized()
    depths = []
    for u in (np.arange(32) + .5) / 32:
        for v in (np.arange(24) + .5) / 24:
            local = tl.lerp(tr, u).lerp(bl.lerp(br, u), v)
            ray = (m.to_3x3() @ local).normalized()
            hit = sc.ray_cast(dg, m.translation, ray)
            if hit[0]:
                depths.append((hit[1] - m.translation).dot(forward))
    return float(np.median(depths)) if depths else 3.0


def spread(cells, start, diagonal=False):
    """Breadth-first walk over grid cells: {reached cell: previous cell}."""
    steps = ((1, 0), (-1, 0), (0, 1), (0, -1)) + (((1, 1), (-1, -1), (1, -1), (-1, 1)) if diagonal else ())
    came, todo = {start: None}, deque([start])
    while todo:
        i, j = todo.popleft()
        for n in ((i + a, j + b) for a, b in steps):
            if n in cells and n not in came:
                came[n] = (i, j)
                todo.append(n)
    return came


def floor_map():
    """Cells of open floor (largest connected region), found by casting down from above furniture."""
    sc, dg = bpy.context.scene, depsgraph()
    pts = np.array([o.matrix_world @ Vector(c) for o in sc.objects if o.type == "MESH" and o.visible_get()
                    for c in o.bound_box])
    lo, hi = np.maximum(pts.min(0)[:2], -30), np.minimum(pts.max(0)[:2], 30)
    free, down = set(), Vector((0, 0, -1))
    for i, j in np.ndindex(*((hi - lo) / STEP).astype(int)):
        hit, loc, normal, *_ = sc.ray_cast(dg, Vector((*xy((i, j), lo), 1.9)), down)
        if hit and abs(loc.z) < .06 and normal.z > .5:   # facing down would mean the ray began inside a wall
            free.add((i, j))
    best, seen = set(), set()
    for cell in sorted(free):
        if cell not in seen:
            part = set(spread(free, cell))
            seen |= part
            best = max(best, part, key=len)
    if not best:
        raise RuntimeError("no open floor found (floor must be at z=0)")
    return best, lo


def clear_cells(free, radius):
    r = int(round(radius / STEP))
    around = [(a, b) for a in range(-r, r + 1) for b in range(-r, r + 1) if a * a + b * b <= r * r]
    return {(i, j) for i, j in free if all((i + a, j + b) in free for a, b in around)}


def xy(cell, lo):
    return np.array([lo[0] + (cell[0] + .5) * STEP, lo[1] + (cell[1] + .5) * STEP])


def group(root):
    return [root, *root.children_recursive]


def bounds(objects, frame=None):
    inv = frame.inverted() if frame else Matrix()
    pts = np.array([inv @ o.matrix_world @ Vector(c) for o in objects if o.type == "MESH" for c in o.bound_box])
    return (pts.min(0), pts.max(0)) if len(pts) else None


def furniture():
    """Free-standing floor furniture, largest footprint first."""
    out = []
    for o in bpy.context.scene.objects:
        if o.get("sr_kind") != "furniture" or "sr_id" not in o or re.search("curtain|blind", o["sr_id"]):
            continue
        b = bounds(group(o))
        if b and b[0][2] < .15:
            out.append((-float(np.prod((b[1] - b[0])[:2])), o["sr_id"], o))
    return [o for *_, o in sorted(out, key=lambda t: t[:2])]


def interest(free, lo):
    spots = [(sum(bounds(group(o))) / 2)[:2] for o in furniture()]
    centre = np.mean(spots if spots else [xy(c, lo) for c in free], axis=0)
    return np.array([*centre, .9])


def wide_views(free, lo):
    """Two opposite corners whose views are the most enclosed by geometry, then the farthest apart."""
    sc, dg = bpy.context.scene, depsgraph()
    cells = sorted(clear_cells(free, .45) or free)
    target = interest(free, lo)
    centre = np.mean([xy(c, lo) for c in cells], axis=0)

    def rate(cell):
        eye = np.array([*xy(cell, lo), EYE])
        pose = orbit.look_at(eye, target)
        hits = []
        for u in np.linspace(-.75, .75, 9):   # the 24 mm frustum
            for v in np.linspace(-.45, .45, 5):
                ray = Vector(pose[:3, :3] @ np.array([u, v, 1.0])).normalized()
                hit, loc, *_ = sc.ray_cast(dg, Vector(eye), ray)
                hits.append((loc - Vector(eye)).length if hit else None)
        inside = sum(h is not None for h in hits) / len(hits)
        blocked = sum(h is not None and h < 1.3 for h in hits) / len(hits)
        return inside - 2 * blocked, pose

    def corner(direction):
        ranked = sorted(cells, key=lambda c: -float((xy(c, lo) - centre) @ direction))
        pool = ranked[:max(1, len(ranked) // 12):max(1, len(ranked) // 150)]
        return max(((*rate(c), c) for c in pool), key=lambda t: t[0])

    pairs = []
    for d in (np.array([1, 1]), np.array([1, -1])):
        a, b = corner(d), corner(-d)
        pairs.append((a[0] + b[0] + .05 * float(np.linalg.norm(xy(a[2], lo) - xy(b[2], lo))), a, b))
    _, a, b = max(pairs, key=lambda t: t[0])
    return [a, b]


def auto_walk():
    """Shortest path over open floor between the two wide corners, looking at the furniture."""
    free, lo = floor_map()
    ends = [v[2] for v in wide_views(free, lo)]
    for radius in (.4, .2, 0):
        came = spread(clear_cells(free, radius) | set(ends), ends[0], diagonal=True)
        if ends[1] in came:
            break
    path = [ends[1] if ends[1] in came else max(came, key=lambda c: math.dist(c, ends[0]))]
    while came[path[-1]]:
        path.append(came[path[-1]])
    path = path[::-1]
    picks = np.linspace(0, len(path) - 1, max(2, len(path) // 10)).astype(int)
    target, keys = interest(free, lo), []
    for i in picks:
        p = xy(path[i], lo)
        d = target - np.array([*p, EYE])
        keys.append([*p, EYE, math.degrees(math.atan2(d[1], d[0])),
                     max(-25, math.degrees(math.atan2(d[2], max(1.5, math.hypot(*d[:2])))))])
    keys = np.array(keys, float)
    keys[:, 3] = orbit._unwrap_deg(keys[:, 3])
    for _ in range(3):   # soften the zig-zag of grid paths, keeping the ends
        keys[1:-1] = (keys[:-2] + 2 * keys[1:-1] + keys[2:]) / 4
    return keys.tolist()


def evening():
    sc = bpy.context.scene
    bg = [n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND"] if sc.world and sc.world.node_tree else []
    for node in bg:
        for name, value in (("Color", (.09, .17, .45, 1)), ("Strength", node.inputs["Strength"].default_value * .25)):
            for link in list(node.inputs[name].links):
                sc.world.node_tree.links.remove(link)
            node.inputs[name].default_value = value
    lamps = 0
    for o in [o for o in sc.objects if o.type == "LIGHT"]:
        light = o.data = o.data.copy()
        # a hidden warm area light without a lamp name is fill, not a lamp somebody could switch on
        fill = light.type == "AREA" and not o.visible_camera and not o.visible_glossy
        if light.type != "SUN" and (LAMP.search(o.name) or (not fill and light.color[0] > light.color[2] * 1.15)):
            light.color, light.energy = (1, .58, .27), max(light.energy * 12, 160)
            lamps += 1
        else:
            light.color, light.energy = (.3, .45, 1), light.energy * .06
    for mat in bpy.data.materials:
        for node in mat.node_tree.nodes if mat.node_tree and LAMP.search(mat.name) else []:
            if node.type == "BSDF_PRINCIPLED" and node.inputs["Emission Strength"].default_value > 0:
                node.inputs["Emission Color"].default_value = (1, .6, .3, 1)
                node.inputs["Emission Strength"].default_value *= 12
    for mat in bpy.data.materials:   # a sky built as a dome glows by itself
        for node in mat.node_tree.nodes if mat.node_tree and SKY.search(mat.name) else []:
            if node.type == "BSDF_PRINCIPLED" and node.inputs["Emission Strength"].default_value > 0:
                for link in list(node.inputs["Emission Color"].links):
                    mat.node_tree.links.remove(link)
                node.inputs["Emission Color"].default_value = (.09, .17, .45, 1)
                node.inputs["Emission Strength"].default_value *= .3
    for lantern in [o for o in sc.objects if o.type == "EMPTY" and o.name.startswith("Lantern")] if not lamps else []:
        lo, hi = bounds(group(lantern))   # modelled street lamps carry no light of their own by day
        lamp = bpy.data.lights.new("Evening lantern", "POINT")
        lamp.color, lamp.energy, lamp.shadow_soft_size = (1, .58, .27), 170, .12
        ob = bpy.data.objects.new("Evening lantern", lamp)
        sc.collection.objects.link(ob)
        ob.location = ((lo[0] + hi[0]) / 2 - .1, (lo[1] + hi[1]) / 2, lo[2] - .15)
        lamps += 1
    if not lamps:   # a room without any lamp still needs an evening light
        free, lo = floor_map()
        lamp = bpy.data.lights.new("Evening lamp", "POINT")
        lamp.color, lamp.energy, lamp.shadow_soft_size = (1, .58, .27), 160, .15
        ob = bpy.data.objects.new("Evening lamp", lamp)
        sc.collection.objects.link(ob)
        ob.location = (*interest(free, lo)[:2], 2.2)


def arrange(layout):
    """A layout made by hand: {root name: [x, y, turn_deg]}. Things resting on a piece go along."""
    sc, moved = bpy.context.scene, []
    small = [o for o in sc.objects if o.get("sr_kind") in ("prop", "plant") and "sr_id" in o and o.name not in layout]
    plans = []
    for name, (x, y, turn) in layout.items():
        piece = sc.objects[name]
        own = group(piece)   # attached things follow by themselves
        lo, hi = bounds(own)
        riders = [o for o in small if o not in own and (bb := bounds(group(o))) and .05 < bb[0][2] < hi[2] + .1 and name != "rug"
                  and all(lo[k] < (bb[0][k] + bb[1][k]) / 2 < hi[k] for k in (0, 1))]
        small = [o for o in small if o not in riders]
        old = (lo + hi) / 2
        plans.append((piece, riders, Matrix.Translation((x, y, 0)) @ Matrix.Rotation(math.radians(turn), 4, "Z")
                      @ Matrix.Translation((-old[0], -old[1], 0)), old))
    for piece, riders, shift, old in plans:
        for o in (piece, *riders):
            o.matrix_world = shift @ o.matrix_world
        moved.append({"id": piece.name, "with": [r["sr_id"] for r in riders], "turn_deg": layout[piece.name][2],
                      "from": [round(float(v), 3) for v in old[:2]], "to": layout[piece.name][:2]})
    bpy.context.view_layer.update()
    return moved


def rearrange(cam, want=3):
    """Move and turn up to three pieces to open floor in view. Things resting on them go along."""
    from bpy_extras.object_utils import world_to_camera_view
    sc, rng, moved = bpy.context.scene, random.Random(0), []
    tagged = [o for o in sc.objects if "sr_id" in o and o.get("sr_kind") in ("prop", "plant", "flat")]
    for piece in furniture():
        if len(moved) == want:
            break
        parts = group(piece)
        lo_l, hi_l = bounds(parts, piece.matrix_world)
        a, b = bounds(parts)
        riders = [o for o in tagged if (bb := bounds(group(o))) and bb[0][2] > .05 and bb[0][2] < b[2] + .1
                  and all(a[k] < (bb[0][k] + bb[1][k]) / 2 < b[k] for k in (0, 1))]
        tagged = [o for o in tagged if o not in riders]
        local = [Vector((x, y, lo_l[2])) for x, y in ((lo_l[0], lo_l[1]), (hi_l[0], lo_l[1]),
                                                      (hi_l[0], hi_l[1]), (lo_l[0], hi_l[1]))]
        corners = np.array([(piece.matrix_world @ v)[:2] for v in local])
        old = corners.mean(0)
        carried = [o for r in (piece, *riders) for o in group(r)]
        for o in carried:
            o.hide_viewport = True
        free, lo = floor_map()   # the floor as it is now, without this piece
        for o in carried:
            o.hide_viewport = False
        cells = sorted(free)
        rng.shuffle(cells)
        for cell in cells:
            new, turn = xy(cell, lo), rng.choice((45, -45, 90, -90, 135, -135))
            if not .7 < np.linalg.norm(new - old) < 4:
                continue
            a_ = math.radians(turn)
            rot = np.array([[math.cos(a_), -math.sin(a_)], [math.sin(a_), math.cos(a_)]])
            quad = (corners - old) @ rot.T + new
            seen = [world_to_camera_view(sc, cam, Vector((*p, .5))) for p in quad]
            if not all(.03 < p.x < .97 and .03 < p.y < .9 and p.z > 1.5 for p in seen):
                continue
            # Every cell of the turned footprint, plus 8 cm of clearance, must be open floor.
            u, v = quad[1] - quad[0], quad[3] - quad[0]
            w, d = np.linalg.norm(u), np.linalg.norm(v)
            samples = [quad[0] + u / w * s + v / d * t
                       for s in np.arange(-.08, w + .12, STEP / 2) for t in np.arange(-.08, d + .12, STEP / 2)]
            if all(tuple(np.floor((p - lo) / STEP).astype(int)) in free for p in samples):
                shift = (Matrix.Translation((*new, 0)) @ Matrix.Rotation(a_, 4, "Z")
                         @ Matrix.Translation((*-old, 0)))
                for o in (piece, *riders):
                    o.matrix_world = shift @ o.matrix_world
                bpy.context.view_layer.update()
                moved.append({"id": piece["sr_id"], "with": [r["sr_id"] for r in riders], "turn_deg": turn,
                              "from": old.round(3).tolist(), "to": new.round(3).tolist()})
                break
    return moved


def still(job, used, cam, name, view, lens=None, **extra):
    """Render one picture through render_blender, publishing it only when complete."""
    out, tmp = Path(job["out"]), Path(job["out"]) / f"_tmp_{job['prefix']}"
    target = out / name
    result = rb.render_views({"out_dir": str(tmp), "width": job["width"], "views": [view]}, cam, used)["views"][0]
    bpy.context.scene.camera = cam   # the old scenes have no InputCamera to find again
    os.replace(tmp / f"{view['name']}.png", target)
    show(name, seconds=result["seconds"], camera={"cam_to_world": result["pose"],
         "lens_mm": lens or cam.data.lens, "source": cam.name}, **extra)


def reopen(job):
    bpy.ops.wm.open_mainfile(filepath=job["blend"])
    used = rb.configure_engine({**job, "cpu_threads": job["threads"]})
    return used, rb.find_input_camera()


def pack(job):
    t = time.monotonic()
    for image in bpy.data.images:
        if image.source in {"FILE", "TILED"} and not image.packed_file and image.filepath:
            if Path(bpy.path.abspath(image.filepath, library=image.library)).is_file():
                image.pack()
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(job["out"]) / "scene.blend"), copy=True,
                                compress=True, relative_remap=False)
    show("scene.blend", seconds=round(time.monotonic() - t, 3), camera=None)


def check():
    images = [i for i in bpy.data.images if i.source in {"FILE", "TILED", "SEQUENCE", "MOVIE"}]
    missing = [i.name for i in images if not (i.packed_file or len(i.packed_files)) or not i.size[0]]
    missing += [lib.filepath for lib in bpy.data.libraries if not lib.packed_file]
    show("scene.blend", images=len(images), missing=missing)


def main():
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    if job["mode"] == "check":
        check()
        print("SHOWCASE_OK")
        return
    global JOURNAL
    JOURNAL = Path(job["out"]) / f"_records_{job['prefix']}.jsonl"
    used, cam = reopen(job)
    if job.get("pack"):
        pack(job)
        used, cam = reopen(job)
    prefix = job["prefix"]
    if job["views"]:
        base, depth = rb.cv_c2w_from_object(cam), median_depth(cam)
        pivot = orbit.pivot_from_depth(base, depth)
        for name in job["views"]:
            view = INPUT
            if name != "input":
                yaw = float(name[3:])
                view = {"name": name, "kind": "orbit", "yaw": yaw, "pivot": pivot.tolist(),
                        "cam_to_world": orbit.orbit_pose(base, yaw, pivot=pivot).tolist()}
            still(job, used, cam, f"views/{prefix}_{name}.png", view, median_depth=depth)
    stills = job.get("stills", [])
    wanted = [n for n in ("still_input", "still_wide_1", "still_wide_2") if n in stills]
    if "still_input" in wanted:
        still(job, used, cam, "still_input.png", INPUT)
    if set(wanted) - {"still_input"}:
        # poses set by hand in camera.json `wide` ([x, y, z, yaw, pitch]) spare a street the search over its whole floor
        keys = job.get("wide")
        wides = ([np.array(render.resolve_walk({"walk": [k, k]}, 1, 1)["poses"][0]) for k in keys] if keys
                 else [v[1] for v in wide_views(*floor_map())])
        for i, pose in enumerate(wides, 1):
            if f"still_wide_{i}" in wanted:
                still(job, used, cam, f"still_wide_{i}.png",
                      {"name": f"wide{i}", "kind": "wide", "lens": 24, "cam_to_world": pose.tolist()}, lens=24)
    for name, change in (("still_evening", evening), ("still_rearranged", None)):
        if name in stills:
            used, cam = reopen(job)
            extra = {}
            if change:
                change()
            else:
                extra["moved"] = arrange(job["layout"]) if job.get("layout") else rearrange(cam)
            still(job, used, cam, f"{name}.png", INPUT, **extra)
    if walk := job.get("walk"):
        used, cam = reopen(job)
        t = time.monotonic()
        keys = walk["camera"].get("walk")
        source = "camera.json" if keys else "automatic"
        keys = keys or auto_walk()
        poses = render.resolve_walk({"walk": keys}, walk["frames"] / walk["fps"], walk["fps"])["poses"]
        cam.data.lens, cam.data.shift_x, cam.data.shift_y, cam.data.sensor_fit = 22, 0, 0, "HORIZONTAL"
        bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = 1280, 720
        rb.render_walk({"walk": {"poses": poses, "width": walk["width"], "samples": walk["samples"]}},
                       cam, Path(walk["dir"]))
        show("walk.mp4", seconds=round(time.monotonic() - t, 3), camera={
            "source": source, "keys": keys, "lens_mm": 22, "frames": len(poses), "fps": walk["fps"]})
    print("SHOWCASE_OK")


if __name__ == "__main__":
    main()
