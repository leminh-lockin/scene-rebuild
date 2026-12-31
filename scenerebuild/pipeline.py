"""image -> run folder with scene.json, meshes and textures (CPU; perception is done before)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from .appearance import lighting
from .assets.place import generate_backs
from .completion import amodal, shadow
from .completion.background import inpaint, sky_environment
from .completion.shape import mirrored_back, respect_view, tuck_behind
from .geometry.camera import rays, transform
from .geometry.mesh import Mesh, grid_mesh
from .scene.extend import street
from .scene.buildings import split_buildings
from .scene.layout import analyse, is_background, structure_depth
from .scene.schema import Camera, Material, Node, Part, Scene

K3 = np.ones((3, 3), np.uint8)


def _save_rgb(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def build(perc, out_dir, name="scene", source=None, inpaint_backend="lama", completion="generate", margin=0.35, extend=0.0, seed=0):
    """completion: none (visible shell only) | mirror (cheap guess) | generate (TripoSR, else mirror)"""
    out = Path(out_dir)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    (out / "textures").mkdir(exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    rgb, K = perc["rgb"], perc["K"]
    h, w = perc["depth"].shape
    lay = analyse(perc)
    T, pts, z = lay.cam_to_world, lay.points, lay.points[..., 2]
    nodes = []

    things, scenery = [], []
    for m in lay.objects:
        (scenery if is_background(m, lay, K) else things).append(m)
    if (~lay.valid).mean() > 0.005 and lay.has_ground:
        low = [np.percentile(transform(T, pts[m])[:, 2], 3) for m in things]
        air = [l > 0.6 * T[2, 3] and m.sum() < 0.05 * h * w for l, m in zip(low, things)]
        scenery += [m for m, a in zip(things, air) if a]
        things = [m for m, a in zip(things, air) if not a]
    occluder = np.any(things, axis=0) if things else np.zeros((h, w), bool)
    # the source texture bleeds across object borders, so the background is repainted a bit wider
    hidden = cv2.dilate(occluder.astype(np.uint8), K3, iterations=5).astype(bool)

    sky = ~lay.valid
    things.sort(key=lambda m: -m.sum())
    lit, shadows = rgb, [None] * len(things)
    if inpaint_backend == "lama" and things:
        lit, shadows, extra = shadow.separate(rgb, things, hidden, lay.structure, lambda a, b: inpaint(a, b, "lama"))
        things = [m | e for m, e in zip(things, extra)]
        lay.structure[np.any(things, axis=0)] = -1
        hidden = cv2.dilate(np.any(things, axis=0).astype(np.uint8), K3, iterations=5).astype(bool)
    # Background lives on a canvas larger than the photo, so walls and ground go on past the frame.
    pad = int(round(margin * max(h, w) / 8)) * 8
    grow_ = lambda x, v: np.pad(x, ((pad, pad), (pad, pad)) + ((0, 0),) * (x.ndim - 2), constant_values=v)
    H, W = h + 2 * pad, w + 2 * pad
    KP = K.copy()
    KP[:2, 2] += pad
    R = rays(KP, W, H)
    hidden_p = grow_(hidden, True)
    stage_z, stage_i = structure_depth(lay, KP, (H, W))
    clean = inpaint(np.pad(lit, ((pad, pad), (pad, pad), (0, 0)), "edge"), hidden_p, inpaint_backend)
    _save_rgb(out / "textures/source.png", rgb)
    _save_rgb(out / "textures/background.png", clean)
    materials = [Material("source_baked", "textures/source.png"),
                 Material("background_baked", "textures/background.png"),
                 Material("background_inpainted", "textures/background.png", provenance="inferred"),
                 Material("generated_color", use_vertex_color=True, provenance="generated")]

    # approximate relightable layer: same UVs, light divided out
    N = lay.normals @ T[:3, :3].T
    seg = np.full((h, w), -1, np.int32)
    for k, m in enumerate(sorted(perc["masks"], key=lambda m: -m.sum())):
        seg[m] = k
    light = lighting.estimate(rgb, N, seg, lay.valid)
    NP = grow_(N, 0.0)
    for i, p in enumerate(lay.planes):
        NP[(stage_i == i) & (hidden_p | (grow_(lay.structure, -1) == i))] = T[:3, :3] @ p.normal
    _save_rgb(out / "textures/source_albedo.png", lighting.albedo(rgb, N, light))
    _save_rgb(out / "textures/background_albedo.png", lighting.albedo(clean, NP, light))
    for tex, em in (("source", light["emissive"]), ("background", grow_(light["emissive"], False) & ~hidden_p)):
        cv2.imwrite(str(out / f"textures/{tex}_emissive.png"), em.astype(np.uint8) * 255)
    materials[0].albedo, materials[0].emissive = "textures/source_albedo.png", "textures/source_emissive.png"
    for m in materials[1:3]:
        m.albedo, m.emissive = "textures/background_albedo.png", "textures/background_emissive.png"

    # Behind an object the sky continues only where the surroundings are sky.
    sky_p, valid_p = grow_(sky, False), grow_(lay.valid, False)
    near_label = ndimage.distance_transform_edt(hidden_p, return_indices=True)[1]
    sky_filled = sky_p[tuple(near_label)] & hidden_p | (sky_p & ~hidden_p)

    def add_node(id_, name_, kind, parts, pivot, **kw):
        ps = []
        for i, (mesh, mat, prov, conf) in enumerate(parts):
            if len(mesh.faces) == 0:
                continue
            rel = f"meshes/{id_}_{i}_{prov}.npz"
            Mesh(mesh.vertices - pivot, mesh.faces, mesh.uvs, mesh.colors).save(out / rel)
            geo = "guessed" if prov != "observed" else "fitted" if kind in ("ground", "wall", "ceiling", "building") else "measured"
            ps.append(Part(rel, mat, prov, conf, geo))
        if ps:
            nodes.append(Node(id_, name_, kind, ps, tuple(float(x) for x in pivot), **kw))

    def world(mesh):
        mesh.vertices = transform(T, mesh.vertices)
        return mesh

    # structure: vertices sit exactly on the fitted plane; regions overlap a little to avoid cracks
    origin = np.zeros(3)
    struct_p, z_p = grow_(lay.structure, -1), grow_(z, 0.0)
    residual = valid_p & ~hidden_p & (struct_p < 0)
    R1 = rays(K, w, h)
    counts = {}
    outdoor = sky.mean() > 0.005
    facades = []
    for i, p in enumerate(lay.planes):
        own = (struct_p == i) & ~hidden_p
        fill = hidden_p & (stage_i == i) & np.isfinite(stage_z) & ~sky_filled
        zp = p.depth(R)
        ok = np.isfinite(zp) & (zp < 4 * np.percentile(z[lay.valid], 99))
        pp = R * np.where(ok, zp, 0)[..., None]
        grow = cv2.dilate((own | fill).astype(np.uint8), K3, iterations=4).astype(bool) & ok & ~sky_filled
        parts = []
        for region, mat, prov, conf in ((grow & ~hidden_p, "background_baked", "observed", 0.9),
                                        (cv2.dilate(fill.astype(np.uint8), K3, iterations=4).astype(bool) & ok & ~sky_filled,
                                         "background_inpainted", "inferred", 0.4)):
            parts.append((world(grid_mesh(pp, region, step=4, rel_jump=0.5)), mat, prov, conf))
        if p.kind == "wall" and outdoor:
            parts, blocks = split_buildings(parts, rgb, z, (lay.structure == i) & ~hidden, p, K, T, sky, seen=facades, trim=extend > 0)
            for ps_, b, piv in blocks:
                k = counts["building"] = counts.get("building", 0) + 1
                add_node(f"building_{k:02d}", f"Building {k}", "building", ps_, piv,
                         support="ground_01" if lay.has_ground else None,
                         collider={"type": "box", "size": [b.x1 - b.x0, b.depth_guess, b.height]},
                         notes=json.dumps({"storeys": b.storeys, "windows": len(b.windows),
                                           "height_is_lower_bound": bool(b.height_cut), "confidence": round(float(b.confidence), 3)}))
        n = counts[p.kind] = counts.get(p.kind, 0) + 1
        add_node(f"{p.kind}_{n:02d}", f"{p.kind.title()} {n}", p.kind, parts, origin,
                 collider={"type": "mesh"})
    style = None
    if extend > 0 and lay.has_ground:
        g = (lay.structure == 0) & ~hidden
        made = street(facades, T[:2, 3], transform(T, pts[g]), rgb[g], extend, seed)
        if made:
            blocks, road, style = made
            add_node("generated_ground", "Generated street", "ground", [(road, "generated_color", "generated", 0.1)],
                     origin, collider={"type": "mesh"})
            for k, (mesh, b, piv) in enumerate(blocks, 1):
                add_node(f"generated_building_{k:02d}", f"Generated building {k}", "building",
                         [(mesh, "generated_color", "generated", 0.1)], piv, support="generated_ground",
                         collider={"type": "box", "size": [b.x1 - b.x0, b.depth_guess, b.height]},
                         notes=json.dumps({"storeys": b.storeys, "windows": len(b.windows)}))
    # Facades and other real relief that no plane explains keep their measured depth. Where an
    # object hides something no plane covers, continue the depth around the hole.
    gap = hidden_p & ~grow_(np.zeros((h, w), bool), True) & ~np.isfinite(stage_z) & ~sky_filled
    zr = z_p
    if gap.any():
        idx = ndimage.distance_transform_edt(~(valid_p & ~hidden_p), return_indices=True)[1]
        zr = np.where(gap, z_p[tuple(idx)], z_p)
        # a guess may never stand in front of the surface that hides it
        zr = np.where(gap & valid_p, np.maximum(zr, 1.02 * z_p), zr)
    residual_mesh = grid_mesh(R * zr[..., None], residual, step=2, rel_jump=0.025)
    add_node("background", "Background relief", "background",
             [(world(residual_mesh), "background_baked", "observed", 0.7),
              (world(grid_mesh(R * zr[..., None], gap, step=2, rel_jump=0.025)), "background_inpainted", "inferred", 0.2)],
             origin, collider={"type": "mesh"})

    # parts of objects hidden by nearer objects: one shared atlas row per object that needs it
    extras, amodal_rgb, amodal_z = {}, {}, {}
    if completion != "none":
        for i, m in enumerate(things):
            core = m & lay.valid
            e = amodal.hidden_part(core, [o for j, o in enumerate(things) if j != i], z)
            if e.any():
                extras[i] = e
                amodal_rgb[i], amodal_z[i] = amodal.complete(rgb, z, core, e)
                _save_rgb(out / f"textures/object_{i + 1:03d}_hidden.png", amodal_rgb[i])
                materials.append(Material(f"object_{i + 1:03d}_hidden", f"textures/object_{i + 1:03d}_hidden.png",
                                          provenance="inferred"))
    generated, reports = {}, {}
    if completion == "generate" and things:
        generated, reports = generate_backs(
            [amodal_rgb.get(i, rgb) for i in range(len(things))], [m & lay.valid for m in things],
            [extras.get(i) for i in range(len(things))], pts, K, T, 0.0 if lay.has_ground else None,
            out / "generated")
    meta = []
    for i, m in enumerate(things, 1):
        id_ = f"object_{i:03d}"
        core = m & lay.valid
        inner = cv2.erode(core.astype(np.uint8), K3).astype(bool)
        # border pixels mix two surfaces: take their depth from just inside the object
        zi = z.copy()
        rim = core & ~cv2.erode(core.astype(np.uint8), K3, iterations=3).astype(bool)
        solid = core & ~rim
        if solid.sum() > 30:
            idx = ndimage.distance_transform_edt(~solid, return_indices=True)[1]
            bad = rim & (np.abs(z - z[tuple(idx)]) > 0.03 * z)
            zi = np.where(bad, z[tuple(idx)], z)
        front = grid_mesh(R1 * zi[..., None], inner if inner.sum() > 0.7 * core.sum() else core)
        if len(front.faces) == 0:
            continue
        front = world(front)
        shell, whole = front, core
        joined = Mesh(np.zeros((0, 3)), np.zeros((0, 3), int))
        if i - 1 in extras:
            e = extras[i - 1]
            whole = core | e
            zj = np.where(e, amodal_z[i - 1], zi)
            # overlap the visible part by a few pixels so no seam opens
            region = cv2.dilate(e.astype(np.uint8), K3, iterations=4).astype(bool) & whole
            joined = world(grid_mesh(R1 * (zj * 1.002)[..., None], region))
            shell = Mesh(np.concatenate([front.vertices, joined.vertices]),
                         np.concatenate([front.faces, joined.faces + len(front.vertices)]),
                         np.concatenate([front.uvs, joined.uvs]))
            zi = zj
        method = "generated" if i - 1 in generated else "mirror" if completion != "none" else "none"
        if method == "generated":
            back = tuck_behind(generated[i - 1], whole, zi, K, T)
        elif method == "mirror":
            back = mirrored_back(shell, T[:3, 3])
        else:
            back = Mesh(np.zeros((0, 3)), np.zeros((0, 3), int))
        back = respect_view(back, whole, np.where(whole, zi, z), lay.valid, K, T)
        v = front.vertices
        lo, hi = np.percentile(v, 1, axis=0), np.percentile(v, 99, axis=0)
        pivot = np.array([(lo[0] + hi[0]) / 2, np.percentile(v[:, 1], 50), max(lo[2], 0.0)])
        cv2.imwrite(str(out / f"masks/{id_}.png"), core.astype(np.uint8) * 255)
        size = hi - lo
        add_node(id_, f"Object {i}", "object",
                 [(front, "source_baked", "observed", 0.8),
                  (joined, f"{id_}_hidden", "inferred", 0.4),
                  (back, "generated_color", "generated", 0.4) if method == "generated"
                  else (back, f"{id_}_hidden" if i - 1 in extras else "source_baked", "inferred", 0.3)],
                 pivot, notes=json.dumps({"completion": method, **reports.get(i - 1, {})}), mask=f"masks/{id_}.png",
                 collider={"type": "box", "size": [float(s) for s in size]})
        meta.append((nodes[-1], lo, hi, core))
        if shadows[i - 1] is not None:
            a = shadows[i - 1]
            tex = f"textures/{id_}_shadow.png"
            cv2.imwrite(str(out / tex), np.round((1 - a) * 255).astype(np.uint8))
            materials.append(Material(f"{id_}_shadow", tex, mode="shadow"))
            for j, p in enumerate(lay.planes):
                stage1 = structure_depth(lay, K, (h, w))[1]
                s = (a < 0.999) & ((lay.structure == j) | (hidden & (stage1 == j)))
                if s.sum() < 30:
                    continue
                s = cv2.dilate(s.astype(np.uint8), K3, iterations=6).astype(bool) & np.isfinite(p.depth(R1))
                d = world(grid_mesh(R1 * np.where(s, p.depth(R1), 0)[..., None] * (0.998 - 0.0005 * i), s, step=3, rel_jump=0.5))
                if len(d.faces) == 0:
                    continue
                rel = f"meshes/{id_}_shadow{j}.npz"
                Mesh(d.vertices - pivot, d.faces, d.uvs).save(out / rel)
                nodes[-1].parts.append(Part(rel, f"{id_}_shadow", "observed", 0.5, "fitted"))

    # support: rests on the ground, or on the highest object top just beneath it
    ground = next((n.id for n in nodes if n.kind == "ground"), None)
    for n, lo, hi, _ in meta:
        if ground and lo[2] < 0.12 * (hi[2] - lo[2]) + 0.01 * np.linalg.norm(T[:3, 3]):
            n.support = ground
            continue
        c = (lo + hi) / 2
        best = []
        for o, lo2, hi2, _ in meta:
            if o is not n and np.all(c[:2] > lo2[:2] - .1 * (hi2 - lo2)[:2]) and \
                    np.all(c[:2] < hi2[:2] + .1 * (hi2 - lo2)[:2]) and lo2[2] < lo[2]:
                best.append((abs(hi2[2] - lo[2]), o))
        if best:
            gap_, o = min(best, key=lambda t: t[0])
            if gap_ < 0.6 * (hi[2] - lo[2]):
                n.support = n.parent = o.id

    env = None
    if sky.mean() > 0.005:
        env = "textures/sky_equirect.png"
        _save_rgb(out / env, sky_environment(rgb, sky, K, T))
    scene = Scene(name, Camera(K.tolist(), w, h, T.tolist()), nodes, materials,
                  provenance={"source": str(source) if source else None, "sky_texture": env,
                              "perception": perc["info"],
                              "light": {"direction": [float(x) for x in light["direction"]], "ambient": light["ambient"],
                                        "sun": light["sun"], "confident": light["confident"], "residual": light["residual"]}, "inpaint": inpaint_backend, "style": style, "completion": completion,
                              "limits": "single image: hidden sides and hidden background are inferred"})
    scene.save(out / "scene.json")
    ids = np.full((h, w), -1, np.int16)
    for k, (n, _, _, core) in enumerate(meta):
        ids[core] = k
    np.savez_compressed(out / "labels.npz", ids=ids, structure=lay.structure, hidden=hidden,
                        names=[n.id for n, *_ in meta])
    return scene
