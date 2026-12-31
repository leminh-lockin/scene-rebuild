"""A landmark from an image-to-3D mesh: its shape, with the kit's own materials (the texture only sorts the faces)."""
import bpy
import numpy as np

from city.kit import mats
from city.kit.mega import dim


def _face_colours(ob, faces):
    """Mean texture colour per face, 0..1 sRGB, read once and then thrown away."""
    grey = np.full((faces, 3), 0.5)
    image = next((n.image for m in ob.data.materials if m and m.use_nodes for n in m.node_tree.nodes
                  if n.type == "TEX_IMAGE" and n.image and n.image.colorspace_settings.name == "sRGB"), None)
    if image is None or not ob.data.uv_layers:
        return grey
    w, h = image.size
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    uv = np.empty(len(ob.data.loops) * 2, np.float32)
    ob.data.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 3, 2).mean(1) % 1
    return px.reshape(h, w, 4)[(uv[:, 1] * (h - 1)).astype(int), (uv[:, 0] * (w - 1)).astype(int), :3]


def _smooth(labels, tri, count, rounds=2):
    """Majority of the faces that share a point, so that materials come in patches and not as noise."""
    for _ in range(rounds):
        votes = np.zeros((tri.max() + 1, count))
        for k in range(3):
            np.add.at(votes, (tri[:, k], labels), 1)
        labels = votes[tri].sum(1).argmax(1)
    return labels


def scanned(path, width, height, depth, body="glass", window="warm", accent="#8ff4ff", yaw=0.0, lit=0.5, **_):
    """One mesh with bounding box width x depth x height, origin at the bottom centre, front -Y."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before]
    ob = max((o for o in new if o.type == "MESH"), key=lambda o: len(o.data.polygons))
    world = np.array(ob.matrix_world)
    me = ob.data
    n = len(me.polygons)
    colour = _face_colours(ob, n)
    tri = np.empty(n * 3, np.int64)
    me.polygons.foreach_get("vertices", tri)
    p = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", p)
    p = p.reshape(-1, 3) @ world[:3, :3].T
    a = np.radians(yaw)
    p = p @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    lo, hi = p.min(0), p.max(0)
    p = (p - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) * np.array([width, depth, height]) / (hi - lo)
    for o in new:
        bpy.data.objects.remove(o)
    _, index = np.unique(p.round(3), axis=0, return_index=True)            # weld the seams of the texture
    p_round = {tuple(p[i].round(3)): k for k, i in enumerate(index)}
    tri = np.array([p_round[tuple(q)] for q in p.round(3)])[tri].reshape(-1, 3)
    p = p[index]
    keep = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    tri, colour = tri[keep], colour[keep]

    normal = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    light = colour.max(1)
    tealish = np.minimum(colour[:, 1], colour[:, 2]) - colour[:, 0]
    split = np.quantile(light, 0.45)
    label = np.where(light > max(split, 0.35), 1, 0)                       # 0 windows, 1 cladding, 2 light, 3 flat top
    label[tealish > np.median(tealish) + 0.08] = 2                         # clearly bluer than the rest: lit glass
    label = _smooth(label, tri, 3)
    label[normal[:, 2] > 0.75] = 3

    t = np.stack([-normal[:, 1], normal[:, 0]], 1)
    main = np.round(np.arctan2(t[:, 1], t[:, 0]) / (np.pi / 8)) * np.pi / 8  # one direction per wall, so windows line up
    corners = p[tri]
    uv = np.stack([corners[..., 0] * np.cos(main)[:, None] + corners[..., 1] * np.sin(main)[:, None], corners[..., 2]], -1)
    out = bpy.data.meshes.new("scanned")
    out.from_pydata(p.tolist(), [], tri.tolist())
    out.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    for m in (mats.facade(body, window, lit), mats.body("concrete") if body == "concrete" else mats.facade("white" if body == "white" else "glass", window, 0.3),
              mats.neon(dim(accent, 0.45)), mats.body("dark")):
        out.materials.append(m)
    out.polygons.foreach_set("material_index", label.astype(np.int32))
    out.update()
    result = bpy.data.objects.new("scanned", out)
    result.lightgroup = "windows"
    return result
