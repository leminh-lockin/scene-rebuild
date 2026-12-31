"""python -m production.meshfix in.glb out.glb [--voxel 0.006]: one closed, untextured mesh for assets that get a scene material.

--voxel also seals pin-hole tunnels: solid voxel fill, marching cubes, light smoothing, decimation."""
import argparse

import numpy as np
import pymeshfix
import trimesh


def fix(m, voxel=0.0, faces=50000):
    m.merge_vertices(merge_tex=True, merge_norm=True)
    m = trimesh.Trimesh(m.vertices, m.faces)
    if voxel:
        from scipy import ndimage
        g = m.voxelized(voxel)
        solid = np.pad(g.matrix, 6)
        k = ndimage.generate_binary_structure(3, 1)
        solid = ndimage.binary_fill_holes(ndimage.binary_closing(solid, k, iterations=3))
        solid = ndimage.binary_erosion(solid, k, iterations=1) | False
        f = ndimage.gaussian_filter(solid.astype(np.float32), 1.0)
        from skimage.measure import marching_cubes
        v, t, _, _ = marching_cubes(f, 0.5)
        v = trimesh.transform_points(v - 6, g.transform)
        m = trimesh.Trimesh(v, t[:, ::-1])
        trimesh.smoothing.filter_taubin(m, iterations=8)
        m = m.simplify_quadric_decimation(face_count=faces)
    f = pymeshfix.MeshFix(np.asarray(m.vertices), np.asarray(m.faces))
    f.repair()
    pts = getattr(f, "points", None)
    pts, tri = (pts, f.faces) if pts is not None else (f.v, f.f)
    out = trimesh.Trimesh(pts, tri)
    out.fix_normals()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--voxel", type=float, default=0)
    a = ap.parse_args()
    m = trimesh.load(a.src, force="mesh")
    ext = m.extents
    o = fix(m, a.voxel)
    o.export(a.dst)
    print(a.dst, "watertight", o.is_watertight, len(o.faces), "size change", np.round(o.extents / ext, 3))
