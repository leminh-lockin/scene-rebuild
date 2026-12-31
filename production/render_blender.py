"""Runs inside Blender for `production.render`.

    blender -b <scene.blend> -P production/render_blender.py -- <job.json>

The job file (written by ``production.render``) holds everything resolved on the
Python side: the resolved view poses (as OpenCV cam_to_world matrices), render
settings, output paths, and the optional walk. This process opens the already
built .blend, sets up Cycles once, renders each view and each walk frame, and
writes ``render.json`` with Blender's version, device, and per-view timing and
triangle counts.

Never import this outside Blender: it needs ``bpy``.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

# render_blender runs inside Blender; orbit.py is pure numpy and safe to import.
try:
    from production import orbit
except Exception:  # pragma: no cover - path fallback when not on sys.path
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "orbit", Path(__file__).resolve().parent / "orbit.py")
    orbit = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(orbit)

# OpenCV camera (x right, y down, z forward) -> Blender camera (x right, y up, z back).
CV_TO_BLENDER_CAM = np.diag([1.0, -1.0, -1.0, 1.0])

LOOK_TRANSFORMS = {"standard": "Standard", "filmic": "AgX"}


# --------------------------------------------------------------------------- setup
def configure_engine(job: dict) -> str:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles

    device = job["device"].upper()
    prefs = bpy.context.preferences.addons.get("cycles")
    used_device = "CPU"
    if device != "CPU" and prefs is not None:
        cprefs = prefs.preferences
        # Prefer OptiX; fall back to whatever the box exposes.
        chosen = None
        for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                cprefs.compute_device_type = backend
            except TypeError:
                continue
            cprefs.get_devices()
            gpus = [d for d in cprefs.devices if d.type == backend]
            if gpus:
                for d in cprefs.devices:
                    d.use = (d.type == backend)
                chosen = backend
                break
        if chosen:
            cy.device = "GPU"
            used_device = chosen
        else:
            cy.device = "CPU"
    else:
        cy.device = "CPU"

    # Adaptive sampling + persistent data for speed across the many views.
    cy.use_adaptive_sampling = True
    cy.samples = int(job["samples"])
    cy.use_denoising = True
    # OptiX denoiser on GPU, OpenImageDenoise on CPU.
    try:
        cy.denoiser = "OPTIX" if used_device == "OPTIX" else "OPENIMAGEDENOISE"
    except TypeError:
        cy.denoiser = "OPENIMAGEDENOISE"
    sc.render.use_persistent_data = True
    # Texture limit left alone on purpose (no simplify change).

    # View transform.
    look = job.get("look", "standard")
    try:
        sc.view_settings.view_transform = LOOK_TRANSFORMS.get(look, "Standard")
    except TypeError:
        sc.view_settings.view_transform = "Standard"

    if used_device == "CPU":
        sc.render.threads_mode = "FIXED"
        sc.render.threads = int(job.get("cpu_threads", 6))
    return used_device


def set_resolution(width: int):
    sc = bpy.context.scene
    aspect = sc.render.resolution_y / sc.render.resolution_x if sc.render.resolution_x else 9 / 16
    sc.render.resolution_x = int(width)
    sc.render.resolution_y = max(1, round(width * aspect))
    sc.render.resolution_percentage = 100


# --------------------------------------------------------------------------- cameras
def make_render_camera(name: str):
    cd = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(cam)
    return cam


def apply_cv_pose(cam, cam_to_world):
    c2w = np.asarray(cam_to_world, dtype=np.float64) @ CV_TO_BLENDER_CAM
    cam.matrix_world = Matrix(c2w.tolist())


def copy_intrinsics(dst_cam, src_cam):
    s, d = src_cam.data, dst_cam.data
    d.sensor_fit = s.sensor_fit
    d.sensor_width = s.sensor_width
    d.lens = s.lens
    d.shift_x = s.shift_x
    d.shift_y = s.shift_y
    d.clip_start, d.clip_end = s.clip_start, s.clip_end


def find_input_camera():
    for obj in bpy.data.objects:
        if obj.type == "CAMERA" and obj.name == "InputCamera":
            return obj
    # Fall back to the scene camera.
    return bpy.context.scene.camera


def center_ray_pivot(cam):
    """World point where the camera's central ray first hits scene geometry.

    Falls back to a point 3 m in front of the camera if nothing is hit.
    """
    import mathutils

    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene
    origin = cam.matrix_world.translation.copy()
    # Blender camera looks down local -Z.
    direction = (cam.matrix_world.to_3x3() @ mathutils.Vector((0.0, 0.0, -1.0))).normalized()
    hit, loc, _n, _i, _o, _m = scene.ray_cast(depsgraph, origin, direction, distance=1e4)
    if hit:
        return np.array([loc.x, loc.y, loc.z])
    return np.array((origin + direction * 3.0)[:])


def cv_c2w_from_object(cam) -> np.ndarray:
    """Recover the OpenCV cam_to_world from a Blender camera object."""
    blender_c2w = np.array(cam.matrix_world)
    return blender_c2w @ np.linalg.inv(CV_TO_BLENDER_CAM)


def nearest_architecture_hit(pivot, eye):
    """Distance from `pivot` to the nearest ``sr_kind == 'architecture'`` mesh along
    the eye->pivot ray, or None if nothing blocks the view.

    Measured in the same world units as eye/pivot. Walks the ray casting
    repeatedly so a non-architecture object in front does not hide an
    architecture wall behind it (up to the pivot distance).
    """
    import mathutils

    start = mathutils.Vector(np.asarray(pivot, dtype=float).tolist())
    end = mathutils.Vector(np.asarray(eye, dtype=float).tolist())
    direction = (end - start)
    total = direction.length
    if total < 1e-9:
        return None
    direction = direction / total

    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene
    origin = start.copy()
    travelled = 0.0
    eps = 1e-4
    for _ in range(32):
        remaining = total - travelled
        if remaining <= eps:
            break
        hit, loc, _normal, _idx, obj, _m = scene.ray_cast(depsgraph, origin, direction, distance=remaining)
        if not hit:
            return None
        dist = (loc - start).length
        if _is_architecture(obj):
            return dist
        # Step past this hit and keep looking toward the pivot.
        travelled = dist + eps
        origin = start + direction * travelled
    return None


def _is_architecture(obj) -> bool:
    cur = obj
    while cur is not None:
        if cur.get("sr_kind") == "architecture":
            return True
        cur = cur.parent
    return False


# --------------------------------------------------------------------------- stats
def total_triangles() -> int:
    """Triangle count of the evaluated visible mesh geometry."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total = 0
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not obj.visible_get():
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        try:
            mesh = eval_obj.to_mesh()
        except RuntimeError:
            continue
        if mesh is None:
            continue
        mesh.calc_loop_triangles()
        total += len(mesh.loop_triangles)
        eval_obj.to_mesh_clear()
    return total


# --------------------------------------------------------------------------- render
def render_to(filepath: Path):
    sc = bpy.context.scene
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = str(filepath)
    t0 = time.monotonic()
    bpy.ops.render.render(write_still=True)
    return time.monotonic() - t0


def render_views(job: dict, input_cam, used_device: str) -> dict:
    sc = bpy.context.scene
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    set_resolution(job["width"])

    cam = make_render_camera("RenderCam")
    copy_intrinsics(cam, input_cam)
    sc.camera = cam

    tri_count = total_triangles()
    results = []
    for view in job["views"]:
        name = view["name"]
        kind = view.get("kind")
        final_pose = view.get("cam_to_world")

        if kind == "input":
            if final_pose is not None:
                apply_cv_pose(cam, final_pose)
            else:
                cam.matrix_world = input_cam.matrix_world.copy()
                final_pose = None
        elif kind == "wide":
            apply_cv_pose(cam, final_pose)
            cam.data.lens = float(view["lens"])
            cam.data.shift_x = 0.0
            cam.data.shift_y = 0.0
        elif kind == "orbit":
            copy_intrinsics(cam, input_cam)
            yaw = float(view["yaw"])
            if final_pose is None or view.get("pivot") is None:
                # Deferred: pivot comes from a centre ray-cast off the input camera.
                input_cv = cv_c2w_from_object(input_cam)
                pivot = center_ray_pivot(input_cam)
                final_pose = orbit.orbit_pose(input_cv, yaw, pivot=pivot)
            else:
                pivot = np.asarray(view["pivot"], dtype=float)
                final_pose = np.asarray(final_pose, dtype=float)
            eye = np.asarray(final_pose, dtype=float)[:3, 3]
            # Pull in if an architecture mesh blocks the view to the pivot.
            hit = nearest_architecture_hit(pivot, eye)
            if hit is not None:
                new_eye = orbit.pull_in(eye, pivot, hit, fraction=0.95)
                final_pose = np.array(final_pose, dtype=float)
                final_pose[:3, 3] = new_eye
            final_pose = np.asarray(final_pose, dtype=float)
            apply_cv_pose(cam, final_pose.tolist())
        else:
            copy_intrinsics(cam, input_cam)
            apply_cv_pose(cam, final_pose)

        png = out_dir / f"{name}.png"
        secs = render_to(png)
        if final_pose is not None:
            pose_list = np.asarray(final_pose, dtype=float).tolist()
        else:
            # input view: report the OpenCV cam_to_world, matching orbit poses.
            pose_list = cv_c2w_from_object(cam).tolist()
        results.append({
            "view": name,
            "seconds": round(secs, 3),
            "triangles": tri_count,
            "pose": pose_list,
        })
        print(f"VIEW_OK {name} {secs:.2f}s")
    return {"views": results, "triangles": tri_count}


def render_walk(job: dict, input_cam, out_dir: Path):
    walk = job.get("walk")
    if not walk:
        return None
    frames_dir = out_dir / "walk_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    sc = bpy.context.scene

    # Walk gets its own width/samples.
    set_resolution(walk["width"])
    sc.cycles.samples = int(walk["samples"])

    cam = make_render_camera("WalkCam")
    copy_intrinsics(cam, input_cam)
    sc.camera = cam

    poses = walk["poses"]  # list of OpenCV cam_to_world 4x4
    rendered = 0
    for i, pose in enumerate(poses):
        png = frames_dir / f"frame_{i:05d}.png"
        if png.exists() and png.stat().st_size > 0:
            # Reuse frames already produced before an interruption.
            rendered += 1
            continue
        apply_cv_pose(cam, pose)
        render_to(png)
        rendered += 1
        print(f"WALK_FRAME {i}")
    return {"frames_dir": str(frames_dir), "count": len(poses), "rendered": rendered}


# --------------------------------------------------------------------------- main
def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:]
    job = json.loads(Path(argv[0]).read_text())

    used_device = configure_engine(job)
    input_cam = find_input_camera()
    if input_cam is None:
        raise RuntimeError("no InputCamera and no scene camera to render from")

    out_dir = Path(job["out_dir"])
    result = render_views(job, input_cam, used_device)
    walk_result = render_walk(job, input_cam, out_dir)

    render_json = {
        "blender_version": bpy.app.version_string,
        "device": used_device,
        "width": job["width"],
        "samples": job["samples"],
        "look": job.get("look", "standard"),
        "triangles": result["triangles"],
        "views": result["views"],
        "walk": walk_result,
    }
    (out_dir / "render.json").write_text(json.dumps(render_json, indent=2))
    print("RENDER_OK")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
