"""Pinhole camera shared by layout and Blender."""

import numpy as np


class Cam:
    def __init__(self, form, aspect):
        camera = form.get("camera", {})
        self.height = camera.get("height", 80)
        self.horizon = camera.get("horizon", 500)
        self.fov = camera.get("fov", 60)
        self.aspect = aspect
        self.tan_x = np.tan(np.deg2rad(self.fov) / 2)
        self.tan_z = self.tan_x / aspect
        self.pitch = np.arctan((self.horizon / 500 - 1) * self.tan_z)
        self.c, self.s = np.cos(self.pitch), np.sin(self.pitch)

    def point(self, x, y, d):
        u = (np.asarray(x) / 500 - 1) * self.tan_x
        v = (1 - np.asarray(y) / 500) * self.tan_z
        depth = np.asarray(d) / (self.c - v * self.s)
        return np.stack(np.broadcast_arrays(u * depth, d, self.height + (self.s + v * self.c) * depth), axis=-1)

    def project(self, xyz):
        x, y, z = np.moveaxis(np.asarray(xyz), -1, 0)
        z = z - self.height
        depth = y * self.c + z * self.s
        with np.errstate(divide="ignore", invalid="ignore"):
            u = x / depth
            v = (z * self.c - y * self.s) / depth
        return np.stack((500 * (1 + u / self.tan_x), 500 * (1 - v / self.tan_z), depth), axis=-1)

    def ground(self, x, y):
        unit = self.point(x, y, 1)
        fall = self.height - unit[2]
        if fall <= 1e-10:
            return None
        d = self.height / fall
        if self.project(self.point(x, y, d))[2] <= 0:
            return None
        return np.array([unit[0] * d, d, 0.0])

    def width_at(self, x0, x1, d):
        return float(abs(self.point(x1, self.horizon, d)[0] - self.point(x0, self.horizon, d)[0]))
