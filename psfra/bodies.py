"""Rigid bodies: shape + material + state (position, angle, velocities)."""
import numpy as np

from .shapes import Circle, Polygon, rotate
from .materials import DEFAULT


class Body:
    def __init__(self, shape, material=None, pos=(0.0, 0.0), angle=0.0,
                 static=False, name=""):
        self.shape = shape
        self.material = material or DEFAULT
        self.pos = np.array(pos, dtype=float)
        self.vel = np.zeros(2)
        self.force = np.zeros(2)
        self.angle = float(angle)
        self.omega = 0.0
        self.torque = 0.0
        self.name = name
        self.static = static
        self.user_data = {}

        if static:
            self.mass = float("inf")
            self.inv_mass = 0.0
            self.inertia = float("inf")
            self.inv_inertia = 0.0
        else:
            rho = self.material.density
            self.mass = rho * shape.area
            self.inv_mass = 1.0 / self.mass
            self.inertia = shape.inertia(rho)
            self.inv_inertia = 1.0 / self.inertia

    # ---- queries ---------------------------------------------------------
    @property
    def is_static(self):
        return self.static

    def world_verts(self):
        """World-space vertices (polygons only)."""
        return rotate(self.shape.verts, self.angle) + self.pos

    def world_point(self, local):
        return rotate(np.asarray(local, dtype=float), self.angle) + self.pos

    def to_local(self, world_point):
        return rotate(np.asarray(world_point, dtype=float) - self.pos,
                      -self.angle)

    def aabb(self):
        half = self.shape.aabb_half()
        # rotate the half-extent bound conservatively for polygons
        if isinstance(self.shape, Polygon):
            wv = np.abs(rotate(self.shape.verts, self.angle)).max(axis=0)
            half = wv
        lo = self.pos - half
        hi = self.pos + half
        return lo, hi

    # ---- forces ----------------------------------------------------------
    def apply_force(self, force, point=None):
        f = np.asarray(force, dtype=float)
        self.force = self.force + f
        if point is not None:
            r = np.asarray(point, dtype=float) - self.pos
            self.torque += float(r[0] * f[1] - r[1] * f[0])

    def apply_impulse(self, impulse, point=None):
        impulse = np.asarray(impulse, dtype=float)
        self.vel = self.vel + self.inv_mass * impulse
        if point is not None:
            r = np.asarray(point, dtype=float) - self.pos
            self.omega += self.inv_inertia * float(r[0] * impulse[1]
                                                   - r[1] * impulse[0])

    def apply_torque(self, t):
        self.torque += float(t)

    def clear_forces(self):
        self.force[:] = 0.0
        self.torque = 0.0

    def speed(self):
        return float(np.hypot(self.vel[0], self.vel[1]))