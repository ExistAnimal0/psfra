"""3D rigid body: position, quaternion orientation, velocity, forces."""
import numpy as np

from .materials import DEFAULT
from .quat3 import qidentity, qintegrate, qmat
from .shapes3d import Box3D, Compound3D, Sphere3D


class Body3D:
    """A dynamic or static rigid body.

    orientation is a unit quaternion [w, x, y, z]; omega is world-frame.
    """

    _next_id = 0

    def __init__(self, shape, pos=(0.0, 0.0, 0.0), orient=None,
                 material=None, dynamic=True, density=None, name=None):
        if isinstance(shape, (Sphere3D, Box3D, Compound3D)):
            self.shape = shape
        else:
            raise TypeError(f"unsupported 3D shape: {shape!r}")
        if density is not None:
            # rescale mass/inertia for a custom density
            scale = density / self._default_density()
            self.shape.mass *= scale
            self.shape.inertia = self.shape.inertia * scale
        self.pos = np.asarray(pos, dtype=float)
        self.orient = qidentity() if orient is None else np.asarray(orient, dtype=float).copy()
        self.vel = np.zeros(3)
        self.omega = np.zeros(3)          # world-frame angular velocity
        self.force = np.zeros(3)
        self.torque = np.zeros(3)
        self.material = material if material is not None else DEFAULT
        self.dynamic = bool(dynamic)
        self.name = name or f"body{Body3D._next_id}"
        Body3D._next_id += 1
        if not self.dynamic:
            self.mass = np.inf
            self.inv_mass = 0.0
            self.inv_inertia_world = np.zeros((3, 3))
        else:
            self.mass = self.shape.mass
            self.inv_mass = 1.0 / self.shape.mass
            self._update_inertia()

    def _default_density(self):
        s = self.shape
        if isinstance(s, Compound3D):
            return s.mass / s.volume
        if isinstance(s, Sphere3D):
            return s.mass / ((4.0 / 3.0) * np.pi * s.radius ** 3)
        return s.mass / float(np.prod(s.size))

    def _update_inertia(self):
        """World-space inverse inertia: I^-1 = R I_body^-1 R^T.

        I_body is diagonal for a single box/sphere but a full matrix for a
        Compound3D, where offset parts contribute products of inertia.
        """
        R = qmat(self.orient)
        I = self.shape.inertia
        inv_body = np.diag(1.0 / I) if np.ndim(I) == 1 else np.linalg.inv(I)
        self.inv_inertia_world = R @ inv_body @ R.T

    def set_orientation(self, orient):
        self.orient = np.asarray(orient, dtype=float)
        self._update_inertia()

    def apply_force(self, f, point=None):
        if not self.dynamic:
            return
        self.force = self.force + np.asarray(f, dtype=float)
        if point is not None:
            r = np.asarray(point, dtype=float) - self.pos
            self.torque = self.torque + np.cross(r, f)

    def apply_impulse(self, imp, point=None):
        if not self.dynamic:
            return
        self.vel = self.vel + imp * self.inv_mass
        if point is not None:
            r = np.asarray(point, dtype=float) - self.pos
            self.omega = self.omega + self.inv_inertia_world @ np.cross(r, imp)

    def apply_torque(self, t):
        if not self.dynamic:
            return
        self.torque = self.torque + np.asarray(t, dtype=float)

    def integrate(self, dt, gravity=(0.0, 0.0, -9.81)):
        if not self.dynamic:
            self.vel[:] = 0.0
            self.omega[:] = 0.0
            return
        # semi-implicit Euler
        self.vel = self.vel + dt * (self.force * self.inv_mass + np.asarray(gravity))
        alpha = self.inv_inertia_world @ self.torque
        self.omega = self.omega + dt * alpha
        self.pos = self.pos + dt * self.vel
        self.orient = qintegrate(self.orient, self.omega, dt)
        self._update_inertia()
        self.force[:] = 0.0
        self.torque[:] = 0.0

    def aabb(self):
        if isinstance(self.shape, Compound3D):
            return self.shape.world_aabb(self.pos, self.orient)
        half = self.shape.aabb_half(self.pos, self.orient)
        return self.pos - half, self.pos + half

    def point_velocity(self, point):
        r = np.asarray(point, dtype=float) - self.pos
        return self.vel + np.cross(self.omega, r)

    def kinetic_energy(self):
        """0.5 m v^2 + 0.5 w^T I w, with I taken in the world frame.

        This was written against the inverses -- inv_mass and
        inv_inertia_world -- which is not energy at all: an 8 g box spinning
        at 0.85 rad/s reported 6.8e3 J where the true figure is 1.3e-4 J.
        """
        if not self.dynamic:
            return 0.0
        R = qmat(self.orient)
        I = self.shape.inertia
        I_world = R @ (I[:, None] * R.T) if np.ndim(I) == 1 else R @ I @ R.T
        return 0.5 * (self.mass * float(self.vel @ self.vel)
                      + float(self.omega @ (I_world @ self.omega)))