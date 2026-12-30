"""3D shapes: sphere and oriented box, with mass properties."""
import numpy as np

from .quat3 import qmat, qrot


class Sphere3D:
    """Solid sphere of radius r."""

    def __init__(self, radius, density=1.0):
        self.radius = float(radius)
        r = self.radius
        self.mass = density * (4.0 / 3.0) * np.pi * r ** 3
        # isotropic inertia
        self.inertia = np.array([0.4 * self.mass * r * r] * 3)

    def world_verts(self, pos, orient):
        return np.empty((0, 3))

    def aabb_half(self, pos, orient):
        return np.full(3, self.radius)


class Box3D:
    """Axis-aligned-in-body-frame box with full extents, oriented by a quaternion."""

    def __init__(self, size=(1.0, 1.0, 1.0), density=1.0):
        self.size = np.asarray(size, dtype=float)  # full extents (w, h, d)
        self.half = self.size / 2.0
        w, h, d = self.size
        self.mass = density * w * h * d
        m = self.mass
        # diagonal inertia in the body frame
        self.inertia = np.array([
            m / 12.0 * (h * h + d * d),
            m / 12.0 * (w * w + d * d),
            m / 12.0 * (w * w + h * h),
        ])
        s = self.half
        # 8 corners
        self._verts = np.array([
            [-s[0], -s[1], -s[2]], [s[0], -s[1], -s[2]],
            [s[0], s[1], -s[2]], [-s[0], s[1], -s[2]],
            [-s[0], -s[1], s[2]], [s[0], -s[1], s[2]],
            [s[0], s[1], s[2]], [-s[0], s[1], s[2]],
        ])
        # faces: (vertex indices CCW seen from outside, outward axis index, sign)
        self.faces = [
            ([0, 3, 2, 1], 2, -1.0),  # -z
            ([4, 5, 6, 7], 2, +1.0),  # +z
            ([0, 1, 5, 4], 1, -1.0),  # -y
            ([3, 7, 6, 2], 1, +1.0),  # +y
            ([0, 4, 7, 3], 0, -1.0),  # -x
            ([1, 2, 6, 5], 0, +1.0),  # +x
        ]
        self._face_normals_local = np.array([
            f[2] * np.eye(3)[f[1]] for f in self.faces
        ])

    def world_verts(self, pos, orient):
        """(8, 3) world-space corners."""
        return self._verts @ qmat(orient).T + np.asarray(pos)

    def face_normals_world(self, orient):
        """(6,3) array; row i is the outward normal of faces[i]."""
        return self._face_normals_local @ qmat(orient).T

    def world_face(self, orient, idx):
        """World-space polygon (4x3, origin-centred) and outward normal of face `idx`."""
        verts = self.world_verts(np.zeros(3), orient)
        idxs, axis, sign = self.faces[idx]
        n = qrot(orient, np.eye(3)[axis] * sign)
        return verts[idxs], n

    def aabb_half(self, pos, orient):
        """Conservative world-space AABB half-extents (|R| bound)."""
        R = np.abs(qmat(orient))
        return R @ self.half