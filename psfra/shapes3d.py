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


class Compound3D:
    """A rigid body made of several convex parts locked together.

    ``parts`` is a list of ``(shape, center)`` pairs, where *shape* is a
    Box3D or Sphere3D (each already carrying its own mass and inertia from
    its density) and *center* is that part's centre in the design frame.
    The body's centre of mass is the mass-weighted average of the part
    centres; the parts are internally re-expressed relative to it, so a
    Compound3D placed at ``pos`` has its COM exactly at ``pos``.

    ``mass`` is the total and ``inertia`` the FULL 3x3 tensor about the COM:
    unlike a single box (diagonal, axis-aligned), offset parts contribute
    products of inertia, so this must be a matrix. The solver already treats
    ``inv_inertia_world`` as a full matrix, so nothing downstream changes.

    This is what lets a limb be one solid piece with a non-convex profile —
    a thigh with a tenon tab, a shin with a mortise notch — instead of a
    single box, which is the only thing Box3D can express.
    """

    def __init__(self, parts):
        parts = [(s, np.asarray(c, dtype=float)) for (s, c) in parts]
        if not parts:
            raise ValueError("Compound3D needs at least one part")
        m_total = 0.0
        com = np.zeros(3)
        for s, c in parts:
            m_total += s.mass
            com += s.mass * c
        com /= m_total
        # re-express every part centre relative to the COM
        self.parts = [(s, c - com) for (s, c) in parts]
        self.mass = m_total
        self.com = com   # COM in the design frame the parts were given in

        E = np.eye(3)
        inertia = np.zeros((3, 3))
        volume = 0.0
        for s, d in self.parts:
            if isinstance(s, Sphere3D):
                inertia += s.inertia[0] * E
                volume += (4.0 / 3.0) * np.pi * s.radius ** 3
            else:
                inertia += np.diag(s.inertia)
                volume += float(np.prod(s.size))
            # parallel-axis shift from the part's own centre to the COM
            inertia += s.mass * (float(d @ d) * E - np.outer(d, d))
        self.inertia = inertia
        self.volume = volume

    def world_parts(self, pos, orient):
        """[(shape, world_centre, world_orient)] — each part as a placed convex."""
        R = qmat(orient)
        pos = np.asarray(pos, dtype=float)
        return [(s, pos + R @ d, orient) for (s, d) in self.parts]

    def world_aabb(self, pos, orient):
        """Tight-enough world AABB (lo, hi) covering every part."""
        R = np.abs(qmat(orient))
        pos = np.asarray(pos, dtype=float)
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        for s, d in self.parts:
            wc = pos + qmat(orient) @ d
            if isinstance(s, Sphere3D):
                r = s.radius
                lo = np.minimum(lo, wc - r)
                hi = np.maximum(hi, wc + r)
            else:
                h = R @ s.half          # conservative rotated-box half extents
                lo = np.minimum(lo, wc - h)
                hi = np.maximum(hi, wc + h)
        return lo, hi