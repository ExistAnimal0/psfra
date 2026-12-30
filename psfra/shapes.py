"""Shapes: Circle and Polygon, plus small 2D geometry helpers.

Polygons store their vertices centred on the centroid and in CCW order, so
mass properties are computed about the centre of mass.
"""
import numpy as np


def rotate(v, a):
    """Rotate 2D vector(s) `v` by angle `a` (radians, CCW)."""
    v = np.asarray(v, dtype=float)
    c, s = np.cos(a), np.sin(a)
    if v.ndim == 1:
        x, y = v
        return np.array([c * x - s * y, s * x + c * y])
    return np.stack([c * v[:, 0] - s * v[:, 1],
                     s * v[:, 0] + c * v[:, 1]], axis=1)


def signed_area(verts):
    v = np.asarray(verts, dtype=float)
    x, y = v[:, 0], v[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ensure_ccw(verts):
    v = np.asarray(verts, dtype=float)
    return v[::-1].copy() if signed_area(v) < 0 else v


def cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


class Circle:
    __slots__ = ("radius",)

    def __init__(self, radius):
        if radius <= 0:
            raise ValueError("circle radius must be positive")
        self.radius = float(radius)

    @property
    def area(self):
        return np.pi * self.radius ** 2

    def inertia(self, density):
        """Moment of inertia about the centre, 2D solid disc."""
        return 0.5 * density * self.area * self.radius ** 2

    def aabb_half(self):
        return np.array([self.radius, self.radius])


class Polygon:
    __slots__ = ("verts",)

    def __init__(self, verts):
        v = np.asarray(verts, dtype=float)
        if v.ndim != 2 or v.shape[0] < 3:
            raise ValueError("polygon needs at least 3 vertices")
        v = ensure_ccw(v)
        # centre on the vertex mean (good enough for convex shapes)
        v = v - v.mean(axis=0)
        self.verts = np.ascontiguousarray(v)

    @property
    def area(self):
        return abs(signed_area(self.verts))

    def inertia(self, density):
        """Moment of inertia about the centroid (uniform density)."""
        v = self.verts
        w = np.roll(v, -1, axis=0)
        cr = v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]
        dot = (v * v).sum(axis=1) + (v * w).sum(axis=1) + (w * w).sum(axis=1)
        return abs(density * float(np.sum(cr * dot)) / 12.0)

    def aabb_half(self):
        return np.abs(self.verts).max(axis=0)


def box_verts(w, h):
    """Corners of an axis-aligned box of size w x h, CCW, centred."""
    return [(-w / 2, -h / 2), (w / 2, -h / 2),
            (w / 2, h / 2), (-w / 2, h / 2)]