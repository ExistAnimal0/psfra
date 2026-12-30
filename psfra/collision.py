"""Narrowphase collision detection.

Produces manifolds with a consistent convention: the normal always points
from body A to body B, and each contact point carries its penetration depth.
"""
import numpy as np

from .shapes import Circle, Polygon


class Manifold:
    __slots__ = ("a", "b", "normal", "points")

    def __init__(self, a, b, normal, points):
        self.a = a
        self.b = b
        self.normal = normal          # unit vector, a -> b
        self.points = points          # list of (world_point, penetration)


def collide(a, b):
    sa, sb = a.shape, b.shape
    if isinstance(sa, Circle) and isinstance(sb, Circle):
        return _circle_circle(a, b)
    if isinstance(sa, Polygon) and isinstance(sb, Polygon):
        return _poly_poly(a, b)
    if isinstance(sa, Circle):
        return _circle_poly(a, b)
    m = _circle_poly(b, a)
    if m is None:
        return None
    return Manifold(a, b, -m.normal, m.points)


# ---- circle / circle ------------------------------------------------------
def _circle_circle(a, b):
    ra, rb = a.shape.radius, b.shape.radius
    d = b.pos - a.pos
    dist = float(np.hypot(d[0], d[1]))
    pen = ra + rb - dist
    if pen <= 0.0:
        return None
    if dist < 1e-9:
        n = np.array([0.0, 1.0])
    else:
        n = d / dist
    pt = a.pos + n * ra
    return Manifold(a, b, n, [(pt, pen)])


# ---- circle / polygon -----------------------------------------------------
def _face_normal(p0, p1):
    e = p1 - p0
    n = np.array([e[1], -e[0]])
    ln = float(np.hypot(n[0], n[1]))
    return n / ln if ln > 1e-12 else n


def _circle_poly(circ_body, poly_body):
    """Normal points from the circle body to the polygon body."""
    r = circ_body.shape.radius
    c = circ_body.pos
    verts = poly_body.world_verts()
    nv = len(verts)

    best_sep = -np.inf
    best_i = 0
    for i in range(nv):
        n = _face_normal(verts[i], verts[(i + 1) % nv])
        sep = float(np.dot(n, c - verts[i]))
        if sep > best_sep:
            best_sep = sep
            best_i = i

    if best_sep > r:
        return None

    if best_sep < 1e-9:
        # circle centre inside the polygon: push out through the deepest face
        n_out = _face_normal(verts[best_i], verts[(best_i + 1) % nv])
        pen = r - best_sep
        pt = c
        # normal circle -> polygon is -outward
        return Manifold(circ_body, poly_body, -n_out, [(pt, pen)])

    # closest point on the best face
    p0 = verts[best_i]
    p1 = verts[(best_i + 1) % nv]
    e = p1 - p0
    t = float(np.dot(c - p0, e)) / float(np.dot(e, e))
    t = min(1.0, max(0.0, t))
    q = p0 + t * e
    d = c - q
    dist = float(np.hypot(d[0], d[1]))
    if dist > r or dist < 1e-12:
        if dist < 1e-12:
            n_out = _face_normal(p0, p1)
            return Manifold(circ_body, poly_body, -n_out, [(c, r)])
        return None
    pen = r - dist
    n_circle_to_poly = -d / dist
    return Manifold(circ_body, poly_body, n_circle_to_poly, [(q, pen)])


# ---- polygon / polygon ----------------------------------------------------
def _clip_segment(p1, p2, n, offset):
    """Keep the part of segment p1->p2 where dot(n, p) <= offset."""
    d1 = float(np.dot(n, p1)) - offset
    d2 = float(np.dot(n, p2)) - offset
    out = []
    if d1 <= 0.0:
        out.append(p1)
    if d2 <= 0.0:
        out.append(p2)
    if d1 * d2 < 0.0:
        t = d1 / (d1 - d2)
        out.append(p1 + t * (p2 - p1))
    return out


def _poly_poly(a, b):
    va = a.world_verts()
    vb = b.world_verts()

    best_sep = -np.inf
    best = None  # (ref_is_a, face_index)
    for ref_is_a, own, other in ((True, va, vb), (False, vb, va)):
        nv = len(own)
        for i in range(nv):
            p0 = own[i]
            n = _face_normal(p0, own[(i + 1) % nv])
            sep = float(np.min(np.dot(other - p0, n)))
            if sep > 0.0:
                return None            # separating axis found
            if sep > best_sep:
                best_sep = sep
                best = (ref_is_a, i)

    ref_is_a, fi = best
    if ref_is_a:
        ref_verts, inc_verts = va, vb
        n_geom = _face_normal(ref_verts[fi],
                              ref_verts[(fi + 1) % len(ref_verts)])
        manifold_normal = n_geom
    else:
        ref_verts, inc_verts = vb, va
        n_geom = _face_normal(ref_verts[fi],
                              ref_verts[(fi + 1) % len(ref_verts)])
        # geometric normal points ref->incident (b->a); flip for a->b
        manifold_normal = -n_geom

    # incident face: the one most anti-parallel to the reference normal
    ni = len(inc_verts)
    best_dot = np.inf
    inc_i = 0
    for i in range(ni):
        n = _face_normal(inc_verts[i], inc_verts[(i + 1) % ni])
        d = float(np.dot(n, n_geom))
        if d < best_dot:
            best_dot = d
            inc_i = i
    i1 = inc_verts[inc_i]
    i2 = inc_verts[(inc_i + 1) % ni]

    # clip the incident edge against the reference face side planes
    p0 = ref_verts[fi]
    p1 = ref_verts[(fi + 1) % len(ref_verts)]
    edge = p1 - p0
    length = float(np.hypot(edge[0], edge[1]))
    if length < 1e-12:
        return None
    t = edge / length

    pts = _clip_segment(i1, i2, -t, -float(np.dot(t, p0)))
    if len(pts) >= 2:
        pts = _clip_segment(pts[0], pts[1], t,
                            float(np.dot(t, p0)) + length)

    contacts = []
    for p in pts:
        pen = -float(np.dot(n_geom, p - p0))
        if pen > 0.0:
            contacts.append((p, pen))
    if not contacts:
        return None

    # keep at most two points, deepest first
    contacts.sort(key=lambda cp: -cp[1])
    return Manifold(a, b, manifold_normal, contacts[:2])