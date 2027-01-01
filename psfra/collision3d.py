"""3D collision detection: sphere/sphere, sphere/box, box/box.

Box/box uses 15-axis SAT (6 face normals + 9 edge-edge crosses) for the
separation test, then reference-face / incident-face polygon clipping for
contact generation. Pure edge-edge overlap (no face-axis penetration) is
not supported and returns None — face-face contacts dominate in practice.

Manifold normals always point from body A to body B.
"""
import numpy as np

from .quat3 import qmat
from .shapes3d import Box3D, Compound3D, Sphere3D

_EPS = 1e-9


class Manifold3D:
    """Contact manifold between two bodies."""

    __slots__ = ("points", "normals", "penetration")

    def __init__(self, points, normals, penetration):
        self.points = np.asarray(points, dtype=float)        # (N, 3)
        self.normals = np.asarray(normals, dtype=float)      # (N, 3), A -> B
        self.penetration = np.asarray(penetration, dtype=float)  # (N,)

    def __len__(self):
        return len(self.penetration)


def aabb_overlap(a, b, margin=0.0):
    (amin, amax) = a.aabb()
    (bmin, bmax) = b.aabb()
    return bool(np.all(amin - margin <= bmax) and np.all(bmin - margin <= amax))


class _Part:
    """A body-like view of one Compound3D part: just (shape, pos, orient)."""
    __slots__ = ("shape", "pos", "orient")

    def __init__(self, shape, pos, orient):
        self.shape = shape
        self.pos = pos
        self.orient = orient


def collide(a, b):
    """Return a Manifold3D (normal A->B) or None when not touching.

    A Compound3D is decomposed into its convex parts; every part-pair contact
    is merged into one manifold (normals stay A->B) so the solver resolves all
    penetrations at once rather than only the deepest.
    """
    if isinstance(a.shape, Compound3D) or isinstance(b.shape, Compound3D):
        return _collide_compound(a, b)
    return _collide_single(a, b)


def _collide_compound(a, b):
    parts_a = (a.shape.world_parts(a.pos, a.orient)
               if isinstance(a.shape, Compound3D) else [(a.shape, a.pos, a.orient)])
    parts_b = (b.shape.world_parts(b.pos, b.orient)
               if isinstance(b.shape, Compound3D) else [(b.shape, b.pos, b.orient)])
    points, normals, penetration = [], [], []
    for sha, pa, oa in parts_a:
        for shb, pb, ob in parts_b:
            m = _collide_single(_Part(sha, pa, oa), _Part(shb, pb, ob))
            if m is not None:
                points.extend(m.points)
                normals.extend(m.normals)
                penetration.extend(m.penetration)
    if not points:
        return None
    return Manifold3D(points, normals, penetration)


def _collide_single(a, b):
    """Return a Manifold3D (normal A->B) or None when not touching."""
    sa, sb = a.shape, b.shape
    if isinstance(sa, Sphere3D) and isinstance(sb, Sphere3D):
        return _sphere_sphere(a, b)
    if isinstance(sa, Sphere3D) and isinstance(sb, Box3D):
        return _sphere_box(a, b)
    if isinstance(sa, Box3D) and isinstance(sb, Sphere3D):
        m = _sphere_box(b, a)
        if m is None:
            return None
        return Manifold3D(m.points, -m.normals, m.penetration)
    if isinstance(sa, Box3D) and isinstance(sb, Box3D):
        return _box_box(a, b)
    return None


# ---------------------------------------------------------------- sphere/sphere

def _sphere_sphere(a, b):
    ra, rb = a.shape.radius, b.shape.radius
    d = b.pos - a.pos
    dist = float(np.linalg.norm(d))
    if dist >= ra + rb or dist < _EPS:
        if dist < _EPS:
            d = np.array([0.0, 0.0, 1.0])
            dist = _EPS
        else:
            return None
    n = d / dist                      # A -> B
    pen = ra + rb - dist
    point = a.pos + n * ra
    return Manifold3D([point], [n], [pen])


# ------------------------------------------------------------------ sphere/box

def _sphere_box(sphere, box):
    """Sphere body A, box body B. Returns manifold with normal A->B or None."""
    r = sphere.shape.radius
    R = qmat(box.orient)
    local = R.T @ (sphere.pos - box.pos)          # sphere centre in box frame
    clamped = np.clip(local, -box.shape.half, box.shape.half)
    d_local = local - clamped
    dist = float(np.linalg.norm(d_local))

    if dist > _EPS:
        if dist > r:
            return None
        n_local = d_local / dist                  # box -> sphere
        pen = r - dist
        contact_local = clamped
    else:
        # centre inside the box: push out along the shallowest axis
        half = box.shape.half
        slack = half - np.abs(local)
        axis = int(np.argmin(slack))
        sign = 1.0 if local[axis] >= 0.0 else -1.0
        n_local = np.zeros(3)
        n_local[axis] = sign
        pen = r + float(slack[axis])
        contact_local = local.copy()
        contact_local[axis] = sign * half[axis]

    n_world = R @ n_local                         # box -> sphere
    contact_world = box.pos + R @ contact_local
    # manifold normal must point A(sphere) -> B(box) = -n_world
    return Manifold3D([contact_world], [-n_world], [pen])


# --------------------------------------------------------------------- box/box

def _clip_halfspace(poly, m, d):
    """Sutherland-Hodgman: keep the part of convex polygon `poly` with m.p <= d."""
    out = []
    n = len(poly)
    for i in range(n):
        p = poly[i]
        q = poly[(i + 1) % n]
        dp = float(m @ p) - d
        dq = float(m @ q) - d
        if dp <= 0.0:
            out.append(p)
        if (dp < 0.0 and dq > 0.0) or (dp > 0.0 and dq < 0.0):
            t = dp / (dp - dq)
            out.append(p + t * (q - p))
    return out


def _box_box(a, b):
    va = a.shape.world_verts(a.pos, a.orient)     # (8, 3)
    vb = b.shape.world_verts(b.pos, b.orient)
    Ra = qmat(a.orient)
    Rb = qmat(b.orient)

    def _separated(u):
        qa = va @ u
        qb = vb @ u
        return float(qa.max()) <= float(qb.min()) or float(qb.max()) <= float(qa.min())

    # ---- 15-axis SAT: 6 face normals + 9 edge-edge crosses
    fn_a = a.shape.face_normals_world(a.orient)   # (6, 3)
    fn_b = b.shape.face_normals_world(b.orient)
    for u in fn_a:
        if _separated(u):
            return None
    for u in fn_b:
        if _separated(u):
            return None
    for i in range(3):
        for j in range(3):
            c = np.cross(Ra[:, i], Rb[:, j])
            nc = float(np.linalg.norm(c))
            if nc < 1e-6:
                continue
            if _separated(c / nc):
                return None

    # ---- pick the shallowest face axis as reference
    best = None  # (depth, normal, ref_body, face_idx)
    for fi in range(6):
        u = fn_a[fi]
        depth = float((va @ u).max()) - float((vb @ u).min())
        if depth > 0.0 and (best is None or depth < best[0]):
            best = (depth, u, a, fi)
        u = fn_b[fi]
        depth = float((vb @ u).max()) - float((va @ u).min())
        if depth > 0.0 and (best is None or depth < best[0]):
            best = (depth, u, b, fi)
    if best is None:
        return None  # edge-edge-only overlap: unsupported

    depth, n_ref, ref_body, ref_face = best
    other = b if ref_body is a else a

    # reference face polygon (world) and outward normal
    ref_poly, n = ref_body.shape.world_face(ref_body.orient, ref_face)
    ref_poly = ref_poly + ref_body.pos
    n = n / max(_EPS, float(np.linalg.norm(n)))

    # incident face: most anti-parallel to the reference normal
    best_dot, inc_poly = None, None
    for fi in range(6):
        poly, fn = other.shape.world_face(other.orient, fi)
        poly = poly + other.pos
        fn = fn / max(_EPS, float(np.linalg.norm(fn)))
        d = float(fn @ n)
        if best_dot is None or d < best_dot:
            best_dot, inc_poly = d, poly

    # clip incident polygon against the reference face's three side planes
    poly = [np.asarray(p, dtype=float) for p in inc_poly]
    centroid = ref_poly.mean(axis=0)
    for i in range(4):
        p0 = ref_poly[i]
        p1 = ref_poly[(i + 1) % 4]
        e = p1 - p0
        m = np.cross(n, e)
        mn = float(np.linalg.norm(m))
        if mn < _EPS:
            continue
        m = m / mn
        mid = 0.5 * (p0 + p1)
        if float(m @ (mid - centroid)) < 0.0:
            m = -m
        poly = _clip_halfspace(poly, m, float(m @ p0))
        if not poly:
            return None

    # clip against the reference face plane; keep penetrating vertices
    d_plane = float(n @ ref_poly[0])
    contacts = []
    for p in poly:
        pen = d_plane - float(n @ p)
        if pen > 1e-7:
            contacts.append((pen, p))
    if not contacts:
        return None
    contacts.sort(key=lambda t: -t[0])
    contacts = contacts[:4]

    points = np.array([p for _, p in contacts])
    pens = np.array([pen for pen, _ in contacts])
    normal = n if ref_body is a else -n
    return Manifold3D(points, np.tile(normal, (len(points), 1)), pens)