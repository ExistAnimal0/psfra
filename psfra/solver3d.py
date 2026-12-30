"""Sequential-impulse solver for 3D contacts.

Mirrors the 2D solver: per-contact normal + two tangents, accumulated
impulse clamping, Coulomb friction with a proper cone (the tangential
impulse vector is scaled when its magnitude exceeds mu * lambda_n), and
deformation-aware Baumgarte bias so soft materials sink instead of bouncing.

`repair_overlaps` handles the case the velocity solver cannot: a body that
has ended up deeply inside another. The normal impulse is clamped at zero,
so nothing there can push it out — it stays embedded and drifts through.
"""
import numpy as np

from .collision3d import collide
from .materials import (combine_friction, combine_restitution,
                        combine_softness)


def rel_vel(a, b, rA, rB):
    return (b.vel + np.cross(b.omega, rB)) - (a.vel + np.cross(a.omega, rA))


def _tangent_basis(n):
    """Two unit vectors orthogonal to n, deterministic."""
    ax = int(np.argmin(np.abs(n)))
    t = np.cross(n, np.eye(3)[ax])
    t /= max(1e-12, float(np.linalg.norm(t)))
    u = np.cross(n, t)
    u /= max(1e-12, float(np.linalg.norm(u)))
    return t, u


def _eff_mass(a, b, rA, rB, u):
    """k = (M^-1 u . u) for an impulse of direction u at the contact."""
    k = a.inv_mass + b.inv_mass
    wA = a.inv_inertia_world @ np.cross(rA, u)
    k += float(np.cross(wA, rA) @ u)
    wB = b.inv_inertia_world @ np.cross(rB, u)
    k += float(np.cross(wB, rB) @ u)
    return k


class ContactPoint3D:
    __slots__ = ("a", "b", "p", "n", "t1", "t2", "rA", "rB", "pen",
                 "lam_n", "lam_t1", "lam_t2", "mu", "bias",
                 "k_n", "k_t1", "k_t2", "slop")

    def __init__(self, a, b, p, n, pen, h):
        self.a = a
        self.b = b
        self.p = np.asarray(p, dtype=float)
        self.n = np.asarray(n, dtype=float)
        self.n /= max(1e-12, float(np.linalg.norm(self.n)))
        self.t1, self.t2 = _tangent_basis(self.n)
        self.rA = self.p - a.pos
        self.rB = self.p - b.pos
        self.pen = pen
        self.lam_n = 0.0
        self.lam_t1 = 0.0
        self.lam_t2 = 0.0

        mu = combine_friction(a.material, b.material)
        e = combine_restitution(a.material, b.material)
        soft = combine_softness(a.material, b.material)
        beta = 0.2 * (1.0 - 0.65 * soft)
        slop = 0.005 + 0.05 * soft
        self.slop = slop

        vn0 = float(rel_vel(a, b, self.rA, self.rB) @ self.n)
        bias = (beta / h) * max(0.0, pen - slop)
        if vn0 < -1.0:
            bias += -e * vn0
        self.mu = mu
        self.bias = bias

        self.k_n = _eff_mass(a, b, self.rA, self.rB, self.n)
        self.k_t1 = _eff_mass(a, b, self.rA, self.rB, self.t1)
        self.k_t2 = _eff_mass(a, b, self.rA, self.rB, self.t2)

    def _apply(self, dP):
        self.a.vel -= dP * self.a.inv_mass
        self.a.omega -= self.a.inv_inertia_world @ np.cross(self.rA, dP)
        self.b.vel += dP * self.b.inv_mass
        self.b.omega += self.b.inv_inertia_world @ np.cross(self.rB, dP)

    def solve(self):
        # --- normal impulse ---
        vn = float(rel_vel(self.a, self.b, self.rA, self.rB) @ self.n)
        if self.k_n > 0.0:
            dlam = (-vn + self.bias) / self.k_n
            new_n = max(0.0, self.lam_n + dlam)
            self._apply(self.n * (new_n - self.lam_n))
            self.lam_n = new_n

        # --- friction: solve both tangents, then clamp the cone ---
        vrel = rel_vel(self.a, self.b, self.rA, self.rB)
        vt1 = float(vrel @ self.t1)
        vt2 = float(vrel @ self.t2)
        dlt1 = dlt2 = 0.0
        if self.k_t1 > 0.0:
            dlt1 = -vt1 / self.k_t1
        if self.k_t2 > 0.0:
            dlt2 = -vt2 / self.k_t2
        new1 = self.lam_t1 + dlt1
        new2 = self.lam_t2 + dlt2
        max_t = self.mu * self.lam_n
        mag = float(np.hypot(new1, new2))
        if mag > max_t and mag > 0.0:
            scale = max_t / mag
            new1 *= scale
            new2 *= scale
        d1 = new1 - self.lam_t1
        d2 = new2 - self.lam_t2
        self._apply(self.t1 * d1 + self.t2 * d2)
        self.lam_t1 = new1
        self.lam_t2 = new2


def solve_contacts(points, iterations=10):
    for _ in range(iterations):
        for cp in points:
            cp.solve()


REPAIR_MARGIN = 0.02   # metres past a pair's own slop before it is repaired


def repair_overlaps(points, joints, margin=REPAIR_MARGIN, iterations=3):
    """Push apart pairs that are deeply embedded in each other.

    Runs after position integration, where the velocity solver has already
    had its chance. Any pair overlapping past its own material slop is a
    candidate; it is pushed apart only once its *current* overlap exceeds the
    slop by more than `margin`, so bodies that sink to their slop by design
    are left alone while embedded pairs are separated. Pairs are re-detected
    so the normal is current; jointed pairs are skipped, since their joints
    govern them. Correction is weighted by inverse mass, so static bodies do
    not move.
    """
    joined = {(id(j.a), id(j.b)) for j in joints}
    deep = {}
    for cp in points:
        if cp.pen > cp.slop:
            deep[(id(cp.a), id(cp.b))] = (cp.a, cp.b)

    for key, (a, b) in deep.items():
        if key in joined or (not a.dynamic and not b.dynamic):
            continue
        slop = 0.005 + 0.05 * combine_softness(a.material, b.material)
        total = a.inv_mass + b.inv_mass
        if total <= 0.0:
            continue
        for _ in range(iterations):
            m = collide(a, b)
            if m is None or len(m) == 0:
                break
            idx = int(np.argmax(m.penetration))
            pen = float(m.penetration[idx])
            if pen <= slop + margin:
                break
            shift = m.normals[idx] * ((pen - slop) / total)
            a.pos -= shift * a.inv_mass
            b.pos += shift * b.inv_mass