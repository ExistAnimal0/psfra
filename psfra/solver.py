"""Sequential-impulse solver for contacts and joints.

Deformation-aware: soft material pairs get a lower Baumgarte beta and a
larger slop, so squishy bodies visibly sink in instead of bouncing apart.

`repair_overlaps` handles the case the velocity solver cannot: a body that
has ended up deeply inside another. The normal impulse is clamped at zero,
so nothing there can push it out — it stays embedded and drifts through.
"""
import numpy as np

from .collision import collide
from .materials import (combine_friction, combine_restitution,
                        combine_softness)


def _cross_w(w, r):
    return np.array([-w * r[1], w * r[0]])


def _cross(r, v):
    return float(r[0] * v[1] - r[1] * v[0])


def rel_vel(a, b, rA, rB):
    return (b.vel + _cross_w(b.omega, rB)) - (a.vel + _cross_w(a.omega, rA))


class ContactPoint:
    __slots__ = ("a", "b", "p", "n", "t", "rA", "rB", "pen",
                 "lam_n", "lam_t", "mu", "bias", "slop")

    def __init__(self, a, b, p, n, pen, h):
        self.a = a
        self.b = b
        self.p = p
        self.n = n
        self.t = np.array([-n[1], n[0]])
        self.rA = p - a.pos
        self.rB = p - b.pos
        self.pen = pen
        self.lam_n = 0.0
        self.lam_t = 0.0

        mu = combine_friction(a.material, b.material)
        e = combine_restitution(a.material, b.material)
        soft = combine_softness(a.material, b.material)
        beta = 0.2 * (1.0 - 0.65 * soft)
        slop = 0.005 + 0.05 * soft
        self.slop = slop

        vrel = rel_vel(a, b, self.rA, self.rB)
        vn0 = float(np.dot(vrel, n))
        bias = (beta / h) * max(0.0, pen - slop)
        if vn0 < -1.0:
            bias += -e * vn0
        self.mu = mu
        self.bias = bias

    def solve(self):
        a, b = self.a, self.b
        # --- normal impulse ---
        vrel = rel_vel(a, b, self.rA, self.rB)
        vn = float(np.dot(vrel, self.n))
        rnA = _cross(self.rA, self.n)
        rnB = _cross(self.rB, self.n)
        k = (a.inv_mass + b.inv_mass
             + a.inv_inertia * rnA * rnA + b.inv_inertia * rnB * rnB)
        if k <= 0.0:
            return
        dlam = (-vn + self.bias) / k
        new_n = max(0.0, self.lam_n + dlam)
        dlam = new_n - self.lam_n
        self.lam_n = new_n
        P = self.n * dlam
        a.vel -= P * a.inv_mass
        a.omega -= a.inv_inertia * _cross(self.rA, P)
        b.vel += P * b.inv_mass
        b.omega += b.inv_inertia * _cross(self.rB, P)

        # --- friction impulse (Coulomb, clamped by normal impulse) ---
        vrel = rel_vel(a, b, self.rA, self.rB)
        vt = float(np.dot(vrel, self.t))
        rtA = _cross(self.rA, self.t)
        rtB = _cross(self.rB, self.t)
        kt = (a.inv_mass + b.inv_mass
              + a.inv_inertia * rtA * rtA + b.inv_inertia * rtB * rtB)
        if kt <= 0.0:
            return
        dlt = -vt / kt
        max_t = self.mu * self.lam_n
        new_t = min(max_t, max(-max_t, self.lam_t + dlt))
        dlt = new_t - self.lam_t
        self.lam_t = new_t
        P = self.t * dlt
        a.vel -= P * a.inv_mass
        a.omega -= a.inv_inertia * _cross(self.rA, P)
        b.vel += P * b.inv_mass
        b.omega += b.inv_inertia * _cross(self.rB, P)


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
        if key in joined or (a.is_static and b.is_static):
            continue
        slop = 0.005 + 0.05 * combine_softness(a.material, b.material)
        total = a.inv_mass + b.inv_mass
        if total <= 0.0:
            continue
        for _ in range(iterations):
            m = collide(a, b)
            if m is None:
                break
            pen = max(float(p) for _, p in m.points)
            if pen <= slop + margin:
                break
            shift = m.normal * ((pen - slop) / total)
            a.pos -= shift * a.inv_mass
            b.pos += shift * b.inv_mass