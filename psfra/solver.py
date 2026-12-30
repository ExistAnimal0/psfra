"""Sequential-impulse solver for contacts and joints.

Deformation-aware: soft material pairs get a lower Baumgarte beta and a
larger slop, so squishy bodies visibly sink in instead of bouncing apart.
"""
import numpy as np

from .materials import combine_friction, combine_restitution, combine_softness


def _cross_w(w, r):
    return np.array([-w * r[1], w * r[0]])


def _cross(r, v):
    return float(r[0] * v[1] - r[1] * v[0])


def rel_vel(a, b, rA, rB):
    return (b.vel + _cross_w(b.omega, rB)) - (a.vel + _cross_w(a.omega, rA))


class ContactPoint:
    __slots__ = ("a", "b", "p", "n", "t", "rA", "rB", "pen",
                 "lam_n", "lam_t", "mu", "bias")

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