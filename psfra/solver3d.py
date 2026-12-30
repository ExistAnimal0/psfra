"""Sequential-impulse solver for 3D contacts.

Mirrors the 2D solver: per-contact normal + two tangents, accumulated
impulse clamping, Coulomb friction with a proper cone (the tangential
impulse vector is scaled when its magnitude exceeds mu * lambda_n), and
deformation-aware Baumgarte bias so soft materials sink instead of bouncing.
"""
import numpy as np

from .materials import combine_friction, combine_restitution, combine_softness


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
                 "k_n", "k_t1", "k_t2")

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