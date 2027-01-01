"""3D joints — ball (spherical) and revolute (hinge) with motors and limits.

The revolute joint enforces point coincidence plus axis alignment. The
two blocks are solved separately against their own inertia: the point
rows (3 equations) with the full 12-DOF inverse mass, the alignment rows
(rank-2, least-squares via pinv) against the angular inverse mass alone.
Solving them as one coupled system lets an alignment impulse inject
linear velocity that the point rows then chase, and the loop resonates —
the hinge tilts itself apart and a servo-driven arm erupts after ~25 s.
Decoupled, the same constraints hold sub-millimetre for minutes. The
motor is a PD servo on the relative angle about the hinge axis; limits
project the relative angular velocity.
"""
import numpy as np

from .quat3 import qmat, qrot


def _world_point(body, r_local):
    return body.pos + qrot(body.orient, r_local)


class BallJoint3D:
    """Pins two bodies at a shared point (3 DOF removed, free spin)."""

    def __init__(self, a, b, anchor=None, name=""):
        self.a = a
        self.b = b
        self.name = name
        if anchor is None:
            anchor = (a.pos + b.pos) / 2.0
        self.anchor = np.asarray(anchor, dtype=float)
        RA = qmat(a.orient)
        RB = qmat(b.orient)
        self.rA_local = RA.T @ (self.anchor - a.pos)
        self.rB_local = RB.T @ (self.anchor - b.pos)
        self.anchor_error = 0.0

    def world_anchor(self):
        return _world_point(self.a, self.rA_local)

    def solve(self, h, beta=0.2):
        for _ in range(6):
            rA = qrot(self.a.orient, self.rA_local)
            rB = qrot(self.b.orient, self.rB_local)
            pA = self.a.pos + rA
            pB = self.b.pos + rB
            C = pB - pA
            self.anchor_error = float(np.linalg.norm(C))

            a, b = self.a, self.b
            vrel = (b.vel + np.cross(b.omega, rB)) - (a.vel + np.cross(a.omega, rA))
            bias = (beta / h) * C

            # K = (imA+imB) I + KA + KB ;  KX = ((IX^-1 (rX x e)) x rX) . e
            K = np.eye(3) * (a.inv_mass + b.inv_mass)
            for k in range(3):
                e = np.eye(3)[k]
                wA = a.inv_inertia_world @ np.cross(rA, e)
                K[:, k] += np.cross(wA, rA)
                wB = b.inv_inertia_world @ np.cross(rB, e)
                K[:, k] += np.cross(wB, rB)
            try:
                lam = np.linalg.solve(K, -(vrel + bias))
            except np.linalg.LinAlgError:
                return

            a.vel -= lam * a.inv_mass
            a.omega -= a.inv_inertia_world @ np.cross(rA, lam)
            b.vel += lam * b.inv_mass
            b.omega += b.inv_inertia_world @ np.cross(rB, lam)


class RevoluteJoint3D:
    """Hinge joint: point coincidence + axis alignment, motor, limits.

    axis is expressed in body A's local frame; body B is assumed to start
    with the same axis in its own local frame (orient them accordingly).
    """

    def __init__(self, a, b, anchor=None, axis=(0.0, 0.0, 1.0),
                 motor=None, limits=None, name=""):
        self.a = a
        self.b = b
        self.name = name
        if anchor is None:
            anchor = (a.pos + b.pos) / 2.0
        self.anchor = np.asarray(anchor, dtype=float)
        self.axis_local_a = np.asarray(axis, dtype=float)
        self.axis_local_a /= max(1e-12, float(np.linalg.norm(self.axis_local_a)))
        RA = qmat(a.orient)
        RB = qmat(b.orient)
        self.rA_local = RA.T @ (self.anchor - a.pos)
        self.rB_local = RB.T @ (self.anchor - b.pos)
        self.motor = motor
        self.limits = limits
        self.anchor_error = 0.0
        self.axis_error = 0.0
        # A direction perpendicular to the hinge axis, in the bodies' shared
        # local frame; the hinge angle is measured about the axis from it. An
        # anchor offset along the axis, or absent, cannot serve as one.
        ref = self.rB_local
        if float(np.linalg.norm(ref)) < 1e-9:
            ref = self.rA_local
        n_ref = float(np.linalg.norm(ref))
        if n_ref < 1e-9 or abs(float(ref @ self.axis_local_a)) > 0.9 * n_ref:
            ref = _perpendicular(self.axis_local_a)
        ref = ref - float(ref @ self.axis_local_a) * self.axis_local_a
        self.ref_local = ref / max(1e-12, float(np.linalg.norm(ref)))
        self.rel_angle = 0.0   # refreshed from the orientations each step

    # ---- helpers ---------------------------------------------------------
    def world_anchor(self):
        return _world_point(self.a, self.rA_local)

    def hinge_axis(self):
        return qrot(self.a.orient, self.axis_local_a)

    def rel_angle_about_axis(self):
        """Signed relative rotation of B about A around the hinge axis.

        Measured from the orientations rather than integrated from angular
        velocity: the alignment solver rotates bodies slightly off-axis, and an
        integrated angle never recovers those corrections, so a servo on it
        chases a drifting target and diverges.
        """
        n = self.hinge_axis()
        u = qrot(self.a.orient, self.ref_local)
        v = qrot(self.b.orient, self.ref_local)
        return float(np.arctan2(float(n @ np.cross(u, v)), float(u @ v)))

    def rel_omega_axis(self):
        return float((self.b.omega - self.a.omega) @ self.hinge_axis())

    def set_motor(self, target=None, omega=None):
        if self.motor is None:
            self.motor = {"kp": 40.0, "kd": 4.0, "max_torque": 50.0}
        if target is not None:
            self.motor["target"] = target
            self.motor.pop("omega", None)
        if omega is not None:
            self.motor["omega"] = omega
            self.motor.pop("target", None)

    def apply_motor(self, h):
        m = self.motor
        if not m:
            return
        kp = m.get("kp", 40.0)
        kd = m.get("kd", 4.0)
        max_t = m.get("max_torque", 50.0)
        if "target" in m:
            err = m["target"] - self.rel_angle_about_axis()
            tau = kp * err - kd * self.rel_omega_axis()
        elif "omega" in m:
            tau = kp * (m["omega"] - self.rel_omega_axis())
        else:
            return
        tau = float(np.clip(tau, -max_t, max_t))
        # A servo driving past a hard stop fights the limit solver; the two
        # amplify each other until the hinge diverges. At the stop the servo
        # damps instead of pushing.
        if self.limits is not None:
            lo, hi = self.limits
            rel = self.rel_angle_about_axis()
            if (rel > hi and tau > 0.0) or (rel < lo and tau < 0.0):
                tau = float(np.clip(-kd * self.rel_omega_axis(), -max_t, max_t))
        axis_w = self.hinge_axis()
        self.b.apply_torque(tau * axis_w)
        self.a.apply_torque(-tau * axis_w)

    # ---- stepping --------------------------------------------------------
    def solve(self, h, beta=0.2):
        # the hinge angle, read from the orientations (see rel_angle_about_axis)
        self.rel_angle = self.rel_angle_about_axis()

        a, b = self.a, self.b
        Minv = np.zeros((12, 12))
        Minv[0:3, 0:3] = a.inv_mass * np.eye(3)
        Minv[3:6, 3:6] = a.inv_inertia_world
        Minv[6:9, 6:9] = b.inv_mass * np.eye(3)
        Minv[9:12, 9:12] = b.inv_inertia_world

        for _ in range(6):
            rA = qrot(a.orient, self.rA_local)
            rB = qrot(b.orient, self.rB_local)
            pA = a.pos + rA
            pB = b.pos + rB
            C = pB - pA
            self.anchor_error = float(np.linalg.norm(C))

            aW = qrot(a.orient, self.axis_local_a)
            bW = qrot(b.orient, self.axis_local_a)
            self.axis_error = float(np.linalg.norm(np.cross(aW, bW)))

            # --- build 6x6 Jacobian (point rows 0-2, alignment rows 3-5) ---
            J = np.zeros((6, 12))
            I3 = np.eye(3)
            # point: Cdot = -vA + rA x wA + vB - rB x wB
            J[0:3, 0:3] = -I3
            J[0:3, 3:6] = _skew(rA)
            J[0:3, 6:9] = I3
            J[0:3, 9:12] = -_skew(rB)
            # alignment: C = aW x bW
            # Cdot = aW (bW . wA) - wA (aW . bW)  +  wB (aW . bW) - bW (aW . wB)
            dot = float(aW @ bW)
            J[3:6, 3:6] = np.outer(aW, bW) - dot * I3
            J[3:6, 9:12] = dot * I3 - np.outer(bW, aW)

            # point rows rhs
            vrel_p = (b.vel + np.cross(b.omega, rB)) - (a.vel + np.cross(a.omega, rA))
            rhs_p = -(vrel_p + (beta / h) * C)
            # alignment rows rhs: drive cross(aW, bW) to zero
            C_a = np.cross(aW, bW)
            # Cdot_a already expressed via J; rhs = -C_a * (beta_a / h)
            rhs_a = -(beta / h) * C_a * 0.5  # gentle alignment drive

            # Point block: 3 equations, full 12-DOF inverse mass.
            Jp = J[0:3, :]
            Myp = Minv @ Jp.T
            lamp = np.linalg.pinv(Jp @ Myp, rcond=1e-8) @ rhs_p
            dup = Myp @ lamp
            a.vel += dup[0:3]
            a.omega += dup[3:6]
            b.vel += dup[6:9]
            b.omega += dup[9:12]

            # Alignment block: rank-2, solved against the ANGULAR inverse
            # mass alone. A correction here must not touch linear velocity,
            # or the point rows chase it and the pair resonates — that loop
            # is what tilts a servo-driven hinge apart (measured: anchor
            # error 0.01 m growing to 125 m within ~26 s of drive, and the
            # eruption came earlier the stronger the coupled correction
            # was). Angular-only keeps the full constraint strength while
            # cutting the feedback path; recovery from an impulse kick is
            # also cleaner than the coupled form (10 deg wobble vs 19).
            Ja = np.hstack([J[3:6, 3:6], J[3:6, 9:12]])
            Mr = np.zeros((6, 6))
            Mr[0:3, 0:3] = a.inv_inertia_world
            Mr[3:6, 3:6] = b.inv_inertia_world
            Mra = Mr @ Ja.T
            lama = np.linalg.pinv(Ja @ Mra, rcond=1e-8) @ rhs_a
            dua = Mra @ lama
            a.omega += dua[0:3]
            b.omega += dua[3:6]

        # ---- angular limits about the hinge axis ----
        if self.limits is not None:
            lo, hi = self.limits
            rel = self.rel_angle
            wrel = self.rel_omega_axis()
            aW = self.hinge_axis()
            kA = float(aW @ (a.inv_inertia_world @ aW))
            kB = float(aW @ (b.inv_inertia_world @ aW))
            kmass = kA + kB
            if kmass <= 0.0:
                return
            target_w = None
            if rel < lo:
                target_w = -(0.3 / h) * (rel - lo)
            elif rel > hi:
                target_w = -(0.3 / h) * (rel - hi)
            if target_w is not None:
                lam = (target_w - wrel) / kmass
                b.omega += lam * (b.inv_inertia_world @ aW)
                a.omega -= lam * (a.inv_inertia_world @ aW)


def _perpendicular(axis):
    """Any unit vector perpendicular to `axis`."""
    other = np.eye(3)[int(np.argmin(np.abs(axis)))]
    v = np.cross(axis, other)
    return v / max(1e-12, float(np.linalg.norm(v)))


def _skew(r):
    """Cross-product matrix: skew(r) @ v = r x v."""
    return np.array([
        [0.0, -r[2], r[1]],
        [r[2], 0.0, -r[0]],
        [-r[1], r[0], 0.0],
    ])