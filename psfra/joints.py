"""Joints — revolute (pins) with optional motors and limits.

Chaining these gives robot arms; the motor is a PD servo on the relative
angle (or relative angular velocity), so a script or a neural net can drive
each joint.
"""
import numpy as np

from .shapes import rotate


class RevoluteJoint:
    def __init__(self, a, b, anchor=None, motor=None, limits=None, name=""):
        """
        a, b      : bodies to pin together
        anchor    : world-space pin point (default: midpoint of the bodies)
        motor     : None, or dict with any of:
                        target      : desired relative angle (rad)
                        omega       : desired relative angular velocity
                        kp, kd      : servo gains (default 40, 4)
                        max_torque  : torque clamp (default 50)
        limits    : (lower, upper) relative-angle limits or None
        """
        self.a = a
        self.b = b
        self.name = name
        if anchor is None:
            anchor = (a.pos + b.pos) / 2.0
        self.anchor = np.asarray(anchor, dtype=float)
        self.rA_local = a.to_local(self.anchor)
        self.rB_local = b.to_local(self.anchor)
        self.angle_offset = b.angle - a.angle
        self.motor = motor
        self.limits = limits
        self.anchor_error = 0.0   # diagnostic: |C| after solve

    # ---- helpers ---------------------------------------------------------
    def rel_angle(self):
        return self.b.angle - self.a.angle - self.angle_offset

    def rel_omega(self):
        return self.b.omega - self.a.omega

    def world_anchor(self):
        return self.a.world_point(self.rA_local)

    def set_motor(self, target=None, omega=None):
        """Quick way for scripts/agents to retarget the servo each step."""
        if self.motor is None:
            self.motor = {"kp": 40.0, "kd": 4.0, "max_torque": 50.0}
        if target is not None:
            self.motor["target"] = target
            self.motor.pop("omega", None)
        if omega is not None:
            self.motor["omega"] = omega
            self.motor.pop("target", None)

    # ---- stepping --------------------------------------------------------
    def apply_motor(self):
        m = self.motor
        if not m:
            return
        kp = m.get("kp", 40.0)
        kd = m.get("kd", 4.0)
        max_t = m.get("max_torque", 50.0)
        if "target" in m:
            err = m["target"] - self.rel_angle()
            tau = kp * err - kd * self.rel_omega()
        elif "omega" in m:
            tau = kp * (m["omega"] - self.rel_omega()) - kd * 0.0
        else:
            return
        tau = float(np.clip(tau, -max_t, max_t))
        # A servo driving past a hard stop fights the limit solver; the two
        # amplify each other until the hinge diverges. At the stop the servo
        # damps instead of pushing.
        if self.limits is not None:
            lo, hi = self.limits
            rel = self.rel_angle()
            if (rel > hi and tau > 0.0) or (rel < lo and tau < 0.0):
                tau = float(np.clip(-kd * self.rel_omega(), -max_t, max_t))
        self.b.apply_torque(tau)
        self.a.apply_torque(-tau)

    def solve(self, h, beta=0.2):
        """Velocity-level point-to-point constraint + limits."""
        for _ in range(6):
            rA = rotate(self.rA_local, self.a.angle)
            rB = rotate(self.rB_local, self.b.angle)
            C = (self.b.pos + rB) - (self.a.pos + rA)
            self.anchor_error = float(np.hypot(C[0], C[1]))

            vrel = ((self.b.vel + np.array([-self.b.omega * rB[1],
                                            self.b.omega * rB[0]]))
                    - (self.a.vel + np.array([-self.a.omega * rA[1],
                                              self.a.omega * rA[0]])))
            bias = (beta / h) * C

            imA, imB = self.a.inv_mass, self.b.inv_mass
            iiA, iiB = self.a.inv_inertia, self.b.inv_inertia
            ax, ay = rA
            bx, by = rB
            k11 = imA + imB + iiA * ay * ay + iiB * by * by
            k12 = -iiA * ax * ay - iiB * bx * by
            k22 = imA + imB + iiA * ax * ax + iiB * bx * bx
            det = k11 * k22 - k12 * k12
            if abs(det) < 1e-12:
                return
            rhs = -(vrel + bias)
            ux = (k22 * rhs[0] - k12 * rhs[1]) / det
            uy = (-k12 * rhs[0] + k11 * rhs[1]) / det
            u = np.array([ux, uy])

            self.a.vel -= u * imA
            self.a.omega -= iiA * float(ax * uy - ay * ux)
            self.b.vel += u * imB
            self.b.omega += iiB * float(bx * uy - by * ux)

        # ---- angular limits ----
        if self.limits is not None:
            lo, hi = self.limits
            rel = self.rel_angle()
            wrel = self.rel_omega()
            kmass = self.a.inv_inertia + self.b.inv_inertia
            if kmass <= 0.0:
                return
            if rel < lo:
                target_w = -(0.3 / h) * (rel - lo)
                lam = (target_w - wrel) / kmass
                self.b.omega += lam * self.b.inv_inertia
                self.a.omega -= lam * self.a.inv_inertia
            elif rel > hi:
                target_w = -(0.3 / h) * (rel - hi)
                lam = (target_w - wrel) / kmass
                self.b.omega += lam * self.b.inv_inertia
                self.a.omega -= lam * self.a.inv_inertia