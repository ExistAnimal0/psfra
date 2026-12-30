"""Thrusters / propellers with rotation-thrust curves.

A thruster maps an rpm setpoint to a thrust magnitude through a curve
(piecewise-linear, clamped at the ends), applies it as a force at a local
anchor on a body, and can optionally add torque. The `input` attribute is
just a number — connect a PID, a script, or a neural-net output to it.
"""
import numpy as np


class ThrustCurve:
    """Piecewise-linear rotation-thrust curve: rpm -> thrust, clamped."""

    def __init__(self, rpm, thrust):
        rpm = np.asarray(rpm, dtype=float)
        thrust = np.asarray(thrust, dtype=float)
        if len(rpm) != len(thrust) or len(rpm) < 2:
            raise ValueError("curve needs matching pairs, at least 2")
        order = np.argsort(rpm)
        self.rpm = rpm[order]
        self.thrust = thrust[order]

    def __call__(self, x):
        return float(np.interp(x, self.rpm, self.thrust))

    @property
    def max_thrust(self):
        return float(self.thrust.max())


class Thruster:
    def __init__(self, body, anchor_local=(0.0, 0.0),
                 direction_local=(0.0, 1.0), curve=None,
                 rpm_range=(0.0, 1000.0), max_torque=0.0, name=""):
        """
        body            : the body this thruster is mounted on
        anchor_local    : mount point in body frame
        direction_local : unit direction of the force it applies, body frame
                          (e.g. (0, 1) fires "upward", pushing the body down;
                           (0, -1) pushes the body up)
        curve           : ThrustCurve, callable(rpm)->thrust, or None for a
                          linear 0..max curve over rpm_range
        rpm_range       : (min, max) rpm this thruster accepts
        max_torque      : if > 0, also apply this torque (Nm) scaled by rpm
        """
        self.body = body
        self.anchor_local = np.asarray(anchor_local, dtype=float)
        d = np.asarray(direction_local, dtype=float)
        self.direction_local = d / max(1e-12, float(np.hypot(*d)))
        self.rpm_range = (float(rpm_range[0]), float(rpm_range[1]))
        self.max_torque = float(max_torque)
        self.name = name
        self.input = self.rpm_range[0]   # rpm setpoint, set by you each step
        self.last_thrust = 0.0

        if curve is None:
            lo, hi = self.rpm_range
            tmax = 20.0
            self.curve = ThrustCurve([lo, hi], [0.0, tmax])
        else:
            self.curve = curve

    def thrust(self, rpm=None):
        r = self.input if rpm is None else rpm
        r = min(self.rpm_range[1], max(self.rpm_range[0], r))
        return self.curve(r)

    def world_direction(self):
        from .shapes import rotate
        return rotate(self.direction_local, self.body.angle)

    def world_anchor(self):
        return self.body.world_point(self.anchor_local)

    def apply(self):
        """Apply this thruster's force (and torque) to its body. One call
        per substep, done automatically by World.step."""
        f_mag = self.thrust()
        self.last_thrust = f_mag
        d = self.world_direction()
        self.body.apply_force(d * f_mag, self.world_anchor())
        if self.max_torque > 0.0:
            frac = self.input / max(1e-9, self.rpm_range[1])
            self.body.apply_torque(self.max_torque * frac)
        return f_mag