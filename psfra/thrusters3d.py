"""3D thrusters with rotation-thrust curves.

Same idea as the 2D `Thruster`: an rpm setpoint maps through a curve to a
thrust magnitude, applied as a force at a body-frame anchor along a
body-frame direction. `direction_local=(0, 0, 1)` pushes the body upward.
"""
import numpy as np

from .quat3 import qrot
from .thrusters import ThrustCurve  # reuse the 2D curve (it is dimension-agnostic)


class Thruster3D:
    def __init__(self, body, anchor_local=(0.0, 0.0, 0.0),
                 direction_local=(0.0, 0.0, 1.0), curve=None,
                 rpm_range=(0.0, 1000.0), max_torque=0.0,
                 torque_axis_local=(0.0, 0.0, 1.0), name=""):
        """
        body              : the body this thruster is mounted on
        anchor_local      : mount point in body frame
        direction_local   : direction of the applied force, body frame
        curve             : ThrustCurve / callable(rpm)->thrust, or None for
                            a linear 0..20N curve over rpm_range
        rpm_range         : (min, max) rpm this thruster accepts
        max_torque        : if > 0, extra torque (Nm) about torque_axis_local,
                            scaled by the rpm fraction
        """
        self.body = body
        self.anchor_local = np.asarray(anchor_local, dtype=float)
        d = np.asarray(direction_local, dtype=float)
        self.direction_local = d / max(1e-12, float(np.linalg.norm(d)))
        self.rpm_range = (float(rpm_range[0]), float(rpm_range[1]))
        self.max_torque = float(max_torque)
        self.torque_axis_local = np.asarray(torque_axis_local, dtype=float)
        self.name = name
        self.input = self.rpm_range[0]
        self.last_thrust = 0.0

        if curve is None:
            lo, hi = self.rpm_range
            self.curve = ThrustCurve([lo, hi], [0.0, 20.0])
        else:
            self.curve = curve

    def thrust(self, rpm=None):
        r = self.input if rpm is None else rpm
        r = min(self.rpm_range[1], max(self.rpm_range[0], r))
        return self.curve(r)

    def world_direction(self):
        return qrot(self.body.orient, self.direction_local)

    def world_anchor(self):
        return self.body.pos + qrot(self.body.orient, self.anchor_local)

    def apply(self):
        """Apply force (and optional torque) to the body. One call per substep."""
        f_mag = self.thrust()
        self.last_thrust = f_mag
        d = self.world_direction()
        self.body.apply_force(d * f_mag, self.world_anchor())
        if self.max_torque > 0.0:
            frac = self.input / max(1e-9, self.rpm_range[1])
            axis_w = qrot(self.body.orient, self.torque_axis_local)
            self.body.apply_torque(axis_w * (self.max_torque * frac))
        return f_mag