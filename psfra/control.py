"""Small control helpers — e.g. a PID you can wire to a thruster."""
import numpy as np


class PID:
    def __init__(self, kp=1.0, ki=0.0, kd=0.0,
                 out_min=-np.inf, out_max=np.inf, i_limit=None):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.out_min = float(out_min)
        self.out_max = float(out_max)
        self.i_limit = i_limit
        self.reset()

    def reset(self):
        self._i = 0.0
        self._prev_err = None

    def update(self, error, dt):
        if dt <= 0:
            return self._clamp()
        self._i += error * dt
        if self.i_limit is not None:
            self._i = float(np.clip(self._i, -self.i_limit, self.i_limit))
        deriv = 0.0 if self._prev_err is None else (error - self._prev_err) / dt
        self._prev_err = error
        out = self.kp * error + self.ki * self._i + self.kd * deriv
        return self._clamp(out)

    def _clamp(self, out=None):
        if out is None:
            out = 0.0
        return float(min(self.out_max, max(self.out_min, out)))