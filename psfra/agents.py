"""Agents: a body, a neural-net brain, and thrusters/joints as actuators.

The NN's outputs drive the registered thrusters (mapped over their rpm
range) and revolute joints (mapped to angular-velocity targets). Override
`obs_fn` to give an agent eyes — e.g. a camera render or raycasts.
"""
import numpy as np


def default_obs(world, agent):
    b = agent.body
    angle_norm = ((b.angle + np.pi) % (2.0 * np.pi)) / np.pi - 1.0
    return np.array([
        b.pos[1] / 10.0,
        b.vel[1] / 10.0,
        b.vel[0] / 10.0,
        angle_norm,
        b.omega / 5.0,
    ])


class Agent:
    def __init__(self, body, nn, thrusters=(), joints=(), obs_fn=None,
                 name="agent", max_omega=4.0):
        n_act = len(thrusters) + len(joints)
        if nn.sizes[-1] != n_act:
            raise ValueError(
                f"NN output dim {nn.sizes[-1]} != actuators {n_act} "
                f"({len(thrusters)} thrusters + {len(joints)} joints)")
        self.body = body
        self.nn = nn
        self.thrusters = list(thrusters)
        self.joints = list(joints)
        self.obs_fn = obs_fn or default_obs
        self.name = name
        self.max_omega = float(max_omega)
        self.score = 0.0
        self.done = False
        self.t = 0.0
        self.last_actions = np.zeros(n_act)

    @property
    def obs_dim(self):
        return self.nn.sizes[0]

    def observe(self, world):
        return np.asarray(self.obs_fn(world, self), dtype=float)

    def act(self, world):
        x = self.observe(world)
        a = np.asarray(self.nn.forward(x), dtype=float)
        self.last_actions = a
        for i, thr in enumerate(self.thrusters):
            lo, hi = thr.rpm_range
            frac = float(np.clip(a[i] * 0.5 + 0.5, 0.0, 1.0))
            thr.input = lo + frac * (hi - lo)
        for k, j in enumerate(self.joints):
            j.set_motor(omega=float(a[len(self.thrusters) + k])
                        * self.max_omega)

    def step(self, world):
        """Act, then advance the world one step."""
        if self.done:
            return
        self.act(world)
        world.step()
        self.t += world.dt