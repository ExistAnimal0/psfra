"""3D task: thruster landing.

A box lander dropped from 8 m with one main thruster (up) and four lateral
ones (+x, -x, +y, -y); a neural net reads proprioception (height,
velocities, tilt, spin) and drives all five. Fitness rewards surviving,
touching down slow and upright. Used by `python -m psfra demo3d` /
`evolve3d`.
"""
import numpy as np

from .agents import Agent
from .bodies3d import Body3D
from .materials import WOOD
from .nn import MLP
from .quat3 import qaxis_angle, qrot
from .shapes3d import Box3D
from .thrusters import ThrustCurve
from .thrusters3d import Thruster3D
from .world3d import World3D

NN_SIZES = [6, 12, 5]
EPISODE_STEPS = 600
DT = 1.0 / 60.0
UP = np.array([0.0, 0.0, 1.0])


def obs3d(world, agent):
    b = agent.body
    up = qrot(b.orient, UP)
    tilt = float(np.arccos(np.clip(up[2], -1.0, 1.0))) / np.pi
    return np.array([
        b.pos[2] / 10.0,
        b.vel[2] / 10.0,
        b.vel[0] / 10.0,
        b.vel[1] / 10.0,
        tilt,
        float(np.linalg.norm(b.omega)) / 5.0,
    ])


def tilt_of(body):
    up = qrot(body.orient, UP)
    return float(np.arccos(np.clip(up[2], -1.0, 1.0)))


def make_landing_world():
    world = World3D(gravity=(0.0, 0.0, -9.81), dt=DT)
    world.add_ground(size=(60.0, 60.0))
    return world


def make_landing_agent(params, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    nn = MLP(NN_SIZES, rng=rng, params=params)
    body = Body3D(Box3D((0.8, 0.5, 0.8), density=7.0), material=WOOD,
                  pos=(0.0, 0.0, 8.0), name="lander3d")
    # small random tilt about a horizontal axis, plus some spin
    axis = rng.normal(size=3)
    axis[2] = 0.0
    axis /= max(1e-9, float(np.linalg.norm(axis)))
    body.set_orientation(qaxis_angle(axis, float(rng.uniform(-0.25, 0.25))))
    body.omega = rng.normal(size=3) * 0.3

    main = Thruster3D(body, anchor_local=(0.0, 0.0, -0.25),
                      direction_local=(0.0, 0.0, 1.0),
                      curve=ThrustCurve([0, 1000], [0.0, 45.0]),
                      rpm_range=(0.0, 1000.0), name="main")
    lat_x = Thruster3D(body, anchor_local=(-0.4, 0.0, 0.0),
                       direction_local=(1.0, 0.0, 0.0),
                       curve=ThrustCurve([0, 1000], [0.0, 12.0]),
                       rpm_range=(0.0, 1000.0), name="lat_x")
    lat_nx = Thruster3D(body, anchor_local=(0.4, 0.0, 0.0),
                        direction_local=(-1.0, 0.0, 0.0),
                        curve=ThrustCurve([0, 1000], [0.0, 12.0]),
                        rpm_range=(0.0, 1000.0), name="lat_nx")
    lat_y = Thruster3D(body, anchor_local=(0.0, -0.4, 0.0),
                       direction_local=(0.0, 1.0, 0.0),
                       curve=ThrustCurve([0, 1000], [0.0, 12.0]),
                       rpm_range=(0.0, 1000.0), name="lat_y")
    lat_ny = Thruster3D(body, anchor_local=(0.0, 0.4, 0.0),
                        direction_local=(0.0, -1.0, 0.0),
                        curve=ThrustCurve([0, 1000], [0.0, 12.0]),
                        rpm_range=(0.0, 1000.0), name="lat_ny")

    return Agent(body, nn, thrusters=[main, lat_x, lat_nx, lat_y, lat_ny],
                 obs_fn=obs3d, name="lander3d")


def landing_episode(agent, steps=EPISODE_STEPS, on_step=None):
    """Run one episode; returns the score. `on_step(world)` renders frames."""
    world = make_landing_world()
    world.add_body(agent.body)
    # share the agent's own thruster objects: the NN writes their .input,
    # the world applies them
    world.thrusters.extend(agent.thrusters)
    world.add_agent(agent)

    landed = 0
    for i in range(steps):
        b = agent.body
        agent.done = False
        world.step()
        if on_step is not None:
            on_step(world)
        speed = float(np.linalg.norm(b.vel))
        low = b.pos[2] < 0.5
        if low and speed < 0.5 and tilt_of(b) < 0.35:
            landed += 1
        else:
            landed = 0
        if landed > 30:
            agent.score = i * 0.01 + 50.0
            break
        if low and (speed > 4.0 or tilt_of(b) > 1.0):
            agent.score = max(0.0, i * 0.01 - 20.0)
            break
        if b.pos[2] > 30.0 or b.pos[2] < -5.0:
            agent.score = i * 0.01
            break
        agent.score = i * 0.01
    agent.done = True
    return agent.score