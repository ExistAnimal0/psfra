"""Example task: thruster landing.

A box lander with one main thruster and two lateral ones; a neural net
reads proprioception and drives all three. Fitness rewards surviving,
touching down slow and upright. Used by `python -m psfra demo` and
`python -m psfra evolve`, and as a template for your own tasks.
"""
import numpy as np

from .agents import Agent
from .bodies import Body
from .materials import WOOD
from .nn import MLP
from .shapes import Polygon, box_verts
from .thrusters import Thruster, ThrustCurve
from .world import World

NN_SIZES = [5, 10, 3]
EPISODE_STEPS = 600
DT = 1.0 / 60.0


def make_landing_world():
    world = World(gravity=(0.0, -9.81), dt=DT)
    world.add_ground(width=200.0)
    return world


def make_landing_agent(params, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    nn = MLP(NN_SIZES, rng=rng, params=params)
    body = Body(Polygon(box_verts(1.0, 0.6)), material=WOOD,
                pos=(0.0, 8.0), name="lander")
    body.angle = float(rng.uniform(-0.3, 0.3))
    body.omega = float(rng.uniform(-0.6, 0.6))

    main = Thruster(body, anchor_local=(0.0, -0.3),
                    direction_local=(0.0, 1.0),
                    curve=ThrustCurve([0, 1000], [0.0, 45.0]),
                    rpm_range=(0.0, 1000.0), name="main")
    left = Thruster(body, anchor_local=(-0.5, 0.0), direction_local=(1.0, 0.0),
                    curve=ThrustCurve([0, 1000], [0.0, 15.0]),
                    rpm_range=(0.0, 1000.0), name="lat_l")
    right = Thruster(body, anchor_local=(0.5, 0.0), direction_local=(-1.0, 0.0),
                     curve=ThrustCurve([0, 1000], [0.0, 15.0]),
                     rpm_range=(0.0, 1000.0), name="lat_r")

    return Agent(body, nn, thrusters=[main, left, right], name="lander")


def _upright(angle):
    return abs(float(np.arctan2(np.sin(angle), np.cos(angle))))


def landing_episode(agent, steps=EPISODE_STEPS, on_step=None):
    """Run one episode; returns the score. `on_step(world)` is called each
    step (use it to render frames)."""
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
        speed = b.speed()
        low = b.pos[1] < 0.5
        if low and speed < 0.5 and _upright(b.angle) < 0.35:
            landed += 1
        else:
            landed = 0
        if landed > 30:
            agent.score = i * 0.01 + 50.0
            break
        if low and (speed > 4.0 or _upright(b.angle) > 1.0):
            agent.score = max(0.0, i * 0.01 - 20.0)
            break
        if b.pos[1] > 30.0 or b.pos[1] < -5.0:
            agent.score = i * 0.01
            break
        agent.score = i * 0.01
    agent.done = True
    return agent.score