"""PSFRA showcase — a small world worth watching.

    cd /home/joao/Projects/psfra
    /home/joao/Projects/.venv/bin/python -m psfra script examples/showcase.py \
        --realtime --seconds 300 --view 8000

Four things running at once, so the stream never settles:

* a steel ramp feeding blocks and balls of mixed materials into the pit —
  rubber bounces, foam thuds, ice slides
* a two-link servo arm sweeping overhead, retargeted every step
* a PID thruster holding a hover at a fixed altitude
* a hopper that drops a new body every few seconds and recycles the oldest
"""
import math
import random

import numpy as np

from psfra.bodies import Body
from psfra.control import PID
from psfra.materials import RUBBER, STEEL, WOOD, FOAM, ICE, GLASS
from psfra.shapes import Circle, Polygon, box_verts
from psfra.thrusters import Thruster, ThrustCurve

MAX_LIVE = 16          # spawned bodies kept in play
DROP_EVERY = 2.5       # seconds of simulated time between drops
DROP_X = (-3.4, -1.6)  # hopper range, above the top of the ramp
DROP_Y = 5.6

MATERIALS = (RUBBER, ICE, GLASS, WOOD, FOAM, STEEL)


def setup(world):
    world.add_ground()

    # ramp: long axis tilted down to the right, resting above the pit
    world.add_box(5.0, 0.35, pos=(-2.1, 1.35), angle=-0.34,
                  static=True, material=STEEL, name="ramp")
    # a shelf to catch things that roll off the ramp end
    world.add_box(2.6, 0.25, pos=(3.2, 1.05), static=True,
                  material=WOOD, name="shelf")

    # supports, so the ramp and shelf read as built rather than floating
    for x, top in ((-4.45, 2.20), (-2.1, 1.35), (0.25, 0.51)):
        world.add_box(0.25, top, pos=(x, top / 2.0), static=True,
                      material=STEEL, name="ramp_leg")
    for x in (2.2, 4.2):
        world.add_box(0.25, 0.925, pos=(x, 0.4625), static=True,
                      material=WOOD, name="shelf_leg")

    # ---- hinge on a fixed post, two links, servo-driven ----
    post = world.add_box(0.3, 0.3, pos=(0.9, 4.35), static=True,
                         material=STEEL, name="post")
    arm1 = world.add_box(0.22, 1.8, pos=(0.9, 3.25), material=STEEL,
                         name="arm1")
    # arm2's top edge sits 0.15 m below the elbow pivot: its corners clear
    # arm1 through the whole sweep instead of pivoting into it
    arm2 = world.add_box(0.20, 1.4, pos=(0.9, 1.5), material=WOOD,
                         name="arm2")
    world.arm1 = world.add_joint(post, arm1, anchor=(0.9, 4.15),
                                 motor={"kp": 60.0, "kd": 6.0,
                                        "max_torque": 90.0},
                                 limits=(-1.2, 1.2), name="shoulder")
    world.arm2 = world.add_joint(arm1, arm2, anchor=(0.9, 2.35),
                                 motor={"kp": 50.0, "kd": 5.0,
                                        "max_torque": 60.0},
                                 limits=(-0.7, 0.7), name="elbow")

    # ---- PID hover ----
    hover = world.add_box(0.7, 0.7, pos=(-5.2, 1.0), material=WOOD,
                          name="hover")
    world.hover = hover
    world.hover_thruster = world.add_thruster(
        hover,
        anchor_local=(0.0, -0.35),
        curve=ThrustCurve([0, 250, 500, 750, 1000],
                          [0.0, 4.0, 12.0, 22.0, 30.0]),
        rpm_range=(0.0, 1000.0),
        name="hover_thruster",
    )
    world.hover_target = 3.4
    world.hover_pid = PID(kp=55.0, ki=7.0, kd=25.0, out_min=0.0,
                          out_max=1000.0)

    world.rng = random.Random(7)
    world.spawned = []
    world.last_drop = -DROP_EVERY


def _drop(world):
    rng = world.rng
    x = rng.uniform(*DROP_X)
    mat = rng.choice(MATERIALS)
    if rng.random() < 0.5:
        body = Body(Circle(rng.uniform(0.18, 0.34)), mat,
                    pos=(x, DROP_Y), name="drop")
    else:
        s = rng.uniform(0.3, 0.5)
        body = Body(Polygon(box_verts(s, s)), mat, pos=(x, DROP_Y),
                    angle=rng.uniform(0, math.pi), name="drop")
    body.vel = np.array([rng.uniform(0.5, 2.0), 0.0])
    world.add_body(body)
    world.spawned.append(body)


def _recycle(world):
    while len(world.spawned) > MAX_LIVE:
        old = world.spawned.pop(0)
        world.bodies.remove(old)


def step(world, dt):
    t = world.time

    # servo arm: sweep the shoulder, flutter the elbow
    world.arm1.set_motor(target=math.sin(t * 0.7) * 0.85)
    world.arm2.set_motor(target=math.sin(t * 1.15 + 1.2) * 1.0)

    # hover: hold the altitude
    err = world.hover_target - world.hover.pos[1]
    world.hover_thruster.input = world.hover_pid.update(err, dt)

    if t - world.last_drop >= DROP_EVERY:
        world.last_drop = t
        _drop(world)
    _recycle(world)


def teardown():
    pass
