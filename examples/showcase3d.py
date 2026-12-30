"""PSFRA showcase, 3D — the same kind of scene, in the 3D engine.

    cd /home/joao/Projects/psfra
    /home/joao/Projects/.venv/bin/python -m psfra script3d examples/showcase3d.py \
        --realtime --seconds 300 --view 8000

z is up. Four things running at once, so the stream never settles:

* a supported ramp feeding spheres and blocks of mixed materials into the pit
* a two-link hinge arm sweeping over it, retargeted every step
* a PID thruster holding a hover at a fixed height
* a hopper that drops a new body every few seconds and recycles the oldest
"""
import math
import random

import numpy as np

from psfra.bodies3d import Body3D
from psfra.control import PID
from psfra.materials import RUBBER, STEEL, WOOD, FOAM, ICE, GLASS
from psfra.quat3 import qaxis_angle
from psfra.shapes3d import Box3D, Sphere3D
from psfra.thrusters import ThrustCurve
from psfra.thrusters3d import Thruster3D

MAX_LIVE = 14
DROP_EVERY = 2.5
DROP_X = (0.4, 1.4)   # the high end of the ramp: bodies roll down into the pit
DROP_Z = 4.2          # short fall, so landing speed stays under one step's resolution
ESCAPE_Z = -2.0       # below the ground: the body tunnelled through and is gone
PIT_X = (-5.6, -3.6)  # open ground past the ramp's low end, where they collect
HOVER_X = -5.0        # above the pit, clear of every static prop

# (material, density) — 3D masses come from the density argument
MATERIALS = ((RUBBER, 1.2), (ICE, 0.9), (GLASS, 2.5), (WOOD, 0.7),
             (FOAM, 0.25), (STEEL, 7.8))

RAMP = (-1.0, 0.0, 1.35)   # deck centre
TILT = -0.34              # rotation about y: the deck rises towards +x, so
                          # it slopes down towards -x and into the pit


def servo(body, axis, k=120.0):
    """PD gains scaled to the link's inertia about the hinge axis.

    A fixed kp on a light link saturates and the hinge drags; scaled gains
    track the target instead.
    """
    a = np.asarray(axis, dtype=float)
    inertia = 1.0 / max(1e-9, float(a @ (body.inv_inertia_world @ a)))
    kp = k * inertia
    return {"kp": kp, "kd": 2.0 * math.sqrt(kp * inertia),
            "max_torque": 1.2 * k * inertia}


def setup(world):
    # 60 Hz: the 3D scene is heavier than the 2D one, and at 120 Hz it does
    # not keep up with a wall clock
    world.dt = 1 / 60.0

    world.add_ground()

    ramp_orient = qaxis_angle((0.0, 1.0, 0.0), TILT)
    world.add_box((5.0, 1.2, 0.35), pos=RAMP,
                  orient=ramp_orient, static=True, material=STEEL, name="ramp")
    world.add_box((2.6, 1.0, 0.25), pos=(4.2, 0.0, 1.05), static=True,
                  material=WOOD, name="shelf")

    # supports, so the ramp and shelf read as built rather than floating
    ax, az = math.cos(TILT), -math.sin(TILT)      # ramp axis towards +x
    for s in (-2.5, 0.0, 2.5):
        top = RAMP[2] + s * az                    # tall at the high end
        world.add_box((0.25, 0.25, top), pos=(RAMP[0] + s * ax, 0.0, top / 2.0),
                      static=True, material=STEEL, name="ramp_leg")
    for x in (3.2, 5.2):
        world.add_box((0.25, 0.25, 0.925), pos=(x, 0.0, 0.4625), static=True,
                      material=WOOD, name="shelf_leg")

    # ---- hinge on a fixed post, two links, servo-driven ----
    # clear of the deck above, and of the pit below
    AXIS_X = 2.3
    post = world.add_box((0.3, 0.3, 0.3), pos=(AXIS_X, 0.0, 4.35), static=True,
                         material=STEEL, name="post")
    arm1 = world.add_box((0.22, 0.22, 1.8), pos=(AXIS_X, 0.0, 3.25),
                         material=STEEL, density=7.8, name="arm1")
    # arm2's top edge sits 0.15 m below the elbow pivot, so its corners clear
    # arm1 through the whole sweep instead of pivoting into it
    arm2 = world.add_box((0.20, 0.20, 1.4), pos=(AXIS_X, 0.0, 1.5),
                         material=STEEL, density=7.8, name="arm2")
    axis = (1.0, 0.0, 0.0)
    world.arm1 = world.add_revolute(post, arm1, anchor=(AXIS_X, 0.0, 4.15),
                                    axis=axis, motor=servo(arm1, axis),
                                    limits=(-1.2, 1.2), name="shoulder")
    world.arm2 = world.add_revolute(arm1, arm2, anchor=(AXIS_X, 0.0, 2.35),
                                    axis=axis, motor=servo(arm2, axis),
                                    limits=(-0.7, 0.7), name="elbow")

    # ---- PID hover ----
    hover = world.add_box((0.7, 0.7, 0.7), pos=(HOVER_X, 0.0, 2.0),
                          material=WOOD, density=0.7, name="hover")
    world.hover = hover
    world.hover_thruster = world.add_thruster(
        Thruster3D(hover, anchor_local=(0.0, 0.0, -0.35),
                   direction_local=(0.0, 0.0, 1.0),
                   curve=ThrustCurve([0, 250, 500, 750, 1000],
                                     [0.0, 4.0, 12.0, 22.0, 30.0]),
                   rpm_range=(0.0, 1000.0), name="hover_thruster"))
    world.hover_target = 3.2
    # gains matched to the thrust curve: a lower kp leaves the craft
    # hovering at whatever thrust its error happens to buy
    world.hover_pid = PID(kp=240.0, ki=60.0, kd=90.0, out_min=0.0,
                          out_max=1000.0)

    world.rng = random.Random(7)
    world.spawned = []
    world.last_drop = -DROP_EVERY


def _drop(world):
    rng = world.rng
    x = rng.uniform(*DROP_X)
    y = rng.uniform(-0.5, 0.5)
    mat, rho = rng.choice(MATERIALS)
    if rng.random() < 0.5:
        body = Body3D(Sphere3D(rng.uniform(0.18, 0.34), density=rho),
                      pos=(x, y, DROP_Z), material=mat, name="drop")
    else:
        s = rng.uniform(0.3, 0.5)
        axis = np.array([rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0),
                         rng.uniform(-0.3, 0.3)])
        orient = qaxis_angle(axis, rng.uniform(0.0, math.pi))
        body = Body3D(Box3D((s, s, s), density=rho), pos=(x, y, DROP_Z),
                      orient=orient, material=mat, name="drop")
    # downhill, towards the pit
    body.vel = np.array([-rng.uniform(0.3, 1.2), 0.0, 0.0])
    world.add_body(body)
    world.spawned.append(body)


def _recycle(world):
    # a body that fell through the ground accelerates forever and buys
    # substeps every tick, so retire anything that has left the pit
    for body in list(world.spawned):
        if (body.pos[2] < ESCAPE_Z or abs(body.pos[0]) > 25.0
                or abs(body.pos[1]) > 25.0):
            world.spawned.remove(body)
            world.bodies.remove(body)
    while len(world.spawned) > MAX_LIVE:
        old = world.spawned.pop(0)
        world.bodies.remove(old)


def step(world, dt):
    t = world.time

    # servo arm: sweep the shoulder, flutter the elbow
    world.arm1.set_motor(target=math.sin(t * 1.2) * 0.55)
    world.arm2.set_motor(target=math.sin(t * 2.0 + 1.2) * 0.45)

    # hover: hold the height
    err = world.hover_target - world.hover.pos[2]
    world.hover_thruster.input = world.hover_pid.update(err, dt)

    if t - world.last_drop >= DROP_EVERY:
        world.last_drop = t
        _drop(world)
    _recycle(world)


def teardown():
    pass
