"""PSFRA robot scene, 3D — a servo-driven arm in a robot cell.

    cd /home/joao/Projects/psfra
    /home/joao/Projects/.venv/bin/python -m psfra script3d examples/robot3d.py \
        --seconds 24 --frames robot3d.gif --view 8000

z is up. A gantry column carries a beam; from its end hangs a two-link
arm — shoulder and elbow — over a workbench. The arm sweeps sideways
along the bench and nudges the rubber ball; foam cubes ride along as
scenery. A head box with dark eyes sits on top, so the cell reads as a
robot rather than a crane.

Design notes, learned the hard way (do not re-derive):

* The arm hangs, it does not stand. An upright serial cantilever of
  heavy links diverges in this solver within seconds — anchor drift
  compounds down the chain and the velocity-level joint constraints
  cannot recover the position error of a tipping column. A hanging arm
  is a pendulum: gravity pulls every link taut against its pivot. The
  two-link geometry below is the showcase's — the most stable shape
  this engine has for a servo-driven arm.
* Three joints plus a wide paddle end-effector was tried first and did
  not survive servo drive: the shoulder servo, scaled to the upper arm's
  own inertia, cannot hold the whole chain against gravity (17 N·m of
  load against 15 N·m of torque) — it strains and stalls. (Its ~20 s
  eruption was probably the joint-drift bug too, since fixed.) Two
  links, moderate masses, k=120 servos.
* The workbench runs along y, under the arm's swing, with its top 0.1 m
  below the forearm's lowest point: the arm sweeps over the bench and
  the ball, never into the steel. A steel link touching a static body
  at speed is the one contact that launches the whole chain.
* The drift this scene used to suffer — anchor error creeping to metres
  after ~25 s of servo drive, then the chain letting go — was an engine
  bug, fixed in RevoluteJoint3D.solve: the alignment rows are now
  solved against the angular inertia alone, instead of inside one
  coupled least-squares whose feedback loop resonated. The arm holds
  sub-centimetre indefinitely; verified 90 s in this scene, 120 s on a
  bare two-link bench, 110/110 tests green.
"""
import math

import numpy as np

from psfra.bodies3d import Body3D
from psfra.materials import FOAM, RUBBER, STEEL, WOOD, Material
from psfra.shapes3d import Box3D, Sphere3D

DARK = Material("dark_panel", friction=0.5, density=1.0, color=(38, 40, 46))

# ---- layout (z heights) ---------------------------------------------------
# column     0.00 .. 4.50 at x = -1.7, static
# beam       4.30 .. 4.60 from the column to x = 0, static — bottom clear
#            of the upper arm's corner sweep (they peak at z~4.21)
# head       4.52 .. 4.98 on the beam end, above the shoulder
# shoulder   anchor (0, 0, 4.15), axis x — the arm sweeps in the y-z plane
# upper arm  2.35 .. 4.15 hanging (top at the pivot, showcase geometry)
# elbow      anchor (0, 0, 2.35); forearm top 0.15 below it
# forearm    1.00 .. 2.20 hanging — the lowest point of the arm
# bench top  0.90, running along y under the swing

BENCH_TOP = 0.90
SWEEP_PERIOD = 0.9     # rad/s of the shoulder; slow keeps contacts gentle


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

    # ---- the cell: column, beam, head ----
    world.add_box((0.40, 0.50, 4.5), pos=(-1.7, 0.0, 2.25), static=True,
                  material=STEEL, name="column")
    world.add_box((0.80, 0.90, 0.12), pos=(-1.7, 0.0, 0.06), static=True,
                  material=STEEL, name="column_foot")
    world.add_box((1.75, 0.30, 0.30), pos=(-0.85, 0.0, 4.45), static=True,
                  material=STEEL, name="beam")
    # shoulder mount, directly above the pivot (showcase's post) — its
    # bottom sits at 4.30, above the reach of the upper arm's corners at
    # the ends of the sweep (they rise to z~4.21), so the swing never
    # scrapes it
    world.add_box((0.30, 0.30, 0.30), pos=(0.0, 0.0, 4.45), static=True,
                  material=STEEL, name="shoulder_mount")
    # the head, and two dark eyes on its forward face
    world.add_box((0.55, 0.48, 0.46), pos=(0.0, 0.0, 4.75), static=True,
                  material=DARK, name="head")
    for sy in (-0.13, 0.13):
        world.add_box((0.05, 0.10, 0.10), pos=(0.29, sy, 4.80), static=True,
                      material=DARK, name="eye")

    # ---- the workbench: runs along y, under the arm's swing ----
    world.add_box((1.4, 2.8, 0.10), pos=(0.0, 0.0, BENCH_TOP - 0.05),
                  static=True, material=WOOD, name="bench_top")
    for sx in (-0.55, 0.55):
        for sy in (-1.2, 1.2):
            world.add_box((0.10, 0.10, BENCH_TOP - 0.10),
                          pos=(sx, sy, (BENCH_TOP - 0.10) / 2.0),
                          static=True, material=WOOD, name="bench_leg")
    # low end stops, so the ball stays on the bench; the arm passes far
    # above them at the ends of its swing
    for sy in (-1.35, 1.35):
        world.add_box((1.4, 0.08, 0.20), pos=(0.0, sy, BENCH_TOP + 0.10),
                      static=True, material=WOOD, name="bench_stop")

    # ---- the arm: the showcase's two-link geometry, repositioned ----
    axis = (1.0, 0.0, 0.0)
    mount = [b for b in world.bodies if b.name == "shoulder_mount"][0]

    upper = world.add_box((0.22, 0.22, 1.8), pos=(0.0, 0.0, 3.25),
                          material=STEEL, density=7.8, name="upper_arm")
    world.shoulder = world.add_revolute(mount, upper, anchor=(0.0, 0.0, 4.15),
                                        axis=axis, motor=servo(upper, axis),
                                        limits=(-1.2, 1.2), name="shoulder")

    fore = world.add_box((0.26, 0.26, 1.2), pos=(0.0, 0.0, 1.6),
                         material=STEEL, density=7.8, name="forearm")
    world.elbow = world.add_revolute(upper, fore, anchor=(0.0, 0.0, 2.35),
                                     axis=axis, motor=servo(fore, axis),
                                     limits=(-0.7, 0.7), name="elbow")

    # ---- parts on the bench ----
    # the ball sits at y=0.55, in the swing path but clear of the arm's
    # starting pose (hanging vertical at y=0, it would start 0.18 m inside
    # a ball at y=0 and repair_overlaps would fire the ball on frame one).
    # The forearm passes over it mid-sweep and nudges it: one light
    # dynamic body, the kind of contact the engine handles.
    world.add_body(Body3D(Sphere3D(0.14, density=1.2),
                          pos=(0.0, 0.55, BENCH_TOP + 0.14),
                          material=RUBBER, name="ball"))
    # foam cubes as scenery, offset in x clear of the tip's plane so the
    # arm never touches them
    world.add_body(Body3D(Box3D((0.20, 0.20, 0.20), density=0.25),
                          pos=(0.38, -0.75, BENCH_TOP + 0.10),
                          material=FOAM, name="cube1"))
    world.add_body(Body3D(Box3D((0.16, 0.16, 0.16), density=0.25),
                          pos=(-0.38, 0.80, BENCH_TOP + 0.08),
                          material=FOAM, name="cube2"))


def step(world, dt):
    t = world.time

    # sweep the shoulder along the bench, fold and unfold the elbow —
    # the showcase's motion, a touch slower
    world.shoulder.set_motor(target=math.sin(t * SWEEP_PERIOD + 1.2) * 0.55)
    world.elbow.set_motor(target=math.sin(t * 1.3 + 0.7) * 0.35)


def teardown():
    pass