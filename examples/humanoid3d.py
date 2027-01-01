"""PSFRA humanoid robot scene, 3D.

    cd /home/joao/Projects/psfra
    /home/joao/Projects/.venv/bin/python -m psfra script3d examples/humanoid3d.py \
        --seconds 24 --frames humanoid3d.gif --view 8000

(The CLI's fixed camera was framed for the 4.5 m gantry, so the committed
GIF was rendered from (3.6, -4.2, 2.4) looking at (0, 0, 1.05); in
--view mode, orbit with WASD and zoom with Q/E.)

z is up; the robot faces +x. A standing humanoid: feet, shins, thighs,
pelvis, torso and neck base are static — a standing frame is a balance
problem this engine has no controller for, so the lower body is planted
and the robot works from the waist up. The head turns on a neck yaw
revolute; each arm hangs from the torso on a shoulder + elbow revolute
(the showcase's pendulum pattern); two dark eyes ride ball joints on the
head's face.

Why it holds together (the robot3d rules, applied):

* The arms hang, never stand — pendulums, gravity taut against the
  pivots. Servo gains are scaled per joint and sized against the real
  gravity load of the whole distal chain, not the link's own inertia
  (servo() alone under-provisions: 0.15 N·m of capacity against 0.4 of
  load would stall a shoulder mid-swing). Shoulders run k=600, elbows
  k=400 — both with >1.8x margin.
* Nothing dynamic may touch a static body at speed. The eyes sit 5 mm
  off the head's face; the arm corners clear the shoulder pads through
  the whole swing; the forearms pass 2 cm outside the thighs in y, and
  with the decoupled joint solver the out-of-plane drift is zero, so
  that clearance never closes.
* The neck anchor sits at the head's base and the head floats 1 cm
  above the neck box: the yaw axis is vertical, gravity loads it not at
  all, and the point constraint simply carries the head's weight.
"""
import math

import numpy as np

from psfra.bodies3d import Body3D
from psfra.materials import FOAM, STEEL, Material
from psfra.shapes3d import Box3D

DARK = Material("dark_panel", friction=0.5, density=1.0, color=(38, 40, 46))

# ---- layout (z heights; the robot faces +x) -------------------------------
# feet    0.00 .. 0.08   shins 0.08 .. 0.50   thighs 0.50 .. 0.92  (static)
# pelvis  0.92 .. 1.10   torso 1.10 .. 1.60   neck 1.60 .. 1.72    (static)
# head    1.73 .. 1.99   dynamic, neck yaw anchor (0, 0, 1.72), axis z
# eyes    ball-jointed to the head, 5 mm off its face
# shoulders (0, ±0.30, 1.52), axis y — arms swing forward/back in x-z
# upper arm 1.37 .. 0.87 hanging (top 0.15 below the pivot)
# elbows  (0, ±0.30, 0.90); forearms 0.75 .. 0.30, tops 0.15 below
# shoulder pads (static decor) 1.50 .. 1.62, clear of the corner sweep

SHOULDER_K = 600.0
ELBOW_K = 400.0
SWING = 0.55           # shoulder amplitude, rad
SWING_RATE = 1.0       # rad/s


def servo(body, axis, k=120.0):
    """PD gains scaled to the link's inertia about the hinge axis."""
    a = np.asarray(axis, dtype=float)
    inertia = 1.0 / max(1e-9, float(a @ (body.inv_inertia_world @ a)))
    kp = k * inertia
    return {"kp": kp, "kd": 2.0 * math.sqrt(kp * inertia),
            "max_torque": 1.2 * k * inertia}


def setup(world):
    world.dt = 1 / 60.0
    world.add_ground()

    # ---- the planted lower body ----
    for sy in (1.0, -1.0):
        y = 0.16 * sy
        world.add_box((0.30, 0.14, 0.08), pos=(0.06, y, 0.04), static=True,
                      material=STEEL, name="foot")
        world.add_box((0.12, 0.12, 0.42), pos=(0.0, y, 0.29), static=True,
                      material=STEEL, name="shin")
        world.add_box((0.14, 0.14, 0.42), pos=(0.0, y, 0.71), static=True,
                      material=STEEL, name="thigh")
    world.add_box((0.24, 0.46, 0.18), pos=(0.0, 0.0, 1.01), static=True,
                  material=STEEL, name="pelvis")
    torso = world.add_box((0.26, 0.42, 0.50), pos=(0.0, 0.0, 1.35),
                          static=True, material=STEEL, name="torso")
    # chest core: a lit panel on the breast (static decor, may overlap)
    world.add_box((0.06, 0.16, 0.16), pos=(0.14, 0.0, 1.40), static=True,
                  material=FOAM, name="core")
    world.add_box((0.10, 0.10, 0.12), pos=(0.0, 0.0, 1.66), static=True,
                  material=STEEL, name="neck")

    # ---- the head: dynamic, yaw on a neck revolute ----
    head = world.add_box((0.24, 0.26, 0.26), pos=(0.0, 0.0, 1.86),
                         material=STEEL, density=2.0, name="head")
    world.neck = world.add_revolute(torso, head, anchor=(0.0, 0.0, 1.72),
                                    axis=(0.0, 0.0, 1.0),
                                    motor=servo(head, (0.0, 0.0, 1.0), k=60.0),
                                    limits=(-0.9, 0.9), name="neck_yaw")

    # eyes: 5 mm off the face, ball-jointed at their own centres of mass —
    # a ball joint with the anchor at the CoM carries the eye's weight with
    # no tipping moment, and nothing spins them
    for side, sy in (("l", 1.0), ("r", -1.0)):
        eye = world.add_body(Body3D(Box3D((0.03, 0.05, 0.05), density=7.8),
                                    pos=(0.14, 0.06 * sy, 1.89),
                                    material=DARK, name=f"eye_{side}"))
        world.add_ball_joint(head, eye, anchor=(0.14, 0.06 * sy, 1.89),
                             name=f"eye_mount_{side}")

    # ---- the arms: shoulder + elbow, mirrored ----
    axis = (0.0, 1.0, 0.0)
    for side, sy in (("l", 1.0), ("r", -1.0)):
        y = 0.30 * sy
        # shoulder pad, static decor above the arm's corner sweep
        world.add_box((0.14, 0.10, 0.12), pos=(0.0, 0.26 * sy, 1.56),
                      static=True, material=STEEL, name=f"pad_{side}")

        upper = world.add_box((0.11, 0.11, 0.50), pos=(0.0, y, 1.12),
                              material=STEEL, density=7.8,
                              name=f"upper_{side}")
        setattr(world, f"shoulder_{side}", world.add_revolute(
            torso, upper, anchor=(0.0, y, 1.52), axis=axis,
            motor=servo(upper, axis, k=SHOULDER_K),
            limits=(-1.2, 1.2), name=f"shoulder_{side}"))

        fore = world.add_box((0.10, 0.10, 0.45), pos=(0.0, y, 0.525),
                             material=STEEL, density=7.8, name=f"fore_{side}")
        setattr(world, f"elbow_{side}", world.add_revolute(
            upper, fore, anchor=(0.0, y, 0.90), axis=axis,
            motor=servo(fore, axis, k=ELBOW_K),
            limits=(-1.3, 1.3), name=f"elbow_{side}"))


def step(world, dt):
    t = world.time

    # arms swing in antiphase, elbows flex a beat behind the shoulders
    swing = math.sin(t * SWING_RATE)
    world.shoulder_l.set_motor(target=swing * SWING)
    world.shoulder_r.set_motor(target=-swing * SWING)
    world.elbow_l.set_motor(target=0.30 + 0.25 * math.sin(t * SWING_RATE + 1.2))
    world.elbow_r.set_motor(target=0.30 + 0.25 * math.sin(t * SWING_RATE + 1.2 + math.pi))

    # the head looks slowly from side to side
    world.neck.set_motor(target=math.sin(t * 0.45) * 0.7)


def teardown():
    pass