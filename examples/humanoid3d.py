"""PSFRA humanoid robot scene, 3D — seated, with moving legs.

    cd /home/joao/Projects/psfra
    /home/joao/Projects/.venv/bin/python -m psfra script3d examples/humanoid3d.py \
        --seconds 24 --frames humanoid3d.gif --view 8000

z is up; the robot faces +x and sits on a bench. The lower body is
jointed and MOVES: thighs hinge at the hips, shins at the knees, and
the legs swing in antiphase like a person kicking their legs on a
bench. Standing was the old design's compromise — a standing frame is
a balance problem this engine has no controller for — but seated, the
legs need no balance and swing freely.

The head turns on a neck yaw revolute; the eyes ride ball joints at
their own centres of mass; each arm hangs from the torso on a
shoulder + elbow revolute.

The "rotators" — every revolute now wears a visible static housing:
a sphere capping the pivot plus a yoke bridging it to the body
(shoulders), or the sphere seated in the pelvis corner (hips). The
limb hangs a fixed distance below the pivot, so the clearance between
limb and housing is rotation-invariant: the arm's top face sits 0.10
from the shoulder pivot against a 0.07 housing (0.03 clear), the
thigh's rear face 0.08 from the hip pivot against a 0.06 housing
(0.02 clear). No gap at the joints to stare at, and nothing to
collide with at any joint angle.

Joint ranges are clearance-derived, not guessed:

* Knee (0.18, 0.78): past ~0.8 rad the shin's top corner swings up
  into the thigh's underside — the showcase's 0.15 top-gap pattern
  only buys ~0.75 rad of bend before the corner crosses the parent's
  bottom plane. The 0.18 floor keeps the shin's bottom 5 cm clear of
  the ground at the lowest hip position.
* Hip (-0.40, +0.05): the thigh may lift (negative) but barely press
  down — the shins already hang to 0.07 above the floor at rest.
* Shoulder/elbow as before; servos sized against the real distal load,
  not the link's own inertia (shoulders+hips k=600, elbows+knees 400).
"""
import math

import numpy as np

from psfra.bodies3d import Body3D
from psfra.materials import FOAM, RUBBER, STEEL, Material
from psfra.shapes3d import Box3D, Sphere3D

DARK = Material("dark_panel", friction=0.5, density=1.0, color=(38, 40, 46))

LEG_RATE = 1.1           # rad/s of the leg swing
ARM_RATE = 0.9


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

    # ---- the bench ----
    # seat narrow (y ±0.20) and pulled back (front edge x=0.25): the arms
    # hang at y 0.245..0.355 and the shins swing from x≈0.49 — these
    # clearances make limb-vs-bench contact structurally impossible
    world.add_box((0.60, 0.40, 0.08), pos=(-0.05, 0.0, 0.51), static=True,
                  material=STEEL, name="seat")
    for sx in (-0.25, -0.05):
        for sy in (-0.16, 0.16):
            world.add_box((0.08, 0.08, 0.47), pos=(sx, sy, 0.235),
                          static=True, material=STEEL, name="bench_leg")

    # ---- pelvis, torso, neck (static; the robot sits on the bench) ----
    pelvis = world.add_box((0.24, 0.46, 0.18), pos=(-0.02, 0.0, 0.64),
                           static=True, material=STEEL, name="pelvis")
    torso = world.add_box((0.26, 0.42, 0.50), pos=(0.0, 0.0, 0.98),
                          static=True, material=STEEL, name="torso")
    world.add_box((0.06, 0.16, 0.16), pos=(0.14, 0.0, 1.03), static=True,
                  material=FOAM, name="core")
    world.add_box((0.10, 0.10, 0.12), pos=(0.0, 0.0, 1.29), static=True,
                  material=STEEL, name="neck")

    # ---- head: dynamic, yaw on a neck revolute ----
    head = world.add_box((0.24, 0.26, 0.26), pos=(0.0, 0.0, 1.49),
                         material=STEEL, density=2.0, name="head")
    world.neck = world.add_revolute(torso, head, anchor=(0.0, 0.0, 1.35),
                                    axis=(0.0, 0.0, 1.0),
                                    motor=servo(head, (0.0, 0.0, 1.0), k=60.0),
                                    limits=(-0.9, 0.9), name="neck_yaw")
    for side, sy in (("l", 1.0), ("r", -1.0)):
        eye = world.add_body(Body3D(Box3D((0.03, 0.05, 0.05), density=7.8),
                                    pos=(0.14, 0.06 * sy, 1.52),
                                    material=DARK, name=f"eye_{side}"))
        world.add_ball_joint(head, eye, anchor=(0.14, 0.06 * sy, 1.52),
                             name=f"eye_mount_{side}")

    # ---- arms: static rotator housing + shoulder/elbow revolutes ----
    axis = (0.0, 1.0, 0.0)
    for side, sy in (("l", 1.0), ("r", -1.0)):
        y = 0.30 * sy
        # housing: sphere capping the pivot, yoke bridging to the torso
        world.add_body(Body3D(Sphere3D(0.07, density=2.0),
                              pos=(0.0, y, 1.13), material=STEEL,
                              dynamic=False, name=f"shoulder_{side}"))
        world.add_box((0.08, 0.12, 0.12), pos=(0.0, 0.24 * sy, 1.13),
                      static=True, material=STEEL, name=f"yoke_{side}")

        upper = world.add_box((0.11, 0.11, 0.40), pos=(0.0, y, 0.83),
                              material=STEEL, density=7.8,
                              name=f"upper_{side}")
        setattr(world, f"shoulder_j_{side}", world.add_revolute(
            torso, upper, anchor=(0.0, y, 1.13), axis=axis,
            motor=servo(upper, axis, k=600.0),
            limits=(-1.2, 1.2), name=f"shoulder_j_{side}"))

        fore = world.add_box((0.10, 0.10, 0.37), pos=(0.0, y, 0.375),
                             material=STEEL, density=7.8, name=f"fore_{side}")
        setattr(world, f"elbow_{side}", world.add_revolute(
            upper, fore, anchor=(0.0, y, 0.66), axis=axis,
            motor=servo(fore, axis, k=400.0),
            limits=(-0.7, 0.7), name=f"elbow_{side}"))

    # ---- legs: static hip housings seated in the pelvis corners,
    #      thigh hinges at the hip, shin at the knee ----
    for side, sy in (("l", 1.0), ("r", -1.0)):
        y = 0.16 * sy
        world.add_body(Body3D(Sphere3D(0.06, density=2.0),
                              pos=(0.10, y, 0.58), material=STEEL,
                              dynamic=False, name=f"hip_{side}"))

        thigh = world.add_box((0.40, 0.13, 0.13), pos=(0.38, y, 0.615),
                              material=STEEL, density=7.8,
                              name=f"thigh_{side}")
        setattr(world, f"hip_j_{side}", world.add_revolute(
            pelvis, thigh, anchor=(0.10, y, 0.58), axis=axis,
            motor=servo(thigh, axis, k=600.0),
            limits=(-0.40, 0.05), name=f"hip_j_{side}"))

        shin = world.add_box((0.12, 0.12, 0.40), pos=(0.55, y, 0.265),
                             material=STEEL, density=7.8, name=f"shin_{side}")
        setattr(world, f"knee_{side}", world.add_revolute(
            thigh, shin, anchor=(0.55, y, 0.615), axis=axis,
            motor=servo(shin, axis, k=400.0),
            limits=(0.18, 0.78), name=f"knee_{side}"))


def step(world, dt):
    t = world.time
    s = t * LEG_RATE

    # legs swing in antiphase: as one hip lifts (negative hinge angles
    # raise the knee end), its knee extends; the other leg mirrors
    world.hip_j_l.set_motor(target=-0.12 - 0.15 * math.sin(s))
    world.knee_l.set_motor(target=0.45 - 0.25 * math.sin(s))
    world.hip_j_r.set_motor(target=-0.12 + 0.15 * math.sin(s))
    world.knee_r.set_motor(target=0.45 + 0.25 * math.sin(s))

    # arms swing in antiphase, elbows flex a beat behind
    a = math.sin(t * ARM_RATE)
    world.shoulder_j_l.set_motor(target=a * 0.40)
    world.shoulder_j_r.set_motor(target=-a * 0.40)
    world.elbow_l.set_motor(target=0.30 + 0.25 * math.sin(t * ARM_RATE + 1.2))
    world.elbow_r.set_motor(target=0.30 + 0.25 * math.sin(t * ARM_RATE + 1.2 + math.pi))

    # the head looks slowly from side to side
    world.neck.set_motor(target=math.sin(t * 0.45) * 0.7)


def teardown():
    pass