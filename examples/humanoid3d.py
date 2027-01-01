"""PSFRA humanoid robot scene, 3D — standing, marching in place.

    cd /home/joao/Projects/psfra
    /home/joao/Projects/.venv/bin/python -m psfra script3d examples/humanoid3d.py \
        --seconds 24 --frames humanoid3d.gif --view 8000

z is up; the robot faces +x and stands upright, marching in place: the
legs swing at the hips in antiphase, the arms counter them at the
shoulders, the head looks about, the eyes ride ball joints.

Two honest constraints shaped this design:

1. The torso is static. A robot standing on its own feet is an inverted
   pendulum; keeping it up needs a balance controller (contact/inertial
   feedback driving ankle+hip torques) which this engine does not have —
   a free-standing dynamic version topples in seconds. So the torso is
   fixed at standing height and the legs hang from it as jointed
   pendulums that march. It stands and moves; it is not dynamically
   balanced.

2. The arms and legs are ONE PIECE each, articulating only at the
   shoulder and hip. Segmenting a limb (adding an elbow or knee) forces
   a gap between the two segments — the corner of the lower segment has
   to swing clear of the upper one as the joint bends, and that sweep
   needs several centimetres of room. A gap that size reads as an
   exploded diagram, not a joint, and this engine offers no way to close
   it (a sphere capping the pivot either overlaps the swinging segment
   or sits in the gap). One-piece limbs have no internal gaps at all, so
   the robot reads as a coherent figure. The price is stiff limbs: the
   march is a leg swing, not a knee bend.

Because the legs march, the feet never touch the floor — the stance foot
stays a couple of centimetres clear, the swing foot lifts higher — so no
foot-versus-ground contact over-constrains the chain. The legs are pure
pendulums under servo drive, the configuration the decoupled revolute
solver holds indefinitely. The shoulders and hips still wear visible
static housings (sphere + yoke, sphere in the pelvis) so those two
articulations read as connected ball joints.
"""
import math

import numpy as np

from psfra.bodies3d import Body3D
from psfra.materials import FOAM, STEEL, Material
from psfra.shapes3d import Box3D, Sphere3D

DARK = Material("dark_panel", friction=0.5, density=1.0, color=(38, 40, 46))

LEG_RATE = 1.8           # rad/s of the march
ARM_RATE = 1.8           # arms counter the legs at the same cadence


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

    # ---- pelvis, torso, neck (static; fixed at standing height) ----
    # pelvis 0.94..1.12, torso 1.12..1.62, neck 1.62..1.74
    pelvis = world.add_box((0.24, 0.46, 0.18), pos=(-0.02, 0.0, 1.03),
                           static=True, material=STEEL, name="pelvis")
    torso = world.add_box((0.26, 0.42, 0.50), pos=(0.0, 0.0, 1.37),
                          static=True, material=STEEL, name="torso")
    world.add_box((0.06, 0.16, 0.16), pos=(0.14, 0.0, 1.42), static=True,
                  material=FOAM, name="core")
    world.add_box((0.10, 0.10, 0.12), pos=(0.0, 0.0, 1.68), static=True,
                  material=STEEL, name="neck")

    # ---- head: dynamic, yaw on a neck revolute ----
    head = world.add_box((0.24, 0.26, 0.26), pos=(0.0, 0.0, 1.88),
                         material=STEEL, density=2.0, name="head")
    world.neck = world.add_revolute(torso, head, anchor=(0.0, 0.0, 1.74),
                                    axis=(0.0, 0.0, 1.0),
                                    motor=servo(head, (0.0, 0.0, 1.0), k=60.0),
                                    limits=(-0.9, 0.9), name="neck_yaw")
    for side, sy in (("l", 1.0), ("r", -1.0)):
        eye = world.add_body(Body3D(Box3D((0.03, 0.05, 0.05), density=7.8),
                                    pos=(0.14, 0.06 * sy, 1.91),
                                    material=DARK, name=f"eye_{side}"))
        world.add_ball_joint(head, eye, anchor=(0.14, 0.06 * sy, 1.91),
                             name=f"eye_mount_{side}")

    # ---- arms: one piece each, hanging from the shoulder ----
    # shoulder sphere + yoke are the visible articulation; the arm is a
    # single box (top 0.10 below the pivot vs the 0.07 sphere) that swings
    # as one, so there is no elbow gap to read as an exploded joint.
    axis = (0.0, 1.0, 0.0)
    for side, sy in (("l", 1.0), ("r", -1.0)):
        y = 0.30 * sy
        world.add_body(Body3D(Sphere3D(0.07, density=2.0),
                              pos=(0.0, y, 1.54), material=STEEL,
                              dynamic=False, name=f"shoulder_{side}"))
        world.add_box((0.08, 0.12, 0.12), pos=(0.0, 0.24 * sy, 1.54),
                      static=True, material=STEEL, name=f"yoke_{side}")

        arm = world.add_box((0.11, 0.11, 0.84), pos=(0.0, y, 1.02),
                            material=STEEL, density=7.8, name=f"arm_{side}")
        setattr(world, f"shoulder_j_{side}", world.add_revolute(
            torso, arm, anchor=(0.0, y, 1.54), axis=axis,
            motor=servo(arm, axis, k=600.0),
            limits=(-1.2, 1.2), name=f"shoulder_j_{side}"))

    # ---- legs: one piece each, hanging from the hip ----
    # hip sphere in the pelvis is the visible articulation; the leg is a
    # single box (top 0.06 below the pivot vs the 0.04 sphere) that swings
    # as one — a stiff-legged march with no knee gap.
    for side, sy in (("l", 1.0), ("r", -1.0)):
        y = 0.16 * sy
        world.add_body(Body3D(Sphere3D(0.04, density=2.0),
                              pos=(0.0, y, 0.96), material=STEEL,
                              dynamic=False, name=f"hip_{side}"))

        leg = world.add_box((0.13, 0.13, 0.88), pos=(0.0, y, 0.46),
                            material=STEEL, density=7.8, name=f"leg_{side}")
        setattr(world, f"hip_j_{side}", world.add_revolute(
            pelvis, leg, anchor=(0.0, y, 0.96), axis=axis,
            motor=servo(leg, axis, k=600.0),
            limits=(-0.45, 0.45), name=f"hip_j_{side}"))


def step(world, dt):
    t = world.time
    s = t * LEG_RATE
    sw = math.sin(s)

    # march: legs swing in antiphase (stiff legs — one forward, one back)
    world.hip_j_l.set_motor(target=0.32 * sw)
    world.hip_j_r.set_motor(target=-0.32 * sw)

    # arms counter the legs (opposite arm forward with the opposite leg)
    world.shoulder_j_l.set_motor(target=-0.38 * sw)
    world.shoulder_j_r.set_motor(target=0.38 * sw)

    # the head looks slowly from side to side
    world.neck.set_motor(target=math.sin(t * 0.45) * 0.7)


def teardown():
    pass