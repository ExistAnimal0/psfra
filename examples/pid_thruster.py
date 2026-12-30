"""PID-controlled propeller — from the "PSFRA Thrust" email.

A box with a main thruster holds a target altitude: a PID reads the height
error and writes the thruster's rpm setpoint through a rotation-thrust
curve. Run with:

    cd /home/joao/Projects/psfra
    /home/joao/Projects/.venv/bin/python -m psfra script examples/pid_thruster.py --frames pid.gif
"""
from psfra.bodies import Body
from psfra.control import PID
from psfra.materials import WOOD
from psfra.shapes import Polygon, box_verts
from psfra.thrusters import Thruster, ThrustCurve


def setup(world):
    world.add_ground()
    body = Body(Polygon(box_verts(0.8, 0.8)), material=WOOD,
                pos=(4.0, 0.4), name="pid_lander")
    world.add_body(body)
    thruster = Thruster(
        body,
        anchor_local=(0.0, -0.4),

        curve=ThrustCurve([0, 250, 500, 750, 1000],
                          [0.0, 4.0, 12.0, 22.0, 30.0]),
        rpm_range=(0.0, 1000.0),
        name="pid_thruster",
    )
    world.add_thruster(thruster)

    world.pid_body = body
    world.pid_thruster = thruster
    world.pid_target_alt = 5.0
    world.pid = PID(kp=60.0, ki=8.0, kd=30.0, out_min=0.0, out_max=1000.0)


def step(world, dt):
    y = world.pid_body.pos[1]
    err = world.pid_target_alt - y
    world.pid_thruster.input = world.pid.update(err, dt)