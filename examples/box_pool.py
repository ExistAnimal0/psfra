"""PSFRA box pool — 15 boxes in the air, 3 of them respawned every 5 s.

    cd /home/joao/Projects/psfra
    /home/joao/Projects/.venv/bin/python -m psfra script3d examples/box_pool.py \
        --realtime --seconds 120 --view 8000

Fifteen boxes are dropped at once in a staggered rack. Every 5 seconds the
three that have settled longest are retired and re-spawned in the air with a
new size, material and orientation, so the world always holds exactly 15
boxes and never settles.
"""
import math
import random

import numpy as np

from psfra.bodies3d import Body3D
from psfra.materials import RUBBER, STEEL, WOOD, FOAM, ICE, GLASS
from psfra.quat3 import qaxis_angle
from psfra.shapes3d import Box3D

COUNT = 15
RESPAWN_EVERY = 5.0
RESPAWN_N = 3

SPAWN_X = (-4.0, 4.0)
SPAWN_Y = (-3.0, 3.0)
SPAWN_Z = (4.0, 8.5)          # the rack: high enough to clear any pile

MATERIALS = ((RUBBER, 1.2), (ICE, 0.9), (GLASS, 2.5), (WOOD, 0.7),
             (FOAM, 0.25), (STEEL, 7.8))

GROUND_SPAN = 22.0


def _make_box(world, pos):
    """A fresh box of random size, material and orientation."""
    rng = world.rng
    mat, rho = rng.choice(MATERIALS)
    sx, sy, sz = (rng.uniform(0.35, 0.7) for _ in range(3))
    orient = qaxis_angle(np.array([rng.uniform(-1.0, 1.0),
                                   rng.uniform(-1.0, 1.0),
                                   rng.uniform(-0.4, 0.4)]),
                         rng.uniform(0.0, math.pi))
    body = Body3D(Box3D((sx, sy, sz), density=rho), pos=pos, orient=orient,
                  material=mat, name="box")
    body.vel = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), 0.0])
    return body


def _slot(world):
    rng = world.rng
    return (rng.uniform(*SPAWN_X), rng.uniform(*SPAWN_Y),
            rng.uniform(*SPAWN_Z))


def setup(world):
    # 60 Hz: a pool of 15 boxes at 120 Hz does not keep up with a wall clock
    world.dt = 1 / 60.0
    # fifteen boxes resting on the ground make ~60 contact pairs; ten solver
    # iterations per step is more than a wall clock can afford. Four keeps
    # penetration inside the material slop (measured deepest 0.006 m).
    world.iterations = 4

    world.add_ground(size=(GROUND_SPAN, GROUND_SPAN))
    world.rng = random.Random(11)

    # a staggered rack: three rows of five, so the first drop reads as a
    # grid rather than a heap
    world.pool = []
    rows = [(x, y, z) for x in (-4.0, -2.0, 0.0, 2.0, 4.0)
            for y, z in ((-3.0, 5.0), (0.0, 6.5), (3.0, 8.0))]
    for slot in rows[:COUNT]:
        body = _make_box(world, slot)
        world.add_body(body)
        world.pool.append(body)

    # the retired boxes are picked round-robin, so every box gets cycled
    world.cursor = 0
    world.next_respawn = RESPAWN_EVERY
    world.respawned = 0


def _respawn(world):
    """Retire the next RESPAWN_N boxes and re-spawn them in the air."""
    for _ in range(RESPAWN_N):
        old = world.pool[world.cursor % len(world.pool)]
        world.cursor += 1
        world.bodies.remove(old)
        fresh = _make_box(world, _slot(world))
        world.add_body(fresh)
        # keep the pool in spawn order so the cursor walks it predictively
        world.pool[(world.cursor - 1) % len(world.pool)] = fresh
        world.respawned += 1


def step(world, dt):
    if world.time >= world.next_respawn:
        world.next_respawn += RESPAWN_EVERY
        _respawn(world)


def teardown():
    pass
