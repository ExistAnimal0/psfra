import unittest

import numpy as np

from psfra import World
from psfra.bodies import Body
from psfra.materials import Material, DEFAULT, RUBBER, ICE
from psfra.shapes import Circle, Polygon, box_verts


class TestPhysics(unittest.TestCase):
    def test_box_falls_and_rests(self):
        w = World(dt=1 / 120)
        w.add_ground()
        box = w.add_box(1.0, 1.0, pos=(0.0, 5.0), name="box")
        w.run(5.0)
        self.assertGreater(box.pos[1], 0.45)
        self.assertLess(box.pos[1], 0.60)
        self.assertLess(box.speed(), 0.15)

    def test_static_body_does_not_move(self):
        w = World()
        g = w.add_ground()
        w.run(1.0)
        self.assertEqual(g.pos[1], -1.0)

    def test_bouncy_ball(self):
        w = World(dt=1 / 120)
        w.add_ground()
        bouncy = Material("bouncy", friction=0.5, restitution=0.9)
        ball = w.add_circle(0.4, pos=(0.0, 8.0), material=bouncy)
        ys = []
        for _ in range(600):
            w.step()
            ys.append(ball.pos[1])
        ys = np.array(ys)
        first_hit = int(np.argmax(ys < 0.45))
        self.assertGreater(float(ys[first_hit:].max()), 1.0,
                           "ball should bounce back up metres")

    def test_friction_stops_sliding(self):
        w = World(dt=1 / 120)
        w.add_ground()
        grippy = Material("grip", friction=2.0)
        box = w.add_box(0.5, 0.5, pos=(0.0, 0.25), material=grippy)
        box.vel[0] = 5.0
        w.run(2.0)
        self.assertGreater(box.pos[0], 0.3, "box should have slid")
        self.assertLess(box.speed(), 0.1, "friction should stop the slide")
        self.assertLess(box.pos[0], 3.0)

    def test_ice_slides_far(self):
        w = World(dt=1 / 120)
        w.add_ground()
        box = w.add_box(0.5, 0.5, pos=(0.0, 0.25), material=ICE)
        box.vel[0] = 4.0
        w.run(2.0)
        self.assertGreater(box.pos[0], 4.5, "ice should barely slow it")

    def test_circle_rests_on_ground(self):
        w = World(dt=1 / 120)
        w.add_ground()
        ball = w.add_circle(0.5, pos=(0.0, 3.0), material=RUBBER)
        w.run(4.0)
        self.assertAlmostEqual(ball.pos[1], 0.5, delta=0.05)

    def test_box_box_stack_is_stable(self):
        w = World(dt=1 / 120)
        w.add_ground()
        a = w.add_box(1.0, 1.0, pos=(0.0, 0.5))
        b = w.add_box(1.0, 1.0, pos=(0.0, 1.5))
        c = w.add_box(1.0, 1.0, pos=(0.0, 2.5))
        w.run(3.0)
        self.assertAlmostEqual(a.pos[1], 0.5, delta=0.15)
        self.assertAlmostEqual(b.pos[1], 1.5, delta=0.2)
        self.assertAlmostEqual(c.pos[1], 2.5, delta=0.25)

    def test_mass_from_density(self):
        steel = Material("s", density=7.8)
        b = Body(Polygon(box_verts(1.0, 1.0)), material=steel)
        self.assertAlmostEqual(b.mass, 7.8, places=6)
        self.assertGreater(b.inertia, 0.0)


class TestJoints(unittest.TestCase):
    def test_anchor_holds(self):
        w = World(dt=1 / 120)
        a = w.add_box(1.0, 1.0, pos=(0.0, 5.0))
        b = w.add_box(1.0, 1.0, pos=(0.8, 5.0))
        j = w.add_joint(a, b, anchor=(0.5, 5.0))
        w.run(2.0)
        self.assertLess(j.anchor_error, 0.05)
        self.assertLess(a.pos[1], 4.0, "should have fallen")




    def test_motor_drives_angle(self):
        w = World(dt=1 / 120)
        base = w.add_box(1.0, 1.0, pos=(0.0, 5.0), static=True)
        arm = w.add_box(2.0, 0.3, pos=(1.5, 5.0))
        j = w.add_joint(base, arm, anchor=(0.5, 5.0),
                        motor={"target": -1.0, "kp": 200.0, "kd": 20.0,
                               "max_torque": 500.0})
        w.run(3.0)
        self.assertAlmostEqual(j.rel_angle(), -1.0, delta=0.1)

    def test_limits(self):
        w = World(dt=1 / 120)
        base = w.add_box(1.0, 1.0, pos=(0.0, 5.0), static=True)
        arm = w.add_box(2.0, 0.3, pos=(1.5, 5.0))
        j = w.add_joint(base, arm, anchor=(0.5, 5.0),
                        limits=(-0.5, 0.5),
                        motor={"target": -2.0, "kp": 200.0, "kd": 20.0,
                               "max_torque": 500.0})
        w.run(3.0)
        self.assertGreaterEqual(j.rel_angle(), -0.55)


if __name__ == "__main__":
    unittest.main()

class TestRealtimePacing(unittest.TestCase):
    def test_run_realtime_paces_to_wall_clock(self):
        import time

        w = World(dt=1 / 60)
        w.add_ground()
        w.add_box(1.0, 1.0, pos=(0.0, 3.0))
        t0 = time.monotonic()
        w.run(0.5, realtime=True)
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, 0.40)   # slept, not raced ahead
        self.assertLess(elapsed, 3.0)
        self.assertAlmostEqual(w.time, 0.5, places=6)

    def test_default_run_still_races_ahead(self):
        import time

        w = World(dt=1 / 60)
        w.add_ground()
        w.add_box(1.0, 1.0, pos=(0.0, 3.0))
        t0 = time.monotonic()
        w.run(2.0)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertAlmostEqual(w.time, 2.0, places=6)

    def test_on_step_still_called_in_realtime(self):
        from psfra import World3D

        seen = []
        w3 = World3D(dt=1 / 60)
        w3.add_ground()
        w3.add_box((1.0, 1.0, 1.0), pos=(0.0, 0.0, 3.0))
        w3.run(0.2, on_step=lambda world: seen.append(world.time),
               realtime=True)
        self.assertGreater(len(seen), 0)
        self.assertEqual(sorted(seen), seen)  # monotonic, one per step


def _worst_penetration(w):
    """Largest overlap among pairs involving a movable body, in metres."""
    from psfra import collide
    worst = 0.0
    for i, a in enumerate(w.bodies):
        for b in w.bodies[i + 1:]:
            if a.is_static and b.is_static:
                continue
            m = collide(a, b)
            if m is None:
                continue
            worst = max(worst, max(float(pen) for _, pen in m.points))
    return worst


class TestDeepOverlap(unittest.TestCase):
    def test_embedded_body_is_pushed_out(self):
        w = World(gravity=(0.0, 0.0), dt=1 / 120)   # isolate the contact fix
        w.add_box(0.4, 3.0, pos=(4.0, 1.5), static=True, name="wall")
        body = w.add_box(0.6, 0.6, pos=(4.3, 1.5), name="embedded")  # 0.2 deep
        w.run(0.3)
        self.assertLess(_worst_penetration(w), 0.02)

    def test_deep_overlap_resolves_within_one_step(self):
        w = World(gravity=(0.0, 0.0), dt=1 / 120)
        w.add_box(0.4, 3.0, pos=(4.0, 1.5), static=True, name="wall")
        body = w.add_box(0.6, 0.6, pos=(4.3, 1.5), name="embedded")
        w.step()
        self.assertLess(_worst_penetration(w), 0.2)   # not left embedded

    def test_fast_body_is_not_left_inside_the_wall(self):
        from psfra.materials import RUBBER
        w = World(dt=1 / 120)
        w.add_ground()
        w.add_box(0.4, 3.0, pos=(4.0, 1.5), static=True, name="wall")
        bullet = w.add_box(0.6, 0.6, pos=(0.0, 1.0), material=RUBBER,
                           name="bullet")
        bullet.vel = np.array([60.0, 0.0])   # 0.5 m per step through a 0.4 m wall
        w.run(0.6)
        self.assertLess(_worst_penetration(w), 0.02)

    def test_heavy_stack_stays_within_slop(self):
        from psfra.materials import STEEL
        w = World(dt=1 / 120)
        w.add_ground()
        for i in range(6):
            w.add_box(1.0, 1.0, pos=(0.0, 0.5 + i * 1.02), material=STEEL)
        w.run(3.0)
        ys = sorted(b.pos[1] for b in w.bodies if not b.is_static)
        gaps = np.diff(ys)
        self.assertGreater(min(gaps), 0.98)   # overlap under 2 cm

    def test_soft_pair_still_sinks(self):
        from psfra.materials import FOAM
        w = World(dt=1 / 120)
        w.add_ground()
        foam = w.add_box(1.0, 1.0, pos=(0.0, 2.0), material=FOAM)
        w.run(2.0)
        # foam is meant to sink in: its centre ends below the resting height
        self.assertLess(foam.pos[1], 0.5)

    def test_soft_pairs_stay_within_their_slop(self):
        # the repair threshold is per-pair, so soft bodies may sink but never
        # past their own slop, and never sit embedded
        from psfra.materials import DEFAULT, FOAM, combine_softness
        from psfra.solver import REPAIR_MARGIN

        slop = 0.005 + 0.05 * combine_softness(FOAM, DEFAULT)
        w = World(dt=1 / 120)
        w.add_ground()
        for i in range(5):
            w.add_box(0.8, 0.8, pos=(-0.4 + i * 0.2, 1.0 + i * 0.9),
                      material=FOAM)
        w.run(3.0)
        self.assertLess(_worst_penetration(w), slop + REPAIR_MARGIN + 0.01)
        foam = w.bodies[1]
        self.assertLess(foam.pos[1], 0.45)   # sank past a rigid rest height


class TestContinuousCollision(unittest.TestCase):
    def test_fast_body_stops_at_the_wall_instead_of_passing(self):
        w = World(dt=1 / 120)
        w.add_ground()
        wall = w.add_box(0.4, 3.0, pos=(4.0, 1.5), static=True, name="wall")
        bullet = w.add_box(0.6, 0.6, pos=(0.0, 1.0), name="bullet")
        bullet.vel = np.array([60.0, 0.0])   # 0.5 m per step, wall is 0.4 m
        self.assertGreater(w._substeps(w.dt, 1), 1)   # forced extra substeps
        w.run(0.6)
        self.assertLess(bullet.pos[0], 3.8)           # never crossed the wall
        self.assertLess(_worst_penetration(w), 0.02)

    def test_ccd_off_reproduces_the_tunnel(self):
        w = World(dt=1 / 120, ccd=False)
        w.add_ground()
        w.add_box(0.4, 3.0, pos=(4.0, 1.5), static=True, name="wall")
        bullet = w.add_box(0.6, 0.6, pos=(0.0, 1.0), name="bullet")
        bullet.vel = np.array([60.0, 0.0])
        w.run(0.6)
        self.assertGreater(bullet.pos[0], 4.2)   # the old behaviour

    def test_substep_count_is_capped(self):
        w = World(dt=1 / 120, ccd_substeps=3)
        w.add_ground()
        bullet = w.add_box(0.6, 0.6, pos=(0.0, 1.0), name="bullet")
        bullet.vel = np.array([1000.0, 0.0])
        self.assertEqual(w._substeps(w.dt, 1), 3)   # bounded, not unbounded

    def test_slow_world_gets_no_extra_substeps(self):
        w = World(dt=1 / 120)
        w.add_ground()
        w.add_box(1.0, 1.0, pos=(0.0, 3.0))
        self.assertEqual(w._substeps(w.dt, 1), 1)
