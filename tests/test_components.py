import unittest

import numpy as np

from psfra import Material, combine_friction, ThrustCurve, Thruster, PID, MLP
from psfra.bodies import Body
from psfra.shapes import Circle


class TestMaterials(unittest.TestCase):
    def test_defaults_and_clamps(self):
        m = Material("x", friction=-1, restitution=2, deformation=3)
        self.assertEqual(m.friction, 0.0)
        self.assertEqual(m.restitution, 1.0)
        self.assertEqual(m.deformation, 1.0)

    def test_combine_friction_is_geometric_mean(self):
        a = Material("a", friction=0.04)
        b = Material("b", friction=1.0)
        self.assertAlmostEqual(combine_friction(a, b), 0.2)

    def test_deformation_affects_contacts(self):
        # soft pair should sink deeper than a rigid pair at equal impulse
        from psfra.world import World
        from psfra.solver import ContactPoint
        w_soft = World()
        g = w_soft.add_ground()
        soft = Material("soft", deformation=0.9)
        box = w_soft.add_box(1.0, 1.0, pos=(0.0, 0.5), material=soft)
        w_soft.run(3.0)
        self.assertLess(box.pos[1], 0.5, "soft box should squash into ground")
        self.assertGreater(box.pos[1], 0.3, "but not fall through")


class TestThrusters(unittest.TestCase):
    def test_curve_interp_and_clamp(self):
        c = ThrustCurve([0, 500, 1000], [0, 10, 40])
        self.assertAlmostEqual(c(0), 0.0)
        self.assertAlmostEqual(c(250), 5.0)
        self.assertAlmostEqual(c(1000), 40.0)
        self.assertAlmostEqual(c(-500), 0.0, msg="clamped at low end")
        self.assertAlmostEqual(c(5000), 40.0, msg="clamped at high end")




    def test_thruster_force_direction(self):
        body = Body(Circle(0.5))
        t = Thruster(body, anchor_local=(0, -0.5), direction_local=(0, 1),
                     curve=ThrustCurve([0, 1000], [0, 30]))
        t.input = 1000
        f = t.apply()
        self.assertAlmostEqual(f, 30.0)
        # direction_local is the direction of the force on the body
        np.testing.assert_allclose(body.force, [0.0, 30.0], atol=1e-9)
        # applied below the centre, straight up -> zero torque
        self.assertAlmostEqual(body.torque, 0.0, places=9)

    def test_rpm_range_clamps_input(self):
        body = Body(Circle(0.5))

        class Linear:
            def __call__(self, x):
                return min(99.0, max(0.0, x * 0.1))

        t = Thruster(body, curve=Linear(), rpm_range=(100, 500))
        t.input = 10_000
        # setpoint clamps to the thruster's rpm range before the curve
        self.assertAlmostEqual(t.thrust(), 50.0)
        t.input = -5
        self.assertAlmostEqual(t.thrust(), 10.0)


class TestPID(unittest.TestCase):
    def test_converges_on_first_order_plant(self):
        pid = PID(kp=2.0, ki=1.0, kd=0.2, out_min=0.0, out_max=20.0)
        y = 0.0
        dt = 0.01
        for _ in range(1000):
            u = pid.update(1.0 - y, dt)
            y += dt * (-y + u)
        self.assertAlmostEqual(y, 1.0, delta=0.02)

    def test_reset(self):
        pid = PID(ki=5.0)
        pid.update(1.0, 0.1)
        pid.reset()
        self.assertEqual(pid._i, 0.0)


class TestNN(unittest.TestCase):
    def test_forward_shapes(self):
        rng = np.random.default_rng(0)
        nn = MLP([5, 10, 3], rng=rng)
        out = nn.forward(np.zeros(5))
        self.assertEqual(out.shape, (3,))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_mutate_changes_params(self):
        rng = np.random.default_rng(1)
        nn = MLP([4, 6, 2], rng=rng)
        m = nn.mutate(sigma=0.5, rate=1.0, rng=rng)
        self.assertFalse(np.allclose(nn.params, m.params))
        self.assertEqual(m.params.shape, nn.params.shape)

    def test_save_load_roundtrip(self):
        import tempfile, os
        rng = np.random.default_rng(2)
        nn = MLP([3, 4, 2], rng=rng)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "nn.npz")
            nn.save(p)
            nn2 = MLP.load(p)
        np.testing.assert_allclose(nn.params, nn2.params)
        self.assertEqual(nn2.sizes, [3, 4, 2])

    def test_params_length_validated(self):
        with self.assertRaises(ValueError):
            MLP([3, 4], params=np.zeros(5))


if __name__ == "__main__":
    unittest.main()