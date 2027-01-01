"""Tests for the 3D engine: quaternions, shapes, collision, solver,
joints, thrusters, camera, and the landing task."""
import unittest

import numpy as np

from psfra import (World3D, Body3D, Box3D, Sphere3D, Compound3D, collide3d,
                   BallJoint3D, RevoluteJoint3D, Thruster3D, ThrustCurve,
                   Camera3D, qaxis_angle, qrot, qmat, qintegrate, qidentity)
from psfra.materials import RUBBER, WOOD, ICE
from psfra.tasks3d import NN_SIZES, make_landing_agent, landing_episode, obs3d
from psfra.nn import MLP


class TestQuat(unittest.TestCase):
    def test_qrot_90deg_about_z(self):
        q = qaxis_angle((0, 0, 1), np.pi / 2)
        v = qrot(q, np.array([1.0, 0.0, 0.0]))
        np.testing.assert_allclose(v, [0, 1, 0], atol=1e-12)

    def test_qrot_batch(self):
        q = qaxis_angle((0, 0, 1), np.pi / 2)
        vs = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        out = qrot(q, vs)
        np.testing.assert_allclose(out, [[0, 1, 0], [-1, 0, 0]], atol=1e-12)

    def test_qmat_matches_qrot(self):
        q = qaxis_angle((0.3, -0.5, 1.0), 0.7)
        R = qmat(q)
        v = np.array([1.0, 2.0, -3.0])
        np.testing.assert_allclose(R @ v, qrot(q, v), atol=1e-12)

    def test_qintegrate_preserves_norm(self):
        q = qidentity()
        omega = np.array([1.0, -2.0, 0.5])
        for _ in range(200):
            q = qintegrate(q, omega, 1 / 120)
        self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=10)

    def test_qintegrate_rotates_vector(self):
        q = qidentity()
        omega = np.array([0.0, 0.0, 1.0])
        v = np.array([1.0, 0.0, 0.0])
        for _ in range(120):  # one second -> 1 rad about z
            q = qintegrate(q, omega, 1 / 120)
        # first-order integration: allow the O(dt) discretisation error
        np.testing.assert_allclose(qrot(q, v), [np.cos(1), np.sin(1), 0],
                                   atol=0.02)


class TestShapes(unittest.TestCase):
    def test_box_mass_and_inertia(self):
        b = Box3D((2.0, 1.0, 1.0), density=3.0)
        self.assertAlmostEqual(b.mass, 6.0)
        # Ix = m/12 (h^2 + d^2) = 6/12 * 2 = 1
        self.assertAlmostEqual(b.inertia[0], 1.0)

    def test_box_face_normals_outward(self):
        b = Box3D((1.0, 2.0, 3.0))
        verts = b.world_verts(np.zeros(3), qidentity())
        normals = b.face_normals_world(qidentity())
        for fi, (idxs, _, _) in enumerate(b.faces):
            center = verts[idxs].mean(axis=0)
            self.assertGreater(float(normals[fi] @ center), 0.0)

    def test_box_face_winding_ccw(self):
        b = Box3D((1.0, 1.0, 1.0))
        verts = b.world_verts(np.zeros(3), qidentity())
        normals = b.face_normals_world(qidentity())
        for fi, (idxs, _, _) in enumerate(b.faces):
            p = verts[idxs]
            n = np.cross(p[1] - p[0], p[2] - p[1])
            self.assertGreater(float(n @ normals[fi]), 0.0)

    def test_sphere_mass(self):
        s = Sphere3D(1.0, density=1.0)
        self.assertAlmostEqual(s.mass, 4.0 / 3.0 * np.pi)


class TestBody3D(unittest.TestCase):
    def _ke(self, b):
        """0.5 m v^2 + 0.5 w^T I w, inertia carried into the world frame."""
        R = qmat(b.orient)
        I = R @ np.diag(b.shape.inertia) @ R.T
        return (0.5 * b.mass * float(b.vel @ b.vel)
                + 0.5 * float(b.omega @ (I @ b.omega)))

    def test_kinetic_energy_matches_analytic(self):
        b = Body3D(Box3D((0.2, 0.2, 0.2)))
        b.vel = np.array([0.0, 0.17, 0.0])
        b.omega = np.array([0.0, 0.0, 0.85])
        self.assertAlmostEqual(b.kinetic_energy(), self._ke(b), places=12)

    def test_kinetic_energy_uses_world_inertia(self):
        # an off-axis spin on a rotated box: only the world-frame inertia
        # gives the right answer
        b = Body3D(Box3D((0.4, 0.2, 0.1), density=3.0))
        b.set_orientation(qaxis_angle(np.array([0.3, 1.0, -0.2]), 0.7))
        b.vel = np.array([1.0, -2.0, 0.5])
        b.omega = np.array([0.3, 0.2, -0.7])
        self.assertAlmostEqual(b.kinetic_energy(), self._ke(b), places=12)

    def test_kinetic_energy_is_not_the_inverse_metric(self):
        # regression: this used inv_mass and inv_inertia_world, which reported
        # 6.8e3 J for a body whose true energy is 1.3e-4 J
        b = Body3D(Box3D((0.2, 0.2, 0.2)))
        b.vel = np.array([0.0, 0.17, 0.0])
        b.omega = np.array([0.0, 0.0, 0.85])
        self.assertLess(b.kinetic_energy(), 1.0)

    def test_kinetic_energy_static_is_zero(self):
        s = Body3D(Box3D((1.0, 1.0, 1.0)), dynamic=False)
        s.vel = np.array([5.0, 0.0, 0.0])
        s.omega = np.array([0.0, 0.0, 5.0])
        self.assertEqual(s.kinetic_energy(), 0.0)

    def test_dynamic_body_carries_its_mass(self):
        b = Body3D(Box3D((0.2, 0.2, 0.2), density=2.0))
        self.assertEqual(b.mass, b.shape.mass)
        self.assertAlmostEqual(b.inv_mass, 1.0 / b.mass)


class TestCollision(unittest.TestCase):
    def _world(self):
        return World3D(dt=1 / 120)

    def test_sphere_sphere_touching(self):
        w = self._world()
        a = w.add_sphere(0.5, pos=(0, 0, 0))
        b = w.add_sphere(0.5, pos=(0.8, 0, 0))
        m = collide3d(a, b)
        self.assertIsNotNone(m)
        self.assertGreater(m.penetration[0], 0.0)
        # normal points a -> b (+x)
        self.assertGreater(m.normals[0][0], 0.99)

    def test_sphere_box_outside(self):
        w = self._world()
        s = w.add_sphere(0.5, pos=(0, 0, 2))
        b = w.add_box((1, 1, 1), pos=(0, 0, 0))
        self.assertIsNone(collide3d(s, b))

    def test_sphere_box_penetrating(self):
        w = self._world()
        s = w.add_sphere(0.5, pos=(0, 0, 0.7))
        b = w.add_box((1, 1, 1), pos=(0, 0, 0))
        m = collide3d(b, s)  # box A, sphere B
        self.assertIsNotNone(m)
        # normal box -> sphere is +z; manifold a->b must be +z
        self.assertGreater(m.normals[0][2], 0.99)
        self.assertAlmostEqual(m.penetration[0], 0.5 - 0.2, places=6)

    def test_sphere_inside_box(self):
        w = self._world()
        s = w.add_sphere(0.3, pos=(0.4, 0, 0))  # inside the unit box
        b = w.add_box((1, 1, 1), pos=(0, 0, 0))
        m = collide3d(s, b)
        self.assertIsNotNone(m)
        self.assertGreater(m.penetration[0], 0.0)

    def test_box_box_separated(self):
        w = self._world()
        a = w.add_box((1, 1, 1), pos=(0, 0, 0))
        b = w.add_box((1, 1, 1), pos=(3, 0, 0))
        self.assertIsNone(collide3d(a, b))

    def test_box_box_face_contact(self):
        w = self._world()
        a = w.add_box((1, 1, 1), pos=(0, 0, 0))
        b = w.add_box((1, 1, 1), pos=(0, 0, 0.9))  # 0.1 overlap
        m = collide3d(a, b)
        self.assertIsNotNone(m)
        self.assertGreater(m.normals[0][2], 0.99)  # a -> b is +z
        self.assertAlmostEqual(m.penetration[0], 0.1, places=6)
        self.assertGreaterEqual(len(m), 1)

    def test_rotated_box_box(self):
        w = self._world()
        a = w.add_box((1, 1, 1), pos=(0, 0, 0))
        q = qaxis_angle((1, 0, 0), 0.3)
        b = w.add_box((1, 1, 1), pos=(0, 0, 0.85), orient=q)
        m = collide3d(a, b)
        self.assertIsNotNone(m)
        self.assertGreater(m.normals[0][2], 0.9)


class TestWorld3D(unittest.TestCase):
    def test_sphere_settles_on_ground(self):
        w = World3D(dt=1 / 120)
        w.add_ground()
        s = w.add_sphere(0.5, pos=(0, 0, 5))
        for _ in range(120 * 5):
            w.step()
        self.assertAlmostEqual(s.pos[2], 0.5, delta=0.02)
        self.assertLess(float(np.linalg.norm(s.vel)), 0.05)

    def test_box_stack_settles(self):
        w = World3D(dt=1 / 120)
        w.add_ground()
        b1 = w.add_box((1, 1, 1), pos=(0, 0, 0.5))
        b2 = w.add_box((1, 1, 1), pos=(0, 0, 1.5))
        b3 = w.add_box((1, 1, 1), pos=(0, 0, 2.5))
        for _ in range(120 * 6):
            w.step()
        self.assertAlmostEqual(b1.pos[2], 0.5, delta=0.03)
        self.assertAlmostEqual(b2.pos[2], 1.5, delta=0.05)
        self.assertAlmostEqual(b3.pos[2], 2.5, delta=0.08)

    def test_tilted_box_settles_flat(self):
        w = World3D(dt=1 / 120)
        w.add_ground()
        q = qaxis_angle((1, 0.3, 0.2), 0.4)
        b = w.add_box((1, 1, 1), pos=(0, 0, 3), orient=q, material=WOOD)
        for _ in range(120 * 6):
            w.step()
        self.assertAlmostEqual(b.pos[2], 0.5, delta=0.05)
        up = qrot(b.orient, np.array([0, 0, 1.0]))
        self.assertGreater(up[2], 0.95)

    def test_sphere_rests_on_box(self):
        w = World3D(dt=1 / 120)
        w.add_ground()
        w.add_box((2, 2, 1), pos=(0, 0, 0.5), static=True)
        s = w.add_sphere(0.4, pos=(0.1, 0, 3))
        for _ in range(120 * 5):
            w.step()
        self.assertAlmostEqual(s.pos[2], 1.4, delta=0.05)

    def test_friction_stops_sliding_box(self):
        w = World3D(dt=1 / 120)
        w.add_ground()
        b = w.add_box((1, 1, 1), pos=(0, 0, 0.5), material=RUBBER)
        b.vel = np.array([5.0, 0.0, 0.0])
        for _ in range(120 * 4):
            w.step()
        self.assertLess(abs(b.vel[0]), 0.05)
        self.assertGreater(b.pos[0], 0.5)  # it did slide

    def test_ice_is_slippery(self):
        w = World3D(dt=1 / 120)
        w.add_ground()
        b = w.add_box((1, 1, 1), pos=(0, 0, 0.5), material=ICE)
        b.vel = np.array([5.0, 0.0, 0.0])
        for _ in range(120 * 2):
            w.step()
        self.assertGreater(b.vel[0], 2.0)  # barely slowed

    def test_static_body_immune(self):
        w = World3D(dt=1 / 120)
        g = w.add_ground()
        g_pos = g.pos.copy()
        w.add_sphere(0.5, pos=(0, 0, 5))
        for _ in range(120):
            w.step()
        np.testing.assert_allclose(g.pos, g_pos)

    def test_bouncy_sphere(self):
        from psfra.materials import Material
        bouncy = Material("bouncy", friction=0.5, restitution=0.8)
        w = World3D(dt=1 / 240)
        w.add_ground()
        s = w.add_sphere(0.3, pos=(0, 0, 4), material=bouncy)
        peak_after = 0.0
        v_prev = 0.0
        for _ in range(240 * 4):
            w.step()
            if s.vel[2] > 0.5:  # just bounced
                peak_after = max(peak_after, s.pos[2])
        # dropped from 4 - 0.3; with e=0.8 it should rebound well above 1 m
        self.assertGreater(peak_after, 1.5)

    def test_spin_forces_extra_substeps(self):
        # a fast-spinning body is integrated too coarsely to hold its own
        # constraints: a driven hinge delivered 21% of its analytic response
        # at 27 degrees per substep, and 55% once spin counted as travel
        w = World3D(gravity=(0.0, 0.0, 0.0), dt=1 / 60)
        b = w.add_box((0.2, 0.2, 0.2), pos=(0.0, 0.0, 5.0))
        b.omega = np.array([0.0, 0.0, 0.5])
        self.assertEqual(w._substeps(1 / 60, 1), 1)
        b.omega = np.array([0.0, 0.0, 40.0])
        self.assertGreater(w._substeps(1 / 60, 1), 1)

    def test_spin_is_ignored_when_ccd_is_off(self):
        w = World3D(gravity=(0.0, 0.0, 0.0), dt=1 / 60, ccd=False)
        b = w.add_box((0.2, 0.2, 0.2), pos=(0.0, 0.0, 5.0))
        b.omega = np.array([0.0, 0.0, 40.0])
        self.assertEqual(w._substeps(1 / 60, 1), 1)

    def test_substeps_stay_bounded(self):
        # the cap is a pacing guard: a body that runs away must not be able
        # to force max substeps on every tick forever
        w = World3D(gravity=(0.0, 0.0, 0.0), dt=1 / 60)
        b = w.add_box((0.2, 0.2, 0.2), pos=(0.0, 0.0, 5.0))
        b.omega = np.array([0.0, 0.0, 5000.0])
        b.vel = np.array([900.0, 0.0, 0.0])
        self.assertEqual(w._substeps(1 / 60, 1), w.ccd_substeps)


class TestJoints3D(unittest.TestCase):
    def test_ball_joint_holds_anchor(self):
        w = World3D(dt=1 / 120)
        anchor = Body3D(Sphere3D(0.3), pos=(0, 0, 5), dynamic=False)
        w.add_body(anchor)
        pend = w.add_sphere(0.3, pos=(1, 0, 5))
        j = w.add_ball_joint(anchor, pend, anchor=(0.5, 0, 5))
        for _ in range(120 * 3):
            w.step()
        self.assertLess(j.anchor_error, 0.05)
        # it swung down below the anchor
        self.assertLess(pend.pos[2], 5.0)

    def test_revolute_motor_reaches_target(self):
        w = World3D(gravity=(0, 0, 0), dt=1 / 240)
        base = Body3D(Sphere3D(0.2), pos=(0, 0, 0), dynamic=False)
        w.add_body(base)
        arm = w.add_box((2, 0.2, 0.2), pos=(1, 0, 0))
        j = w.add_revolute(base, arm, anchor=(0, 0, 0), axis=(0, 0, 1),
                           motor={"kp": 40, "kd": 4, "max_torque": 50,
                                  "target": 1.0})
        for _ in range(240 * 3):
            w.step()
        self.assertAlmostEqual(j.rel_angle, 1.0, delta=0.05)
        self.assertLess(j.anchor_error, 1e-3)
        self.assertLess(j.axis_error, 1e-3)

    def test_revolute_limits(self):
        w = World3D(gravity=(0, 0, 0), dt=1 / 240)
        base = Body3D(Sphere3D(0.2), pos=(0, 0, 0), dynamic=False)
        w.add_body(base)
        arm = w.add_box((2, 0.2, 0.2), pos=(1, 0, 0))
        j = w.add_revolute(base, arm, anchor=(0, 0, 0), axis=(0, 0, 1),
                           limits=(-0.5, 0.5))
        arm.omega = np.array([0, 0, 3.0])
        for _ in range(240 * 2):
            w.step()
        self.assertLessEqual(j.rel_angle, 0.6)
        self.assertLess(j.anchor_error, 1e-3)

    def test_set_motor_omega(self):
        w = World3D(gravity=(0, 0, 0), dt=1 / 240)
        base = Body3D(Sphere3D(0.2), pos=(0, 0, 0), dynamic=False)
        w.add_body(base)
        arm = w.add_box((2, 0.2, 0.2), pos=(1, 0, 0))
        j = w.add_revolute(base, arm, anchor=(0, 0, 0), axis=(0, 0, 1))
        j.set_motor(omega=2.0)
        for _ in range(240):
            w.step()
        self.assertAlmostEqual(j.rel_omega_axis(), 2.0, delta=0.2)


class TestThruster3D(unittest.TestCase):
    def test_curve_and_clamp(self):
        body = Body3D(Box3D((1, 1, 1)), pos=(0, 0, 0))
        t = Thruster3D(body, curve=ThrustCurve([0, 1000], [0, 45]))
        t.input = 500
        self.assertAlmostEqual(t.thrust(), 22.5)
        t.input = 5000
        self.assertAlmostEqual(t.thrust(), 45.0)  # clamped
        t.input = -10
        self.assertAlmostEqual(t.thrust(), 0.0)

    def test_world_direction_follows_body(self):
        body = Body3D(Box3D((1, 1, 1)))
        t = Thruster3D(body, direction_local=(0, 0, 1))
        np.testing.assert_allclose(t.world_direction(), [0, 0, 1], atol=1e-12)
        body.set_orientation(qaxis_angle((0, 1, 0), np.pi / 2))
        np.testing.assert_allclose(t.world_direction(), [1, 0, 0], atol=1e-12)

    def test_thruster_lifts_body(self):
        w = World3D(dt=1 / 120)
        w.add_ground()
        lander = w.add_box((0.8, 0.5, 0.8), pos=(0, 0, 4),
                           material=WOOD, density=7.0)
        t = Thruster3D(lander, anchor_local=(0, 0, -0.25),
                       direction_local=(0, 0, 1),
                       curve=ThrustCurve([0, 1000], [0, 45]))
        t.input = 600
        w.add_thruster(t)
        for _ in range(120):
            w.step()
        self.assertGreater(lander.pos[2], 4.0)

    def test_add_thruster_polymorphic(self):
        w = World3D()
        body = w.add_box((1, 1, 1), pos=(0, 0, 5))
        t = Thruster3D(body)
        got = w.add_thruster(t)
        self.assertIs(got, t)
        self.assertEqual(len(w.thrusters), 1)


class TestCamera3D(unittest.TestCase):
    def test_render_size_and_array(self):
        w = World3D()
        w.add_ground()
        w.add_box((1, 1, 1), pos=(0, 0, 1), material=RUBBER)
        w.add_sphere(0.4, pos=(2, 0, 1))
        cam = Camera3D(width=200, height=150)
        img = cam.render(w)
        self.assertEqual(img.size, (200, 150))
        arr = cam.render_array(w)
        self.assertEqual(arr.shape, (150, 200, 3))

    def test_orbit_raises_and_lowers_the_viewpoint(self):
        cam = Camera3D(pos=(7.0, -8.0, 5.0), target=(0.0, 0.0, 2.0),
                       width=120, height=90)
        cam.orbit(dpitch=0.4)
        self.assertGreater(cam.pos[2], 5.0)
        cam.reset()
        cam.orbit(dpitch=-0.4)
        self.assertLess(cam.pos[2], 5.0)
        cam.reset()
        self.assertEqual(tuple(cam.pos.round(6)), (7.0, -8.0, 5.0))

    def test_orbit_stays_above_the_ground_and_zoom_stays_sane(self):
        cam = Camera3D(pos=(7.0, -8.0, 5.0), target=(0.0, 0.0, 2.0),
                       width=120, height=90)
        cam.orbit(dpitch=-3.0)
        self.assertGreater(cam.pos[2], 0.3)
        cam.orbit(dzoom=-1.5)
        self.assertGreater(float(np.linalg.norm(cam.pos - cam.target)), 1.9)
        cam.orbit(dzoom=20.0)
        self.assertLess(float(np.linalg.norm(cam.pos - cam.target)), 61.0)

    def test_orbit_keeps_rendering(self):
        w = World3D()
        w.add_ground()
        w.add_box((1, 1, 1), pos=(0, 0, 1), material=RUBBER)
        cam = Camera3D(width=120, height=90)
        cam.orbit(dyaw=0.8, dpitch=0.5, dzoom=-0.3)
        self.assertEqual(cam.render(w).size, (120, 90))

    def test_body_behind_camera_not_drawn(self):
        w = World3D()
        cam = Camera3D(pos=(0, 0, 0), target=(1, 0, 0), width=64, height=64)
        behind = w.add_sphere(1.0, pos=(-5, 0, 0))
        img = cam.render(w)  # must not raise
        self.assertEqual(img.size, (64, 64))


class TestTask3D(unittest.TestCase):
    def test_obs_dim(self):
        rng = np.random.default_rng(0)
        agent = make_landing_agent(MLP(NN_SIZES, rng=rng).params, rng)
        w = World3D()
        x = agent.observe(w)
        self.assertEqual(x.shape, (NN_SIZES[0],))
        self.assertTrue(np.all(np.isfinite(x)))

    def test_episode_runs_and_scores(self):
        rng = np.random.default_rng(1)
        agent = make_landing_agent(MLP(NN_SIZES, rng=rng).params, rng)
        score = landing_episode(agent, steps=200)
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertTrue(np.isfinite(agent.body.pos).all())

    def test_hover_controller_keeps_lander_up(self):
        """Physics sanity: a fixed ~55% throttle should hold the lander up."""
        w = World3D(dt=1 / 120)
        w.add_ground()
        lander = w.add_box((0.8, 0.5, 0.8), pos=(0, 0, 4),
                           material=WOOD, density=7.0)
        t = Thruster3D(lander, anchor_local=(0, 0, -0.25),
                       direction_local=(0, 0, 1),
                       curve=ThrustCurve([0, 1000], [0, 45]))
        t.input = 520  # ~23.4 N vs ~22 N weight
        w.add_thruster(t)
        for _ in range(120 * 2):
            w.step()
        self.assertGreater(lander.pos[2], 4.0)


class TestDeepOverlap3D(unittest.TestCase):
    def test_embedded_sphere_is_pushed_out_of_a_box(self):
        w = World3D(gravity=(0.0, 0.0, 0.0), dt=1 / 120)  # isolate the repair
        box = w.add_box((2.0, 2.0, 2.0), pos=(0.0, 0.0, 0.0), static=True,
                        name="box")
        sph = w.add_sphere(0.5, pos=(0.3, 0.2, 0.1), name="sph")
        w.run(0.4)

        m = collide3d(box, sph)
        pen = 0.0 if m is None else max(float(p) for p in m.penetration)
        self.assertLess(pen, 0.02)
        self.assertGreater(np.linalg.norm(sph.pos), 1.4)   # clear of the faces

    def test_heavy_box_stack_stays_within_slop(self):
        from psfra.materials import STEEL
        w = World3D(dt=1 / 120)
        w.add_ground()
        for i in range(5):
            w.add_box((1.0, 1.0, 1.0), pos=(0.0, 0.0, 0.52 + i * 1.02),
                      material=STEEL)
        w.run(3.0)
        zs = sorted(b.pos[2] for b in w.bodies if b.dynamic)
        self.assertGreater(min(np.diff(zs)), 0.98)

    def test_fast_sphere_stops_at_the_wall_instead_of_passing(self):
        w = World3D(dt=1 / 120)
        wall = w.add_box((0.4, 3.0, 3.0), pos=(4.0, 0.0, 1.5), static=True,
                         name="wall")
        sph = w.add_sphere(0.3, pos=(0.0, 0.0, 1.5), name="bullet")
        sph.vel = np.array([80.0, 0.0, 0.0])   # 0.67 m per step, wall is 0.4 m
        self.assertGreater(w._substeps(w.dt, 1), 1)
        w.run(0.6)
        self.assertLess(sph.pos[0], 3.7)   # never crossed the wall
        m = collide3d(wall, sph)
        if m is not None:
            self.assertLess(max(float(p) for p in m.penetration), 0.02)

    def test_slow_world_gets_no_extra_substeps(self):
        w = World3D(dt=1 / 120)
        w.add_ground()
        w.add_box((1.0, 1.0, 1.0), pos=(0.0, 0.0, 3.0))
        self.assertEqual(w._substeps(w.dt, 1), 1)


class TestCompound3D(unittest.TestCase):
    """Composite (multi-part) rigid bodies — the tenon-knee enabler."""

    def _two_box(self, density=1.0, size=(0.2, 0.2, 0.2), dz=0.15):
        return Compound3D([(Box3D(size, density=density), [0, 0, dz]),
                           (Box3D(size, density=density), [0, 0, -dz])])

    def test_single_part_matches_plain_box(self):
        box = Box3D((0.2, 0.3, 0.4), density=5.0)
        comp = Compound3D([(Box3D((0.2, 0.3, 0.4), density=5.0), [0, 0, 0])])
        self.assertAlmostEqual(comp.mass, box.mass)
        np.testing.assert_allclose(np.diag(comp.inertia), box.inertia, rtol=1e-9)

    def test_com_is_mass_weighted_and_parts_recentered(self):
        comp = self._two_box()
        self.assertAlmostEqual(comp.mass, 0.016)
        offs = [d for _, d in comp.parts]
        np.testing.assert_allclose(offs[0], -offs[1], atol=1e-12)
        first = sum(s.mass * d for s, d in comp.parts)
        np.testing.assert_allclose(first, [0, 0, 0], atol=1e-12)

    def test_parallel_axis_inertia_is_exact(self):
        m, d, L = 0.008, 0.15, 0.2
        comp = self._two_box(density=1.0, size=(L, L, L), dz=d)
        I_own = m / 12.0 * (L * L + L * L)
        self.assertAlmostEqual(comp.inertia[0, 0], 2 * (I_own + m * d * d), places=9)
        self.assertAlmostEqual(comp.inertia[0, 2], 0.0, places=12)  # symmetric

    def test_full_tensor_has_products_of_inertia(self):
        d = 0.1
        comp = Compound3D([(Box3D((0.05, 0.05, 0.05), density=1.0), [d, 0, d]),
                           (Box3D((0.05, 0.05, 0.05), density=1.0), [-d, 0, -d])])
        self.assertTrue(np.allclose(comp.inertia, comp.inertia.T))
        self.assertTrue(np.all(np.linalg.eigvalsh(comp.inertia) > 0))
        # parts offset in both x and z -> a genuine, non-zero Ixz product
        self.assertNotAlmostEqual(float(comp.inertia[0, 2]), 0.0, places=6)

    def test_compound_collision_part_pairs(self):
        comp = Compound3D([(Box3D((0.2, 0.2, 0.4), density=7.8), [0, 0, 0]),
                           (Box3D((0.08, 0.2, 0.1), density=7.8), [0.06, 0, -0.25])])
        a = Body3D(comp, pos=(0, 0, 1.0))
        hit = Body3D(Box3D((0.1, 0.2, 0.1)), pos=(0.06, 0, 0.75))   # on the tab
        miss = Body3D(Box3D((0.1, 0.2, 0.1)), pos=(0.06, 0, 0.30))  # clear of it
        self.assertIsNotNone(collide3d(a, hit))
        self.assertIsNone(collide3d(a, miss))

    def test_compound_falls_under_gravity(self):
        w = World3D(dt=1 / 120)
        b = w.add_body(Body3D(self._two_box(density=7.8), pos=(0, 0, 2.0)))
        z0 = b.pos[2]
        for _ in range(120):
            w.step()
        self.assertAlmostEqual(z0 - b.pos[2], 4.9, delta=0.2)
        self.assertTrue(np.all(np.isfinite(b.pos)))
        self.assertEqual(b.inv_inertia_world.shape, (3, 3))

    def test_compound_renders(self):
        w = World3D(dt=1 / 120)
        w.add_ground()
        w.add_body(Body3D(self._two_box(density=7.8), pos=(0, 0, 1.0)))
        cam = Camera3D(pos=(3, -3, 2), target=(0, 0, 1), width=120, height=90)
        arr = np.array(cam.render(w))
        bg = np.array([24, 26, 32])
        self.assertGreater(int(np.sum(np.any(arr != bg, axis=-1))), 0)

    def test_revolute_holds_and_swings_composites(self):
        # tenon-style knee: a fixed composite thigh hinged to a dynamic
        # composite shin; the motor swings the shin and the joint must hold.
        w = World3D(dt=1 / 120)
        thigh = w.add_body(Body3D(
            Compound3D([(Box3D((0.13, 0.13, 0.30), density=7.8), [0, 0, 0.15]),
                        (Box3D((0.06, 0.13, 0.08), density=7.8), [0, 0, -0.04])]),
            pos=(0, 0, 1.0), dynamic=False, name="thigh"))
        shin = w.add_body(Body3D(
            Compound3D([(Box3D((0.12, 0.12, 0.30), density=7.8), [0, 0, 0.0])]),
            pos=(0, 0, 0.6), name="shin"))
        # A weak, inertia-scaled motor. The set_motor() default (max_torque=50)
        # overpowers the constraint solver on a light link and drifts the anchor
        # -- for a plain box exactly as much as for a composite, so that drift is
        # a motor-choice artefact, not a composite one.
        j = w.add_revolute(thigh, shin, anchor=(0, 0, 0.85), axis=(0, 1, 0),
                           motor={"kp": 2.0, "kd": 0.5, "max_torque": 0.05},
                           limits=(-1.2, 1.2))
        q0 = shin.orient.copy()
        for _ in range(240):
            j.set_motor(target=0.8)
            w.step()
        self.assertLess(j.anchor_error, 0.05)
        self.assertTrue(np.all(np.isfinite(shin.pos)))
        self.assertGreater(float(np.linalg.norm(shin.orient - q0)), 0.05)


if __name__ == "__main__":
    unittest.main()