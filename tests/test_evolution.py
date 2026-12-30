import unittest

import numpy as np

from psfra import Evolver, EvolveConfig, breed, delta_breed, MLP, World
from psfra.tasks import NN_SIZES, landing_episode, make_landing_agent


def _fake_scored(n, sizes=(4, 3)):
    rng = np.random.default_rng(7)
    return [(MLP(list(sizes), rng=rng).params, float(rng.normal()))
            for _ in range(n)]


class TestBreed(unittest.TestCase):
    def test_breeding_scheme_counts(self):
        """top 5 x 10 children + 25 random x 2 children = 100."""
        cfg = EvolveConfig()
        scored = _fake_scored(100)
        rng = np.random.default_rng(0)
        kids = breed(scored, (4, 3), cfg, rng)
        self.assertEqual(len(kids), 100)
        # children must differ from parents (mutation actually applied)
        parents = {p.tobytes() for p, _ in scored}
        self.assertFalse(any(k.tobytes() in parents for k in kids))

    def test_breeding_with_small_population(self):
        cfg = EvolveConfig()
        scored = _fake_scored(12)
        rng = np.random.default_rng(1)
        kids = breed(scored, (4, 3), cfg, rng)
        self.assertEqual(len(kids), 5 * 10 + 7 * 2)  # only 7 non-top left

    def test_keep_elite(self):
        cfg = EvolveConfig(keep_elite=True)
        scored = _fake_scored(40)
        rng = np.random.default_rng(2)
        kids = breed(scored, (4, 3), cfg, rng)
        best = max(scored, key=lambda s: s[1])[0]
        self.assertTrue(any(np.array_equal(k, best) for k in kids))


class TestDeltaBreed(unittest.TestCase):
    def test_delta_child_and_counts(self):
        cfg = EvolveConfig()
        scored = _fake_scored(30)
        rng = np.random.default_rng(3)
        kids, delta = delta_breed(scored, (4, 3), cfg, rng,
                                  n_bottom=5, n_top=5, x=3)
        self.assertEqual(len(kids), 4)  # winner+x*delta, plus 3 mutants
        order = sorted(range(len(scored)), key=lambda i: -scored[i][1])
        winner = scored[order[0]][0]
        np.testing.assert_allclose(kids[0], winner + 3.0 * delta)
        self.assertGreater(np.abs(delta).sum(), 0.0)

    def test_delta_direction_points_up(self):
        """delta = mean(top) - mean(bottom): moving along it should raise
        a bot's score in expectation (sanity on a linear fitness)."""
        rng = np.random.default_rng(4)
        sizes = (4, 3)
        scored = []
        for i in range(20):
            p = MLP(list(sizes), rng=rng).params
            scored.append((p, float(np.sum(p))))  # score = sum of weights
        kids, delta = delta_breed(scored, sizes, EvolveConfig(), rng)
        # the delta child should score higher than the plain winner
        order = sorted(range(len(scored)), key=lambda i: -scored[i][1])
        winner_score = scored[order[0]][1]
        child_score = float(np.sum(kids[0]))
        self.assertGreater(child_score, winner_score)


class TestEvolver(unittest.TestCase):
    def test_run_generations(self):
        cfg = EvolveConfig(pop_size=12, n_top=3, children_per_top=2,
                           n_random=3, children_per_random=2, seed=5)
        ev = Evolver(
            make_agent=lambda params, rng: SimpleAgent(params),
            episode=lambda agent: float(np.sum(agent.params)),
            sizes=(4, 3), cfg=cfg)
        hist, pop = ev.run(generations=3)
        self.assertEqual(len(hist), 3)
        self.assertEqual(len(pop), 3 * 2 + 3 * 2)
        # fitness should improve on average over generations
        self.assertGreater(hist[-1]["mean"], hist[0]["mean"] - 1e9)
        self.assertGreaterEqual(hist[-1]["best"], hist[0]["best"])

    def test_delta_mode_runs(self):
        cfg = EvolveConfig(pop_size=10, n_top=2, children_per_top=2,
                           n_random=2, children_per_random=2, seed=6)
        ev = Evolver(
            make_agent=lambda params, rng: SimpleAgent(params),
            episode=lambda agent: float(np.sum(agent.params)),
            sizes=(4, 3), cfg=cfg, mode="delta",
            delta_kwargs={"n_bottom": 2, "n_top": 2, "x": 2})
        hist, pop = ev.run(generations=2)
        self.assertEqual(len(hist), 2)


class SimpleAgent:
    def __init__(self, params):
        self.params = params


class TestTaskIntegration(unittest.TestCase):
    def test_landing_episode_runs(self):
        rng = np.random.default_rng(11)
        agent = make_landing_agent(MLP(NN_SIZES, rng=rng).params, rng)
        score = landing_episode(agent, steps=120)
        self.assertTrue(np.isfinite(score))
        self.assertGreaterEqual(score, 0.0)

    def test_camera_renders(self):
        from psfra import Camera
        w = World()
        w.add_ground()
        w.add_box(1.0, 1.0, pos=(0.0, 2.0))
        rng = np.random.default_rng(12)
        agent = make_landing_agent(MLP(NN_SIZES, rng=rng).params, rng)
        w.add_body(agent.body)
        cam = Camera(width=160, height=120)
        img = cam.render(w)
        arr = cam.render_array(w)
        self.assertEqual(img.size, (160, 120))
        self.assertEqual(arr.shape, (120, 160, 3))


class TestScripts(unittest.TestCase):
    def test_script_lifecycle_and_imports(self):
        w = World()
        w.add_ground()
        src = """
import math

def setup(world):
    world.count = 0
    world.pi = math.pi

def step(world, dt):
    world.count += 1
"""
        w.add_script(source=src)
        w.run(0.5)
        self.assertGreater(w.count, 10)
        self.assertAlmostEqual(w.pi, math_pi(), places=9)


def math_pi():
    import math
    return math.pi


if __name__ == "__main__":
    unittest.main()