"""Evolutionary training — the scheme from existanimal0's emails.

Breed (default), "PSFRA Evolution":
    top 5 scorers  -> 10 mutated children each   (50)
    25 random      ->  2 mutated children each   (50)
    = 100 children per generation.

Delta mode, "PSFRA evolution idea 3":
    pick n random bots from the bottom and n from the top,
    delta = mean(top NNs) - mean(bottom NNs),
    the winning bot gets a child with `delta * x` added to every weight,
    plus x more children of the top-x with random mutations.
    (Mixed into an otherwise normal breed generation.)
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .nn import MLP


@dataclass
class EvolveConfig:
    pop_size: int = 100
    n_top: int = 5
    children_per_top: int = 10
    n_random: int = 25
    children_per_random: int = 2
    mutation_sigma: float = 0.1
    mutation_rate: float = 0.25
    keep_elite: bool = False
    seed: Optional[int] = None


def _mutate(params, sizes, cfg, rng):
    return MLP(sizes, rng=rng,
               params=params).mutate(cfg.mutation_sigma, cfg.mutation_rate,
                                     rng=rng).params


def breed(scored, sizes, cfg, rng):
    """scored: list of (params, score). Returns a list of child genomes."""
    order = sorted(range(len(scored)), key=lambda i: -scored[i][1])
    children = []
    for idx in order[:cfg.n_top]:
        p = scored[idx][0]
        for _ in range(cfg.children_per_top):
            children.append(_mutate(p, sizes, cfg, rng))
    rest = order[cfg.n_top:]
    if rest:
        k = min(cfg.n_random, len(rest))
        pick = rng.choice(len(rest), size=k, replace=False)
        for pi in pick:
            p = scored[rest[int(pi)]][0]
            for _ in range(cfg.children_per_random):
                children.append(_mutate(p, sizes, cfg, rng))
    if cfg.keep_elite and order:
        children.insert(0, scored[order[0]][0].copy())
    return children


def delta_breed(scored, sizes, cfg, rng, n_bottom=5, n_top=5, x=3):
    """Idea-3 operator. Returns (children, delta)."""
    order = sorted(range(len(scored)), key=lambda i: -scored[i][1])
    n = len(scored)
    half = max(1, n // 2)
    top_pool = order[:half]
    bottom_pool = order[half:]
    if not bottom_pool:
        bottom_pool = order  # degenerate tiny population
    tb = rng.choice(top_pool, size=min(n_top, len(top_pool)), replace=False)
    bb = rng.choice(bottom_pool, size=min(n_bottom, len(bottom_pool)),
                    replace=False)
    delta = (np.mean([scored[int(i)][0] for i in tb], axis=0)
             - np.mean([scored[int(i)][0] for i in bb], axis=0))
    winner = scored[order[0]][0]
    children = [winner + x * delta]
    for k in range(min(x, len(order))):
        children.append(_mutate(scored[order[k]][0], sizes, cfg, rng))
    return children, delta


class Evolver:
    def __init__(self, make_agent, episode, sizes, cfg=None, mode="breed",
                 delta_kwargs=None, rng=None):
        """
        make_agent(params, rng) -> Agent   (fresh agent per genome)
        episode(agent) -> score            (sets up its own world)
        sizes: NN layer sizes
        mode: "breed" or "delta"
        """
        self.make_agent = make_agent
        self.episode = episode
        self.sizes = list(sizes)
        self.cfg = cfg or EvolveConfig()
        self.mode = mode
        self.delta_kwargs = delta_kwargs or {}
        self.rng = rng or np.random.default_rng(self.cfg.seed)

    def run(self, generations=10, on_generation=None, initial=None):
        rng = self.rng
        cfg = self.cfg
        pop = initial if initial is not None else \
            [MLP(self.sizes, rng=rng).params for _ in range(cfg.pop_size)]
        history = []
        for gen in range(generations):
            scored = []
            for params in pop:
                agent = self.make_agent(params, rng)
                s = float(self.episode(agent))
                scored.append((np.asarray(params), s))
            scores = [s for _, s in scored]
            best_i = int(np.argmax(scores))
            stats = {
                "gen": gen,
                "best": scores[best_i],
                "mean": float(np.mean(scores)),
                "worst": min(scores),
                "best_params": scored[best_i][0].copy(),
                "scores": scores,
            }
            history.append(stats)
            if on_generation is not None:
                on_generation(stats)

            if self.mode == "delta" and gen > 0:
                children, _ = delta_breed(scored, self.sizes, cfg, rng,
                                          **self.delta_kwargs)
            else:
                children = breed(scored, self.sizes, cfg, rng)
            pop = children
        return history, pop