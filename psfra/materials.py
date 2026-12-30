"""PSFRA materials — grip (friction), bounce, density, deformation.

`deformation` is 0 for rigid bodies up to 1 for very soft ones. It is used
by the solver to soften contacts (lower Baumgarte beta, larger slop) and by
the camera renderer to draw squash on impact.
"""
from dataclasses import dataclass
import math


@dataclass
class Material:
    name: str = "default"
    friction: float = 0.6       # grip: 0 = ice, ~1 = rubber, >1 = grippy
    restitution: float = 0.0    # bounciness, 0..1
    density: float = 1.0        # mass per unit area (this is a 2D engine)
    deformation: float = 0.0    # 0 = rigid, 1 = soft / squishy
    color: tuple = (170, 170, 178)

    def __post_init__(self):
        self.friction = max(0.0, self.friction)
        self.restitution = min(1.0, max(0.0, self.restitution))
        self.deformation = min(1.0, max(0.0, self.deformation))
        if self.density <= 0:
            raise ValueError("density must be positive")


def combine_friction(a: "Material", b: "Material") -> float:
    """Box2D-style geometric mean of the two grips."""
    return math.sqrt(max(a.friction, 0.0) * max(b.friction, 0.0))


def combine_restitution(a: "Material", b: "Material") -> float:
    return max(a.restitution, b.restitution)


def combine_softness(a: "Material", b: "Material") -> float:
    return max(a.deformation, b.deformation)


DEFAULT = Material()
RUBBER = Material("rubber", friction=1.1, restitution=0.35, density=1.2,
                  color=(62, 62, 68))
ICE = Material("ice", friction=0.02, restitution=0.05, density=0.9,
               color=(190, 225, 245))
STEEL = Material("steel", friction=0.4, restitution=0.1, density=7.8,
                 color=(140, 146, 158))
WOOD = Material("wood", friction=0.6, restitution=0.1, density=0.7,
                color=(176, 128, 84))
FOAM = Material("foam", friction=0.9, restitution=0.0, density=0.25,
                deformation=0.85, color=(240, 200, 120))
GLASS = Material("glass", friction=0.2, restitution=0.25, density=2.5,
                 color=(180, 220, 230))

REGISTRY = {m.name: m for m in
            (DEFAULT, RUBBER, ICE, STEEL, WOOD, FOAM, GLASS)}


def get(name: str) -> Material:
    return REGISTRY[name]