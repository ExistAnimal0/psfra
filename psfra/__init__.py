"""PSFRA — Physics Solver For Robotics Applications.

A self-made physics engine (ISAAC-style ambitions, from-scratch core):
rigid bodies, materials with grip and deformation, joints for arms,
thrusters with rotation-thrust curves, cameras, python script hooks,
evolutionary training of neural-net agents — in 2D and in 3D.
"""
from .materials import (Material, DEFAULT, RUBBER, ICE, STEEL, WOOD, FOAM,
                        GLASS, REGISTRY, combine_friction,
                        combine_restitution, combine_softness)
from .shapes import Circle, Polygon, box_verts, rotate
from .bodies import Body
from .collision import collide, Manifold
from .joints import RevoluteJoint
from .thrusters import Thruster, ThrustCurve
from .control import PID
from .nn import MLP
from .agents import Agent
from .camera import Camera
from .scripts import Script
from .world import World
from .viewer import Viewer
from .evolution import Evolver, EvolveConfig, breed, delta_breed

# ---- 3D engine -----------------------------------------------------------
from .quat3 import qmul, qrot, qmat, qaxis_angle, qintegrate, qidentity
from .shapes3d import Sphere3D, Box3D, Compound3D
from .bodies3d import Body3D
from .collision3d import collide as collide3d, Manifold3D, aabb_overlap
from .solver3d import ContactPoint3D, solve_contacts as solve_contacts3d
from .joints3d import BallJoint3D, RevoluteJoint3D
from .thrusters3d import Thruster3D
from .camera3d import Camera3D
from .world3d import World3D
from .tasks3d import (landing_episode as landing_episode3d,
                      make_landing_agent as make_landing_agent3d, obs3d)

__version__ = "0.2.0"

__all__ = [
    "Material", "DEFAULT", "RUBBER", "ICE", "STEEL", "WOOD", "FOAM", "GLASS",
    "REGISTRY", "combine_friction", "combine_restitution", "combine_softness",
    "Circle", "Polygon", "box_verts", "rotate", "Body",
    "collide", "Manifold", "RevoluteJoint", "Thruster", "ThrustCurve",
    "PID", "MLP", "Agent", "Camera", "Script", "World", "Viewer",
    "Evolver", "EvolveConfig", "breed", "delta_breed",
    "qmul", "qrot", "qmat", "qaxis_angle", "qintegrate", "qidentity",
    "Sphere3D", "Box3D", "Compound3D", "Body3D", "collide3d", "Manifold3D", "aabb_overlap",
    "ContactPoint3D", "solve_contacts3d", "BallJoint3D", "RevoluteJoint3D",
    "Thruster3D", "Camera3D", "World3D",
    "landing_episode3d", "make_landing_agent3d", "obs3d", "__version__",
]