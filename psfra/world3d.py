"""World3D: bodies, joints, thrusters, scripts, agents — and the step loop.

Mirrors the 2D `World` so tasks, scripts and the evolver carry over
unchanged. Substep order: thrusters/joints add forces, velocities
integrate, contacts are detected and solved, joints solve, positions and
orientations integrate.
"""
import math
import time

import numpy as np

from .bodies3d import Body3D
from .collision3d import aabb_overlap, collide
from .joints3d import BallJoint3D, RevoluteJoint3D
from .quat3 import qintegrate
from .shapes3d import Box3D, Sphere3D
from .solver3d import ContactPoint3D, repair_overlaps, solve_contacts
from .thrusters3d import Thruster3D
from .scripts import Script


class World3D:
    def __init__(self, gravity=(0.0, 0.0, -9.81), dt=1.0 / 120.0,
                 ccd=True, ccd_substeps=8):
        """ccd=True substeps a step so no body travels further than half its
        smallest half-width in one substep; ccd_substeps caps the count.
        """
        self.gravity = np.asarray(gravity, dtype=float)
        self.dt = float(dt)
        self.ccd = bool(ccd)
        self.ccd_substeps = int(ccd_substeps)
        # contact solver iterations; a script may lower these to trade solver
        # quality for pacing on a crowded world
        self.iterations = 10
        self.time = 0.0
        self.bodies = []
        self.joints = []
        self.thrusters = []
        self.agents = []
        self.scripts = []
        self.contacts = []          # diagnostic: contacts from last substep

    # ---- building --------------------------------------------------------
    def add_body(self, body):
        self.bodies.append(body)
        return body

    def add_box(self, size=(1.0, 1.0, 1.0), pos=(0.0, 0.0, 0.0),
                material=None, static=False, orient=None, density=None,
                name=""):
        return self.add_body(Body3D(Box3D(size, density=density or 1.0),
                                    pos=pos, orient=orient, material=material,
                                    dynamic=not static, name=name))

    def add_sphere(self, radius, pos=(0.0, 0.0, 0.0), material=None,
                   static=False, density=None, name=""):
        return self.add_body(Body3D(Sphere3D(radius, density=density or 1.0),
                                    pos=pos, material=material,
                                    dynamic=not static, name=name))

    def add_ground(self, size=(60.0, 60.0), thickness=2.0, top=0.0,
                   material=None):
        return self.add_box((size[0], size[1], thickness),
                            pos=(0.0, 0.0, top - thickness / 2.0),
                            static=True, name="ground")

    def add_ball_joint(self, a, b, anchor=None, name=""):
        j = BallJoint3D(a, b, anchor, name)
        self.joints.append(j)
        return j

    def add_revolute(self, a, b, anchor=None, axis=(0.0, 0.0, 1.0),
                     motor=None, limits=None, name=""):
        j = RevoluteJoint3D(a, b, anchor, axis, motor, limits, name)
        self.joints.append(j)
        return j

    def add_thruster(self, body_or_thruster, **kw):
        """Accept either a Thruster3D instance or a body + kwargs."""
        if isinstance(body_or_thruster, Thruster3D):
            t = body_or_thruster
        else:
            t = Thruster3D(body_or_thruster, **kw)
        self.thrusters.append(t)
        return t

    def add_agent(self, agent):
        self.agents.append(agent)
        return agent

    def add_script(self, source=None, path=None):
        s = Script(source=source, path=path)
        s.bind(self)
        s.setup(self)
        self.scripts.append(s)
        return s

    # ---- simulation ------------------------------------------------------
    def _substeps(self, dt, n):
        """Substeps needed so no body crosses another shape within one.

        A body that moves further than half its smallest half-width in a
        substep can pass clean through a neighbour and never be detected —
        tunnelling. Fast bodies therefore force extra substeps. The count is
        capped by `ccd_substeps`: past the ceiling the step is bounded and
        any deep overlap left over is handled by `repair_overlaps`.

        Spin counts as travel too. A hinged link turning 27 degrees a substep
        is integrated so coarsely that its anchor constraint decays: a driven
        hinge delivered 21% of its analytic response at 26.7 degrees per step
        and 94% at 3.6, with nothing about the solver changed between them.
        """
        if not self.ccd or n >= self.ccd_substeps:
            return n
        g = float(np.linalg.norm(self.gravity))
        worst = 0.0
        for b in self.bodies:
            if not b.dynamic:
                continue
            lo, hi = b.aabb()
            ah = np.maximum(np.abs(lo - b.pos), np.abs(hi - b.pos))
            half = float(np.min(ah))
            if half <= 0.0:
                continue
            # surface speed from spin, taken at the body's furthest extent
            travel = (float(np.linalg.norm(b.vel)) + g * dt
                      + float(np.linalg.norm(b.omega)) * float(np.max(ah)))
            worst = max(worst, (travel * dt) / (0.5 * half))
        if worst <= n:
            return n
        return min(self.ccd_substeps, int(math.ceil(worst)))

    def step(self, dt=None, iterations=None):
        dt = self.dt if dt is None else float(dt)
        iterations = self.iterations if iterations is None else int(iterations)
        for ag in self.agents:
            if not ag.done:
                ag.act(self)
        n = self._substeps(dt, max(1, int(round(dt / self.dt))))
        h = dt / n
        for _ in range(n):
            self._substep(h, iterations)
        for s in self.scripts:
            s.step(self, dt)
        self.time += dt

    def _substep(self, h, iterations):
        for t in self.thrusters:
            t.apply()
        for j in self.joints:
            if isinstance(j, RevoluteJoint3D):
                j.apply_motor(h)

        for b in self.bodies:
            if not b.dynamic:
                continue
            b.vel = b.vel + h * (b.force * b.inv_mass + self.gravity)
            b.omega = b.omega + h * (b.inv_inertia_world @ b.torque)

        self.contacts = self._detect(h)
        solve_contacts(self.contacts, iterations)
        for j in self.joints:
            j.solve(h)

        for b in self.bodies:
            if not b.dynamic:
                continue
            b.pos = b.pos + h * b.vel
            b.orient = qintegrate(b.orient, b.omega, h)
            b._update_inertia()
            b.force[:] = 0.0
            b.torque[:] = 0.0

        # the velocity solver cannot separate bodies that are deeply embedded
        # in each other, so repair those pairs after integrating
        repair_overlaps(self.contacts, self.joints)

    def _detect(self, h):
        pts = []
        n = len(self.bodies)
        aabbs = [b.aabb() for b in self.bodies]
        for i in range(n):
            for k in range(i + 1, n):
                a, b = self.bodies[i], self.bodies[k]
                if not a.dynamic and not b.dynamic:
                    continue
                lo1, hi1 = aabbs[i]
                lo2, hi2 = aabbs[k]
                if np.any(hi1 < lo2) or np.any(hi2 < lo1):
                    continue
                m = collide(a, b)
                if m is None:
                    continue
                for idx in range(len(m)):
                    pts.append(ContactPoint3D(
                        a, b, m.points[idx], m.normals[idx],
                        float(m.penetration[idx]), h))
        return pts

    def run(self, seconds, on_step=None, realtime=False):
        """Advance `seconds` of simulation time.

        realtime=True paces the loop to wall-clock time, so a world can be
        watched live instead of racing through the simulation.
        """
        end = self.time + float(seconds)
        if not realtime:
            while self.time < end - 1e-9:
                self.step()
                if on_step is not None:
                    on_step(self)
            return
        while self.time < end - 1e-9:
            start = time.monotonic()
            self.step()
            if on_step is not None:
                on_step(self)
            gap = self.dt - (time.monotonic() - start)
            if gap > 0:
                time.sleep(gap)

    # ---- queries ---------------------------------------------------------
    def bodies_near(self, point, radius):
        p = np.asarray(point, dtype=float)
        out = []
        for b in self.bodies:
            lo, hi = b.aabb()
            half = float(np.max(np.maximum(np.abs(lo - b.pos), np.abs(hi - b.pos))))
            if float(np.linalg.norm(b.pos - p)) <= radius + half:
                out.append(b)
        return out