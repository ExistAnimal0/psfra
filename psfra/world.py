"""World: bodies, joints, thrusters, scripts, agents — and the step loop."""
import math
import time

import numpy as np

from .bodies import Body
from .shapes import Circle, Polygon, box_verts
from .collision import collide
from .solver import ContactPoint, repair_overlaps, solve_contacts
from .joints import RevoluteJoint
from .thrusters import Thruster
from .scripts import Script


class World:
    def __init__(self, gravity=(0.0, -9.81), dt=1.0 / 120.0,
                 ccd=True, ccd_substeps=8):
        """ccd=True substeps a step so no body travels further than half its
        smallest half-width in one substep; ccd_substeps caps the count.
        """
        self.gravity = np.asarray(gravity, dtype=float)
        self.dt = float(dt)
        self.ccd = bool(ccd)
        self.ccd_substeps = int(ccd_substeps)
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

    def add_box(self, w, h, pos=(0.0, 0.0), material=None, static=False,
                angle=0.0, name=""):
        return self.add_body(Body(Polygon(box_verts(w, h)), material, pos,
                                  angle, static, name))

    def add_circle(self, r, pos=(0.0, 0.0), material=None, static=False,
                   name=""):
        return self.add_body(Body(Circle(r), material, pos, 0.0, static, name))

    def add_ground(self, width=200.0, top=0.0, thickness=2.0, material=None):
        return self.add_box(width, thickness,
                            pos=(0.0, top - thickness / 2.0),
                            static=True, name="ground")

    def add_joint(self, a, b, anchor=None, motor=None, limits=None, name=""):
        j = RevoluteJoint(a, b, anchor, motor, limits, name)
        self.joints.append(j)
        return j

    def add_thruster(self, body_or_thruster, **kw):
        """Accept either a Thruster instance or a body + kwargs."""
        from .thrusters import Thruster
        if isinstance(body_or_thruster, Thruster):
            t = body_or_thruster
        else:
            t = Thruster(body_or_thruster, **kw)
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
        """
        if not self.ccd or n >= self.ccd_substeps:
            return n
        g = float(np.hypot(*self.gravity))
        worst = 0.0
        for b in self.bodies:
            if b.is_static:
                continue
            half = float(np.min(b.shape.aabb_half()))
            if half <= 0.0:
                continue
            travel = float(np.hypot(*b.vel)) + g * dt
            worst = max(worst, (travel * dt) / (0.5 * half))
        if worst <= n:
            return n
        return min(self.ccd_substeps, int(math.ceil(worst)))

    def step(self, dt=None, iterations=10):
        dt = self.dt if dt is None else float(dt)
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
            j.apply_motor()

        g_force = self.gravity
        for b in self.bodies:
            if b.is_static:
                continue
            b.vel = b.vel + h * b.inv_mass * (b.force + g_force * b.mass)
            b.omega = b.omega + h * b.inv_inertia * b.torque

        self.contacts = self._detect(h)
        solve_contacts(self.contacts, iterations)
        for j in self.joints:
            j.solve(h)

        for b in self.bodies:
            if b.is_static:
                continue
            b.pos = b.pos + h * b.vel
            b.angle = b.angle + h * b.omega
            b.clear_forces()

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
                if a.is_static and b.is_static:
                    continue
                lo1, hi1 = aabbs[i]
                lo2, hi2 = aabbs[k]
                if np.any(hi1 < lo2) or np.any(hi2 < lo1):
                    continue
                m = collide(a, b)
                if m is None:
                    continue
                for (p, pen) in m.points:
                    pts.append(ContactPoint(a, b, p, m.normal, pen, h))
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
            if float(np.hypot(*(b.pos - p))) <= radius + b.shape.aabb_half().max():
                out.append(b)
        return out