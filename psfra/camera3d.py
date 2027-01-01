"""Camera3D: perspective software renderer for World3D.

Projects bodies through a pinhole camera, shades faces with a directional
light, and paints back-to-front (painter's algorithm). Good enough for
demos, gifs, and feeding vision models — the render is a plain RGB array.
"""
import numpy as np
from types import SimpleNamespace

from PIL import Image, ImageDraw

from .shapes3d import Box3D, Compound3D, Sphere3D

def _rotate(v, axis, angle):
    """Rotate `v` about a unit `axis` by `angle` radians (Rodrigues)."""
    c, s = np.cos(angle), np.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * (axis @ v) * (1.0 - c)


NEAR = 0.05
LIGHT = np.array([0.4, -0.6, 0.8])
LIGHT = LIGHT / float(np.linalg.norm(LIGHT))


class Camera3D:
    def __init__(self, pos=(7.0, -9.0, 5.0), target=(0.0, 0.0, 1.5),
                 up=(0.0, 0.0, 1.0), fov=55.0, width=640, height=480):
        self.pos = np.asarray(pos, dtype=float)
        self.target = np.asarray(target, dtype=float)
        self.up = np.asarray(up, dtype=float)
        self.fov = float(fov)
        self.width = int(width)
        self.height = int(height)
        f = self.target - self.pos
        f /= max(1e-12, float(np.linalg.norm(f)))
        r = np.cross(f, self.up)
        r /= max(1e-12, float(np.linalg.norm(r)))
        self.fwd, self.right, self.upv = f, r, np.cross(r, f)
        self.fx = (self.width / 2.0) / np.tan(np.radians(self.fov) / 2.0)
        self.home = (self.pos.copy(), self.target.copy())
        self._look()

    def _look(self):
        f = self.target - self.pos
        f /= max(1e-12, float(np.linalg.norm(f)))
        r = np.cross(f, self.up)
        r /= max(1e-12, float(np.linalg.norm(r)))
        self.fwd, self.right, self.upv = f, r, np.cross(r, f)

    def follow(self, point, margin=0.0):
        self.target = np.asarray(point, dtype=float)
        self._look()

    # ---- interactive orbit -----------------------------------------------
    def orbit(self, dyaw=0.0, dpitch=0.0, dzoom=0.0):
        """Move the viewpoint around the target.

        dyaw turns about the world up axis, dpitch raises the viewpoint,
        dzoom scales the distance. The view stays above the ground plane and
        within a sane range.
        """
        v = self.pos - self.target
        dist = float(np.linalg.norm(v))
        if dist < 1e-9:
            return
        v = _rotate(v, self.up, dyaw)
        right = np.cross(v, self.up)
        n = float(np.linalg.norm(right))
        if n > 1e-9:
            v = _rotate(v, right / n, dpitch)   # positive raises the viewpoint
        dist = min(60.0, max(2.0, dist * (1.0 + dzoom)))
        v /= max(1e-12, float(np.linalg.norm(v)))
        # keep the viewpoint above the ground plane, preserving its bearing
        min_z = 0.3 - float(self.target[2])
        if float(v[2]) * dist < min_z:
            horiz = np.array([float(v[0]), float(v[1]), 0.0])
            if float(np.linalg.norm(horiz)) < 1e-9:
                horiz = np.array([1.0, 0.0, 0.0])
            v = np.array([float(horiz[0]), float(horiz[1]), max(min_z, 0.0) / dist])
            v /= max(1e-12, float(np.linalg.norm(v)))
        self.pos = self.target + v * dist
        self._look()

    def reset(self):
        """Return the viewpoint to where it was constructed."""
        self.pos, self.target = self.home[0].copy(), self.home[1].copy()
        self._look()

    # ---- projection ------------------------------------------------------
    def _cam(self, p):
        d = np.asarray(p, dtype=float) - self.pos
        return float(d @ self.right), float(d @ self.upv), float(d @ self.fwd)

    def _project(self, p):
        xc, yc, zc = self._cam(p)
        if zc < NEAR:
            return None
        return (self.width / 2.0 + self.fx * xc / zc,
                self.height / 2.0 - self.fx * yc / zc, zc)

    # ---- rendering -------------------------------------------------------
    def render(self, world, background=(24, 26, 32)):
        img = Image.new("RGB", (self.width, self.height), background)
        d = ImageDraw.Draw(img)
        self._draw_grid(d)

        items = []  # (depth, callable)
        for body in world.bodies:
            color = tuple(body.material.color) if body.material else (170, 170, 178)
            if isinstance(body.shape, Sphere3D):
                it = self._sphere_item(body, color)
            elif isinstance(body.shape, Box3D):
                it = self._box_items(body, color)
            elif isinstance(body.shape, Compound3D):
                it = []
                for (shape, wpos, worient) in body.shape.world_parts(
                        body.pos, body.orient):
                    proxy = SimpleNamespace(shape=shape, pos=wpos,
                                            orient=worient)
                    if isinstance(shape, Sphere3D):
                        it.extend(self._sphere_item(proxy, color))
                    else:
                        it.extend(self._box_items(proxy, color))
            else:
                it = []
            items.extend(it)

        items.sort(key=lambda t: -t[0])
        for _, draw in items:
            draw(d)

        self._draw_thrusters(d, world)
        for ag in world.agents:
            s = self._project(ag.body.pos)
            if s is not None:
                d.text((s[0] + 6, s[1] - 16), ag.name, fill=(220, 80, 80))
        d.text((6, 6), f"t={world.time:6.2f}s", fill=(150, 150, 158))
        return img

    def _shade(self, color, normal):
        b = 0.5 + 0.5 * max(0.0, float(normal @ LIGHT))
        return tuple(int(max(0, min(255, c * b))) for c in color)

    def _sphere_item(self, body, color):
        s = self._project(body.pos)
        if s is None:
            return []
        rp = self.fx * body.shape.radius / s[2]
        col = self._shade(color, np.array([0.3, -0.3, 0.9]))
        sx, sy, zc = s

        def draw(d):
            d.ellipse([sx - rp, sy - rp, sx + rp, sy + rp],
                      fill=col, outline=(20, 20, 24))
        return [(zc, draw)]

    def _box_items(self, body, color):
        shape = body.shape
        verts = shape.world_verts(body.pos, body.orient)
        normals = shape.face_normals_world(body.orient)
        out = []
        for fi, (idxs, _, _) in enumerate(shape.faces):
            n = normals[fi]
            poly = verts[idxs]
            center = poly.mean(axis=0)
            if float(n @ (center - self.pos)) >= 0.0:
                continue  # back-facing
            pts = [self._project(p) for p in poly]
            if any(p is None for p in pts):
                continue  # straddles the near plane: skip (simple)
            depth = sum(p[2] for p in pts) / len(pts)
            screen = [(p[0], p[1]) for p in pts]
            col = self._shade(color, n)

            def draw(d, screen=screen, col=col):
                d.polygon(screen, fill=col, outline=(18, 18, 22))
            out.append((depth, draw))
        return out

    def _draw_thrusters(self, d, world):
        for t in world.thrusters:
            a = self._project(t.world_anchor())
            if a is None:
                continue
            dirw = t.world_direction()
            plen = min(2.5, t.last_thrust * 0.06)
            end = t.world_anchor() - dirw * plen
            e = self._project(end)
            if e is not None and t.input > t.rpm_range[0] + 1e-9:
                d.line([a[0], a[1], e[0], e[1]], fill=(255, 140, 40), width=3)
            r = max(2, int(40.0 / max(NEAR, a[2])))
            d.ellipse([a[0] - r, a[1] - r, a[0] + r, a[1] + r],
                      fill=(90, 90, 100))

    def _draw_grid(self, d, extent=12, step=1):
        grey = (52, 56, 64)
        for g in range(-extent, extent + 1, step):
            p1 = self._project((g, -extent, 0.0))
            p2 = self._project((g, extent, 0.0))
            if p1 and p2:
                d.line([p1[0], p1[1], p2[0], p2[1]], fill=grey, width=1)
            p1 = self._project((-extent, g, 0.0))
            p2 = self._project((extent, g, 0.0))
            if p1 and p2:
                d.line([p1[0], p1[1], p2[0], p2[1]], fill=grey, width=1)

    def save(self, img, path):
        img.save(path)

    def render_array(self, world):
        """RGB uint8 array — hand this straight to a vision model."""
        return np.array(self.render(world))