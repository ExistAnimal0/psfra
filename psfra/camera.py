"""Camera: renders the world to an image with PIL.

Pure software rendering — enough for debugging, demos, and feeding
vision models (the render is a plain RGB array, so yolo/torch/etc. can
consume it directly from a script).
"""
import numpy as np
from PIL import Image, ImageDraw

from .shapes import Circle, Polygon


class Camera:
    def __init__(self, x=0.0, y=0.0, zoom=40.0, width=640, height=480):
        self.x = float(x)
        self.y = float(y)
        self.zoom = float(zoom)
        self.width = int(width)
        self.height = int(height)

    def follow(self, point, margin=0.0):
        self.x = float(point[0])
        self.y = float(point[1])

    def to_screen(self, p):
        return ((p[0] - self.x) * self.zoom + self.width / 2.0,
                self.height / 2.0 - (p[1] - self.y) * self.zoom)

    def render(self, world, background=(244, 244, 248)):
        img = Image.new("RGB", (self.width, self.height), background)
        d = ImageDraw.Draw(img)
        self._draw_grid(d)

        for body in world.bodies:
            color = tuple(body.material.color)
            if isinstance(body.shape, Polygon):
                pts = [self.to_screen(v) for v in body.world_verts()]
                d.polygon(pts, fill=color, outline=(40, 40, 46))
            else:
                r = body.shape.radius * self.zoom
                sx, sy = self.to_screen(body.pos)
                d.ellipse([sx - r, sy - r, sx + r, sy + r],
                          fill=color, outline=(40, 40, 46))

        for j in world.joints:
            sx, sy = self.to_screen(j.world_anchor())
            d.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], fill=(20, 20, 20))

        for t in world.thrusters:
            ax, ay = self.to_screen(t.world_anchor())
            dr = t.world_direction()
            # plume opposite the thrust direction, length ~ thrust
            plume = min(60.0, t.last_thrust * 1.5)
            ex = ax - dr[0] * plume
            ey = ay + dr[1] * plume
            if t.input > t.rpm_range[0] + 1e-9:
                d.line([ax, ay, ex, ey], fill=(255, 140, 40), width=3)
            d.ellipse([ax - 4, ay - 4, ax + 4, ay + 4], fill=(90, 90, 100))

        for ag in world.agents:
            b = ag.body
            if isinstance(b.shape, Polygon):
                pts = [self.to_screen(v) for v in b.world_verts()]
                d.polygon(pts, outline=(220, 30, 30), width=2)
            sx, sy = self.to_screen(b.pos)
            d.text((sx + 6, sy - 16), ag.name, fill=(150, 30, 30))

        d.text((6, 6), f"t={world.time:6.2f}s", fill=(60, 60, 60))
        return img

    def _draw_grid(self, d):
        x_min = self.x - (self.width / 2.0) / self.zoom
        x_max = self.x + (self.width / 2.0) / self.zoom
        y_min = self.y - (self.height / 2.0) / self.zoom
        y_max = self.y + (self.height / 2.0) / self.zoom
        grey = (222, 222, 228)
        for gx in range(int(np.floor(x_min)), int(np.ceil(x_max)) + 1):
            sx, _ = self.to_screen((gx, 0))
            d.line([sx, 0, sx, self.height], fill=grey, width=1)
        for gy in range(int(np.floor(y_min)), int(np.ceil(y_max)) + 1):
            _, sy = self.to_screen((0, gy))
            d.line([0, sy, self.width, sy], fill=grey, width=1)

    def save(self, img, path):
        img.save(path)

    def render_array(self, world):
        """RGB uint8 array — hand this straight to a vision model."""
        return np.array(self.render(world))