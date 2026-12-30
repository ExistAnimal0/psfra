"""Quaternion and 3D rotation helpers (Hamilton, q = [w, x, y, z]).

Pure numpy, no external deps: the engine stays self-contained.
"""
import numpy as np


def qmul(a, b):
    """Hamilton product of quaternions [w, x, y, z]."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qnorm(q):
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def qrot(q, v):
    """Rotate 3D vector(s) `v` by quaternion q. v may be (3,) or (N,3)."""
    v = np.asarray(v, dtype=float)
    single = v.ndim == 1
    v2 = np.atleast_2d(v)
    qv = q[1:]
    t = 2.0 * np.cross(qv[None, :], v2)
    out = v2 + q[0] * t + np.cross(qv[None, :], t)
    return out[0] if single else out


def qmat(q):
    """Rotation matrix for quaternion q."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def qaxis_angle(axis, angle):
    """Quaternion from an axis (unit) and angle (rad)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / max(1e-12, float(np.linalg.norm(axis)))
    s = np.sin(angle / 2.0)
    return np.array([np.cos(angle / 2.0), *(axis * s)])


def qidentity():
    return np.array([1.0, 0.0, 0.0, 0.0])


def qintegrate(q, omega, dt):
    """Advance orientation by world-frame angular velocity: q += dt/2 * (0,ω)⊗q."""
    wq = np.array([0.0, *omega])
    dq = 0.5 * dt * qmul(wq, q)
    return qnorm(q + dq)