"""Shared helpers of the path-tracking tools: angles, argument checks, the
kinematic bicycle step and the demo speed profiles.

Ported from PythonRobotics (https://github.com/AtsushiSakai/PythonRobotics):
``utils/angle.py`` (``angle_mod``), the ``State.update`` / ``update``
functions of ``PathTracking/stanley_control/stanley_control.py`` and
``PathTracking/lqr_steer_control/lqr_steer_control.py``, and the
``calc_speed_profile`` functions of the two LQR demos.
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Differences from upstream: one bicycle step serves every controller (steer is
clipped and yaw wrapped to [-pi, pi) for all of them; upstream wraps yaw only
in the pure-pursuit and Stanley demos, which changes no control output).
"""

from __future__ import annotations

import math

import numpy as np


def angle_mod(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def as_state(state, n: int = 4, name: str = "state") -> list[float]:
    arr = np.asarray(state, dtype=float).ravel()
    if arr.size != n or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be {n} finite numbers")
    return [float(a) for a in arr]


def as_path(path, yaw=None, curvature=None, *, need_yaw=False, need_curvature=False):
    """Validate a reference path; returns ``(cx, cy, cyaw, ck)`` float arrays."""
    pts = np.asarray(path, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError("path must be [[x, y], ...] with at least 2 points")
    if not np.all(np.isfinite(pts)):
        raise ValueError("path must be finite")
    out = [pts[:, 0], pts[:, 1]]
    for name, values, needed in (("yaw", yaw, need_yaw), ("curvature", curvature, need_curvature)):
        if values is None:
            if needed:
                raise ValueError(f"{name} is required for this controller")
            out.append(None)
            continue
        arr = np.asarray(values, dtype=float).ravel()
        if len(arr) != len(pts):
            raise ValueError(f"{name} must have one value per path point")
        out.append(arr)
    return tuple(out)


def check_positive(**values) -> None:
    for name, value in values.items():
        if not value > 0:
            raise ValueError(f"{name} must be > 0")


def as_index(index, n: int, name: str = "last_target_index"):
    """``None`` or an index clamped into the path."""
    if index is None:
        return None
    if index < 0:
        raise ValueError(f"{name} must be >= 0")
    return min(int(index), n - 1)


def bicycle_step(state, accel, steer, dt, wheelbase, max_steer) -> list[float]:
    """One Euler step of upstream's rear-axle kinematic bicycle."""
    x, y, yaw, v = state
    steer = min(max(steer, -max_steer), max_steer)
    x = x + v * math.cos(yaw) * dt
    y = y + v * math.sin(yaw) * dt
    yaw = angle_mod(yaw + v / wheelbase * math.tan(steer) * dt)
    v = v + accel * dt
    return [x, y, yaw, v]


def switchback_speed_profile(cyaw, target_speed: float) -> list[float]:
    """``calc_speed_profile`` of lqr_steer_control.py: stop at the last point,
    stop and reverse where the path yaw jumps by 45–90 degrees."""
    profile = [target_speed] * len(cyaw)
    direction = 1.0
    for i in range(len(cyaw) - 1):
        dyaw = abs(cyaw[i + 1] - cyaw[i])
        switch = math.pi / 4.0 <= dyaw < math.pi / 2.0
        if switch:
            direction *= -1
        profile[i] = target_speed if direction == 1.0 else -target_speed
        if switch:
            profile[i] = 0.0
    profile[-1] = 0.0
    return profile


def slowdown_speed_profile(cyaw, target_speed: float) -> list[float]:
    """``calc_speed_profile`` of lqr_speed_steer_control.py: as above, but the
    last 40 points ramp down instead of ending at zero."""
    profile = switchback_speed_profile(cyaw, target_speed)
    profile[-1] = target_speed
    floor = 1.0 / 3.6
    # Upstream's loop starts at ``-0``, i.e. it also slows the *first* point.
    for i in range(min(40, len(profile))):
        profile[-i] = max(target_speed / (50 - i), floor)
    return profile


def cross_track_errors(points, cx, cy) -> np.ndarray:
    """Unsigned distance [m] from each point to the polyline ``(cx, cy)``."""
    ax, ay = cx[:-1], cy[:-1]
    dx, dy = np.diff(cx), np.diff(cy)
    seg2 = np.maximum(dx * dx + dy * dy, 1e-300)
    out = np.empty(len(points))
    for i, (px, py) in enumerate(points):
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / seg2, 0.0, 1.0)
        out[i] = np.sqrt(np.min((ax + t * dx - px) ** 2 + (ay + t * dy - py) ** 2))
    return out
