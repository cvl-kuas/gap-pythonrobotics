"""EKF localization with a velocity scale-factor state.

Ported from PythonRobotics
``Localization/extended_kalman_filter/ekf_with_velocity_correction.py``.
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

State ``[x, y, yaw, v, s]``: the unicycle of ``_model.py`` plus a scale
factor ``s`` multiplying the commanded speed (a mis-calibrated wheel radius or
odometer gain), estimated from GPS-like ``[x, y]`` fixes.

Differences from upstream: one step is a pure function of
``(x, P, u, z, dt, Q, R)`` and ``z=None`` returns the prediction only.

Upstream bug, corrected by default: the motion model overwrites the velocity
state with the commanded ``v``, but upstream's Jacobian differentiates a
model that carries it over (``dv'/dv = 1``, ``dx'/dv = dt s cos(yaw)``). The
velocity variance then grows by ``Q[3][3]`` on every step and absorbs most of
each along-track correction, into a state that is thrown away on the next
prediction, so the scale factor is corrected too little and its estimate is
biased as soon as the fixes are noisy. ``jacobian="exact"`` (default) is the
Jacobian of the model as written (velocity row and column zero);
``jacobian="upstream"`` keeps upstream's.
"""

from __future__ import annotations

import math

import numpy as np

NX = 5  # state [x, y, yaw, v, s]
JACOBIANS = ("exact", "upstream")

#: Upstream defaults: process and GPS observation covariance.
DEFAULT_Q = np.diag([0.1, 0.1, np.deg2rad(1.0), 0.4, 0.1]) ** 2
DEFAULT_R = np.diag([0.1, 0.1]) ** 2

#: GPS-like observation matrix: z = [x, y].
H = np.array([[1.0, 0.0, 0.0, 0.0, 0.0],
              [0.0, 1.0, 0.0, 0.0, 0.0]])


def motion_model(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """``x += s v dt cos(yaw)``, ``y += s v dt sin(yaw)``, ``yaw += yaw_rate dt``,
    ``v = commanded v``, ``s`` constant."""
    return np.array([x[0] + dt * math.cos(x[2]) * x[4] * u[0],
                     x[1] + dt * math.sin(x[2]) * x[4] * u[0],
                     x[2] + dt * u[1],
                     u[0],
                     x[4]])


def ekf_step(x, P, u, z, dt, Q, R, jacobian="exact"):
    x_pred = motion_model(x, u, dt)
    yaw, v, s = x[2], u[0], x[4]
    carried = 1.0 if jacobian == "upstream" else 0.0  # is v' a function of the v state?
    jF = np.array([
        [1.0, 0.0, -dt * v * s * math.sin(yaw), carried * dt * s * math.cos(yaw),
         dt * v * math.cos(yaw)],
        [0.0, 1.0, dt * v * s * math.cos(yaw), carried * dt * s * math.sin(yaw),
         dt * v * math.sin(yaw)],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, carried, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0]])
    P_pred = jF @ P @ jF.T + Q
    if z is None:
        return x_pred, P_pred
    y = z - H @ x_pred
    S = H @ P_pred @ H.T + R
    K = P_pred @ H.T @ np.linalg.inv(S)
    return x_pred + K @ y, (np.eye(NX) - K @ H) @ P_pred
