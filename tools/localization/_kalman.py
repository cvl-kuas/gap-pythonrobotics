"""Gaussian filters (EKF, UKF, CKF) for planar GPS localization.

Ported from PythonRobotics
``Localization/extended_kalman_filter/extended_kalman_filter.py``,
``Localization/unscented_kalman_filter/unscented_kalman_filter.py`` and
``Localization/cubature_kalman_filter/cubature_kalman_filter.py``.
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Differences from upstream:

- ``ekf_step(jacobian="exact")`` (default) uses the Jacobian of the motion
  model as it is actually applied: the velocity state is overwritten by the
  commanded speed, so the predicted state does not depend on it.
  ``jacobian="upstream"`` keeps upstream's matrix, which has velocity terms
  as if the state were carried over, and reproduces upstream's numbers;
- one step is a pure function of ``(x, P, u, z, dt, Q, R)``; ``z=None``
  returns the prediction only;
- the CKF keeps upstream's cubature rule (2n points at ``±sqrt(n)`` columns
  of ``sqrtm(P)``, equal weights) but runs it on the same unicycle model and
  ``[x, y]`` observation as the EKF/UKF, not on upstream's 5-state CTRV model
  with a 4-vector measurement, so the three filters are interchangeable;
- upstream's CKF motion function mutates the cubature points in place, so its
  predicted covariance is built from points propagated twice. Here each point
  is propagated once.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import sqrtm

from ._model import NX, H, motion_model

#: Upstream defaults (EKF/UKF): process and GPS observation covariance.
DEFAULT_Q = np.diag([0.1, 0.1, np.deg2rad(1.0), 1.0]) ** 2
DEFAULT_R = np.diag([1.0, 1.0]) ** 2


def _sqrtm(P: np.ndarray) -> np.ndarray:
    root = np.asarray(sqrtm(P))
    if np.iscomplexobj(root):
        if np.abs(root.imag).max() > 1e-8 * max(1.0, np.abs(root.real).max()):
            raise ValueError("P must be positive semi-definite")
        root = root.real
    if not np.all(np.isfinite(root)):
        raise ValueError("P must be positive semi-definite")
    return root


JACOBIANS = ("exact", "upstream")


def ekf_step(x, P, u, z, dt, Q, R, jacobian="exact"):
    if jacobian not in JACOBIANS:
        raise ValueError(f"jacobian must be one of {JACOBIANS}, got {jacobian!r}")
    x_pred = motion_model(x, u, dt)
    yaw, v = x[2], u[0]
    # The motion model takes the speed from the control and overwrites the
    # velocity state with it, so nothing depends on the previous v: its
    # column is zero. Upstream differentiates as if v were carried over.
    carried = 1.0 if jacobian == "upstream" else 0.0
    jF = np.array([
        [1.0, 0.0, -dt * v * math.sin(yaw), carried * dt * math.cos(yaw)],
        [0.0, 1.0, dt * v * math.cos(yaw), carried * dt * math.sin(yaw)],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, carried]])
    P_pred = jF @ P @ jF.T + Q
    if z is None:
        return x_pred, P_pred
    y = z - H @ x_pred
    S = H @ P_pred @ H.T + R
    K = P_pred @ H.T @ np.linalg.inv(S)
    return x_pred + K @ y, (np.eye(NX) - K @ H) @ P_pred


def _ukf_sigma_points(x, P, gamma):
    root = _sqrtm(P)
    return np.vstack([x, x + gamma * root.T, x - gamma * root.T])  # (2n+1, n)


def _weighted_outer(a, b, w, base):
    out = base.copy()
    for ai, bi, wi in zip(a, b, w, strict=True):  # upstream's summation order
        out = out + wi * np.outer(ai, bi)
    return out


def ukf_step(x, P, u, z, dt, Q, R, alpha, beta, kappa):
    lamb = alpha ** 2 * (NX + kappa) - NX
    if NX + lamb <= 0:
        raise ValueError("alpha must be non-zero and kappa > -4")
    wm = np.full(2 * NX + 1, 1.0 / (2 * (NX + lamb)))
    wc = wm.copy()
    wm[0] = lamb / (lamb + NX)
    wc[0] = lamb / (lamb + NX) + (1 - alpha ** 2 + beta)
    gamma = math.sqrt(NX + lamb)

    sigma = motion_model(_ukf_sigma_points(x, P, gamma), u, dt)
    x_pred = wm @ sigma
    d = sigma - x_pred
    P_pred = _weighted_outer(d, d, wc, Q)
    if z is None:
        return x_pred, P_pred

    sigma = _ukf_sigma_points(x_pred, P_pred, gamma)
    zb = wm @ sigma
    dz = sigma[:, 0:2] - zb[0:2]
    st = _weighted_outer(dz, dz, wc, R)
    Pxz = _weighted_outer(sigma - x_pred, dz, wc, np.zeros((NX, 2)))
    K = Pxz @ np.linalg.inv(st)
    return x_pred + K @ (z - H @ x_pred), P_pred - K @ st @ K.T


def _cubature_points(x, P):
    root = math.sqrt(NX) * _sqrtm(P)
    return np.vstack([x + root.T, x - root.T])  # (2n, n)


def ckf_step(x, P, u, z, dt, Q, R):
    w = np.full(2 * NX, 1.0 / (2 * NX))
    points = motion_model(_cubature_points(x, P), u, dt)
    x_pred = w @ points
    d = points - x_pred
    P_pred = _weighted_outer(d, d, w, Q)
    if z is None:
        return x_pred, P_pred

    points = _cubature_points(x_pred, P_pred)
    zs = points @ H.T
    z_pred = w @ zs
    dz = zs - z_pred
    Pxz = _weighted_outer(points - x_pred, dz, w, np.zeros((NX, 2)))
    S = _weighted_outer(dz, dz, w, R)
    S_inv = np.linalg.pinv(S)
    return x_pred + Pxz @ S_inv @ (z - z_pred), P_pred - Pxz @ S_inv @ Pxz.T
