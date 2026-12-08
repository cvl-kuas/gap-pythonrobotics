"""Unicycle motion model and argument checks shared by the localization tools.

Ported from the ``motion_model`` / ``observation_model`` functions that every
filter in PythonRobotics' ``Localization/`` (``extended_kalman_filter.py`` and
siblings) repeats.
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Differences from upstream: the time step is an argument instead of the module
constant ``DT``, and the model is vectorised over a batch of states.
"""

from __future__ import annotations

import numpy as np

NX = 4  # state [x, y, yaw, v]
NU = 2  # control [v, yaw_rate]

#: GPS-like observation matrix: z = [x, y].
H = np.array([[1.0, 0.0, 0.0, 0.0],
              [0.0, 1.0, 0.0, 0.0]])


def motion_model(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """Unicycle prediction. ``x`` is ``(..., 4)``, ``u`` is ``(..., 2)``.

    ``x += v dt cos(yaw)``, ``y += v dt sin(yaw)``, ``yaw += yaw_rate dt`` and
    the velocity state is overwritten by the commanded ``v`` (as upstream).
    Yaw is not wrapped (as upstream).
    """
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    out = np.empty(np.broadcast_shapes(x.shape, u.shape[:-1] + (NX,)))
    out[..., 0] = x[..., 0] + dt * np.cos(x[..., 2]) * u[..., 0]
    out[..., 1] = x[..., 1] + dt * np.sin(x[..., 2]) * u[..., 0]
    out[..., 2] = x[..., 2] + dt * u[..., 1]
    out[..., 3] = u[..., 0]
    return out


def as_vector(value, n: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (n,):
        raise ValueError(f"{name} must be a list of {n} numbers, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def as_matrix(value, n: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (n, n):
        raise ValueError(f"{name} must be a {n}x{n} matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def as_rows(value, width: int, name: str, min_rows: int = 0) -> np.ndarray:
    """Read ``[[...], ...]`` with ``width`` columns; ``None``/``[]`` is zero rows."""
    if value is None:
        arr = np.zeros((0, width))
    else:
        arr = np.asarray(value, dtype=float)
        if arr.size == 0:
            arr = np.zeros((0, width))
    if arr.ndim != 2 or arr.shape[1] != width:
        raise ValueError(f"{name} must be rows of {width} numbers, got shape {arr.shape}")
    if len(arr) < min_rows:
        raise ValueError(f"{name} needs at least {min_rows} rows, got {len(arr)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def check_dt(dt: float) -> float:
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be > 0")
    return float(dt)
