"""Dynamic movement primitives: fit a demonstration, replay it elsewhere.

Ported from PythonRobotics
(https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``PathPlanning/DynamicMovementPrimitives/dynamic_movement_primitives.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Upstream's ``DMP`` object (weights + the demonstration's step count and time
step) is split into two stateless functions: ``fit`` returns the weights,
``rollout`` integrates the spring-damper system with them. The maths
(normalised Gaussian basis over ``t / T``, least-squares forcing weights,
semi-implicit Euler) is upstream's. Deliberate deviations:

- **Rollout length.** Upstream always integrates the demonstration's number
  of steps at the demonstration's time step, so a rollout with a longer
  ``T`` stops part-way (``T = 2 * T_demo`` covers half the motion). The
  default here integrates ``ceil(duration / dt)`` steps; pass upstream's
  step count as ``n_steps`` to reproduce upstream.
- The returned path starts with the start state at ``t = 0``; upstream's
  first row is the state after one step (labelled ``t = 0``).
- The number of basis functions is an argument (upstream: fixed at 10).
- A demonstration that starts and ends at the same value in some dimension
  raises ``ValueError`` (upstream divides by zero and returns non-finite
  weights).
"""

from __future__ import annotations

import math

import numpy as np


def _basis(phase, n_basis: int) -> np.ndarray:
    """Normalised Gaussian basis at phases ``phase`` → ``(len(phase), n_basis)``."""
    centres = np.linspace(0.0, 1.0, n_basis)
    width = 0.65 * (1.0 / (n_basis - 1)) ** 2
    phi = np.exp(-0.5 * (np.atleast_1d(phase)[:, None] - centres[None, :]) ** 2 / width)
    return phi / phi.sum(axis=1, keepdims=True)


def fit(demonstration, duration: float, n_basis: int, K: float, B: float, dt):
    """Upstream ``find_basis_functions_weights`` → ``(weights (D, n_basis), dt)``."""
    data = np.asarray(demonstration, dtype=float)
    if data.ndim != 2 or data.shape[0] < 3 or data.shape[1] < 1:
        raise ValueError("demonstration must be a list of at least 3 [x, y, ...] samples")
    if not np.all(np.isfinite(data)):
        raise ValueError("demonstration must be finite")
    if not duration > 0.0:
        raise ValueError("duration must be positive")
    if n_basis < 2:
        raise ValueError("n_basis must be at least 2")
    if not (K > 0.0 and B >= 0.0):
        raise ValueError("spring constant must be positive and damping non-negative")
    n = len(data)
    if dt is None:
        dt = duration / n  # upstream's convention
    elif not dt > 0.0:
        raise ValueError("dt must be positive")
    q0, g = data[0], data[-1]
    if np.any(g == q0):
        raise ValueError("demonstration must start and end at different values in every "
                         "dimension (the forcing term is scaled by goal - start)")

    qd = np.vstack([np.diff(data, axis=0) / dt, np.zeros((1, data.shape[1]))])
    qdd = np.diff(np.vstack([np.zeros((1, data.shape[1])), qd]), axis=0) / dt
    q = q0 + np.vstack([np.zeros((1, data.shape[1])), np.cumsum(qd[:-1] * dt, axis=0)])
    f = (qdd * duration ** 2 - K * (g - q) + B * qd * duration) / (g - q0)
    phi = _basis(np.arange(n) * dt / duration, n_basis)
    weights = np.linalg.lstsq(phi, f, rcond=None)[0].T
    return weights, float(dt)


def rollout(weights, start, goal, duration: float, dt: float, n_steps, K: float, B: float):
    """Upstream ``recreate_trajectory`` → ``(time (n+1,), positions (n+1, D))``."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2 or w.shape[1] < 2 or not np.all(np.isfinite(w)):
        raise ValueError("weights must be a finite [dimension][n_basis] table with n_basis >= 2")
    q0 = np.asarray(start, dtype=float)
    g = np.asarray(goal, dtype=float)
    if q0.shape != (w.shape[0],) or g.shape != (w.shape[0],):
        raise ValueError(f"start and goal must have {w.shape[0]} values, one per weight row")
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(g))):
        raise ValueError("start and goal must be finite")
    if not (duration > 0.0 and dt > 0.0):
        raise ValueError("duration and dt must be positive")
    if n_steps is None:
        n_steps = int(math.ceil(duration / dt - 1e-9))
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")

    time = np.cumsum(np.full(n_steps, float(dt)))  # upstream accumulates time step by step
    active = time <= duration  # no forcing once the motion's time is up
    forcing = np.zeros((n_steps, w.shape[0]))
    forcing[active] = _basis(time[active] / duration, w.shape[1]) @ w.T

    T = duration
    q, qd = q0.copy(), np.zeros_like(q0)
    positions = np.empty((n_steps + 1, len(q0)))
    positions[0] = q0
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(n_steps):
            qdd = K * (g - q) / T ** 2 - B * qd / T + (g - q0) * forcing[k] / T ** 2
            qd = qd + qdd * dt
            q = q + qd * dt
            positions[k + 1] = q
    if not np.all(np.isfinite(positions)):
        raise ValueError("rollout diverged: dt is too large for this duration and damping")
    return np.concatenate(([0.0], time)), positions
