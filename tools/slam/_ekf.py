"""One step of EKF SLAM ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``SLAM/EKFSLAM/ekf_slam.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Same maths as upstream's ``ekf_slam`` (predict with a unicycle model, then
for every observation: Mahalanobis nearest-landmark association, state
augmentation for a new landmark, EKF update).

The covariance prediction comes in two forms, chosen by
``covariance_prediction``:

- ``"textbook"`` (default): ``P <- G @ P @ G.T + Q``, the first-order
  propagation of the covariance through the motion model;
- ``"upstream"``: ``P <- G.T @ P @ G + Q``, exactly as upstream writes it.
  With it the step matches upstream number for number, but ``P`` is not the
  covariance of the predicted state (yaw uncertainty never reaches x/y).

Kept from upstream in both modes:

- a freshly initialised landmark is also used for an update in the same step;
- yaw is wrapped to ``[-pi, pi)`` once, at the end of the step.

Differences: the state is a flat vector instead of a column matrix, the time
step and the noise levels are arguments instead of module constants
(upstream uses the top-left 2×2 block of the motion covariance ``Cx`` as the
observation covariance; here the two are separate arguments whose defaults
reproduce that), and malformed inputs raise ``ValueError``.
"""

from __future__ import annotations

import math

import numpy as np

STATE_SIZE = 3  # [x, y, yaw]
LM_SIZE = 2  # [x, y]
COVARIANCE_PREDICTIONS = ("textbook", "upstream")


def wrap(angle):
    """Wrap to ``[-pi, pi)`` (upstream ``utils.angle.angle_mod``)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _innovation(x, p, z, lm_id, r_obs):
    i = STATE_SIZE + LM_SIZE * lm_id
    dx, dy = x[i] - x[0], x[i + 1] - x[1]
    q = dx * dx + dy * dy
    if q == 0.0:
        return None  # landmark estimate on top of the robot: no bearing
    sq = math.sqrt(q)
    y = np.array([z[0] - sq, wrap(z[1] - wrap(math.atan2(dy, dx) - x[2]))])
    h = np.zeros((2, len(x)))
    h[:, 0:3] = np.array([[-sq * dx, -sq * dy, 0.0], [dy, -dx, -q]]) / q
    h[:, i:i + 2] = np.array([[sq * dx, sq * dy], [-dy, dx]]) / q
    s = h @ p @ h.T + r_obs
    return y, s, h


def ekf_slam_step(x, p, u, observations, dt, motion_noise_std, observation_noise_std,
                  mahalanobis_gate, new_landmark_variance,
                  covariance_prediction="textbook"):
    """Returns ``(x, P, associations)``; ``associations[i]`` is the landmark
    index observation ``i`` was matched to (or created as)."""
    x = np.array(x, dtype=float).ravel()
    p = np.array(p, dtype=float)
    u = np.asarray(u, dtype=float).ravel()
    n = len(x)
    if n < STATE_SIZE or (n - STATE_SIZE) % LM_SIZE:
        raise ValueError("x must be [x, y, yaw, lm1_x, lm1_y, ...] (length 3 + 2·n_landmarks)")
    if p.shape != (n, n):
        raise ValueError(f"P must be {n}×{n} to match x, got shape {p.shape}")
    if u.shape != (2,):
        raise ValueError("u must be [v, yaw_rate]")
    z = np.asarray(observations, dtype=float)
    if z.size == 0:
        z = np.zeros((0, 2))
    if z.ndim != 2 or z.shape[1] < 2:
        raise ValueError("observations must be [[range, bearing, ...], ...]")
    m_std = np.asarray(motion_noise_std, dtype=float).ravel()
    o_std = np.asarray(observation_noise_std, dtype=float).ravel()
    if m_std.shape != (3,) or o_std.shape != (2,):
        raise ValueError("motion_noise_std must have 3 entries and observation_noise_std 2")
    if covariance_prediction not in COVARIANCE_PREDICTIONS:
        raise ValueError(
            f"covariance_prediction must be one of {COVARIANCE_PREDICTIONS}, "
            f"got {covariance_prediction!r}")
    if dt <= 0:
        raise ValueError("dt must be > 0")
    if mahalanobis_gate <= 0 or new_landmark_variance <= 0:
        raise ValueError("mahalanobis_gate and new_landmark_variance must be > 0")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(p)) and np.all(np.isfinite(u))
            and np.all(np.isfinite(z))):
        raise ValueError("x, P, u and observations must be finite")
    q_motion = np.diag(m_std ** 2)
    r_obs = np.diag(o_std ** 2)

    # Predict.
    yaw = x[2]
    g = np.eye(n)
    g[0, 2] = -dt * u[0] * math.sin(yaw)
    g[1, 2] = dt * u[0] * math.cos(yaw)
    x[0] += dt * u[0] * math.cos(yaw)
    x[1] += dt * u[0] * math.sin(yaw)
    x[2] += dt * u[1]
    if covariance_prediction == "textbook":
        p = g @ p @ g.T
    else:  # "upstream": sic, see module docstring
        p = g.T @ p @ g
    p[0:3, 0:3] += q_motion

    # Update.
    associations = []
    for zi in z[:, 0:2]:
        n_lm = (len(x) - STATE_SIZE) // LM_SIZE
        dists = []
        for i in range(n_lm):
            inn = _innovation(x, p, zi, i, r_obs)
            dists.append(math.inf if inn is None
                         else float(inn[0] @ np.linalg.solve(inn[1], inn[0])))
        dists.append(mahalanobis_gate)  # new landmark
        min_id = dists.index(min(dists))
        if min_id == n_lm:
            lm = [x[0] + zi[0] * math.cos(x[2] + zi[1]), x[1] + zi[0] * math.sin(x[2] + zi[1])]
            size = len(x)
            x = np.concatenate([x, lm])
            p_aug = np.zeros((size + LM_SIZE, size + LM_SIZE))
            p_aug[:size, :size] = p
            p_aug[size:, size:] = new_landmark_variance * np.eye(LM_SIZE)
            p = p_aug
        associations.append(min_id)
        inn = _innovation(x, p, zi, min_id, r_obs)
        if inn is None:
            continue
        y, s, h = inn
        k = p @ h.T @ np.linalg.inv(s)
        x = x + k @ y
        p = (np.eye(len(x)) - k @ h) @ p

    x[2] = wrap(x[2])
    return x, p, associations
