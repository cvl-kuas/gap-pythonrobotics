"""Sample-based filters (ensemble Kalman filter, particle filter).

Ported from PythonRobotics
``Localization/ensemble_kalman_filter/ensemble_kalman_filter.py`` and
``Localization/particle_filter/particle_filter.py``.
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Differences from upstream:

- samples are rows ``[[x, y, yaw, v], ...]`` (upstream stores columns), the
  sample count is taken from the input, noise levels are arguments, and all
  draws come from a ``numpy.random.Generator`` — so the random stream differs
  from upstream's global ``np.random`` even for equal seeds;
- the EnKF covariance is the full 4x4 ensemble covariance (normalised by the
  ensemble size, as upstream). Upstream's ``calc_covariance`` returns a 3x3
  matrix built from an accidental broadcast and is not reproduced;
- the EnKF gain uses a pseudo-inverse, so a rank-deficient innovation
  covariance (few members, many landmarks) does not raise;
- particle weights are updated in log space, so a very unlikely observation
  cannot underflow every weight to zero (upstream would return NaN). The
  normalised weights are otherwise identical;
- the particle covariance is zero when one particle carries all the weight
  (upstream divides by zero).
"""

from __future__ import annotations

import math

import numpy as np

from ._model import motion_model


def _noisy_controls(u, n, input_std, rng):
    return u + rng.standard_normal((n, 2)) * input_std


def enkf_step(ensemble, u, observations, dt, input_std, range_std, rng):
    """One EnKF step. ``observations`` rows are ``[range, bearing, lm_x, lm_y]``."""
    n = len(ensemble)
    px = motion_model(ensemble, _noisy_controls(u, n, input_std, rng), dt)
    m = len(observations)
    if m:
        # Each member predicts where every landmark is, from its own pose.
        ang = px[:, 2:3] + observations[None, :, 1]
        noise = rng.standard_normal((n, m, 2)) * (range_std / math.sqrt(2.0))
        pz = np.empty((n, m, 2))
        pz[:, :, 0] = px[:, 0:1] + observations[None, :, 0] * np.cos(ang) + noise[:, :, 0]
        pz[:, :, 1] = px[:, 1:2] + observations[None, :, 0] * np.sin(ang) + noise[:, :, 1]
        pz = pz.reshape(n, 2 * m)

        x_dif = px - px.mean(axis=0)
        z_dif = pz - pz.mean(axis=0)
        U = x_dif.T @ z_dif / (n - 1)
        V = z_dif.T @ z_dif / (n - 1)
        K = U @ np.linalg.pinv(V)
        px = px + (observations[:, 2:4].reshape(-1) - pz) @ K.T

    x_est = px.mean(axis=0)
    d = px - x_est
    return x_est, d.T @ d / n, px


def low_variance_resample(weights, rng):
    """Indices drawn by upstream's low-variance (systematic) re-sampling."""
    n = len(weights)
    positions = np.arange(n) / n + rng.uniform(0.0, 1.0 / n)
    idx = np.searchsorted(np.cumsum(weights), positions, side="left")
    return np.minimum(idx, n - 1)


def particle_filter_step(particles, weights, u, observations, dt, input_std, range_std,
                         resample_threshold, rng):
    """One particle-filter step. ``observations`` rows are ``[range, lm_x, lm_y]``."""
    n = len(particles)
    px = motion_model(particles, _noisy_controls(u, n, input_std, rng), dt)

    with np.errstate(divide="ignore"):
        log_w = np.log(weights)
    if len(observations):
        pred = np.hypot(px[:, 0:1] - observations[None, :, 1],
                        px[:, 1:2] - observations[None, :, 2])
        dz = pred - observations[None, :, 0]
        log_w = log_w - (dz ** 2).sum(axis=1) / (2.0 * range_std ** 2)
    pw = np.exp(log_w - log_w.max())
    pw = pw / pw.sum()

    x_est = pw @ px
    d = px - x_est
    spread = 1.0 - pw @ pw
    cov = (d * pw[:, None]).T @ d / spread if spread > 1e-12 else np.zeros((4, 4))

    n_eff = 1.0 / (pw @ pw)
    resampled = bool(n_eff < resample_threshold * n)
    if resampled:
        px = px[low_variance_resample(pw, rng)]
        pw = np.full(n, 1.0 / n)
    return x_est, cov, px, pw, float(n_eff), resampled
