"""localization tool bundle — planar state-estimation filter steps from PythonRobotics.

Thin typed ``@tool`` wrappers; the unicycle model lives in ``_model.py``, the
Gaussian filters in ``_kalman.py``, the sample-based filters in
``_sampling.py`` and the grid filter in ``_histogram.py``. Every tool is one
stateless filter step: the belief goes in and the new belief comes out.
Pure numpy/scipy, CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _histogram, _kalman, _sampling
from ._model import NU, NX, as_matrix, as_rows, as_vector, check_dt, motion_model

_TAGS = ("estimation", "localization", "cpu")

_DEG = math.pi / 180.0


class State(TypedDict):
    x: list[float]  # predicted state [x, y, yaw, v] (m, m, rad, m/s)


class GaussianBelief(TypedDict):
    x: list[float]  # state estimate [x, y, yaw, v] (m, m, rad, m/s)
    P: list[list[float]]  # 4x4 state covariance, same order as x


class EnsembleBelief(TypedDict):
    x: list[float]  # ensemble mean [x, y, yaw, v]
    P: list[list[float]]  # 4x4 ensemble covariance about the mean
    ensemble: list[list[float]]  # updated members [[x, y, yaw, v], ...]; feed back into the next step


class ParticleBelief(TypedDict):
    x: list[float]  # weighted mean [x, y, yaw, v], taken before any re-sampling
    P: list[list[float]]  # 4x4 weighted covariance about x, taken before any re-sampling
    particles: list[list[float]]  # updated particles [[x, y, yaw, v], ...]; feed back into the next step
    weights: list[float]  # normalised weights, one per particle (uniform after re-sampling)
    n_eff: float  # effective particle count 1 / sum(w^2) before any re-sampling
    resampled: bool  # True iff low-variance re-sampling was applied this step


class GridBeliefInit(TypedDict):
    belief: list[list[float]]  # uniform probabilities, belief[ix][iy], summing to 1
    bounds: list[float]  # [min_x, min_y, max_x, max_y] in metres, as passed
    resolution: float  # cell size in metres
    residual: list[float]  # [0.0, 0.0]: sub-cell motion not yet applied to the belief
    shape: list[int]  # [cells along x, cells along y]


class GridBelief(TypedDict):
    belief: list[list[float]]  # probabilities, belief[ix][iy], summing to 1; feed back into the next step
    residual: list[float]  # [dx, dy] metres of motion not yet applied; feed back into the next step
    x_est: list[float]  # [x, y] of the most probable cell (metres)
    x_mean: list[float]  # [x, y] probability-weighted mean position (metres)
    p_max: float  # probability mass of the most probable cell
    reset: bool  # True iff the observations zeroed the whole belief and it was reset to uniform


def _noise(value, default, n, name):
    return default if value is None else as_matrix(value, n, name)


def _gaussian_args(x, P, u, z, dt, Q, R):
    return (as_vector(x, NX, "x"), as_matrix(P, NX, "P"), as_vector(u, NU, "u"),
            None if z is None else as_vector(z, 2, "z"), check_dt(dt),
            _noise(Q, _kalman.DEFAULT_Q, NX, "Q"), _noise(R, _kalman.DEFAULT_R, 2, "R"))


def _gaussian(x, P) -> GaussianBelief:
    return {"x": x.tolist(), "P": P.tolist()}


def _stds(value, n, name) -> np.ndarray:
    arr = as_vector(value, n, name)
    if np.any(arr < 0):
        raise ValueError(f"{name} must be >= 0")
    return arr


def _positive(value, name) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be > 0")
    return float(value)


@tool(name="localization.motion_model",
      summary="Predict a planar unicycle state [x, y, yaw, v] one time step ahead (dead reckoning).",
      tags=_TAGS)
def motion_model_step(x: list[float], u: list[float], dt: float = 0.1) -> State:
    """Unicycle motion model shared by every filter in this bundle.

    Args:
        x: State ``[x, y, yaw, v]`` [m, m, rad, m/s].
        u: Control ``[v, yaw_rate]`` [m/s, rad/s].
        dt: Time step [s].

    The velocity state is replaced by the commanded ``v``; yaw is not wrapped.
    """
    return {"x": motion_model(as_vector(x, NX, "x"), as_vector(u, NU, "u"), check_dt(dt)).tolist()}


@tool(name="localization.ekf_step",
      summary="One extended-Kalman-filter step for a unicycle robot with a GPS-like [x, y] fix.",
      tags=_TAGS)
def ekf_step(
    x: list[float],
    P: list[list[float]],
    u: list[float],
    z: list[float] | None = None,
    dt: float = 0.1,
    Q: list[list[float]] | None = None,
    R: list[list[float]] | None = None,
) -> GaussianBelief:
    """Extended Kalman filter: predict with the unicycle model, correct with a position fix.

    Args:
        x: Previous estimate ``[x, y, yaw, v]`` [m, m, rad, m/s].
        P: Previous 4x4 covariance of ``x``.
        u: Control ``[v, yaw_rate]`` [m/s, rad/s] applied over ``dt``.
        z: Position observation ``[x, y]`` [m]; ``None`` skips the correction
            and returns the prediction.
        dt: Time step [s].
        Q: 4x4 process noise covariance added per step; default
            ``diag([0.1, 0.1, deg2rad(1), 1.0])**2``.
        R: 2x2 observation noise covariance [m^2]; default ``diag([1, 1])**2``.
    """
    return _gaussian(*_kalman.ekf_step(*_gaussian_args(x, P, u, z, dt, Q, R)))


@tool(name="localization.ukf_step",
      summary="One unscented-Kalman-filter step for a unicycle robot with a GPS-like [x, y] fix.",
      tags=_TAGS)
def ukf_step(
    x: list[float],
    P: list[list[float]],
    u: list[float],
    z: list[float] | None = None,
    dt: float = 0.1,
    Q: list[list[float]] | None = None,
    R: list[list[float]] | None = None,
    alpha: float = 0.001,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> GaussianBelief:
    """Unscented Kalman filter; arguments as for ``localization.ekf_step``, plus:

    Args:
        x: Previous estimate ``[x, y, yaw, v]`` [m, m, rad, m/s].
        P: Previous 4x4 covariance of ``x`` (positive semi-definite).
        u: Control ``[v, yaw_rate]`` [m/s, rad/s].
        z: Position observation ``[x, y]`` [m]; ``None`` returns the prediction.
        dt: Time step [s].
        Q: 4x4 process noise covariance per step (default as ``ekf_step``).
        R: 2x2 observation noise covariance [m^2] (default as ``ekf_step``).
        alpha: Sigma-point spread (dimensionless, non-zero).
        beta: Prior-distribution weight; ``2`` is optimal for Gaussians.
        kappa: Secondary scaling parameter (``> -4``).
    """
    xa, Pa, ua, za, dta, Qa, Ra = _gaussian_args(x, P, u, z, dt, Q, R)
    return _gaussian(*_kalman.ukf_step(xa, Pa, ua, za, dta, Qa, Ra, alpha, beta, kappa))


@tool(name="localization.ckf_step",
      summary="One cubature-Kalman-filter step for a unicycle robot with a GPS-like [x, y] fix.",
      tags=_TAGS)
def ckf_step(
    x: list[float],
    P: list[list[float]],
    u: list[float],
    z: list[float] | None = None,
    dt: float = 0.1,
    Q: list[list[float]] | None = None,
    R: list[list[float]] | None = None,
) -> GaussianBelief:
    """Cubature Kalman filter (2n equally weighted points, no tuning parameters).

    Arguments and defaults as for ``localization.ekf_step``; ``P`` must be
    positive semi-definite.

    Args:
        x: Previous estimate ``[x, y, yaw, v]`` [m, m, rad, m/s].
        P: Previous 4x4 covariance of ``x``.
        u: Control ``[v, yaw_rate]`` [m/s, rad/s].
        z: Position observation ``[x, y]`` [m]; ``None`` returns the prediction.
        dt: Time step [s].
        Q: 4x4 process noise covariance per step.
        R: 2x2 observation noise covariance [m^2].
    """
    return _gaussian(*_kalman.ckf_step(*_gaussian_args(x, P, u, z, dt, Q, R)))


@tool(name="localization.enkf_step",
      summary="One ensemble-Kalman-filter step from range/bearing observations of known landmarks.",
      tags=_TAGS)
def enkf_step(
    ensemble: list[list[float]],
    u: list[float],
    observations: list[list[float]] | None = None,
    dt: float = 0.1,
    input_noise_std: list[float] = (1.0, 30.0 * _DEG),
    range_noise_std: float = 0.2,
    seed: int | None = None,
) -> EnsembleBelief:
    """Ensemble Kalman filter step.

    Args:
        ensemble: Members ``[[x, y, yaw, v], ...]`` (at least 2; upstream
            uses 20, all zeros at start).
        u: Measured control ``[v, yaw_rate]`` [m/s, rad/s].
        observations: ``[[range, bearing, lm_x, lm_y], ...]``: range [m] and
            bearing [rad, relative to the robot heading] to a landmark at the
            known position ``(lm_x, lm_y)`` [m]. ``None`` or ``[]`` only
            propagates the ensemble.
        dt: Time step [s].
        input_noise_std: 1-sigma noise ``[v, yaw_rate]`` [m/s, rad/s] added
            to ``u`` separately for every member.
        range_noise_std: 1-sigma landmark observation noise [m].
        seed: Seed for ``numpy.random.default_rng``; pass a different one each
            step (e.g. the step index).
    """
    ens = as_rows(ensemble, NX, "ensemble", min_rows=2)
    obs = as_rows(observations, 4, "observations")
    if range_noise_std < 0:
        raise ValueError("range_noise_std must be >= 0")
    x_est, cov, ens = _sampling.enkf_step(
        ens, as_vector(u, NU, "u"), obs, check_dt(dt),
        _stds(input_noise_std, NU, "input_noise_std"), float(range_noise_std),
        np.random.default_rng(seed))
    return {"x": x_est.tolist(), "P": cov.tolist(), "ensemble": ens.tolist()}


@tool(name="localization.particle_filter_step",
      summary="One particle-filter step from range observations of known landmarks.",
      tags=_TAGS)
def particle_filter_step(
    particles: list[list[float]],
    weights: list[float] | None,
    u: list[float],
    observations: list[list[float]] | None = None,
    dt: float = 0.1,
    input_noise_std: list[float] = (2.0, 40.0 * _DEG),
    range_noise_std: float = 0.2,
    resample_threshold: float = 0.5,
    seed: int | None = None,
) -> ParticleBelief:
    """Particle filter step with low-variance re-sampling.

    Args:
        particles: ``[[x, y, yaw, v], ...]`` (upstream uses 100, all zeros at
            start).
        weights: One non-negative weight per particle; ``None`` means uniform.
        u: Measured control ``[v, yaw_rate]`` [m/s, rad/s].
        observations: ``[[range, lm_x, lm_y], ...]``: range [m] to a landmark
            at the known position ``(lm_x, lm_y)`` [m]. ``None`` or ``[]``
            only propagates the particles and keeps the weights.
        dt: Time step [s].
        input_noise_std: 1-sigma noise ``[v, yaw_rate]`` [m/s, rad/s] added
            to ``u`` separately for every particle.
        range_noise_std: 1-sigma range observation noise [m].
        resample_threshold: Re-sample when the effective particle count drops
            below this fraction of the particle count (``0`` never, ``> 1``
            always).
        seed: Seed for ``numpy.random.default_rng``; pass a different one each
            step (e.g. the step index).
    """
    px = as_rows(particles, NX, "particles", min_rows=1)
    obs = as_rows(observations, 3, "observations")
    if weights is None:
        pw = np.full(len(px), 1.0 / len(px))
    else:
        pw = as_vector(weights, len(px), "weights")
        if np.any(pw < 0) or pw.sum() <= 0:
            raise ValueError("weights must be >= 0 with a positive sum")
    if resample_threshold < 0:
        raise ValueError("resample_threshold must be >= 0")
    x_est, cov, px, pw, n_eff, resampled = _sampling.particle_filter_step(
        px, pw, as_vector(u, NU, "u"), obs, check_dt(dt),
        _stds(input_noise_std, NU, "input_noise_std"),
        _positive(range_noise_std, "range_noise_std"), float(resample_threshold),
        np.random.default_rng(seed))
    return {"x": x_est.tolist(), "P": cov.tolist(), "particles": px.tolist(),
            "weights": pw.tolist(), "n_eff": n_eff, "resampled": resampled}


def _grid_spec(bounds, resolution):
    b = as_vector(bounds, 4, "bounds")
    res = _positive(resolution, "resolution")
    shape = _histogram.grid_shape(b, res)
    if shape[0] < 1 or shape[1] < 1:
        raise ValueError("bounds must span at least one cell: [min_x, min_y, max_x, max_y]")
    return b, res, shape


@tool(name="localization.histogram_filter_init",
      summary="Create a uniform 2D grid belief for localization.histogram_filter_step.",
      tags=_TAGS)
def histogram_filter_init(
    bounds: list[float] = (-15.0, -5.0, 15.0, 25.0),
    resolution: float = 0.5,
) -> GridBeliefInit:
    """Uniform position belief over a grid (the robot may be anywhere).

    Args:
        bounds: ``[min_x, min_y, max_x, max_y]`` [m] of the area to localise in.
        resolution: Cell size [m].
    """
    b, res, shape = _grid_spec(bounds, resolution)
    return {"belief": _histogram.uniform_belief(shape).tolist(), "bounds": b.tolist(),
            "resolution": res, "residual": [0.0, 0.0], "shape": list(shape)}


@tool(name="localization.histogram_filter_step",
      summary="One 2D histogram-filter step: shift/blur a grid belief, then apply landmark ranges.",
      tags=_TAGS)
def histogram_filter_step(
    belief: list[list[float]],
    bounds: list[float],
    u: list[float],
    yaw: float,
    observations: list[list[float]] | None = None,
    resolution: float = 0.5,
    residual: list[float] = (0.0, 0.0),
    dt: float = 0.1,
    motion_std: float = 1.0,
    range_std: float = 3.0,
) -> GridBelief:
    """Histogram (grid Bayes) filter over position; the heading is assumed known.

    Args:
        belief: Probabilities ``belief[ix][iy]`` from
            ``localization.histogram_filter_init`` or the previous step.
        bounds: ``[min_x, min_y, max_x, max_y]`` [m] the belief was created with.
        u: Control ``[v, yaw_rate]`` [m/s, rad/s]; only ``v`` is used.
        yaw: Known heading [rad] during this step.
        observations: ``[[range, lm_x, lm_y], ...]``: range [m] to a landmark
            at the known position ``(lm_x, lm_y)`` [m]. ``None`` or ``[]``
            applies the motion update only.
        resolution: Cell size [m] the belief was created with.
        residual: ``[dx, dy]`` [m] returned by the previous step (motion
            smaller than a cell that has not shifted the belief yet).
        dt: Time step [s].
        motion_std: Gaussian blur applied on every step, in **cells**.
        range_std: 1-sigma range observation noise [m].
    """
    b, res, shape = _grid_spec(bounds, resolution)
    data = np.asarray(belief, dtype=float)
    if data.shape != shape:
        raise ValueError(f"belief must have shape {shape} for these bounds/resolution, "
                         f"got {data.shape}")
    if not np.all(np.isfinite(data)) or np.any(data < 0) or data.sum() <= 0:
        raise ValueError("belief must be finite, non-negative and not all zero")
    if motion_std < 0:
        raise ValueError("motion_std must be >= 0")
    ua = as_vector(u, NU, "u")
    obs = as_rows(observations, 3, "observations")
    data, res_xy = _histogram.motion_update(
        data, as_vector(residual, 2, "residual"), ua[0], float(yaw), check_dt(dt), res,
        float(motion_std))
    data, reset = _histogram.observation_update(data, obs, b, res,
                                                _positive(range_std, "range_std"))
    x_est, x_mean, p_max = _histogram.estimate(data, b, res)
    return {"belief": data.tolist(), "residual": [float(res_xy[0]), float(res_xy[1])],
            "x_est": x_est, "x_mean": x_mean, "p_max": p_max, "reset": reset}
