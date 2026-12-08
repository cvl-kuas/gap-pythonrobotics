"""localization tool bundle — planar state-estimation filter steps from PythonRobotics.

Thin typed ``@tool`` wrappers; the unicycle model lives in ``_model.py``, the
Gaussian filters in ``_kalman.py``, the sample-based filters in
``_sampling.py``, the grid filter in ``_histogram.py``, the scale-factor EKF
in ``_scale_factor.py`` and the GPS/IMU EKF in ``_gps_imu.py``. Every tool is
one stateless filter step: the belief goes in and the new belief comes out.
Pure numpy/scipy, CPU only.
"""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _gps_imu, _histogram, _kalman, _sampling, _scale_factor
from ._model import NU, NX, as_matrix, as_rows, as_vector, check_dt, motion_model

_TAGS = ("estimation", "localization", "cpu")

_DEG = math.pi / 180.0


class State(TypedDict):
    x: list[float]  # predicted state [x, y, yaw, v] (m, m, rad, m/s)


class GaussianBelief(TypedDict):
    x: list[float]  # state estimate [x, y, yaw, v] (m, m, rad, m/s)
    P: list[list[float]]  # 4x4 state covariance, same order as x


class ScaleFactorBelief(TypedDict):
    x: list[float]  # state estimate [x, y, yaw, v, s] (m, m, rad, m/s, speed scale factor)
    P: list[list[float]]  # 5x5 state covariance, same order as x


class InertialBelief(TypedDict):
    x: list[float]  # [x, y, vx, vy, yaw, accel_bias_x, accel_bias_y, gyro_bias], or the first 5 without bias estimation
    P: list[list[float]]  # 8x8 (or 5x5) state covariance, same order as x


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
    jacobian: str = "exact",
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
        jacobian: ``"exact"`` (default) linearises the motion model as it is
            applied (the velocity state is overwritten by ``u``);
            ``"upstream"`` uses PythonRobotics' Jacobian and reproduces its
            numbers exactly.
    """
    return _gaussian(*_kalman.ekf_step(*_gaussian_args(x, P, u, z, dt, Q, R), jacobian))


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


@tool(name="localization.ekf_velocity_correction_step",
      summary="One EKF step that also estimates a speed scale factor, from odometry and a GPS-like [x, y] fix.",
      tags=_TAGS)
def ekf_velocity_correction_step(
    x: list[float],
    P: list[list[float]],
    u: list[float],
    z: list[float] | None = None,
    dt: float = 0.1,
    Q: list[list[float]] | None = None,
    R: list[list[float]] | None = None,
    jacobian: str = "exact",
) -> ScaleFactorBelief:
    """EKF with a velocity scale-factor state: the robot moves at ``s * v``.

    Args:
        x: Previous estimate ``[x, y, yaw, v, s]`` [m, m, rad, m/s, -]; ``s``
            is the factor between the commanded and the true speed (start it
            at 1.0).
        P: Previous 5x5 covariance of ``x``.
        u: Control ``[v, yaw_rate]`` [m/s, rad/s] applied over ``dt``.
        z: Position observation ``[x, y]`` [m]; ``None`` skips the correction
            and returns the prediction.
        dt: Time step [s].
        Q: 5x5 process noise covariance added per step; default
            ``diag([0.1, 0.1, deg2rad(1), 0.4, 0.1])**2``.
        R: 2x2 observation noise covariance [m^2]; default
            ``diag([0.1, 0.1])**2``.
        jacobian: ``"exact"`` (default) linearises the motion model as it is
            (the velocity state is overwritten by ``u``); ``"upstream"``
            reproduces PythonRobotics, whose Jacobian treats the velocity
            state as carried over and biases the scale estimate when the
            fixes are noisy.
    """
    n = _scale_factor.NX
    if jacobian not in _scale_factor.JACOBIANS:
        raise ValueError(f"jacobian must be one of {', '.join(_scale_factor.JACOBIANS)}")
    xa, Pa = _scale_factor.ekf_step(
        as_vector(x, n, "x"), as_matrix(P, n, "P"), as_vector(u, NU, "u"),
        None if z is None else as_vector(z, 2, "z"), check_dt(dt),
        _noise(Q, _scale_factor.DEFAULT_Q, n, "Q"), _noise(R, _scale_factor.DEFAULT_R, 2, "R"),
        jacobian)
    return _gaussian(xa, Pa)


@tool(name="localization.gps_imu_fusion_init",
      summary="Build the initial state and covariance for localization.gps_imu_fusion_step.",
      tags=_TAGS)
def gps_imu_fusion_init(
    position: list[float] = (0.0, 0.0),
    velocity: list[float] = (0.0, 0.0),
    yaw: float = 0.0,
    estimate_bias: bool = True,
    initial_std: list[float] = _gps_imu.DEFAULT_INITIAL_STD,
) -> InertialBelief:
    """Initial belief of the GPS/IMU filter, with zero IMU biases.

    Args:
        position: Initial ``[x, y]`` [m] in the local world frame.
        velocity: Initial world-frame ``[vx, vy]`` [m/s].
        yaw: Initial heading [rad]; it must be roughly right (see
            ``initial_std``), the filter cannot find it from scratch.
        estimate_bias: ``True`` for the 8-state filter that estimates the
            accelerometer and gyroscope biases, ``False`` for the 5-state
            filter that assumes they are zero.
        initial_std: 1-sigma of ``[x, y, vx, vy, yaw, accel_bias_x,
            accel_bias_y, gyro_bias]`` [m, m, m/s, m/s, rad, m/s^2, m/s^2,
            rad/s]; default ``[1, 1, 0.2, 0.2, deg2rad(5), 0.1, 0.1,
            deg2rad(1)]``. The bias entries are ignored without
            ``estimate_bias``.
    """
    n = 8 if estimate_bias else 5
    if not math.isfinite(yaw):
        raise ValueError("yaw must be finite")
    state = np.zeros(n)
    state[0:2] = as_vector(position, 2, "position")
    state[2:4] = as_vector(velocity, 2, "velocity")
    state[4] = yaw if -math.pi <= yaw < math.pi else _gps_imu.wrap_angle(float(yaw))
    std = _stds(initial_std, 8, "initial_std")[:n]
    return _gaussian(state, np.diag(std) ** 2)


@tool(name="localization.gps_imu_fusion_step",
      summary="One GPS/IMU fusion EKF step: predict with a planar IMU sample, optionally correct with a GPS position.",
      tags=_TAGS)
def gps_imu_fusion_step(
    x: list[float],
    P: list[list[float]],
    imu: list[float],
    gps: list[float] | None = None,
    dt: float = 0.05,
    imu_noise_std: list[float] = _gps_imu.DEFAULT_IMU_STD,
    gps_noise_std: float = _gps_imu.DEFAULT_GPS_STD,
    bias_random_walk_std: list[float] = _gps_imu.DEFAULT_BIAS_RW_STD,
) -> InertialBelief:
    """Planar inertial navigation EKF with optional accelerometer/gyro bias states.

    Call it once per IMU sample; pass ``gps`` on the samples where a fix
    arrived (upstream: IMU at 20 Hz, GPS at 1 Hz).

    Args:
        x: Previous estimate ``[x, y, vx, vy, yaw, accel_bias_x,
            accel_bias_y, gyro_bias]`` [m, m, m/s, m/s, rad, m/s^2, m/s^2,
            rad/s] (world-frame position/velocity, body-frame biases), or
            only the first 5 for the filter without bias estimation. From
            ``localization.gps_imu_fusion_init`` or the previous step.
        P: Previous 8x8 (or 5x5) covariance of ``x``.
        imu: IMU sample ``[ax, ay, yaw_rate]`` [m/s^2, m/s^2, rad/s] in the
            body frame (x forward, y left), gravity removed, taken over the
            ``dt`` being predicted.
        gps: Position fix ``[x, y]`` [m] in the world frame, valid at the end
            of the step; ``None`` returns the prediction (dead reckoning).
        dt: IMU sample period [s].
        imu_noise_std: 1-sigma noise of each IMU sample ``[ax, ay,
            yaw_rate]`` [m/s^2, m/s^2, rad/s].
        gps_noise_std: 1-sigma GPS noise per axis [m].
        bias_random_walk_std: Bias random walk ``[accel_x, accel_y, gyro]``
            per sqrt(second); unused by the 5-state filter.
    """
    n = np.asarray(x, dtype=float).size
    if n not in (5, 8):
        raise ValueError("x must have 8 numbers (with IMU biases) or 5 (without)")
    xa, Pa = _gps_imu.step(
        as_vector(x, n, "x"), as_matrix(P, n, "P"), as_vector(imu, 3, "imu"),
        None if gps is None else as_vector(gps, 2, "gps"), check_dt(dt),
        _stds(imu_noise_std, 3, "imu_noise_std"), _positive(gps_noise_std, "gps_noise_std"),
        _stds(bias_random_walk_std, 3, "bias_random_walk_std"))
    return _gaussian(xa, Pa)
