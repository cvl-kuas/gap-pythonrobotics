"""Planar GPS/IMU fusion with an extended Kalman filter.

Ported from PythonRobotics ``Localization/gps_imu_fusion/gps_imu_fusion.py``
(reference: O. J. Woodman, "An introduction to inertial navigation", 2007).
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

State ``[x, y, vx, vy, yaw, accel_bias_x, accel_bias_y, gyro_bias]``:
position and velocity in a local metric world frame, IMU biases in the body
frame. The five-state variant ``[x, y, vx, vy, yaw]`` assumes zero biases.
The IMU sample ``[ax, ay, yaw_rate]`` is in the body frame with gravity
removed; GPS observes the position only. This is a full-state EKF (the
biases are ordinary states), not an error-state filter.

Differences from upstream: the noise levels and the time step are arguments
(upstream's module constants are the defaults), and predict + optional GPS
update is one pure function.
"""

from __future__ import annotations

import math

import numpy as np

#: Upstream defaults.
DEFAULT_IMU_STD = (0.1, 0.1, math.radians(0.3))  # per sample [m/s^2, m/s^2, rad/s]
DEFAULT_GPS_STD = 0.8  # per axis [m]
DEFAULT_BIAS_RW_STD = (0.002, 0.002, math.radians(0.02))  # per sqrt(second)
#: Initial 1-sigma of upstream's ``simulate``.
DEFAULT_INITIAL_STD = (1.0, 1.0, 0.2, 0.2, math.radians(5.0), 0.1, 0.1, math.radians(1.0))


def rotation(yaw: float) -> np.ndarray:
    """Rotate a 2D body-frame vector into the world frame."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def motion_model(state: np.ndarray, imu: np.ndarray, dt: float) -> np.ndarray:
    """Propagate one IMU sample, holding world acceleration constant for dt."""
    bias = state[5:] if len(state) == 8 else np.zeros(3)
    acceleration = rotation(state[4]) @ (imu[:2] - bias[:2])
    predicted = state.copy()
    predicted[:2] += state[2:4] * dt + 0.5 * acceleration * dt ** 2
    predicted[2:4] += acceleration * dt
    predicted[4] = wrap_angle(state[4] + (imu[2] - bias[2]) * dt)
    return predicted


def motion_jacobians(state, imu, dt):
    """State and IMU-input Jacobians of the discrete motion model."""
    n = len(state)
    rot = rotation(state[4])
    bias = state[5:7] if n == 8 else np.zeros(2)
    acceleration = rot @ (imu[:2] - bias)
    yaw_derivative = np.array([-acceleration[1], acceleration[0]])
    f = np.eye(n)
    f[:2, 2:4] = np.eye(2) * dt
    f[:2, 4] = 0.5 * yaw_derivative * dt ** 2
    f[2:4, 4] = yaw_derivative * dt
    if n == 8:
        f[:2, 5:7] = -0.5 * rot * dt ** 2
        f[2:4, 5:7] = -rot * dt
        f[4, 7] = -dt
    g = np.zeros((n, 3))
    g[:2, :2] = 0.5 * rot * dt ** 2
    g[2:4, :2] = rot * dt
    g[4, 2] = dt
    return f, g


def predict(state, covariance, imu, dt, imu_std, bias_rw_std):
    """IMU-rate prediction: sensor noise per sample, bias random walk per sqrt(s)."""
    f, g = motion_jacobians(state, imu, dt)
    process_noise = g @ np.diag(imu_std ** 2) @ g.T
    if len(state) == 8:
        process_noise[5:8, 5:8] += np.diag(bias_rw_std ** 2) * dt
    predicted = f @ covariance @ f.T + process_noise
    return motion_model(state, imu, dt), (predicted + predicted.T) / 2.0


def update_gps(state, covariance, position, gps_std):
    """Position correction (Joseph form)."""
    n = len(state)
    h = np.zeros((2, n))
    h[:, :2] = np.eye(2)
    r = np.eye(2) * gps_std ** 2
    innovation_covariance = h @ covariance @ h.T + r
    gain = np.linalg.solve(innovation_covariance, h @ covariance).T
    updated = state + gain @ (position - h @ state)
    updated[4] = wrap_angle(updated[4])
    residual = np.eye(n) - gain @ h
    updated_covariance = residual @ covariance @ residual.T + gain @ r @ gain.T
    return updated, (updated_covariance + updated_covariance.T) / 2.0


def step(state, covariance, imu, gps, dt, imu_std, gps_std, bias_rw_std):
    state, covariance = predict(state, covariance, imu, dt, imu_std, bias_rw_std)
    if gps is not None:
        state, covariance = update_gps(state, covariance, gps, gps_std)
    return state, covariance
