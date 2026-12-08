"""Denavit-Hartenberg serial-arm kinematics ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``ArmNavigation/n_joint_arm_3d/NLinkArm3d.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Conventions, all upstream's:

- One row per revolute joint, ordered ``[theta, alpha, a, d]`` (classic /
  distal DH): ``T_i = Rz(theta) · Tz(d) · Tx(a) · Rx(alpha)``.
- Orientation is ZYZ Euler angles ``(alpha, beta, gamma)`` with
  ``R = Rz(alpha) · Ry(beta) · Rz(gamma)`` and ``alpha`` folded into
  ``[-pi/2, pi/2]`` (so ``beta`` may be negative).
- The Jacobian is the geometric ("basic") one: rows 0-2 linear velocity,
  rows 3-5 angular velocity, base frame.

Differences from upstream: the ``NLinkArm`` class with mutable links is
replaced by pure functions of ``(dh_params, joint_angles)``; the IK loop
gains a tolerance, an iteration cap and a ``step`` gain (upstream: always 500
iterations of gain 0.01, no convergence test) — with ``tolerance=0`` it is
upstream's loop exactly.
"""

from __future__ import annotations

import math

import numpy as np


def check_dh(dh_params, joint_angles=None):
    """Return an ``(N, 4)`` float table with ``joint_angles`` in the theta column."""
    table = np.array(dh_params, dtype=float)
    if table.ndim != 2 or table.shape[0] == 0 or table.shape[1] != 4:
        raise ValueError("dh_params must be a non-empty list of [theta, alpha, a, d] rows")
    if joint_angles is not None:
        angles = np.asarray(joint_angles, dtype=float)
        if angles.shape != (table.shape[0],):
            raise ValueError("joint_angles must have one entry per dh_params row")
        table[:, 0] = angles
    if not np.all(np.isfinite(table)):
        raise ValueError("dh_params and joint_angles must be finite")
    return table


def link_transform(theta, alpha, a, d):
    st, ct = math.sin(theta), math.cos(theta)
    sa, ca = math.sin(alpha), math.cos(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def frames(table):
    """Base-frame transforms of every DH frame: ``N + 1`` 4x4 matrices, identity first."""
    out = [np.identity(4)]
    for row in table:
        out.append(out[-1] @ link_transform(*row))
    return out


def euler_zyz(trans):
    """Upstream's ZYZ Euler extraction, ``alpha`` folded into ``[-pi/2, pi/2]``."""
    alpha = math.atan2(trans[1][2], trans[0][2])
    if not (-math.pi / 2 <= alpha <= math.pi / 2):
        alpha = math.atan2(trans[1][2], trans[0][2]) + math.pi
    if not (-math.pi / 2 <= alpha <= math.pi / 2):
        alpha = math.atan2(trans[1][2], trans[0][2]) - math.pi
    beta = math.atan2(
        trans[0][2] * math.cos(alpha) + trans[1][2] * math.sin(alpha),
        trans[2][2])
    gamma = math.atan2(
        -trans[0][0] * math.sin(alpha) + trans[1][0] * math.cos(alpha),
        -trans[0][1] * math.sin(alpha) + trans[1][1] * math.cos(alpha))
    return alpha, beta, gamma


def pose(trans):
    """``[x, y, z, alpha, beta, gamma]`` of a 4x4 transform."""
    return np.array([trans[0, 3], trans[1, 3], trans[2, 3], *euler_zyz(trans)])


def jacobian(table, chain=None):
    """6xN geometric Jacobian of the last frame's origin."""
    chain = frames(table) if chain is None else chain
    ee_pos = chain[-1][:3, 3]
    cols = []
    for prev in chain[:-1]:
        z_axis = prev[:3, 2]
        cols.append(np.hstack((np.cross(z_axis, ee_pos - prev[:3, 3]), z_axis)))
    return np.array(cols).T


def inverse_kinematics(table, target, max_iter=500, tolerance=1e-2, step=0.01):
    """Resolved-rate IK on the full pose.

    Returns ``(converged, table, pose, error, iterations, reason)`` where
    ``error`` is the Euclidean norm of ``target - pose`` (metres and radians
    mixed, as upstream's ``diff_pose``).
    """
    ref = np.asarray(target, dtype=float)
    if ref.shape != (6,) or not np.all(np.isfinite(ref)):
        raise ValueError("target must be [x, y, z, alpha, beta, gamma]")
    if max_iter < 0:
        raise ValueError("max_iter must be >= 0")
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    if step <= 0:
        raise ValueError("step must be > 0")
    table = table.copy()

    iterations = 0
    while True:
        chain = frames(table)
        ee_pose = pose(chain[-1])
        diff_pose = ref - ee_pose
        error = float(np.linalg.norm(diff_pose))
        if not math.isfinite(error):
            return False, table, ee_pose, math.inf, iterations, "diverged"
        if error < tolerance:
            return True, table, ee_pose, error, iterations, "ok"
        if iterations >= max_iter:
            return (False, table, ee_pose, error, iterations,
                    f"did not converge within {max_iter} iterations")
        alpha, beta, _ = ee_pose[3:]
        k_alpha = np.identity(6)
        k_alpha[3:, 3:] = np.array(
            [[0, -math.sin(alpha), math.cos(alpha) * math.sin(beta)],
             [0, math.cos(alpha), math.sin(alpha) * math.sin(beta)],
             [1, 0, math.cos(beta)]])
        theta_dot = np.linalg.pinv(jacobian(table, chain)) @ k_alpha @ diff_pose
        table[:, 0] += theta_dot * step
        iterations += 1
