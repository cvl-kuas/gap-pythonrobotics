"""Planar serial-arm kinematics ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``ArmNavigation/two_joint_arm_to_point_control/two_joint_arm_to_point_control.py``
- ``ArmNavigation/n_joint_arm_to_point_control/NLinkArm.py``
- ``ArmNavigation/n_joint_arm_to_point_control/n_joint_arm_to_point_control.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Differences from upstream:

- Only the kinematics is ported. Upstream wraps it in a proportional
  joint-space controller and a click-driven animation loop; those are gone.
- ``two_link_ik`` reports an out-of-reach target instead of silently pointing
  the straight arm at it (upstream), and also handles targets *inside* the
  inner workspace boundary (upstream produces NaN there). The ``elbow``
  argument can force either branch; ``"auto"`` is upstream's rule.
- ``inverse_kinematics`` defaults to the exact Jacobian. Upstream's
  ``jacobian_inverse`` uses ``sum(joint_angles[:j])`` where the absolute
  angle of link ``j`` is ``sum(joint_angles[:j + 1])``; that off-by-one still
  converges on easy targets but can wander for hundreds of iterations.
  ``jacobian="upstream"`` reproduces it bit for bit.
- Returned joint angles are wrapped to ``[-pi, pi)``; a target outside the
  reachable annulus exits immediately instead of burning ``max_iter``.
"""

from __future__ import annotations

import math

import numpy as np


def wrap(angles):
    """Wrap angles to ``[-pi, pi)``."""
    return (np.asarray(angles, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


def _vector(values, name, size=None, positive=False):
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0 or (size is not None and arr.size != size):
        want = f"{size}" if size is not None else "at least 1"
        raise ValueError(f"{name} must be a flat list of {want} number(s)")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if positive and np.any(arr <= 0):
        raise ValueError(f"{name} must be > 0")
    return arr


def check_arm(link_lengths, joint_angles=None):
    """Validate and return ``(link_lengths, joint_angles)`` as float arrays."""
    lengths = _vector(link_lengths, "link_lengths", positive=True)
    if joint_angles is None:
        return lengths, np.zeros(lengths.size)
    angles = _vector(joint_angles, "joint_angles")
    if angles.size != lengths.size:
        raise ValueError("joint_angles and link_lengths must have the same length")
    return lengths, angles


def forward_points(lengths, angles):
    """``(N + 1, 2)`` array: base, every joint, end effector."""
    absolute = np.cumsum(angles)
    steps = np.column_stack([lengths * np.cos(absolute), lengths * np.sin(absolute)])
    return np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)])


def two_link_ik(target, link_lengths, elbow="auto"):
    """Analytic IK of a 2-link planar arm.

    Returns ``(reachable, [theta1, theta2], reason)``. When the target is out
    of reach the angles are the closest pose (arm straight or fully folded,
    aimed at the target).
    """
    x, y = _vector(target, "target", size=2)
    l1, l2 = _vector(link_lengths, "link_lengths", size=2, positive=True)
    if elbow not in ("auto", "positive", "negative"):
        raise ValueError('elbow must be "auto", "positive" or "negative"')

    r = math.hypot(x, y)
    cos_t2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    eps = 1e-12
    if r > l1 + l2 + eps:
        reachable, reason = False, "target is beyond full extension (distance > l1 + l2)"
    elif r < abs(l1 - l2) - eps:
        reachable, reason = False, "target is inside the inner workspace boundary (distance < |l1 - l2|)"
    else:
        reachable, reason = True, "ok"

    def solve(theta2):
        tmp = math.atan2(l2 * math.sin(theta2), l1 + l2 * math.cos(theta2))
        return math.atan2(y, x) - tmp, theta2

    theta2 = math.acos(min(1.0, max(-1.0, cos_t2)))
    if elbow == "negative":
        theta1, theta2 = solve(-theta2)
    else:
        theta1, theta2 = solve(theta2)
        if elbow == "auto" and theta1 < 0:  # upstream's branch choice
            theta1, theta2 = solve(-theta2)
    theta1 = float(wrap(theta1))
    return reachable, [theta1, float(theta2)], reason


def _jacobian(lengths, angles, upstream):
    n = lengths.size
    cum = np.cumsum(angles)
    if upstream:  # sum(joint_angles[:j]) — excludes joint j itself
        cum = np.concatenate([[0.0], cum[:-1]])
    # column i sums the contributions of links i..n-1
    jx = np.cumsum((-lengths * np.sin(cum))[::-1])[::-1]
    jy = np.cumsum((lengths * np.cos(cum))[::-1])[::-1]
    return np.vstack([jx, jy]).reshape(2, n)


def inverse_kinematics(target, link_lengths, joint_angles=None, max_iter=10000,
                       tolerance=0.1, jacobian="exact"):
    """Jacobian pseudo-inverse iteration to a planar point.

    Returns ``(converged, angles, end_effector, error, iterations, reason)``.
    """
    goal = _vector(target, "target", size=2)
    lengths, angles = check_arm(link_lengths, joint_angles)
    if max_iter < 0:
        raise ValueError("max_iter must be >= 0")
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    if jacobian not in ("exact", "upstream"):
        raise ValueError('jacobian must be "exact" or "upstream"')

    def state(q):
        ee = forward_points(lengths, q)[-1]
        return ee, goal - ee, float(np.hypot(*(goal - ee)))

    def result(converged, q, iterations, reason):
        ee, _, dist = state(q)
        return converged, wrap(q), ee, dist, iterations, reason

    reach = float(lengths.sum())
    inner = max(0.0, 2.0 * float(lengths.max()) - reach)
    dist_origin = float(np.hypot(*goal))
    if dist_origin > reach + tolerance:
        return result(False, angles, 0, "target is beyond full extension (distance > sum of link lengths)")
    if dist_origin < inner - tolerance:
        return result(False, angles, 0, "target is inside the inner workspace boundary")

    for iteration in range(max_iter):
        _, errors, dist = state(angles)
        if dist < tolerance:
            return result(True, angles, iteration, "ok")
        angles = angles + np.linalg.pinv(_jacobian(lengths, angles, jacobian == "upstream")) @ errors
        if not np.all(np.isfinite(angles)):
            return False, [math.nan] * lengths.size, [math.nan] * 2, math.inf, iteration + 1, "diverged"
    if state(angles)[2] < tolerance:
        return result(True, angles, max_iter, "ok")
    return result(False, angles, max_iter, f"did not converge within {max_iter} iterations")
