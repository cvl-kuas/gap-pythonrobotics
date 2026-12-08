"""arm-kinematics tool bundle — serial-arm kinematics from PythonRobotics.

Thin typed ``@tool`` wrappers; the algorithms live in ``_planar.py`` (planar
N-link arms), ``_dh.py`` (Denavit-Hartenberg chains) and ``_cspace.py``
(joint-space obstacle navigation). Pure numpy, CPU only.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _cspace, _dh, _planar

_TAGS = ("kinematics", "cpu")
_PLAN_TAGS = ("planning", "kinematics", "cpu")


def _floats(values) -> list:
    return np.asarray(values, dtype=float).tolist()


class TwoLinkIK(TypedDict):
    reachable: bool  # True iff the target lies in the arm's annular workspace
    joint_angles: list[float]  # [theta1, theta2] rad; the closest pose when not reachable
    reason: str  # "ok", or why the target cannot be reached


class PlanarFK(TypedDict):
    points: list[list[float]]  # [[x, y], ...] base, each joint, end effector (N + 1 points) [m]
    end_effector: list[float]  # [x, y] of the arm tip [m]


class PlanarIK(TypedDict):
    converged: bool  # True iff the tip is within `tolerance` of the target
    joint_angles: list[float]  # relative joint angles [rad], wrapped to [-pi, pi)
    end_effector: list[float]  # [x, y] reached with joint_angles [m]
    error: float  # distance from end_effector to target [m]
    iterations: int  # Jacobian updates performed
    reason: str  # "ok", or why the iteration stopped short


class DhFK(TypedDict):
    position: list[float]  # [x, y, z] of the last frame's origin [m]
    euler: list[float]  # ZYZ Euler angles [alpha, beta, gamma] rad, alpha in [-pi/2, pi/2]
    transform: list[list[float]]  # 4x4 homogeneous base→end-effector transform
    joint_positions: list[list[float]]  # [[x, y, z], ...] origin of every frame, base first (N + 1) [m]


class DhJacobian(TypedDict):
    jacobian: list[list[float]]  # 6xN: rows 0-2 linear [m/rad], rows 3-5 angular; base frame


class DhIK(TypedDict):
    converged: bool  # True iff `error` fell below `tolerance`
    joint_angles: list[float]  # joint angles [rad] (not wrapped)
    position: list[float]  # [x, y, z] reached with joint_angles [m]
    euler: list[float]  # ZYZ Euler angles [alpha, beta, gamma] reached [rad]
    error: float  # Euclidean norm of the 6-D pose difference (m and rad mixed)
    iterations: int  # joint updates performed
    reason: str  # "ok", or why the iteration stopped short


class JointPath(TypedDict):
    found: bool  # True iff a collision-free joint path was found
    path: list[list[float]]  # [[theta1, theta2], ...] rad, start → goal, one grid step apart; [] when not found
    reason: str  # "ok", or why no path was returned


@tool(name="arm-kinematics.two_link_ik",
      summary="Analytic inverse kinematics of a 2-link planar arm to an [x, y] target.",
      tags=_TAGS)
def two_link_ik(
    target: list[float],
    link_lengths: list[float] = (1.0, 1.0),
    elbow: str = "auto",
) -> TwoLinkIK:
    """Closed-form IK of a planar 2R arm with its base at the origin.

    Args:
        target: ``[x, y]`` end-effector target [m].
        link_lengths: ``[l1, l2]`` link lengths [m], both > 0.
        elbow: Which of the two solutions: ``"positive"`` (``theta2 >= 0``),
            ``"negative"`` (``theta2 <= 0``) or ``"auto"`` — PythonRobotics'
            rule: positive unless that makes ``theta1`` negative.

    ``theta1`` is the shoulder angle from the +x axis, ``theta2`` the elbow
    angle relative to link 1, both counter-clockwise [rad]. An unreachable
    target gives ``reachable: False`` and the closest pose (arm straight, or
    folded back, along the target direction).
    """
    reachable, angles, reason = _planar.two_link_ik(target, link_lengths, elbow)
    return {"reachable": reachable, "joint_angles": angles, "reason": reason}


@tool(name="arm-kinematics.planar_fk",
      summary="Forward kinematics of an N-link planar arm: every joint position and the tip.",
      tags=_TAGS)
def planar_fk(
    joint_angles: list[float],
    link_lengths: list[float],
) -> PlanarFK:
    """Forward kinematics of a planar revolute chain with its base at the origin.

    Args:
        joint_angles: Relative joint angles [rad], one per link; joint ``i``
            is measured from link ``i - 1`` (the first from the +x axis).
        link_lengths: Link lengths [m], each > 0, same length as
            ``joint_angles``.
    """
    lengths, angles = _planar.check_arm(link_lengths, joint_angles)
    points = _planar.forward_points(lengths, angles)
    return {"points": _floats(points), "end_effector": _floats(points[-1])}


@tool(name="arm-kinematics.planar_ik",
      summary="Iterative Jacobian pseudo-inverse IK of an N-link planar arm to an [x, y] target.",
      tags=_TAGS)
def planar_ik(
    target: list[float],
    link_lengths: list[float],
    joint_angles: list[float] | None = None,
    max_iter: int = 10000,
    tolerance: float = 0.1,
    jacobian: str = "exact",
) -> PlanarIK:
    """Position-only IK of a redundant planar arm by Newton steps ``J⁺ · error``.

    Args:
        target: ``[x, y]`` end-effector target [m].
        link_lengths: Link lengths [m], each > 0.
        joint_angles: Initial relative joint angles [rad]; defaults to all
            zeros (arm stretched along +x).
        max_iter: Maximum number of Jacobian updates.
        tolerance: Stop when the tip is closer than this to the target [m].
            The default is PythonRobotics' coarse 0.1 m; tighten it for
            real use.
        jacobian: ``"exact"`` or ``"upstream"`` (PythonRobotics' Jacobian,
            which has an off-by-one in the link angles; only for reproducing
            its numbers).

    The solution depends on the initial angles. A target outside the
    reachable annulus, or an iteration that runs out, returns
    ``converged: False`` with the last joint angles.
    """
    converged, angles, ee, error, iterations, reason = _planar.inverse_kinematics(
        target, link_lengths, joint_angles, max_iter=max_iter, tolerance=tolerance,
        jacobian=jacobian)
    return {"converged": converged, "joint_angles": _floats(angles), "end_effector": _floats(ee),
            "error": float(error), "iterations": int(iterations), "reason": reason}


@tool(name="arm-kinematics.dh_fk",
      summary="Forward kinematics of a serial arm from Denavit-Hartenberg parameters.",
      tags=_TAGS)
def dh_fk(
    dh_params: list[list[float]],
    joint_angles: list[float] | None = None,
) -> DhFK:
    """Forward kinematics of a revolute chain described by a classic DH table.

    Args:
        dh_params: One row ``[theta, alpha, a, d]`` per joint (PythonRobotics
            ``NLinkArm3d`` order): joint angle about z [rad], link twist
            about x [rad], link length along x [m], link offset along z [m].
            Each link transform is ``Rz(theta)·Tz(d)·Tx(a)·Rx(alpha)``.
        joint_angles: Joint angles [rad], one per row. They *replace* the
            ``theta`` column (offsets in the table are not added); omit to
            use the table's own ``theta`` values.

    ``euler`` is ZYZ: ``R = Rz(alpha)·Ry(beta)·Rz(gamma)``, with ``alpha``
    folded into ``[-pi/2, pi/2]`` so ``beta`` can be negative.
    """
    chain = _dh.frames(_dh.check_dh(dh_params, joint_angles))
    ee_pose = _dh.pose(chain[-1])
    return {"position": _floats(ee_pose[:3]), "euler": _floats(ee_pose[3:]),
            "transform": _floats(chain[-1]),
            "joint_positions": [_floats(t[:3, 3]) for t in chain]}


@tool(name="arm-kinematics.dh_jacobian",
      summary="6xN geometric Jacobian of a serial arm from Denavit-Hartenberg parameters.",
      tags=_TAGS)
def dh_jacobian(
    dh_params: list[list[float]],
    joint_angles: list[float] | None = None,
) -> DhJacobian:
    """Geometric Jacobian of the end-effector origin, expressed in the base frame.

    Args:
        dh_params: ``[[theta, alpha, a, d], ...]`` as for
            ``arm-kinematics.dh_fk``.
        joint_angles: Joint angles [rad] replacing the ``theta`` column;
            omit to use the table's.

    Column ``i`` is ``[z_i × (p_ee - p_i), z_i]``: multiply by joint
    velocities [rad/s] to get ``[vx, vy, vz, wx, wy, wz]``.
    """
    return {"jacobian": _floats(_dh.jacobian(_dh.check_dh(dh_params, joint_angles)))}


@tool(name="arm-kinematics.dh_ik",
      summary="Iterative full-pose inverse kinematics of a DH-parameter serial arm.",
      tags=_TAGS)
def dh_ik(
    dh_params: list[list[float]],
    target: list[float],
    joint_angles: list[float] | None = None,
    max_iter: int = 500,
    tolerance: float = 0.01,
    step: float = 0.01,
) -> DhIK:
    """Resolved-rate IK: ``q += step · J⁺ · K · (target - pose)`` until converged.

    Args:
        dh_params: ``[[theta, alpha, a, d], ...]`` as for
            ``arm-kinematics.dh_fk``.
        target: ``[x, y, z, alpha, beta, gamma]`` — position [m] and ZYZ
            Euler angles [rad] in the convention ``dh_fk`` returns.
        joint_angles: Initial joint angles [rad]; omit to start from the
            table's ``theta`` column.
        max_iter: Maximum number of joint updates.
        tolerance: Stop when the norm of the 6-D pose difference is below
            this (metres and radians mixed). ``0`` always runs ``max_iter``
            updates, like PythonRobotics.
        step: Gain per update. PythonRobotics' 0.01 removes about 1 % of the
            error per iteration; values up to about 0.5 converge much faster.

    Not converging (target out of reach, too few iterations, singularity)
    returns ``converged: False`` with the last iterate.
    """
    table = _dh.check_dh(dh_params, joint_angles)
    converged, table, ee_pose, error, iterations, reason = _dh.inverse_kinematics(
        table, target, max_iter=max_iter, tolerance=tolerance, step=step)
    return {"converged": converged, "joint_angles": _floats(table[:, 0]),
            "position": _floats(ee_pose[:3]), "euler": _floats(ee_pose[3:]),
            "error": float(error), "iterations": int(iterations), "reason": reason}


@tool(name="arm-kinematics.joint_space_plan",
      summary="Collision-free joint path for a 2-link planar arm among circular obstacles.",
      tags=_PLAN_TAGS)
def joint_space_plan(
    link_lengths: list[float],
    start: list[float],
    goal: list[float],
    obstacles: list[list[float]],
    grid_size: int = 100,
    search: str = "a_star",
) -> JointPath:
    """Grid search in the toroidal joint space of a planar 2R arm.

    Args:
        link_lengths: ``[l1, l2]`` link lengths [m]; exactly two links.
        start: ``[theta1, theta2]`` start joint angles [rad].
        goal: ``[theta1, theta2]`` goal joint angles [rad].
        obstacles: ``[[x, y, radius], ...]`` circles [m] in the arm's plane
            (base at the origin). A configuration collides when either link
            touches a circle.
        grid_size: Cells per joint (``M``); the angular resolution is
            ``2*pi / M`` rad.
        search: ``"a_star"`` (shortest route on the grid) or ``"greedy"``
            (PythonRobotics' ``astar_torus``, a greedy best-first search:
            same cells as upstream, often a much longer route).

    Both joints may rotate without limit, so routes can cross ±pi. The path
    is unwrapped: consecutive configurations differ by exactly one grid step
    in one joint, and the last one equals the goal cell modulo 2*pi.
    """
    lengths = _planar._vector(link_lengths, "link_lengths", positive=True)
    if lengths.size != 2:
        raise ValueError("joint_space_plan supports exactly 2 links")
    start_q = _planar._vector(start, "start", size=2)
    goal_q = _planar._vector(goal, "goal", size=2)
    obs = _cspace.check_obstacles(obstacles)
    if int(grid_size) != grid_size or grid_size < 4:
        raise ValueError("grid_size must be an integer >= 4")
    if search not in ("a_star", "greedy"):
        raise ValueError('search must be "a_star" or "greedy"')
    m = int(grid_size)

    grid = _cspace.occupancy_grid(lengths, obs, m)
    s, g = _cspace.to_cell(start_q, m), _cspace.to_cell(goal_q, m)
    if grid[s]:
        return {"found": False, "path": [], "reason": "start configuration collides with an obstacle"}
    if grid[g]:
        return {"found": False, "path": [], "reason": "goal configuration collides with an obstacle"}
    route = (_cspace.a_star_torus if search == "a_star" else _cspace.greedy_torus)(grid, s, g)
    if route is None:
        return {"found": False, "path": [],
                "reason": "no path: goal is unreachable from start in joint space"}
    return {"found": True, "path": _cspace.unwrap_route(route, m), "reason": "ok"}
