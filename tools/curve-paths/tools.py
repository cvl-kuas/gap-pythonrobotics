"""curve-paths tool bundle — smooth planar curves from PythonRobotics.

Thin typed ``@tool`` wrappers; the maths lives in ``_splines.py``,
``_dubins.py``, ``_reeds_shepp.py`` and ``_clothoid.py``. Pure numpy/scipy,
CPU only.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _clothoid, _dubins, _reeds_shepp, _splines

_TAGS = ("planning", "navigation", "cpu")


class CubicSplinePath(TypedDict):
    path: list[list[float]]  # [[x, y], ...] in metres, one sample every ds of s
    yaw: list[float]  # tangent heading at each sample [rad], in (-pi, pi]
    curvature: list[float]  # signed curvature at each sample [1/m], left turn positive
    s: list[float]  # spline parameter of each sample [m]: 0, ds, 2 ds, ... < length
    length: float  # total spline parameter [m] = summed chord length between waypoints


class CurvePath(TypedDict):
    path: list[list[float]]  # [[x, y], ...] in metres, first → last waypoint
    yaw: list[float]  # tangent heading at each sample [rad], in (-pi, pi]
    curvature: list[float]  # signed curvature at each sample [1/m], left turn positive
    length: float  # polyline length of `path` [m]


class BezierPath(TypedDict):
    path: list[list[float]]  # [[x, y], ...] in metres, start → goal
    yaw: list[float]  # tangent heading at each sample [rad], in (-pi, pi]
    curvature: list[float]  # signed curvature at each sample [1/m], left turn positive
    control_points: list[list[float]]  # the four Bezier control points [[x, y], ...] [m]
    length: float  # polyline length of `path` [m]


class CatmullRomPath(TypedDict):
    path: list[list[float]]  # [[x, y], ...] in metres through every waypoint
    yaw: list[float]  # tangent heading at each sample [rad], in (-pi, pi]
    length: float  # polyline length of `path` [m]


class QuinticTrajectory(TypedDict):
    found: bool  # True iff some duration meets the acceleration and jerk limits
    duration: float  # chosen time to the goal [s] (0.0 when not found)
    time: list[float]  # sample times [s], 0 → duration in steps of dt
    path: list[list[float]]  # [[x, y], ...] position at each sample [m]
    yaw: list[float]  # heading of the velocity at each sample [rad]
    v: list[float]  # speed at each sample [m/s]
    a: list[float]  # acceleration magnitude [m/s^2], negative while speed is falling
    jerk: list[float]  # jerk magnitude [m/s^3], negative while `a` is falling
    reason: str  # "ok", or why no trajectory was returned


class DubinsPath(TypedDict):
    found: bool  # True iff a path was built (always, unless selected_types excludes it)
    path: list[list[float]]  # [[x, y], ...] in metres, start → goal
    yaw: list[float]  # heading at each sample [rad], in [-pi, pi)
    modes: list[str]  # the three segment types, each "L", "S" or "R"
    lengths: list[float]  # arc length of each segment [m]
    length: float  # total path length [m] (0.0 when not found)
    reason: str  # "ok", or why no path was returned


class ReedsSheppPath(TypedDict):
    found: bool  # True iff a path was built
    path: list[list[float]]  # [[x, y], ...] in metres, start → goal
    yaw: list[float]  # vehicle heading at each sample [rad], in [-pi, pi)
    directions: list[int]  # per sample: 1 driving forward, -1 reversing
    modes: list[str]  # segment types, each "L", "S" or "R" (3 to 5 segments)
    lengths: list[float]  # signed arc length of each segment [m]; negative = reverse
    length: float  # total distance driven [m] (0.0 when not found)
    reason: str  # "ok", or why no path was returned


class ClothoidPath(TypedDict):
    found: bool  # True iff the clothoid fit converged
    path: list[list[float]]  # [[x, y], ...] in metres, start → goal, equal arc spacing
    yaw: list[float]  # heading at each sample [rad], in [-pi, pi)
    curvature: list[float]  # curvature at each sample [1/m]; varies linearly along the path
    curvature_rate: float  # d(curvature)/ds [1/m^2]
    length: float  # arc length [m] (0.0 when not found)
    reason: str  # "ok", or why no path was returned


class Eta3Path(TypedDict):
    path: list[list[float]]  # [[x, y], ...] in metres, first → last pose
    yaw: list[float]  # tangent heading at each sample [rad], in (-pi, pi]
    curvature: list[float]  # signed curvature at each sample [1/m], left turn positive
    segment_lengths: list[float]  # arc length of each segment [m]
    length: float  # total arc length [m]


def _xy(points) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in points]


def _floats(values) -> list[float]:
    return [float(v) for v in values]


@tool(name="curve-paths.cubic_spline",
      summary="Smooth path through 2D waypoints with a natural cubic spline (yaw, curvature, s).",
      tags=_TAGS)
def cubic_spline(waypoints: list[list[float]], ds: float = 0.1) -> CubicSplinePath:
    """Natural cubic spline through waypoints, sampled every ``ds``.

    Args:
        waypoints: ``[[x, y], ...]`` points to pass through [m]; at least two,
            no two consecutive points equal.
        ds: Sample spacing along the spline parameter [m].
    """
    xy, yaw, curvature, s, length = _splines.cubic_spline(waypoints, ds)
    return {"path": _xy(xy), "yaw": _floats(yaw), "curvature": _floats(curvature),
            "s": _floats(s), "length": length}


@tool(name="curve-paths.bspline",
      summary="B-spline path that approximates (smooths) or interpolates 2D waypoints.",
      tags=_TAGS)
def bspline(
    waypoints: list[list[float]],
    n_points: int = 50,
    degree: int = 3,
    mode: str = "approximation",
    smoothing: float | None = None,
) -> CurvePath:
    """B-spline through or near waypoints.

    Args:
        waypoints: ``[[x, y], ...]`` points [m]; at least ``degree + 1``.
        n_points: Number of samples on the returned path.
        degree: Spline degree, 1 to 5.
        mode: ``"approximation"`` (smooth, need not touch the waypoints) or
            ``"interpolation"`` (passes through every waypoint).
        smoothing: Approximation only — bound on the summed squared distance
            to the waypoints [m^2]; larger is smoother, ``0`` interpolates.
            ``None`` uses scipy's default (the number of waypoints).
    """
    if mode not in ("approximation", "interpolation"):
        raise ValueError('mode must be "approximation" or "interpolation"')
    if mode == "interpolation":
        smoothing = 0.0
    xy, yaw, curvature = _splines.bspline(waypoints, n_points, degree, smoothing)
    return {"path": _xy(xy), "yaw": _floats(yaw), "curvature": _floats(curvature),
            "length": _splines.polyline_length(xy)}


@tool(name="curve-paths.bezier",
      summary="Cubic Bezier path joining a start pose and a goal pose.",
      tags=_TAGS)
def bezier(
    start: list[float],
    goal: list[float],
    offset: float = 3.0,
    n_points: int = 100,
) -> BezierPath:
    """Four-control-point Bezier curve leaving ``start`` and arriving at ``goal``.

    Args:
        start: ``[x, y, yaw]`` start pose [m, m, rad].
        goal: ``[x, y, yaw]`` goal pose [m, m, rad].
        offset: The inner control points sit ``distance(start, goal) / offset``
            along each heading; smaller values give wider, rounder curves.
        n_points: Number of samples, uniform in the curve parameter.
    """
    xy, yaw, curvature, control_points = _splines.bezier(start, goal, offset, n_points)
    return {"path": _xy(xy), "yaw": _floats(yaw), "curvature": _floats(curvature),
            "control_points": _xy(control_points), "length": _splines.polyline_length(xy)}


@tool(name="curve-paths.catmull_rom",
      summary="Catmull-Rom spline passing through every 2D waypoint.",
      tags=_TAGS)
def catmull_rom(waypoints: list[list[float]], n_points: int = 100) -> CatmullRomPath:
    """Catmull-Rom spline through waypoints.

    Args:
        waypoints: ``[[x, y], ...]`` points to pass through [m]; at least three.
        n_points: Samples per segment between consecutive waypoints; the
            result has ``(len(waypoints) - 1) * (n_points - 1) + 1`` points.
    """
    xy, yaw = _splines.catmull_rom(waypoints, n_points)
    return {"path": _xy(xy), "yaw": _floats(yaw), "length": _splines.polyline_length(xy)}


@tool(name="curve-paths.quintic_polynomial",
      summary="Timed quintic-polynomial trajectory between two states under accel/jerk limits.",
      tags=_TAGS)
def quintic_polynomial(
    start: list[float],
    goal: list[float],
    start_speed: float = 1.0,
    start_accel: float = 0.1,
    goal_speed: float = 1.0,
    goal_accel: float = 0.1,
    max_accel: float = 1.0,
    max_jerk: float = 0.5,
    dt: float = 0.1,
    min_time: float = 5.0,
    max_time: float = 100.0,
    time_step: float | None = None,
) -> QuinticTrajectory:
    """Quintic polynomials in x and y, with the shortest feasible duration.

    Durations ``min_time, min_time + time_step, ...`` (below ``max_time``)
    are tried in order; the first whose sampled acceleration and jerk stay
    within the limits is returned.

    Args:
        start: ``[x, y, yaw]`` start pose [m, m, rad].
        goal: ``[x, y, yaw]`` goal pose [m, m, rad].
        start_speed: Speed along the start heading [m/s].
        start_accel: Acceleration along the start heading [m/s^2].
        goal_speed: Speed along the goal heading [m/s].
        goal_accel: Acceleration along the goal heading [m/s^2].
        max_accel: Acceleration limit [m/s^2].
        max_jerk: Jerk limit [m/s^3].
        dt: Sample period [s].
        min_time: Shortest duration tried [s].
        max_time: Durations tried stay below this [s].
        time_step: Spacing of the durations tried [s]; defaults to ``min_time``.
    """
    result = _splines.quintic_polynomial(
        start, start_speed, start_accel, goal, goal_speed, goal_accel,
        max_accel, max_jerk, dt, min_time, max_time, time_step)
    if result is None:
        return {"found": False, "duration": 0.0, "time": [], "path": [], "yaw": [], "v": [],
                "a": [], "jerk": [],
                "reason": "no duration below max_time meets max_accel and max_jerk"}
    time, xy, yaw, v, a, jerk = result
    return {"found": True, "duration": float(time[-1]), "time": _floats(time), "path": _xy(xy),
            "yaw": _floats(yaw), "v": _floats(v), "a": _floats(a), "jerk": _floats(jerk),
            "reason": "ok"}


@tool(name="curve-paths.dubins",
      summary="Shortest forward-only path between two poses under a curvature bound (Dubins).",
      tags=_TAGS)
def dubins(
    start: list[float],
    goal: list[float],
    curvature: float = 1.0,
    step_size: float = 0.1,
    selected_types: list[str] | None = None,
) -> DubinsPath:
    """Dubins path: arcs of maximum curvature and straight lines, no reversing.

    Args:
        start: ``[x, y, yaw]`` start pose [m, m, rad].
        goal: ``[x, y, yaw]`` goal pose [m, m, rad].
        curvature: Maximum curvature [1/m] = 1 / minimum turning radius.
        step_size: Spacing of the path samples [m].
        selected_types: Restrict the search to these words out of ``"LSL"``,
            ``"RSR"``, ``"LSR"``, ``"RSL"``, ``"RLR"``, ``"LRL"``; ``None``
            tries all and keeps the shortest.
    """
    result = _dubins.plan(_splines.as_pose(start, "start"), _splines.as_pose(goal, "goal"),
                          curvature, step_size, selected_types)
    if result is None:
        return {"found": False, "path": [], "yaw": [], "modes": [], "lengths": [], "length": 0.0,
                "reason": "none of selected_types admits a path between these poses"}
    xy, yaw, modes, lengths = result
    return {"found": True, "path": _xy(xy), "yaw": _floats(yaw), "modes": modes,
            "lengths": lengths, "length": float(sum(lengths)), "reason": "ok"}


@tool(name="curve-paths.reeds_shepp",
      summary="Shortest path between two poses under a curvature bound, reversing allowed.",
      tags=_TAGS)
def reeds_shepp(
    start: list[float],
    goal: list[float],
    curvature: float = 1.0,
    step_size: float = 0.2,
) -> ReedsSheppPath:
    """Reeds-Shepp path: like Dubins, but the vehicle may also drive backwards.

    Args:
        start: ``[x, y, yaw]`` start pose [m, m, rad].
        goal: ``[x, y, yaw]`` goal pose [m, m, rad].
        curvature: Maximum curvature [1/m] = 1 / minimum turning radius.
        step_size: Spacing of the path samples [m].
    """
    result = _reeds_shepp.plan(_splines.as_pose(start, "start"), _splines.as_pose(goal, "goal"),
                               curvature, step_size)
    if isinstance(result, str):
        return {"found": False, "path": [], "yaw": [], "directions": [], "modes": [],
                "lengths": [], "length": 0.0, "reason": result}
    xy, yaw, directions, modes, lengths, _ = result
    return {"found": True, "path": _xy(xy), "yaw": _floats(yaw), "directions": directions,
            "modes": modes, "lengths": lengths, "length": float(np.sum(np.abs(lengths))),
            "reason": "ok"}


@tool(name="curve-paths.clothoid",
      summary="Clothoid (linearly varying curvature) path joining two poses.",
      tags=_TAGS)
def clothoid(start: list[float], goal: list[float], n_points: int = 100) -> ClothoidPath:
    """G1 clothoid fit: one curve whose curvature changes linearly with distance.

    Args:
        start: ``[x, y, yaw]`` start pose [m, m, rad].
        goal: ``[x, y, yaw]`` goal pose [m, m, rad].
        n_points: Number of samples, equally spaced in arc length.
    """
    result = _clothoid.plan(_splines.as_pose(start, "start"), _splines.as_pose(goal, "goal"),
                            n_points)
    if isinstance(result, str):
        return {"found": False, "path": [], "yaw": [], "curvature": [], "curvature_rate": 0.0,
                "length": 0.0, "reason": result}
    xy, yaw, curvature, length, rate = result
    return {"found": True, "path": _xy(xy), "yaw": _floats(yaw), "curvature": _floats(curvature),
            "curvature_rate": rate, "length": length, "reason": "ok"}


@tool(name="curve-paths.eta3_spline",
      summary="Curvature-continuous eta^3 spline through a sequence of poses.",
      tags=_TAGS)
def eta3_spline(
    poses: list[list[float]],
    eta: list[list[float]] | None = None,
    kappa: list[list[float]] | None = None,
    n_points: int = 101,
) -> Eta3Path:
    """Seventh-order eta^3 spline: one segment between each pair of poses.

    Args:
        poses: ``[[x, y, yaw], ...]`` poses to pass through [m, m, rad]; at
            least two.
        eta: Per segment, six shaping parameters ``[eta1 .. eta6]``: start and
            end tangent magnitude, then their first and second rates. ``None``
            uses ``[d, d, 0, 0, 0, 0]`` with ``d`` the segment's chord [m].
        kappa: Per segment, ``[curvature_start, curvature_rate_start,
            curvature_end, curvature_rate_end]`` [1/m, 1/m^2]. ``None`` is all
            zeros. Give neighbouring segments matching values for a
            curvature-continuous join.
        n_points: Total number of samples, uniform in the segment parameter.
    """
    xy, yaw, curvature, lengths = _splines.eta3_spline(poses, eta, kappa, n_points)
    return {"path": _xy(xy), "yaw": _floats(yaw), "curvature": _floats(curvature),
            "segment_lengths": lengths, "length": float(sum(lengths))}
