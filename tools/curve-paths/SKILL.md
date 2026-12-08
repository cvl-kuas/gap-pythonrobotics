---
name: curve-paths
description: Smooth planar curve generators ported from PythonRobotics — cubic
  spline, B-spline, Bezier, Catmull-Rom, eta^3 spline, clothoid, quintic
  polynomial trajectory, and Dubins / Reeds-Shepp shortest paths under a
  turning-radius limit. Each tool turns waypoints or start/goal poses into a
  sampled [x, y] path with heading (and curvature where defined). Use when a
  wheeled robot needs a smooth or kinematically feasible reference path
  between known waypoints or poses.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: planning, tags: [planning, navigation, path-smoothing, curves, cpu]}
gap:
  requires: {}
  tools:
    - curve-paths.cubic_spline: Smooth path through 2D waypoints with a natural cubic spline (yaw, curvature, s).
    - curve-paths.bspline: B-spline path that approximates (smooths) or interpolates 2D waypoints.
    - curve-paths.bezier: Cubic Bezier path joining a start pose and a goal pose.
    - curve-paths.catmull_rom: Catmull-Rom spline passing through every 2D waypoint.
    - curve-paths.quintic_polynomial: Timed quintic-polynomial trajectory between two states under accel/jerk limits.
    - curve-paths.dubins: Shortest forward-only path between two poses under a curvature bound (Dubins).
    - curve-paths.reeds_shepp: Shortest path between two poses under a curvature bound, reversing allowed.
    - curve-paths.clothoid: Clothoid (linearly varying curvature) path joining two poses.
    - curve-paths.eta3_spline: Curvature-continuous eta^3 spline through a sequence of poses.
---

# curve-paths

Curve and path-smoothing algorithms from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathPlanning/CubicSpline`, `BSplinePath`, `BezierPath`,
`Catmull_RomSplinePath`, `Eta3SplinePath`, `ClothoidPath`,
`QuinticPolynomialsPlanner`, `DubinsPath`, `ReedsSheppPath`), repackaged as
stateless typed tools. Pure numpy/scipy — no GPU, no weights, no environment
variables.

```bash
uv sync --extra curve-paths
```

Waypoint tools take `[[x, y], ...]`; pose tools take `[x, y, yaw]` (metres,
radians). Every tool returns plain lists:

```python
ref = ctx.tool(
    "curve-paths.cubic_spline",
    waypoints=[[0.0, 0.0], [5.0, 2.0], [10.0, 0.0]],
    ds=0.1,                          # sample spacing, metres
)
# {"path": [[0.0, 0.0], ...], "yaw": [...], "curvature": [...],
#  "s": [0.0, 0.1, ...], "length": 10.77}

park = ctx.tool(
    "curve-paths.reeds_shepp",
    start=[0.0, 0.0, 0.0], goal=[0.0, 2.0, 0.0],
    curvature=1.0,                   # 1 / minimum turning radius, 1/m
    step_size=0.1,
)
# {"found": True, "path": [...], "yaw": [...], "directions": [1, ..., -1, ...],
#  "modes": ["R", "L", "R", "L"], "lengths": [0.51, -1.32, -1.32, 0.51],
#  "length": 3.65, "reason": "ok"}
```

## When to use

- Smoothing the polyline from a grid or sampling planner into a reference a
  path tracker can follow: `cubic_spline` (passes through every waypoint and
  gives `yaw`, `curvature` and `s`), `bspline` with `mode="approximation"`
  (rounds corners), `catmull_rom` (through every waypoint, local control).
- Joining two poses with one smooth curve: `bezier` (cheap), `clothoid`
  (curvature changes linearly, as with a steering wheel turned at a constant
  rate), `eta3_spline` (through several poses, curvature set at each).
- A car-like robot with a minimum turning radius: `dubins` (forward only) or
  `reeds_shepp` (may reverse). These are shortest paths and respect the
  curvature bound exactly.
- A timed manoeuvre with position, velocity and acceleration fixed at both
  ends: `quintic_polynomial`.

## When NOT to use

- Finding a way around obstacles. Nothing here knows about them — plan with
  `grid-planning` or a sampling planner first, then smooth, and re-check the
  smoothed path for collisions.
- Following the path: these tools only generate references. Use a
  path-tracking bundle for steering and speed commands.
- Arm or 3D motion: everything here is planar.

## Gotchas

- **Only the Dubins and Reeds-Shepp tools enforce a curvature limit.** Read
  `curvature` from the spline tools and check it against the robot's limit.
- `cubic_spline`: `s` is `0, ds, 2 ds, ...` strictly below `length`, as
  upstream, so the last sample stops up to `ds` short of the final waypoint.
  `s` and `length` are measured along waypoint chords, not true arc length.
  Fewer than two waypoints or a repeated consecutive waypoint raises
  `ValueError` (all waypoint tools reject repeats).
- `bspline` in approximation mode does not pass through the waypoints, not
  even the first and last. Its `curvature` is the true curvature; upstream's
  formula has a wrong exponent, so those numbers differ on purpose.
- `catmull_rom`: `n_points` is per segment. The sample upstream repeats at
  every segment join is dropped here.
- `bezier` and `eta3_spline` sample uniformly in the curve parameter, not in
  distance, so points bunch up where the curve is slow.
- `quintic_polynomial`: `found: False` when no tried duration meets the
  limits (upstream silently returns the last one tried). Only durations
  `min_time, 2 min_time, ...` are tried unless `time_step` is set, the
  limits are checked at the samples only, and `a` / `jerk` are signed
  magnitudes, not components. With zero speed at an end, `yaw` there is
  arbitrary.
- `dubins`: `step_size` is metres of arc. Upstream's spacing is
  `step_size / curvature`; the two agree at `curvature=1` and the path
  geometry is the same. The last step of each segment is shorter or longer
  than `step_size`. `found` is only `False` when `selected_types` rules out
  every feasible word.
- `reeds_shepp`: at each segment change the junction point appears twice,
  once with each segment's `directions` value. `found: False` when start and
  goal poses coincide, or when `step_size` is too coarse for the path —
  reduce it. `lengths` are signed; `length` is the
  distance driven.
- `clothoid` fits a single clothoid segment, so it cannot hold both end
  curvatures at zero; `found: False` if the root-finder does not converge.
- `eta3_spline`: joins are only curvature-continuous if neighbouring
  segments are given matching `kappa` values. The default `eta` is the chord
  length (upstream defaults to zeros, which gives a degenerate curve);
  where the tangent vanishes, `curvature` is reported as `0.0`.
- Headings are wrapped to ±π, so `yaw` lists jump by 2π when a path turns
  through the −x direction; unwrap before differentiating.
