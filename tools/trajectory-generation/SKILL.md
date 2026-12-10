---
name: trajectory-generation
description: Trajectory generators ported from PythonRobotics — Frenet-frame
  optimal trajectory sampling along a reference path (with the
  Cartesian/Frenet state converter), jerk-limited time parameterisation of
  eta^3 spline paths, dynamic movement primitives (fit a demonstration, replay
  it between new endpoints), elastic-band path deformation on a grid map and
  particle-swarm goal seeking among circular obstacles. Use when a planar
  robot or vehicle needs a timed, limit-respecting trajectory along a
  reference line, has to smooth or re-time an existing rough path, or should
  reproduce a demonstrated motion somewhere else.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: planning, tags: [planning, trajectory, frenet, dmp, elastic-bands, cpu]}
gap:
  requires: {}
  tools:
    - trajectory-generation.frenet_optimal: One cycle of Frenet-frame optimal trajectory sampling along a reference path around obstacle points.
    - trajectory-generation.cartesian_to_frenet: Convert a Cartesian vehicle state to Frenet coordinates about a reference-line point.
    - trajectory-generation.frenet_to_cartesian: Convert a Frenet state about a reference-line point to a Cartesian vehicle state.
    - trajectory-generation.eta3_trajectory: Time-parameterise an eta^3 spline through poses with a jerk-, acceleration- and speed-limited profile.
    - trajectory-generation.dmp_fit: Fit dynamic-movement-primitive weights to a demonstrated trajectory.
    - trajectory-generation.dmp_rollout: Replay fitted dynamic-movement-primitive weights between a new start and goal.
    - trajectory-generation.elastic_bands: Deform a rough 2D path into a smooth, obstacle-clearing one with an elastic band of bubbles.
    - trajectory-generation.particle_swarm: Seek a goal among circular obstacles with a particle swarm and return the trail of its best position.
---

# trajectory-generation

Trajectory generators from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathPlanning/FrenetOptimalTrajectory`, `Eta3SplineTrajectory`,
`DynamicMovementPrimitives`, `ElasticBands`, `ParticleSwarmOptimization`),
repackaged as stateless typed tools. Pure numpy/scipy — no GPU, no weights,
no environment variables.

```bash
uv sync --extra trajectory-generation
```

One Frenet planning cycle, and how to chain cycles:

```python
state = dict(s=0.0, speed=2.78, accel=0.0, d=2.0, d_d=0.0, d_dd=0.0)
out = ctx.tool(
    "trajectory-generation.frenet_optimal",
    reference=[[0, 0], [10, -6], [20.5, 5], [35, 6.5], [70.5, 0]],   # waypoints, metres
    obstacles=[[20, 10], [30, 6], [30, 8], [35, 8], [50, 3]],        # points, metres
    target_speed=8.33, robot_radius=2.0, **state,
)
# {"found": True, "path": [[1.35, 1.47], ...], "yaw": [...], "curvature": [...],
#  "speed": [...], "time": [0.0, 0.2, ...], "s": [...], "d": [...],
#  "cost": 3.22, "n_candidates": 270, "n_feasible": 37, "reason": "ok", ...}
state = {k: out[src][1] for k, src in
         [("s", "s"), ("speed", "s_d"), ("accel", "s_dd"), ("d", "d"), ("d_d", "d_d"), ("d_dd", "d_dd")]}
```

The other tools:

```python
traj = ctx.tool("trajectory-generation.eta3_trajectory",
                poses=[[0, 0, 0], [4, 1.5, 0]], max_vel=2.0, max_accel=0.5, max_jerk=1.0)
# {"found": True, "time": [...], "path": [...], "yaw": [...], "v": [...], "omega": [...], "total_time": ...}

model = ctx.tool("trajectory-generation.dmp_fit", demonstration=demo_xy, duration=4.7)
replay = ctx.tool("trajectory-generation.dmp_rollout", weights=model["weights"],
                  start=[0.5, 0.2], goal=[3.7, -1.2], duration=4.7, dt=model["dt"])

band = ctx.tool("trajectory-generation.elastic_bands",
                initial_path=[[30, 57], [38, 439], [392, 389]], obstacles=[[111, 354], [126, 341]])

swarm = ctx.tool("trajectory-generation.particle_swarm", start=[-40, -40], goal=[40, 35],
                 obstacles=[[10, 15, 8], [-20, 0, 12]], bounds=[-50, -50, 50, 50], seed=0)
```

## When to use

- `frenet_optimal`: a car-like or other forward-moving robot follows a
  reference line (lane centre, global path) and has to swerve around point
  obstacles while holding a target speed, or merge and stop at a given arc
  length. Call it once per control cycle.
- `cartesian_to_frenet` / `frenet_to_cartesian`: express a pose, speed,
  acceleration and curvature relative to a reference line, or back.
- `eta3_trajectory`: a wheeled robot should drive smoothly through a few
  poses and you need speed and yaw-rate commands over time that respect
  speed, acceleration and jerk limits and end at rest.
- `dmp_fit` + `dmp_rollout`: one demonstrated motion (any number of
  dimensions: planar path, joint angles, end-effector pose) is to be
  reproduced between different endpoints or at a different pace.
- `elastic_bands`: a rough collision-free path on a grid map (from a grid or
  sampling planner) should be tightened and pushed away from obstacles.
- `particle_swarm`: a quick, derivative-free goal seek in an open scene with
  a few circular obstacles; also a teaching example of PSO.

## When NOT to use

- Finding a path through a cluttered or maze-like map — use `grid-planning`
  or `sampling-planning`; `elastic_bands` only deforms a path it is given and
  `particle_swarm` is a local optimiser, not a complete planner.
- Geometric curves without timing (splines, Dubins, Reeds-Shepp, the plain
  eta^3 path) — use `curve-paths`.
- Tracking the resulting trajectory — use `path-tracking`.
- Arm motion planning with collision checking — use the connector's motion
  tools or a planner bundle such as `curobo`; `dmp_rollout` does not check
  collisions or joint limits.

## Gotchas

- **Failures are clean exits.** `found` (`collision_free` for
  `elastic_bands`) is `False` and `reason` explains; malformed arguments
  raise `ValueError`.
- **`frenet_optimal` is stateless.** Feed index 1 of `s`, `s_d`, `s_dd`, `d`,
  `d_d`, `d_dd` back as the next state. When `found` is `False` in the middle
  of a drive, keep following the previous cycle's trajectory (upstream does
  the same) and try again.
- **`d_d` and `d_dd` are derivatives with respect to arc length `s`, not
  time**, in the state you pass, in the output and in the converters.
  `speed`/`accel` *inputs* of `frenet_optimal` are `ds/dt` and `d2s/dt2`; the
  `speed`/`accel` *outputs* are Cartesian.
- **`frenet_optimal` samples closed ranges by default; upstream's are
  half-open.** Upstream builds every grid with `numpy.arange`, which leaves
  out the upper end: the left road edge `+max_road_width` (the candidates
  are lopsided about the lane centre), the horizon `max_t`, target speeds
  above `target_speed`, the farthest stop point, and the trajectory's own
  end time (its last point is one `dt` before the end condition, and the
  terminal costs are read there). Float rounding lets an end slip in now and
  then (with the default speeds `arange` does return `target_speed + d_t_s`),
  so upstream's set also depends on the numbers. The default
  `sampling="closed"` samples both ends, from integer counts: offsets
  `k * d_road_w` within `[-max_road_width, max_road_width]` plus the two
  edges (mirror-symmetric, always with 0), horizons `min_t + k * dt` plus
  `max_t`, `2 * n + 1` speeds or stop points centred on the target, and
  times `0 .. horizon` inclusive. `sampling="upstream"` reproduces
  upstream. The closed set is larger (270 instead of 210 candidates per
  cycle with the defaults), so costs and choices differ from upstream's.
- **`frenet_optimal` checks collisions along the path by default.**
  Obstacles are points; a candidate collides when a straight chord between
  consecutive samples comes within `robot_radius` of one
  (`collision_check="segment"`). Upstream tests the samples only
  (`collision_check="upstream"`) and so drives through an obstacle that
  falls between two samples (`speed * dt` apart) when `robot_radius` is
  small. The chord still ignores the bulge of a curved path between
  samples (at most `curvature * (speed * dt)^2 / 8`); keep some margin in
  `robot_radius`. To compare with upstream number for number pass
  `sampling="upstream"`, `collision_check="upstream"` and
  `standstill="upstream"`.
- Ties in `frenet_optimal` cost go to the last candidate (as upstream):
  between two equally good swerves the one to the left (`+d`) wins.
  The path is cut where it runs past the end of the reference; `found`
  turns `False` with fewer than two points left.
- **`frenet_optimal` at a standstill (`lateral_mode="high_speed"`).** There
  `d` is a polynomial of time, so `dd/ds = (dd/dt) / (ds/dt)` is 0/0 where
  the vehicle stands: the last sample of every `merging_and_stopping`
  trajectory, the first one when setting off from rest. Upstream divides by
  `ds/dt + 1e-6` and gets `d_d = 0` there (yaw snaps to the reference
  heading, 0.13 rad away from the sample before on its demo course) and
  rounding noise times `1e12` for `d_dd`; setting off from rest with
  `d_d != 0` and `accel != 0` it rejects every candidate (curvature `1e11`),
  and it accepts candidates that slide sideways without moving along the
  reference. The default `standstill="limit"` returns at such a sample
  (`|ds/dt| <= 1e-3` m/s):
  - `d_d` and `yaw`: the limit of the direction of motion (the ratio of the
    first time derivatives of `d` and `s` that do not vanish), so the
    heading runs continuously into a stop and out of a start;
  - `d_dd` and `curvature`: **not** a limit, because there is none. The
    path of a time-polynomial stop really has curvature growing like
    `1 / (time to stop)^2` (yaw rate stays finite while speed goes to
    zero); samples that move report it truthfully and are checked against
    `max_curvature`, so a finer `dt` sees more of it and rejects more
    stopping candidates. The standstill sample repeats the `d_dd` of the
    nearest moving sample (the one before, if any) and is checked with it.
    Do not read the curvature at a stopped sample as a steering command;
  - a trajectory that never moves has no direction of motion: it keeps the
    `d_d`/`d_dd` (heading, curvature) of the state passed in;
  - sideways motion at zero `ds/dt` is a singular Frenet state and counts
    under `n_rejected_curvature`.

  Setting off from rest with `accel=0`, the state's `d_d`/`d_dd` cannot
  enter the plan at all (they are multiplied by the speed): index 0 then
  shows the direction the path leaves in, not the `d_d` you passed.
  `standstill="upstream"` reproduces upstream. For manoeuvres that start or
  end at rest prefer `lateral_mode="low_speed"`, where `d` is a polynomial
  of `s` and none of this arises.
- `frenet_optimal` yaw, curvature and speed assume the reference spline's
  parameter is arc length. It is the cumulative chord length of the
  waypoints (as upstream), so with sparse waypoints on a bend they are off
  (on upstream's demo course `|dr/ds|` is 0.75 to 1.24 and yaw differs from
  the heading of the returned `path` by up to 0.06 rad). Pass waypoints a
  metre or two apart.
- `cartesian_to_frenet` trusts that the reference point is the foot of the
  perpendicular from the vehicle; it does not project for you.
- **`eta3_trajectory` corrects two upstream errors by default.** Upstream's
  peak speed on a path too short to cruise is too high (the profile covers
  more than the path, so the robot reaches the end while still moving), and
  its first profile section ignores `initial_accel`.
  `velocity_profile="upstream"` reproduces upstream. With a cruise section
  and `initial_accel=0` both modes agree. Positions agree with upstream to
  about 1 mm (upstream's arc-length solver tolerance).
- `eta3_trajectory` always ends at rest, and `eta` matters: zeros in the
  first two entries give a degenerate segment.
- **`dmp_rollout` covers the whole `duration` by default**; upstream always
  integrates the demonstration's step count, which cuts a slowed-down
  rollout short. Pass `n_steps=model["n_samples"]` for upstream's behaviour.
  `path[0]` is `start` (upstream's first row is one step later).
- `dmp_fit` needs a demonstration whose first and last sample differ in
  every dimension (`ValueError` otherwise), and `dmp_rollout` scales the
  learned shape by `goal - start` per dimension: a goal close to the start
  in one dimension flattens that dimension, a flipped sign mirrors it.
  `scaling="none"` (pass it to both tools) drops that scaling: the shape is
  replayed at its demonstrated size, and a dimension may end where it
  started. Keep `spring_constant`/`damping` equal in fit and rollout.
- `fit_rmse` compares the replay with each sample at the same time
  (`path[k]` with sample `k`); until this fix it compared one step late.
- **`elastic_bands` works in grid cells, not metres**, on a map indexed
  `grid[ix][iy]`; scale your path and obstacles to cells first. The default
  gains suit maps of a few hundred cells. Bubble radii are clamped to
  `[min_bubble_radius, max_bubble_radius]`, so the band does not get closer
  than it is pushed, but `collision_free` is checked honestly against the map.
- `elastic_bands` removes the tangential force with a proper vector
  projection; upstream's element-wise expression is available as
  `tangential_projection="upstream"`. The number of path points changes as
  bubbles are inserted and deleted.
- `particle_swarm` obstacles are circles `[x, y, radius]` only (as
  upstream). The returned path is the trail of the swarm's best position,
  which can jump several metres per step and is not smooth; `found` is only
  `True` when no trail segment crosses an obstacle. Pass `seed` for
  reproducible results.
