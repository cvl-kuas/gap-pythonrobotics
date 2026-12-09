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
#  "cost": 3.54, "n_candidates": 210, "n_feasible": 30, "reason": "ok", ...}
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
- **Sampling ranges are half-open, as upstream.** Lateral offsets cover
  `[-max_road_width, max_road_width)`, horizons `[min_t, max_t)`, target
  speeds `n_s_sample` steps below the target up to (roughly) the target.
  The trajectory itself is sampled on `[0, horizon)`, so its last point is
  one `dt` before the end condition. Ties in cost go to the last candidate.
- Obstacles in `frenet_optimal` are points checked only at the trajectory
  samples; choose `robot_radius` larger than `speed * dt / 2`. The path is
  cut where it runs past the end of the reference; `found` turns `False`
  with fewer than two points left.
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
