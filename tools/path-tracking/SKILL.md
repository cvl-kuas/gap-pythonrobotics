---
name: path-tracking
description: Path-following controllers for a kinematic bicycle or unicycle,
  ported from PythonRobotics — pure pursuit, Stanley, rear-wheel feedback, LQR
  steering, LQR speed+steering, linearised MPC, a move-to-pose regulator and
  a Dynamic Window Approach local planner. Each tool is one stateless control
  step (state + reference path + controller memory in, steer/accel or v/omega
  + new memory out), plus a closed-loop rollout for checking a controller on
  a path. Use when a wheeled robot must follow a 2D path or reach a pose.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: control, tags: [control, navigation, path-tracking, mpc, cpu]}
gap:
  requires: {}
  tools:
    - path-tracking.pure_pursuit: Pure-pursuit steering step toward a look-ahead point on a 2D path.
    - path-tracking.stanley: Stanley steering step (heading error plus front-axle cross-track term).
    - path-tracking.rear_wheel_feedback: Rear-wheel feedback steering step using path yaw and curvature.
    - path-tracking.lqr_steer: LQR steering step on lateral/heading error with curvature feedforward.
    - path-tracking.lqr_speed_steer: LQR step that outputs steering and acceleration together.
    - path-tracking.move_to_pose: Unicycle (v, omega) step that drives a robot to a goal pose.
    - path-tracking.dynamic_window: Dynamic Window Approach step choosing (v, omega) toward a goal past obstacle points.
    - path-tracking.mpc_speed_steer: Linearised MPC step (cvxpy QP) for speed and steering along a path.
    - path-tracking.simulate: Closed-loop bicycle rollout of a steering controller along a path, with tracking errors.
---

# path-tracking

Tracking controllers from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathTracking/pure_pursuit`, `stanley_control`,
`rear_wheel_feedback_control`, `lqr_steer_control`,
`lqr_speed_steer_control`, `move_to_pose`,
`model_predictive_speed_and_steer_control` and
`PathPlanning/DynamicWindowApproach`), repackaged as stateless typed tools.
numpy only, except `mpc_speed_steer`, which needs cvxpy. No GPU, no weights,
no environment variables.

```bash
uv sync --extra path-tracking
```

A path controller is called once per control period. The reference is a
point list plus, where the law needs them, per-point `yaw` and `curvature`
(the `path`, `yaw`, `curvature` outputs of a spline tool such as
`curve-paths.cubic_spline`). Whatever memory the law has comes back in the
result and goes into the next call:

```python
memory = {}
while not done:
    state = [x, y, yaw, v]                      # m, m, rad, m/s
    out = ctx.tool("path-tracking.stanley", state=state, path=path, yaw=yaw,
                   target_speed=5.0, wheelbase=2.9, **memory)
    # {"steer": 0.12, "accel": 0.8, "target_index": 41,
    #  "cross_track_error": -0.31, "heading_error": 0.05}
    memory = {"last_target_index": out["target_index"]}
    apply(out["steer"], out["accel"])
```

| Tool | Needs | Memory to pass back |
| --- | --- | --- |
| `pure_pursuit` | `path` | `target_index` → `last_target_index`, `nearest_index` → `nearest_index` |
| `stanley` | `path`, `yaw` | `target_index` → `last_target_index` |
| `rear_wheel_feedback` | `path`, `yaw`, `curvature` | `target_index` → `last_target_index` |
| `lqr_steer`, `lqr_speed_steer` | `path`, `yaw`, `curvature` | `cross_track_error` → `prev_cross_track_error`, `heading_error` → `prev_heading_error` |
| `mpc_speed_steer` | `path`, `yaw` | `target_index` → `last_target_index`, `accel_sequence` → `prev_accel`, `steer_sequence` → `prev_steer` |
| `move_to_pose`, `dynamic_window` | goal (+ obstacle points) | none (feed the measured state back) |

`simulate` runs one of the five steering controllers in closed loop on the
bicycle model and reports the trajectory and its cross-track error:

```python
out = ctx.tool("path-tracking.simulate", controller="pure_pursuit", path=path,
               initial_state=[0.0, -3.0, 0.0, 0.0], target_speed=10 / 3.6)
# {"trajectory": [[x, y, yaw, v], ...], "time": [...], "reached_goal": True,
#  "max_cross_track_error": 3.0, "rms_cross_track_error": 0.85, "reason": "ok"}
```

## When to use

- A car-like or differential-drive base has a planned 2D path and needs
  steering/speed commands at each control tick.
- `pure_pursuit` is the robust default and needs only points. `stanley`
  tracks tighter when path headings are available; `rear_wheel_feedback` and
  the LQR tools also use curvature and suit smooth spline paths.
- `mpc_speed_steer` when steering, steering-rate, speed and acceleration
  limits must be respected explicitly.
- `move_to_pose` to park a unicycle at a pose with a given final heading;
  `dynamic_window` for reactive goal seeking among obstacle points (lidar
  hits) without a global path.
- `simulate` to compare controllers or validate gains on a path before
  commanding hardware.

## When NOT to use

- Planning the path itself — use a planner bundle (`grid-planning`, …) and a
  curve bundle for `yaw`/`curvature`.
- Manipulator trajectory tracking or anything not planar.
- High-speed driving where tyre slip matters: every law here assumes the
  kinematic (no-slip) bicycle or unicycle.
- `dynamic_window` as a global planner: it is greedy and gets trapped in
  concave obstacles.

## Gotchas

- **Nothing is remembered between calls.** Pass the memory in the table
  above back in. Without `last_target_index` the target may jump to another
  branch where a path crosses itself; without the previous errors the LQR
  derivative terms are wrong. The LQR tools always pick the globally nearest
  path point (as upstream), so they are not suited to self-crossing paths.
- **`dt` must be the real control period** for the LQR tools, MPC and
  `dynamic_window`; they are tuned in discrete time.
- **Upstream defaults differ per controller**: wheelbase 2.9 m for pure
  pursuit / Stanley / rear-wheel, 0.5 m for the LQR tools, 2.5 m for MPC.
  Always pass your vehicle's `wheelbase` and `max_steer`.
- `[x, y]` is the rear axle, except in `pure_pursuit`, which (as upstream)
  treats it as the vehicle centre and measures from half a wheelbase behind.
- `steer` is already clipped to `±max_steer`; `accel` is a proportional
  speed loop except in `lqr_speed_steer` and `mpc_speed_steer`, where it
  comes from the optimiser. With a constant `target_speed` nothing brakes at
  the goal — pass a `speed_profile` (LQR speed, MPC) or stop on your own
  goal test.
- Clean failures: `dynamic_window` returns `found: False` with a zero
  command when every sampled command collides (upstream would return an
  arbitrary colliding one); `mpc_speed_steer` returns `ok: False` and the
  solver status in `reason`; `simulate` returns `reached_goal: False`.
  Malformed arguments (wrong lengths, non-positive `dt`/`wheelbase`, unknown
  controller) raise `ValueError`.
- `mpc_speed_steer` imports cvxpy on first use (about a second) and solves
  up to `max_iterations` QPs per call with CLARABEL (OSQP or SCS if it is
  missing); expect tens of milliseconds per step. It assumes roughly evenly
  spaced path points (`path_step`).
- `move_to_pose` drives backwards when the goal is behind the robot, and
  returns a zero command once `at_goal`.
- `dynamic_window` reports `at_goal` when within `robot_radius` of the goal;
  it does not stop by itself. Its `trajectory` rows are
  `[x, y, yaw, v, omega]`.
- `simulate` keeps each PythonRobotics demo loop: pure pursuit and Stanley
  finish when their target index reaches the last path point (the vehicle is
  then about a look-ahead short of it), the others within `goal_tolerance`
  of `goal` (default: the last path point).
  The LQR rollouts use the demos' speed profiles (`lqr_speed_steer` slows
  over the last 40 points). Controller gains are the defaults; to tune them,
  loop the step tools yourself.
- Differences from upstream: `rear_wheel_feedback` works on the sampled
  path (segment projection) instead of a continuous spline and uses the
  true signed lateral error where upstream feeds the squared distance, so
  it matches upstream only approximately; pure pursuit has no reverse mode.
