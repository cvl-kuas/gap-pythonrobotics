---
name: path-tracking
description: Path-following controllers for a kinematic bicycle or unicycle,
  ported from PythonRobotics — pure pursuit, Stanley, rear-wheel feedback, LQR
  steering, LQR speed+steering, linearised MPC, C/GMRES nonlinear MPC to a
  reference state, a move-to-pose regulator and a Dynamic Window Approach
  local planner. Each tool is one stateless control step (state + reference
  + controller memory in, steer/accel or v/omega + new memory out), plus
  closed-loop rollouts for checking a controller. Use when a wheeled robot
  must follow a 2D path or reach a pose.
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
    - path-tracking.cgmres_nmpc: C/GMRES nonlinear MPC step driving a two-wheeled vehicle to a reference state.
    - path-tracking.cgmres_simulate: Closed-loop rollout of the C/GMRES nonlinear MPC on the two-wheeled model.
---

# path-tracking

Tracking controllers from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathTracking/pure_pursuit`, `stanley_control`,
`rear_wheel_feedback_control`, `lqr_steer_control`,
`lqr_speed_steer_control`, `move_to_pose`,
`model_predictive_speed_and_steer_control`, `cgmres_nmpc` and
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
| `cgmres_nmpc` | `reference` state, `time` | `solution` → `solution` (`None` on the first call) |

`simulate` runs one of the five steering controllers in closed loop on the
bicycle model and reports the trajectory and its cross-track error:

```python
out = ctx.tool("path-tracking.simulate", controller="pure_pursuit", path=path,
               initial_state=[0.0, -3.0, 0.0, 0.0], target_speed=10 / 3.6)
# {"trajectory": [[x, y, yaw, v], ...], "time": [...], "reached_goal": True,
#  "max_cross_track_error": 3.0, "rms_cross_track_error": 0.85, "reason": "ok"}
```

`cgmres_nmpc` has no path: it drives the model
`yaw' = v / wheelbase * sin(steer)`, `v' = accel` to a reference state
`[x, y, yaw, v]` (default: the origin, at rest) with a nonlinear MPC whose
whole memory is the `solution` matrix:

```python
solution, t = None, 0.0
while not done:
    t += 0.01
    out = ctx.tool("path-tracking.cgmres_nmpc", state=[x, y, yaw, v], time=t,
                   solution=solution, reference=[0.0, 0.0, 0.0, 0.0], dt=0.01)
    # {"ok": True, "accel": 0.98, "steer": 0.785, "solution": [[...6] x 10],
    #  "f_norm": 1e-05, "iterations": 53, "converged": True, "horizon_dt": 0.0015,
    #  "predicted": [[x, y, yaw, v] x 11], "recovery": "cold_start", "reason": "ok"}
    if not out["ok"]:
        break                                   # no solution at this state: stop
    solution = out["solution"]
    apply(out["accel"], out["steer"])

out = ctx.tool("path-tracking.cgmres_simulate", initial_state=[-4.5, -2.5, 0.785, -1.0])
# {"ok", "reached", "steps", "final_state", "final_solution", "recoveries",
#  "escapes", "restarts", "trajectory", "time", "commands", "f_norm",
#  "max_f_norm", "position_error", "reason"}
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
- `cgmres_nmpc` to regulate a small car to a state (position, heading and
  speed together) at a 100 Hz rate without a QP solver: one update is a few
  dozen model rollouts. Check with `cgmres_simulate` where it parks from
  your start (see Gotchas).
- `simulate` to compare controllers or validate gains on a path before
  commanding hardware.

## When NOT to use

- Planning the path itself — use a planner bundle (`grid-planning`, …) and a
  curve bundle for `yaw`/`curvature`.
- Manipulator trajectory tracking or anything not planar.
- High-speed driving where tyre slip matters: every law here assumes the
  kinematic (no-slip) bicycle or unicycle.
- `cgmres_nmpc` for following a path, around obstacles, for parking to
  better than a few decimetres, or from hundreds of metres away: it only
  knows a terminal state and trades the last of the error against input
  effort (see Gotchas). Use `mpc_speed_steer` or `move_to_pose` there.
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
- `cgmres_nmpc` **must be called every `dt`** (default 0.01 s) with the
  `solution` of the previous call and the measured state. By default the
  command is the first stage of a solution of the optimality condition at
  that state (`f_norm <= residual_limit`, 0.1), clipped to the limits, and
  `solution` is that solution predicted `dt` ahead: `[accel, steer]` is
  therefore not `solution[0][:2]`. `time` is the time since the first call
  and only sets the horizon, which grows from zero; pass `time_rate` if that
  clock does not run in real time.
- `cgmres_nmpc` safeguards (default `gmres_update="exact"`): the first call
  solves the optimality condition instead of guessing (`recovery:
  "cold_start"`); an update never removes more than 90 % of a dummy input or
  multiplier; a solution whose optimality error at the measured state exceeds
  `residual_limit` is corrected by Newton (`"newton"`), then by a descent on
  the cost (`"descent"`), then from a cold start, before it is predicted on.
  Measured on upstream's demo start: `dt` 0.002–0.05 s, `horizon` 3–40,
  `horizon_time` 0.5–8 s, `zeta` 10–200 and `time_scale` 0.5–20 all run to
  the end with `max_f_norm <= 0.1` and every command inside the limits
  (before: divergence at `dt >= 0.02`, `horizon = 40`, `horizon_time = 8`,
  `zeta = 200`, `time_scale >= 10`); with `horizon <= 5` or
  `horizon_time = 0.5` it parks 0.10–0.34 m off. Over 288 starts 1–10 m from the
  reference (4 bearings x 6 headings x speeds 0, ±1 m/s, 30 s each) none
  fails (before: 88 diverged).
- `cgmres_nmpc` **parks beside the reference, not on it.** The cost is
  upstream's `0.5 |x_N - ref|^2 + 0.5 ∫(accel² + steer²)`: once the vehicle
  stands with the reference abeam, removing the rest costs more input than
  it is worth, and `ok` stays `True`. Of those 288 starts 166 end within
  0.1 m, 236 within 0.25 m, 274 within 0.5 m, 286 within 1 m (speed
  below 1 mm/s); from 20 m it parks 0.16–0.28 m off. `terminal_weight=10`
  gives 266 / 278 / 282 / 284 at 7 times as many corrections. What is left
  beyond 0.5 m are starts 1 m from the reference (they end 0.6–1 m off) and,
  with weight 1, the two at rest 3 m abeam. Check `position_error`, not
  only `ok`.
- `cgmres_nmpc` at rest with the reference exactly abeam satisfies the
  optimality condition with zero inputs (steering does nothing at
  standstill). A parked vehicle is therefore compared with go-and-stop
  manoeuvres and set in motion when one is cheaper (`recovery: "escape"`);
  that works from `[0, 5, 0, 0]` and `[0, 10, 0, 0]` but no probed manoeuvre
  is cheaper from `[0, 3, 0, 0]` or `[0, 1, 0, 0]`, which never move
  (upstream's controller does not either).
  Parked on the reference this probe costs 32 extra rollouts per call.
- `cgmres_nmpc` returns `ok: False` (zero command, `reason`) only when no
  solution of the optimality condition is found: measured from 1 km away
  after 2.8 s and from 10 km after 0.15 s (the inputs saturate so deeply
  that the dummy inputs vanish), or for a non-finite problem (a speed of
  1e150). From 100 m it was still running without failure after 30 s.
- `cgmres_nmpc` limits (`max_accel`, `max_steer`) are equality constraints
  with dummy inputs, exact only when `f_norm` is 0; the returned command is
  clipped to them (the clip is bounded by `sqrt(max² + f_norm) - max`).
  `steer` is the
  model's input in `yaw' = v / wheelbase * sin(steer)`, not a bicycle `tan`
  steering angle.
- `cgmres_nmpc` upstream modes: `steer_gradient="upstream"` keeps
  `cos(steer)**2` where the derivative of `sin(steer)` is `cos(steer)`;
  `gmres_update="upstream"` is PythonRobotics' whole solver — its start
  (inputs and dummies 1, multipliers 0), its GMRES update (one Krylov column
  too few, the previous iteration's coefficients; the optimality error stalls
  at 0.07) and no safeguards: the command is `solution[0][:2]`, unclipped
  (1.96 m/s² in the demo), and a solution leaving `±1e3` is `ok: False`.
  With both set and `cgmres_simulate(time_scale=10)` (upstream's demo runs
  the controller clock ten times faster than its 0.01 s plant step) the port
  reproduces PythonRobotics, including its blow-up from
  `[5, -5, 3, 0.5]` at step 15, where the default now parks 0.17 m off.
- `cgmres_simulate` always runs `steps` steps (no early stop, as upstream)
  and keeps every `record_every`-th row (`max_f_norm` covers all of them);
  `reached` only judges the final state. The terminal yaw error is not
  wrapped: give `reference` yaw on the same turn as the state's.
