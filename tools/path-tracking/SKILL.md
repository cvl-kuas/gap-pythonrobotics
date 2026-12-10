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
- `lqr_steer` / `lqr_speed_steer` saturate the feedback steering angle at
  `max_steer` by default. PythonRobotics first wraps it to `[-pi, pi)`, so
  from several metres off the path (beyond about 5.4 m at 10 km/h on a
  straight path with a 2.5 m wheelbase) the command flips sign and the vehicle drives away;
  `feedback="upstream"` (`lqr_feedback="upstream"` in `simulate`) keeps
  that. Both agree while the unclipped feedback stays inside `+-pi`.
- `cgmres_nmpc` to regulate a small car to a state (position, heading and
  speed together) without a QP solver: it arrives within 2 cm and 0.01 rad
  from every start tried up to 100 m away, reversing and shuffling sideways
  where it has to. Check your start and timing with `cgmres_simulate` (see
  Gotchas for the cost per update).
- `simulate` to compare controllers or validate gains on a path before
  commanding hardware.

## When NOT to use

- Planning the path itself — use a planner bundle (`grid-planning`, …) and a
  curve bundle for `yaw`/`curvature`.
- Manipulator trajectory tracking or anything not planar.
- High-speed driving where tyre slip matters: every law here assumes the
  kinematic (no-slip) bicycle or unicycle.
- `cgmres_nmpc` for following a path, around obstacles, from hundreds of
  metres away, or where a speed limit matters: it only knows a target state
  and input limits (see Gotchas). Use `mpc_speed_steer` or `move_to_pose`
  there.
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
  Measured on upstream's demo start with the default cost: `dt` 0.002–0.05 s,
  `horizon` 3–40, `horizon_time` 0.5–8 s, `zeta` 10–200, `time_scale`
  0.5–20, `max_iterations` 5–20 and wheel bases to 1 m all run to the end
  with `max_f_norm <= 0.1`, every command inside the limits, and end within
  0.03 m of the reference (`horizon = 3`: 0.083 m).
- `cgmres_nmpc` **cost** (`cost="arrival"`, the default). Upstream's cost,
  `0.5 |x_N - ref|^2 + 0.5 ∫(accel² + steer²)`, makes the vehicle park beside
  the reference, and that is the optimum of that problem, not a solver fault
  (checked with scipy on the same discretised problem: at rest with the
  reference 1 m abeam the global optimum is to stay; with the terminal
  weight at 10 it still is at 0.5 m, at 100 at 0.05 m). A car cannot move
  sideways: the cheapest inputs that remove a lateral offset `e` in one
  horizon cost `2.72 e^(2/3)` and a heading error `th` costs `0.73 th`
  (measured), which no quadratic weight outbids for small errors; and since
  waiting costs nothing, a plan may start with zero inputs for ever.
  `"arrival"` charges, at the end of the horizon and (weighted
  `1 / horizon_time`) along it, upstream's quadratic plus
  `k |lateral offset|^(2/3) + k' |heading error|` at twice those costs to go
  (quadratic below 0.05 m / 0.05 rad; lateral = across the reference
  heading). `cost="upstream"` restores PythonRobotics' cost.

  288 starts 1–10 m from the reference (4 bearings x 6 headings x speeds 0,
  ±1 m/s), 3000 steps of 0.01 s each, final distance to the reference:

  | | within 0.1 m at < 0.05 m/s | <= 0.25 m | <= 0.5 m | <= 1 m | > 1 m | median / max [m] | max heading error [rad] | corrected steps |
  |---|---|---|---|---|---|---|---|---|
  | before (upstream's cost) | 166 | 236 | 274 | 286 | 2 | 0.091 / 3.0 | 0.277 | 0.6 % |
  | `cost="upstream"` now | 168 | 238 | 276 | 288 | 0 | 0.086 / 1.0 | 0.277 | 0.6 % |
  | `cost="arrival"` (default) | 288 | 288 | 288 | 288 | 0 | 0.005 / 0.015 | 0.004 | 5.5 % |

  No failure, no command outside the limits (`max |accel|` 1.0, `max |steer|`
  0.785), `max_f_norm` 0.1 and no start ending further away than it began in
  any row. With the default the vehicle is within 0.1 m for good after 6.8 s
  (median; 10.0 s for 90 %); at rest with the reference 0.3, 1, 2 and 3 m
  exactly abeam it ends 0.011, 0.008, 0.008 and 0.008 m off (before: it never
  moved), upstream's demo start 0.001 m, starts 20 m and two of three 100 m
  away below 0.001 m. Not solved: from `[100, 100, 2, 1]` the run fails
  cleanly after 15 s, 17 m out at 12.5 m/s (there is no speed limit, and no
  solution of the optimality condition was found); `horizon = 3` ends 0.083 m
  off; the residual 0.5–1.5 cm is the quadratic core of the lateral term.
- `cgmres_nmpc` **cost per update** (one core, Python, 9 starts x 2500
  steps): mean 1.7 ms with the default cost against 1.0 ms before and 0.7 ms
  with `cost="upstream"`; median 0.35 ms, but 8 % of the updates need a
  correction (90th percentile 5 ms, 99th 19 ms, worst 200 ms), mostly while
  the vehicle turns onto the reference line with saturated inputs, where the
  prediction of the continuation method is poor. Those updates exceed a
  10 ms control period in this implementation; `horizon = 40` costs about
  60 ms per update.
- `cgmres_nmpc` plan search: at rest with the reference exactly abeam the
  optimality condition holds with zero inputs (steering does nothing at
  standstill). Every 0.5 s of controller time a vehicle that stands (speed
  error and first acceleration below 0.02) has its plan compared with the
  minima a descent reaches from six go-and-stop manoeuvres and takes the
  cheapest (`recovery: "escape"`). A vehicle parked on the reference pays
  for this search (six descents, tens of ms) twice a second. With
  `cost="upstream"` the search sets `[0, 3, 0, 0]` in motion (it then parks
  0.24 m off) and leaves `[0, 1, 0, 0]` where it is, which is that cost's
  optimum; upstream's own controller moves from neither.
- `cgmres_nmpc` returns `ok: False` (zero command, `reason`) only when no
  solution of the optimality condition is found: measured from 1 km away
  after 1.8 s and from 10 km after 0.14 s (the inputs saturate so deeply
  that the dummy inputs vanish), from `[100, 100, 2, 1]` after 15 s, or for
  a non-finite problem (a speed of 1e150).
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
  (1.96 m/s² in the demo), and a solution leaving `±1e3` is `ok: False`; it
  always has upstream's cost (`cost` is ignored).
  With both set and `cgmres_simulate(time_scale=10)` (upstream's demo runs
  the controller clock ten times faster than its 0.01 s plant step) the port
  reproduces PythonRobotics, including its blow-up from
  `[5, -5, 3, 0.5]` at step 15, from where the default arrives (0.006 m off
  after 15 s), and its parking 0.32 m beside the reference from
  `[1, 0, 0.785, 0]`, where `cost="upstream"` with the default solver parks
  0.26 m off and the default 0.007 m.
- `cgmres_simulate` always runs `steps` steps (no early stop, as upstream)
  and keeps every `record_every`-th row (`max_f_norm` covers all of them);
  `reached` only judges the final state. The terminal yaw error is not
  wrapped: give `reference` yaw on the same turn as the state's.
