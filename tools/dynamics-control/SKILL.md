---
name: dynamics-control
description: Dynamics and optimal-control examples ported from PythonRobotics —
  cart-pole inverted pendulum LQR and linear MPC with a closed-loop simulator,
  quintic 3D trajectories and a quadrotor trajectory-following controller and
  simulator, 6-DoF rocket powered landing by successive convexification, and a
  linear-inverted-pendulum biped walking pattern with footstep modification.
  Stateless and model-based, every model parameter is an argument. Use when a
  task needs a control input, a dynamically feasible trajectory or a quick
  closed-loop simulation for one of these textbook systems.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: control, tags: [control, dynamics, mpc, lqr, trajectory-optimization, cpu]}
gap:
  requires: {}
  tools:
    - dynamics-control.inverted_pendulum_lqr: LQR force and gain for a cart-pole inverted pendulum about the upright.
    - dynamics-control.inverted_pendulum_mpc: Linear MPC force and predicted states for a cart-pole inverted pendulum.
    - dynamics-control.inverted_pendulum_simulate: Closed-loop cart-pole simulation under the LQR or MPC controller.
    - dynamics-control.quintic_trajectory_3d: Quintic polynomial 3D trajectory between two position/velocity/acceleration states.
    - dynamics-control.quadrotor_control_step: Thrust and roll/pitch/yaw torques for a quadrotor tracking a 3D trajectory point.
    - dynamics-control.quadrotor_simulate: Simulate a quadrotor flying quintic segments around a closed 3D waypoint loop.
    - dynamics-control.rocket_landing: Fuel/time-optimal 6-DoF rocket powered-descent trajectory by successive convexification.
    - dynamics-control.bipedal_planner: Biped centre-of-mass trajectory and adjusted footsteps from a linear inverted pendulum walking pattern.
---

# dynamics-control

Dynamics and control demos from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`InvertedPendulum`, `AerialNavigation/drone_3d_trajectory_following`,
`AerialNavigation/rocket_powered_landing`, `Bipedal/bipedal_planner`),
repackaged as stateless typed tools. numpy/scipy, plus cvxpy for the MPC and
rocket tools (imported only when one of them is called) — no GPU, no
weights, no environment variables.

```bash
uv sync --extra dynamics-control
```

Controllers are one step: state in, command out. Apply the command and call
again with the new state:

```python
lqr = ctx.tool("dynamics-control.inverted_pendulum_lqr", state=[0.0, 0.0, 0.3, 0.0])
# {"u": -21.28, "gain": [0.0, -5.05, 70.94, 30.65]}       state = [x, x_dot, theta, theta_dot]
mpc = ctx.tool("dynamics-control.inverted_pendulum_mpc", state=[0.0, 0.0, 0.3, 0.0], horizon=30)
# {"ok": True, "u": -21.20, "inputs": [...30], "predicted": [[x, x_dot, theta, theta_dot], ...31], "reason": "ok"}
run = ctx.tool("dynamics-control.inverted_pendulum_simulate", controller="mpc", sim_time=5.0)
# {"ok": True, "time": [...], "states": [...], "inputs": [...], "final_state": [...], "stabilised": True, "reason": "ok"}

seg = ctx.tool("dynamics-control.quintic_trajectory_3d",
               start_pos=[-5, -5, 5], goal_pos=[5, -5, 5], duration=5.0)
# {"coefficients": [[0.0192, -0.24, 0.8, 0, 0, -5], ...], "time": [...], "positions": [...], ...}
cmd = ctx.tool("dynamics-control.quadrotor_control_step",
               position=p, velocity=v, attitude=[roll, pitch, yaw],
               desired_position=seg["positions"][k], desired_velocity=seg["velocities"][k],
               desired_acceleration=seg["accelerations"][k])
# {"thrust": 1.96, "torques": [roll, pitch, yaw], "desired_attitude": [...], "angular_acceleration": [...]}
flight = ctx.tool("dynamics-control.quadrotor_simulate",
                  waypoints=[[-5, -5, 5], [5, -5, 5], [5, 5, 5], [-5, 5, 5]])
# {"time": [...], "positions": [...], "attitudes": [...], "reference": [...], "final_position": [...], "max_tracking_error": 0.99}
```

Planners return a whole trajectory:

```python
land = ctx.tool("dynamics-control.rocket_landing",
                initial_state=[3.0, 3.5, 1.8, -1.4, -0.5, -0.7, 0.5, 1, 0, 0, 0, 0.0, 0.03, -0.33],
                nodes=30)             # [m, r(3), v(3), q(4), w(3)], x is up
# {"ok": True, "converged": True, "X": [[...14] * 30], "U": [[ux, uy, uz] * 30], "time": [...],
#  "sigma": 3.84, "iterations": 15, "nu_norm": 3e-14, ..., "reason": "ok"}

walk = ctx.tool("dynamics-control.bipedal_planner",
                footsteps=[[0.0, 0.2, 0.0], [0.3, 0.2, 0.0], [0.3, 0.2, 0.2], [0.0, 0.2, 0.2]])
# {"com_trajectory": [[x, y], ...], "time": [...], "final_com_state": [x, x_dot, y, y_dot],
#  "reference_footsteps": [[x, y, heading], ...], "modified_footsteps": [[x, y, heading], ...]}
```

## When to use

- Balancing or analysing a cart-pole: `inverted_pendulum_lqr` for a gain and
  a force, `inverted_pendulum_mpc` when force or angle bounds matter or the
  predicted states are wanted, `inverted_pendulum_simulate` to check a
  choice of weights before using it.
- A smooth point-to-point 3D motion with given boundary velocity and
  acceleration: `quintic_trajectory_3d` (not only for drones).
- A simple quadrotor attitude/thrust command for a trajectory sample
  (`quadrotor_control_step`), or a quick look at how that controller flies a
  waypoint loop (`quadrotor_simulate`).
- A powered-descent guidance trajectory with thrust, gimbal, tilt, rate and
  glide-slope limits and free time of flight: `rocket_landing`.
- A centre-of-mass reference and dynamically consistent foot placements for
  a list of desired steps: `bipedal_planner`.

## When NOT to use

- Flying or balancing real hardware as is: every model is the textbook
  one (linearised cart-pole, torque-to-Euler-rate quadrotor, point-mass
  pendulum biped, normalised rocket). Use the connector's controllers.
- Car-like path tracking (pure pursuit, Stanley, speed/steer MPC) — use
  `path-tracking`. Geometric path planning — `grid-planning`,
  `sampling-planning`. Arm motion — `arm-kinematics`.
- Swing-up or any large-angle pendulum motion: the model is linear about
  the upright.
- Real-time loops with `rocket_landing`: one solve takes seconds.

## Gotchas

- **Failures are clean exits.** `inverted_pendulum_mpc` returns `ok: False`
  when the QP is infeasible (e.g. the state already violates `max_angle`);
  `inverted_pendulum_simulate` stops there and returns what it has.
  `rocket_landing` returns `ok: False` when the first sub-problem cannot be
  solved (start outside the glide-slope cone, impossible limits) and
  `ok: True, converged: False` when iterations run out — then `X`, `U` are
  the last iterate and `nu_norm` tells how far it is from satisfying the
  dynamics. Check `converged`, not just `ok`. Malformed arguments raise
  `ValueError`.
- **Pendulum state is `[x, x_dot, theta, theta_dot]`**, `theta` from the
  upright. The default weights `q_diag=[0, 1, 1, 0]` ignore the cart
  position: the pole is balanced while the cart ends about 1.8 m away.
  Weight `q_diag[0]` to bring it back.
- The pendulum simulator's plant is the controller's own linear model, and
  runs `ceil(sim_time / dt)` steps or one more (float accumulation, as
  upstream: 51 steps for 5 s at 0.1 s).
- `riccati="upstream"` reproduces PythonRobotics' loosely converged LQR
  gain (about 3e-5 relative from the default, converged one).
- **Quadrotor: x/y are open loop by default.** PythonRobotics defines x/y
  gains but tracks horizontally by acceleration feed-forward only, and has
  no attitude damping, so the vehicle oscillates and drifts (about 1 m on
  the demo loop). Set `position_gains`/`velocity_gains` x, y entries and
  `attitude_rate_gains` for feedback. Torques act directly on Euler-angle
  rates; `attitude` is `[roll, pitch, yaw]`, ZYX.
- `formulas="upstream"` keeps two PythonRobotics errors: the desired pitch
  uses `-ay*sin(yaw)` (should be `+`; matters only for `desired_yaw != 0`),
  and the rotation matrix's last entry is `cos(pitch)*cos(yaw)` instead of
  `cos(pitch)*cos(roll)`, which hides the altitude lost when rolling. With
  the corrected matrix the demo loop sags about 0.2 m in z, because the
  thrust law does not compensate for tilt.
- `quadrotor_simulate` flies each segment for `t <= segment_time`, one step
  more than `segment_time / dt`, as upstream; `time` counts actual steps.
- **Rocket frames and units:** inertial x is up, the body x axis is the
  thrust axis, the quaternion is scalar-first, `U` is in the body frame,
  angles are radians. The defaults are PythonRobotics' normalised problem
  (gravity 1, mass 3 → 2.2, thrust 0.3-5); scale your problem likewise or
  the solver's conditioning suffers. `X`/`U` are node-major (`X[k]` is the
  state at node `k`); upstream's arrays are the transpose.
- `rocket_landing` leaves the initial attitude free by default (upstream);
  the quaternion in `initial_state` is then ignored. Pass
  `free_initial_attitude=False` to pin it. The final mass is always free.
- `rocket_landing` cost grows quickly with `nodes`: about 2 s for 15,
  4 s for 30, 10 s for 50 (the upstream default). Fewer nodes give a coarser but still
  constraint-satisfying trajectory.
- **Biped footsteps are relative**: `[stride forward, lateral spacing,
  heading]` per step, sides alternating starting towards +y. Outputs are
  absolute `[x, y, heading]`. `modified_footsteps` are what the pendulum
  actually steps on; they differ from the reference by design.
- `walk_primitive="upstream"` keeps PythonRobotics' doubly rotated terminal
  velocity; it only differs from the default when a heading is non-zero.
- The biped CoM is integrated with explicit Euler (`time_split` sub-steps),
  as upstream, so it drifts slightly from the analytic pendulum the foot
  placement assumes.
