---
name: localization
description: Planar robot state-estimation filters ported from PythonRobotics —
  extended, unscented, cubature and ensemble Kalman filters, a particle filter
  and a 2D histogram filter, an EKF that also estimates an odometry speed
  scale factor, and a GPS/IMU fusion EKF with accelerometer and gyro bias
  states, each as one stateless predict/update step. State is [x, y, yaw, v]
  driven by a unicycle model with control [v, yaw_rate] (or position,
  velocity, yaw and biases driven by IMU samples); observations are a
  GPS-like [x, y] fix or ranges to known landmarks. Use when a mobile base
  must fuse odometry or an IMU with position or landmark measurements to
  track where it is.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: estimation, tags: [estimation, localization, kalman-filter, particle-filter, cpu]}
gap:
  requires: {}
  tools:
    - localization.motion_model: Predict a planar unicycle state [x, y, yaw, v] one time step ahead (dead reckoning).
    - localization.ekf_step: One extended-Kalman-filter step for a unicycle robot with a GPS-like [x, y] fix.
    - localization.ukf_step: One unscented-Kalman-filter step for a unicycle robot with a GPS-like [x, y] fix.
    - localization.ckf_step: One cubature-Kalman-filter step for a unicycle robot with a GPS-like [x, y] fix.
    - localization.enkf_step: One ensemble-Kalman-filter step from range/bearing observations of known landmarks.
    - localization.particle_filter_step: One particle-filter step from range observations of known landmarks.
    - localization.histogram_filter_init: Create a uniform 2D grid belief for localization.histogram_filter_step.
    - localization.histogram_filter_step: "One 2D histogram-filter step: shift/blur a grid belief, then apply landmark ranges."
    - localization.ekf_velocity_correction_step: One EKF step that also estimates a speed scale factor, from odometry and a GPS-like [x, y] fix.
    - localization.gps_imu_fusion_init: Build the initial state and covariance for localization.gps_imu_fusion_step.
    - localization.gps_imu_fusion_step: "One GPS/IMU fusion EKF step: predict with a planar IMU sample, optionally correct with a GPS position."
---

# localization

Localization filters from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`Localization/extended_kalman_filter`, `unscented_kalman_filter`,
`cubature_kalman_filter`, `ensemble_kalman_filter`, `particle_filter`,
`histogram_filter`, `extended_kalman_filter/ekf_with_velocity_correction`,
`gps_imu_fusion`), repackaged as stateless typed tools. Pure numpy/scipy —
no GPU, no weights, no environment variables.

```bash
uv sync --extra localization
```

Every tool is **one filter step**: the previous belief goes in, the new
belief comes out, and the graph carries it to the next step.

```python
# Gaussian filters (ekf_step / ukf_step / ckf_step share this shape)
out = ctx.tool(
    "localization.ekf_step",
    x=[0.0, 0.0, 0.0, 0.0],             # [x, y, yaw, v]  (m, m, rad, m/s)
    P=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    u=[1.0, 0.1],                       # [v, yaw_rate]   (m/s, rad/s)
    z=[0.12, -0.05],                    # GPS-like [x, y]; None = predict only
    dt=0.1,
)
# {"x": [...4], "P": [[...4] x 4]}

# Particle filter: ranges to known landmarks
out = ctx.tool(
    "localization.particle_filter_step",
    particles=particles, weights=weights,       # [[x, y, yaw, v], ...], [w, ...] or None
    u=[1.0, 0.1],
    observations=[[9.8, 10.0, 0.0], ...],       # [range, lm_x, lm_y]
    dt=0.1, seed=step,
)
# {"x", "P", "particles", "weights", "n_eff", "resampled"}

# Histogram filter: position on a grid, heading known
g = ctx.tool("localization.histogram_filter_init", bounds=[-15, -5, 15, 25], resolution=0.5)
out = ctx.tool(
    "localization.histogram_filter_step",
    belief=g["belief"], bounds=g["bounds"], resolution=g["resolution"],
    residual=g["residual"], u=[1.0, 0.1], yaw=0.0,
    observations=[[9.8, 10.0, 0.0]], dt=0.1,
)
# {"belief", "residual", "x_est", "x_mean", "p_max", "reset"}
```

`localization.enkf_step` takes `ensemble=[[x, y, yaw, v], ...]` and
`observations=[[range, bearing, lm_x, lm_y], ...]` (bearing relative to the
robot heading) and returns `{"x", "P", "ensemble"}`.

`localization.ekf_velocity_correction_step` is `ekf_step` with a fifth
state, the factor `s` between the commanded and the true speed, and
`gps_imu_fusion_step` replaces odometry by a body-frame IMU sample:

```python
out = ctx.tool(
    "localization.ekf_velocity_correction_step",
    x=[0.0, 0.0, 0.0, 0.0, 1.0],        # [x, y, yaw, v, s]; start s at 1
    P=np.eye(5).tolist(), u=[1.0, 0.1], z=[0.09, 0.0], dt=0.1,
)
# {"x": [...5], "P": [[...5] x 5]}

b = ctx.tool("localization.gps_imu_fusion_init", position=[0.0, 0.0],
             velocity=[2.0, 2.0], yaw=0.785)             # estimate_bias=False: 5 states
b = ctx.tool(
    "localization.gps_imu_fusion_step",
    x=b["x"], P=b["P"],                 # [x, y, vx, vy, yaw, bias_ax, bias_ay, bias_gyro]
    imu=[0.02, -0.28, -0.1],            # body [ax, ay, yaw_rate], gravity removed
    gps=None,                           # [x, y] on the samples where a fix arrived
    dt=0.05,
)
# {"x": [...8], "P": [[...8] x 8]}
```

## When to use

- A wheeled base has odometry (`v`, `yaw_rate`) plus an absolute position
  fix (GPS, mocap, a fiducial pose): `ekf_step` is the default; `ukf_step`
  or `ckf_step` when the motion is strongly nonlinear over one step (they
  need no Jacobian; `ckf_step` has no tuning parameters).
- The robot measures ranges (and bearings) to beacons at known positions:
  `particle_filter_step` (ranges only, handles multi-modal beliefs) or
  `enkf_step` (range + bearing, few members).
- The start position is unknown but the heading is known (compass):
  `histogram_filter_init` + `histogram_filter_step` for global localization
  on a grid.
- Odometry speed is off by an unknown constant factor (wheel radius, tyre
  pressure, encoder gain) and position fixes are available:
  `ekf_velocity_correction_step` estimates the factor along with the pose.
- A planar IMU (two accelerometer axes and a yaw gyro) at a high rate plus
  GPS position at a low rate, including GPS outages:
  `gps_imu_fusion_init` + `gps_imu_fusion_step`; keep the bias states unless
  the IMU is known to be bias-free.
- `motion_model` alone for dead reckoning, or to simulate the model the
  filters assume.

## When NOT to use

- The map/landmark positions are unknown — that is SLAM, not localization.
- 3D or full 6-DoF pose estimation, IMU pre-integration, roll/pitch or
  gravity compensation, or anything that is not one of the fixed planar
  models here (unicycle `[x, y, yaw, v]`, or the planar IMU model).
- Object or arm state estimation — use the perception or connector tools.

## Gotchas

- **Stateless.** Nothing is remembered between calls. Feed `x`/`P`,
  `ensemble`, `particles`/`weights` or `belief`/`residual` from one step
  into the next.
- **Predict-only is a normal call.** `z=None` (Gaussian filters) or
  `observations=None`/`[]` (the others) skips the correction.
- **Seeds.** `enkf_step` and `particle_filter_step` draw from
  `numpy.random.default_rng(seed)`. The same seed on every step reuses the
  same noise; pass the step index (or leave `None` for fresh entropy).
- **`Q` is per step, not per second**, as upstream: it is added once per
  call whatever `dt` is. Defaults are upstream's
  (`Q = diag([0.1, 0.1, deg2rad(1), 1])**2`, `R = diag([1, 1])**2`).
- The velocity state is overwritten by the commanded `v` on every
  prediction, and yaw is never wrapped to `[-pi, pi]` (both as upstream).
  Wrap it yourself before comparing headings.
- `ekf_step(jacobian="exact")` is the default: the Jacobian has no velocity
  column, because the predicted state does not depend on the previous
  velocity estimate. PythonRobotics differentiates as if the velocity were
  carried over; `jacobian="upstream"` reproduces its numbers. When the
  GPS noise matches `R` (1 m with the defaults) the exact form had the lower
  position RMSE in every one of 60 seeded 500-step runs (0.47 m against
  0.59 m). The upstream form reports a larger `P`, so it trusts the GPS
  more: with a GPS better than `R` says it can come out ahead (0.26 m
  against 0.32 m at 0.25 m GPS noise over 20 runs). Set `R` to the real
  sensor noise rather than choosing the Jacobian for that effect.
- `ukf_step` / `ckf_step` take a matrix square root of `P`; a `P` that is
  not positive semi-definite raises `ValueError`.
- `ckf_step` uses upstream's cubature rule on this bundle's unicycle/GPS
  model, not upstream's 5-state CTRV model with a 4-vector measurement, and
  propagates each cubature point once (upstream's in-place motion function
  propagates them twice for the covariance).
- Observation row shapes differ: `enkf_step` wants
  `[range, bearing, lm_x, lm_y]`, the particle and histogram filters
  `[range, lm_x, lm_y]`. Landmark association is assumed known.
- `enkf_step` returns the full 4x4 ensemble covariance (upstream's 3x3 is
  built from an accidental broadcast) and needs at least 2 members.
- `particle_filter_step` reports `x`/`P` *before* re-sampling (as upstream);
  `resample_threshold` is a fraction of the particle count (upstream:
  `NP / 2`). Weights are updated in log space, so an outlier range cannot
  turn every weight into NaN.
- `histogram_filter_step`: `motion_std` is in **cells**, not metres, and is
  applied on every step, so the belief diffuses even when standing still.
  The belief only shifts by whole cells — keep passing `residual` back or
  slow motion is lost. Cell `(ix, iy)` is at
  `(min_x + ix * resolution, min_y + iy * resolution)`. If the observations
  underflow the whole belief to zero it is reset to uniform and `reset` is
  `True`. A 60x60 belief is 3600 floats in every trace.
- `ekf_velocity_correction_step` needs the 5-state `[x, y, yaw, v, s]` and a
  5x5 `P`/`Q`; its default `R` is `diag([0.1, 0.1])**2` and `Q`
  `diag([0.1, 0.1, deg2rad(1), 0.4, 0.1])**2`, not `ekf_step`'s. The scale
  factor is only observable while the robot moves, and its estimate is noisy
  (averaging it over a few seconds helps) because `Q` lets it random-walk by
  0.1 per step; lower `Q[4][4]` for a constant factor.
- `ekf_velocity_correction_step(jacobian="exact")` is the default and is
  **not** upstream's Jacobian. Upstream differentiates a model that carries
  the velocity state over, although the motion model overwrites it with
  `u`; the scale estimate is then biased as soon as the fixes are noisy
  (about 1.14 instead of 0.9 with 0.1 m fix noise). `jacobian="upstream"`
  reproduces PythonRobotics.
- `gps_imu_fusion_step` is a full-state EKF, not an error-state filter. The
  state length selects the filter: 8 numbers with biases, 5 without. `imu`
  is `[ax, ay, yaw_rate]` in the **body** frame with gravity already removed
  and the sensor level; position and velocity are in the world frame; yaw is
  wrapped to `[-pi, pi)` (unlike the unicycle filters).
- `gps_imu_fusion_step`: the initial heading and velocity must be roughly
  known (`gps_imu_fusion_init` defaults to 5 deg / 0.2 m/s 1-sigma); with a
  wrong heading the filter diverges rather than recovers. `imu_noise_std` is
  per sample, `bias_random_walk_std` per sqrt(second), `gps_noise_std` per
  axis in metres. GPS and IMU are assumed time-aligned and co-located; the
  fix applies at the end of the predicted `dt`. Biases become observable
  only through GPS fixes while the vehicle turns or accelerates.
