---
name: localization
description: Planar robot state-estimation filters ported from PythonRobotics —
  extended, unscented, cubature and ensemble Kalman filters, a particle filter
  and a 2D histogram filter, each as one stateless predict/update step. State
  is [x, y, yaw, v] driven by a unicycle model with control [v, yaw_rate];
  observations are a GPS-like [x, y] fix or ranges to known landmarks. Use
  when a mobile base must fuse odometry with position or landmark
  measurements to track where it is.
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
---

# localization

Localization filters from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`Localization/extended_kalman_filter`, `unscented_kalman_filter`,
`cubature_kalman_filter`, `ensemble_kalman_filter`, `particle_filter`,
`histogram_filter`), repackaged as stateless typed tools. Pure numpy/scipy —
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
- `motion_model` alone for dead reckoning, or to simulate the model the
  filters assume.

## When NOT to use

- The map/landmark positions are unknown — that is SLAM, not localization.
- 3D or full 6-DoF pose estimation, IMU pre-integration, or anything that is
  not a planar unicycle with state `[x, y, yaw, v]`: the models are fixed.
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
