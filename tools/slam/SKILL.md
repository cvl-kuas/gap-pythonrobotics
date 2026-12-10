---
name: slam
description: Localisation-and-mapping building blocks ported from
  PythonRobotics — point-to-point ICP scan matching (2D/3D), EKF SLAM with
  Mahalanobis data association, FastSLAM 1.0 and 2.0 particle filters, and
  batch graph-based SLAM over range-bearing landmark sightings. Every tool is
  one stateless step, the map and belief are passed in and returned. Use
  when a planar robot must estimate its pose and a landmark map from odometry
  plus range-bearing detections, or align two lidar / depth point clouds.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: estimation, tags: [slam, estimation, localization, mapping, icp, cpu]}
gap:
  requires: {}
  tools:
    - slam.icp_matching: Rigid 2D/3D alignment of two point clouds with point-to-point ICP (SVD).
    - slam.transform_points: Apply a rigid transform (R/t or homogeneous matrix) to 2D/3D points.
    - slam.ekf_slam_step: One EKF-SLAM predict/update step with Mahalanobis landmark association.
    - slam.init_particles: Create the initial FastSLAM particle set at a known start pose.
    - slam.fastslam1_step: One FastSLAM 1.0 step with a particle filter over poses, an EKF per landmark, known ids.
    - slam.fastslam2_step: One FastSLAM 2.0 step, FastSLAM 1.0 plus an observation-aware pose proposal.
    - slam.graph_slam: Batch pose-graph SLAM that refines dead-reckoning poses from shared landmark sightings.
---

# slam

SLAM algorithms from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`SLAM/ICPMatching`, `EKFSLAM`, `FastSLAM1`, `FastSLAM2`, `GraphBasedSLAM`),
repackaged as stateless typed tools. Pure numpy/scipy — no GPU, no weights,
no environment variables.

```bash
uv sync --extra slam
```

Scan matching — the transform maps the **current** cloud onto the
**previous** one (`previous ≈ R @ current + t`):

```python
m = ctx.tool("slam.icp_matching",
             previous_points=[[x, y], ...],   # or [[x, y, z], ...], metres
             current_points=[[x, y], ...])
# {"R": [[...]], "t": [...], "transform": [[...]], "error": 0.02,
#  "iterations": 7, "converged": True, "reason": "ok"}
aligned = ctx.tool("slam.transform_points", points=current, transform=m["transform"])
```

Filters are called once per time step and thread their state through the
graph: `u = [v, yaw_rate]`, observations are range-bearing rows taken after
the motion.

```python
s = {"x": [0.0, 0.0, 0.0], "P": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
for u, z in steps:                              # z = [[range, bearing], ...]
    s = ctx.tool("slam.ekf_slam_step", x=s["x"], P=s["P"], u=u, observations=z, dt=0.1)
# s["pose"] = [x, y, yaw], s["landmarks"] = [[x, y], ...]

ps = ctx.tool("slam.init_particles", n_particles=100)["particles"]
for k, (u, z) in enumerate(steps):              # z = [[range, bearing, landmark_id], ...]
    out = ctx.tool("slam.fastslam1_step", particles=ps, u=u, observations=z,
                   dt=0.1, seed=1000 + k)
    ps = out["particles"]                       # out["pose"], out["landmarks"]

g = ctx.tool("slam.graph_slam",
             poses=[[x, y, yaw], ...],          # dead reckoning, one per time step
             observations=[[[range, bearing, landmark_id], ...], ...])
# {"poses": [[x, y, yaw], ...], "iterations": 4, "cost_history": [...],
#  "final_cost": 700.6, "n_edges": 950, "converged": True, "reason": "ok"}
```

## When to use

- `icp_matching`: two overlapping lidar scans or point clouds with a small
  relative motion; gives the relative pose (scan-to-scan odometry) or
  refines a rough alignment.
- `ekf_slam_step`: online SLAM with point landmarks whose identity is
  *unknown* (association is done for you) and a map of up to a few dozen
  landmarks.
- `fastslam1_step` / `fastslam2_step`: online SLAM with *identified*
  landmarks (fiducials, RFID, tracked objects) and strongly non-Gaussian or
  noisy odometry. `fastslam2_step` proposes poses from the
  observations as well as the odometry; whether that beats `fastslam1_step`
  at a given particle count depends on the run and on
  `proposal_covariance` (see Gotchas).
- `graph_slam`: offline smoothing of a whole recorded trajectory from
  identified landmark sightings.

## When NOT to use

- Dense or grid mapping — these tools estimate poses and point landmarks
  only.
- Scans with large unknown rotation or little overlap: ICP is a local
  method and needs a reasonable initial alignment (pre-transform
  `current_points` with `transform_points`).
- 3D / 6-DoF SLAM: only `icp_matching` and `transform_points` handle 3D; the
  filters and `graph_slam` are planar (`[x, y, yaw]`).
- Long trajectories or many landmarks in a real-time loop: `ekf_slam_step`
  is cubic in the state size, the particle set is re-serialised on every
  call, and `graph_slam` builds one edge per pose pair per shared landmark
  with a dense solve.

## Gotchas

- **Transform direction.** `icp_matching` returns current → previous. Invert
  the transform for the opposite direction.
- **Not converged is a clean exit.** `icp_matching` and `graph_slam` return
  `converged: False` and a `reason` (iteration limit, growing residual,
  degenerate or disconnected input) together with the best estimate so far;
  check the flag before using the result. For `icp_matching` the flag only
  says the iteration settled, not that the alignment is right: from a poor
  initial guess (rotations beyond roughly 30 deg between 2D scans) it can
  settle on a wrong match with `converged: True`, and a good match can end
  with "residual increased". Judge the match by `error / n_points` against
  the sensor noise, and restart from other initial headings when it is
  large. Malformed shapes, non-finite
  values and non-positive `dt` raise `ValueError`.
- **Bearings are relative to the robot heading**, in radians, and
  observations belong to the pose *after* applying `u` for `dt`.
- **Observation row shapes differ per tool.** `ekf_slam_step` reads
  `[range, bearing]` (extra columns ignored); the FastSLAM tools need
  exactly `[range, bearing, landmark_id]`; `graph_slam` reads range, bearing
  and the *last* column as id.
- **Landmark ids are list indices** in the FastSLAM tools: use small
  consecutive integers. Unseen landmarks are `null` in `landmarks` and
  `landmark_covs`.
- **Seeds.** The FastSLAM tools are deterministic for a given `seed`. Pass a
  different seed each step (`base + k`); reusing one seed correlates the
  noise across steps, and `seed=None` is not reproducible.
- **Default noise levels are upstream's demo values** and are large
  (FastSLAM: 3 m range std, 20°/s yaw-rate std). Set `motion_noise_std` and
  `observation_noise_std` to your sensors. In `ekf_slam_step` the default
  bearing std is 0.5 rad because upstream reuses its motion covariance for
  observations.
- `ekf_slam_step` predicts the covariance as `G P Gᵀ + Q` by default
  (`covariance_prediction="textbook"`). PythonRobotics itself computes
  `Gᵀ P G + Q`; pass `covariance_prediction="upstream"` to reproduce its
  numbers exactly. In that mode yaw uncertainty never grows the x/y
  uncertainty, so `P` is not a calibrated covariance — use it only for
  comparison with upstream.
  Measured over 100 seeded 300-step runs (four landmarks, arc trajectory):
  with noise levels matched to the simulation the textbook form has the
  lower position RMSE (0.20 m against 0.28 m; 0.41 m against 0.65 m when
  landmarks are only seen within 12 m); with upstream's own, much larger
  default noise levels the two are level (0.335 m against 0.331 m).
- `icp_matching` deliberately differs from upstream in two places: the
  per-iteration transforms are composed in the order that actually aligns
  the clouds (upstream's returned translation is off whenever more than one
  iteration rotates), and reflections are rejected.
- The FastSLAM tools copy particles when resampling (upstream aliases them)
  and average yaw on the circle. `fastslam2_step` moves each pose to the
  proposal mean, as upstream does, rather than sampling from the proposal.
- **FastSLAM 2.0's default proposal is upstream's, and it fades out.** Each
  particle's `pose_cov` is carried from step to step and only ever shrinks,
  so after a few steps the proposal stops moving the poses and 2.0 behaves
  like 1.0. Pass `proposal_covariance="motion"` for the textbook proposal
  (restart from the motion noise every step, sample the pose from the
  proposal); over the tests' five 200-step runs it cut the mean position
  RMSE from 1.02 m to 0.51 m (0.57 m to 0.35 m on the first run; the gain
  varies from run to run, and upstream's proposal won one of the five).
- `graph_slam` holds the first pose exactly by default (`anchor="fixed"`,
  not upstream). Upstream only anchors it softly: the unit prior barely
  holds the graph, which can turn about the first pose by tens of degrees
  and end worse than dead reckoning. Pass `anchor="soft"` only to
  reproduce upstream's numbers. Every pose must be linked to
  it through shared landmarks, otherwise the result is
  `converged: False`. Poses are not otherwise tied to odometry, so the
  dead-reckoning input is only the initial guess.
