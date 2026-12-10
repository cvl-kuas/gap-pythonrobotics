---
name: sampling-planning
description: Sampling-based 2D planners ported from PythonRobotics — RRT (uniform
  or Sobol samples), RRT*, informed RRT*, BIT*, PRM and shortcut smoothing
  for point/disc robots; Dubins and Reeds-Shepp RRT/RRT* for car-like robots
  with a turning radius; LQR steering and LQR-RRT*; closed-loop RRT* that
  returns a pure-pursuit-simulated car trajectory. Obstacles are circles
  (PRM takes points) in continuous space, no grid; paths are start→goal
  [x, y] waypoints in metres, checked collision-free. Use when a mobile base
  or car needs a path or pose-to-pose manoeuvre through open space with
  round obstacles, or to shorten an existing polyline.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: planning, tags: [planning, navigation, path-planning, sampling, rrt, cpu]}
gap:
  requires: {}
  tools:
    - sampling-planning.rrt: 2D path around circular obstacles with a rapidly-exploring random tree (RRT).
    - sampling-planning.rrt_star: Shorter 2D path around circular obstacles with RRT* (rewiring tree).
    - sampling-planning.informed_rrt_star: Near-optimal 2D path with informed RRT* (ellipse-focused sampling).
    - sampling-planning.prm: 2D path around obstacle points with a probabilistic road map (PRM) and Dijkstra.
    - sampling-planning.smooth_path: Shorten a 2D polyline by random collision-free shortcuts around circular obstacles.
    - sampling-planning.rrt_dubins: Forward-only curvature-bounded path between two poses around circles (RRT with Dubins steering).
    - sampling-planning.rrt_star_dubins: Shorter forward-only curvature-bounded path between two poses around circles (RRT* with Dubins steering).
    - sampling-planning.rrt_star_reeds_shepp: Curvature-bounded path with reversing between two poses around circles (RRT* with Reeds-Shepp steering).
    - sampling-planning.lqr_planner: Obstacle-free LQR steering roll-out from one 2D point to another.
    - sampling-planning.lqr_rrt_star: 2D path around circular obstacles with RRT* using LQR roll-outs as edges.
    - sampling-planning.batch_informed_rrt_star: 2D path around circular obstacles with Batch Informed Trees (BIT*).
    - sampling-planning.closed_loop_rrt_star: Drivable car trajectory between two poses around circles (Reeds-Shepp RRT* checked by pure-pursuit simulation).
---

# sampling-planning

Sampling-based planners from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathPlanning/RRT`, `RRTStar`, `InformedRRTStar`, `ProbabilisticRoadMap`,
`RRTDubins`, `RRTStarDubins`, `RRTStarReedsShepp`, `LQRPlanner`,
`LQRRRTStar`, `BatchInformedRRTStar`, `ClosedLoopRRTStar`), repackaged as
stateless typed tools. Pure numpy/scipy — no GPU, no weights,
no environment variables.

```bash
uv sync --extra sampling-planning
```

The point-robot planners (`rrt`, `rrt_star`, `informed_rrt_star`,
`batch_informed_rrt_star`, `lqr_rrt_star`, `prm`) share one result shape;
the tree planners among them share one call shape:

```python
out = ctx.tool(
    "sampling-planning.rrt_star",
    start=[0.0, 0.0], goal=[6.0, 10.0],
    obstacles=[[5, 5, 1], [3, 6, 2], ...],   # circles [x, y, radius], metres
    bounds=[-2, -2, 15, 15],                 # [min_x, min_y, max_x, max_y]
    expand_dis=1.0, robot_radius=0.8,
    seed=0,                                  # fixed seed → same path every call
    smooth=True,                             # shortcut the raw tree path
)
# {"found": True, "path": [[0.0, 0.0], ..., [6.0, 10.0]], "length": 22.3,
#  "iterations": 236, "reason": "ok"}

out = ctx.tool("sampling-planning.prm", start=[10, 10], goal=[50, 50],
               obstacles=[[x, y], ...],      # points, metres
               robot_radius=5.0, seed=0)

out = ctx.tool("sampling-planning.smooth_path", path=[[x, y], ...],
               obstacles=[[x, y, radius], ...], robot_radius=0.3, seed=0)
# {"path": [...], "length": 12.4, "original_length": 17.9, "collision_free": True}
```

The car-like planners take poses `[x, y, yaw]` and also return headings:

```python
out = ctx.tool(
    "sampling-planning.rrt_star_dubins",           # or rrt_dubins
    start=[0.0, 0.0, 0.0], goal=[10.0, 10.0, 0.0], # [x, y, yaw] m, m, rad
    obstacles=[[5, 5, 1], [3, 6, 2], ...], bounds=[-2, -2, 15, 15],
    curvature=1.0,                                 # 1 / turning radius [1/m]
    max_iter=200, seed=0,
)
# {"found": True, "path": [[0.0, 0.0], ..., [10.0, 10.0]], "yaw": [0.0, ...],
#  "length": 21.6, "iterations": 200, "reason": "ok"}

out = ctx.tool("sampling-planning.rrt_star_reeds_shepp", start=[0, 0, 0],
               goal=[6, 7, 1.5708], obstacles=[...], bounds=[-2, -2, 15, 15], seed=0)
# ... plus "directions": [1, 1, ..., -1, ...]   (1 forward, -1 reversing)

out = ctx.tool("sampling-planning.closed_loop_rrt_star", start=[0, 0, 0],
               goal=[6, 7, 1.5708], obstacles=[...], bounds=[-2, -2, 20, 20],
               max_iter=100, seed=0)
# {"found": True, "path": [...], "yaw": [...], "v": [...], "time": [...],
#  "accel": [...], "steer": [...], "reference_path": [...],
#  "travel_time": 14.2, "length": 28.1, "iterations": 100, "reason": "ok"}

out = ctx.tool("sampling-planning.lqr_planner", start=[0.0, 0.0], goal=[6.0, 7.0])
# {"found": True, "path": [[0, 0], [-1.6, 7.02], ...], "length": 14.75,
#  "iterations": 3, "gain": [0.0033, 0.1003], "reason": "ok"}
```

## When to use

- A planar robot needs a path through continuous space with circular
  obstacles (object footprints, keep-out discs) and no grid to tune.
- `rrt` for any feasible path, fast. `rrt_star` for a shorter one
  (`search_until_max_iter=True` to keep refining). `informed_rrt_star` when
  path length matters most and iterations are affordable.
- `rrt(sampler="sobol")` for even, nearly seed-independent coverage.
  `batch_informed_rrt_star` (BIT*) for a near-optimal path in few collision
  checks; its path only gets shorter as `max_iter` grows.
- A car-like robot must go from one pose to another: `rrt_star_dubins`
  (forward only; `rrt_dubins` is faster and longer), `rrt_star_reeds_shepp`
  (may reverse — parking, tight spots), `closed_loop_rrt_star` when the
  answer should be a simulated, timed trajectory with speed and steering.
- `prm` when the map is a set of obstacle points (lidar hits, wall samples)
  and a clearance of `robot_radius` is wanted.
- `smooth=True`, or `smooth_path` on any polyline (including a
  `grid-planning` path), to cut the zigzags out of a raw path.

## When NOT to use

- A regular occupancy grid, or a query that needs the true shortest path or
  a proof that none exists — use `grid-planning`. Sampling planners are only
  probabilistically complete.
- Arm motion planning in joint space — use the connector's motion tools or a
  planner bundle such as `curobo`.
- Obstacle-free pose-to-pose curves — use `curve-paths` (Dubins,
  Reeds-Shepp) directly. Tracking a path on a real robot — use
  `path-tracking`; `closed_loop_rrt_star` only simulates a nominal car.
- Velocity or acceleration limits on a point-robot path — the output of the
  point planners is a geometric polyline.
- `lqr_planner` / `lqr_rrt_star` as general shortest-path tools: upstream's
  toy linear model makes paths that swing sideways; prefer `rrt_star`.
- Non-circular obstacles (walls, boxes): cover them with circles or points
  first, or use `grid-planning`.

## Gotchas

- **Random by design.** Without `seed` every call returns a different path.
  Pass a `seed` for reproducible graphs. Paths differ from upstream's for
  the same scene (different random generator), lengths are comparable.
- **"Not found" is a clean exit, and not a proof.** `found` is `False` and
  `reason` explains (start/goal inside an inflated obstacle or outside
  `bounds`, or the budget ran out). Raise `max_iter` / `n_samples` or change
  the seed before concluding there is no path. Malformed arguments raise
  `ValueError`.
- **`bounds` is required for the tree planners** and the path never leaves
  it. `prm` defaults to the bounding box of its obstacle points, so enclose
  the scene with wall points or pass `bounds`.
- **Defaults are upstream's and scene-dependent.** `rrt_star` defaults to
  `expand_dis=30` (for ~100 m scenes); in a 10–20 m scene pass about `1.0`
  as upstream's demo does. `informed_rrt_star` defaults to 200 iterations
  of 0.5 m steps: on upstream's 11 m demo that misses the goal for about
  4 % of seeds; use `max_iter` of 1000 or more for a reliable, tight path.
  `rrt_star` with 300 iterations of 1 m steps solves upstream's demo for
  only about a quarter of seeds (upstream's own code behaves the same).
- `rrt` and `rrt_star` (default) stop at the first path;
  `informed_rrt_star` and `rrt_star` with `search_until_max_iter=True`
  always use the whole budget.
- Collision checks are exact segment-to-circle distances (upstream samples
  points along each edge), so returned paths clear every obstacle by more
  than `robot_radius` along their whole length, not just at the waypoints.
  Touching counts as collision.
- `prm` obstacles are points `[x, y]`; the tree planners and `smooth_path`
  take circles `[x, y, radius]`. `prm` has no `smooth` flag — pass its path
  to `smooth_path` with the points as zero-radius circles `[x, y, 0]`.
- Smoothing only removes detours; it keeps the end points, adds waypoints
  on the old path, and never rounds corners. `smooth_path` does not repair a
  colliding input: check `collision_free` in its result.
- `iterations` counts samples drawn (`prm`: road-map nodes expanded), useful
  for comparing effort.
- **Pose planners** (`rrt_dubins`, `rrt_star_dubins`,
  `rrt_star_reeds_shepp`, `closed_loop_rrt_star`): yaw is in radians and
  comes back wrapped to [-pi, pi). `path` is sampled about every
  `step_size` metres of arc (the last gap of a Dubins segment can be twice
  that); collision checks are exact on that polyline, so an arc can bulge
  past its chords by up to 5 mm with the defaults — add it to `robot_radius`
  if it matters. A node within `goal_xy_tolerance` / `goal_yaw_tolerance` of
  the goal is joined to it by a straight, collision-checked hop.
  `length` is the polyline length. They spend all of `max_iter` by default
  (`search_until_max_iter=True`, as upstream) and cost O(n²) curve
  evaluations: 200 iterations take ~0.3 s (Dubins) to ~3 s (Reeds-Shepp).
- **`stay_in_bounds=True` rejects curves that leave `bounds`** (upstream
  only samples inside it). A sample whose collision-free curve from the
  nearest node swings outside is joined from one of the 10 nearest nodes
  instead when that curve stays inside, which recovers most of what the
  bounds test costs. Measured on upstream's Dubins demo (2 m of margin
  around the start, turning radius 1 m): `rrt_dubins`, 100 iterations, 200
  seeds — 195 solved (175 if such samples are simply dropped, 198 with
  `stay_in_bounds=False`); `rrt_star_dubins`, 60 iterations, 100 seeds — 90
  (74 dropped, 97 unbounded); `rrt_star_reeds_shepp` loses nothing. The rest
  is inherent: about 6 samples in 100 are poses no tree node can reach
  without leaving the box. Leave a turning radius of margin around start
  and goal. `stay_in_bounds=False` is upstream's behaviour — with it and the
  same random draws the Dubins / Reeds-Shepp planners return upstream's
  path — and the returned path may then leave `bounds`.
- **`yaw_check="upstream"` reproduces an upstream bug**: headings are
  compared without wrapping, so a goal yaw of pi (or outside [-pi, pi)) is
  never reached. The default wraps. `rrt_star_reeds_shepp` has no goal bias;
  it steers every new node to the goal instead.
- **`closed_loop_rrt_star` returns the simulation, not the plan**: `path`
  starts at the start pose and ends within 0.5 m of the goal (upstream then
  appends the goal pose unchecked; this port does not), with a final heading
  within 30°. `reference_path` is the Reeds-Shepp path that was tracked.
  The car model (wheelbase 0.9 m, 40° steering) turns slightly wider than
  `curvature=1.0`, so the roll-out cuts corners; some seeds fail with
  "none of N planned paths could be tracked". Upstream always starts the
  simulated car at the origin; here it starts at `start`.
- **`closed_loop_rrt_star(candidates=...)`**: the default `"all"` drives one
  planned path per tree node that has a collision-free Reeds-Shepp curve
  onto the goal and keeps the fastest. `"upstream"` drives upstream's set:
  its near-node search (`dist_list.index`) only ever sees the first of
  several nodes at the same distance, so of the nodes sitting on the goal
  pose only the first is rewired onto cheaper routes and the others keep
  the route they were created with. That accident is where upstream's
  alternatives come from; a correctly rewired RRT* alone would leave a
  single route (and fail when it cannot be tracked). `"upstream"` matches
  upstream's travel time on all 8 seeds compared; `"all"` is a superset —
  never slower on 30 seeds, faster on 6 (demo seed 4: 14.9 s vs 17.25 s).
- **`riccati="upstream"` reproduces an upstream bug** in `lqr_planner` /
  `lqr_rrt_star`: upstream iterates the Riccati equation with element-wise
  products (gain [0, 0.05]); the default uses the true solution (gain
  [0.0033, 0.1003] at `dt=0.1`). Both reach the goal. The model is
  upstream's `A = [[dt, 1], [0, dt]]`: the first stride moves x by about the
  y-error, so roll-outs swing wide and `lqr_rrt_star` loses many edges to
  `bounds`. `lqr_rrt_star` nodes within `goal_xy_tolerance` are joined to
  the goal by a straight, collision-checked hop; its `step_size` is a
  fraction of a stride, not metres.
- **`lqr_rrt_star(variant="upstream")` is for comparison only.** Upstream
  tests an LQR edge at 5 points per stride (strides are metres long), never
  tests the hop onto the goal, and its rewire moves the rewired node to
  where the new roll-out stopped, leaving its children's paths starting at
  the old position. `"upstream"` grows exactly that tree: with
  `riccati="upstream"`, `stay_in_bounds=False` and the same random draws it
  has upstream's path length to 12 digits (18 seeds, 2 scenes). Three of
  the 14 paths upstream returned there cut through an obstacle between
  samples; the tool then returns `found=False` and says so. The default
  `"checked"` tests whole segments and keeps the tree connected, so it
  grows a different tree and agrees with upstream only in length range.
- **`batch_informed_rrt_star` is BIT* as published by default**
  (`variant="bit_star"`: best-first edge queue, rewiring, pruning, goal
  reconnection, fixed `connect_radius`). For a fixed seed its length never
  increases with `max_iter`, and it always spends the whole budget.
  `variant="upstream"` is upstream's simplified version: it expands
  vertices against the worst queued edge, never queues a rewiring edge and
  never reconnects the goal, so its first path is final (demo seed 4: a
  31 m detour for a 9 m query, whatever the budget) — with the same random
  draws it returns upstream's path. The default `max_iter=300` solves
  upstream's demo on all 200 seeds tried (mean length 9.26 m, longest
  9.59 m, straight line 8.94 m, about 50 ms a call). Upstream's own
  default, 80, solves 176 of the 200 (longest 30.96 m); pass
  `max_iter=80` with `variant="upstream"` to reproduce its demo. Edges are at most `connect_radius` long; the upstream
  variant also snaps vertices to a 1 cm lattice.
