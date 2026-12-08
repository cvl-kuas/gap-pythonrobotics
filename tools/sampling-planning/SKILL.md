---
name: sampling-planning
description: Sampling-based 2D path planners ported from PythonRobotics — RRT,
  RRT*, informed RRT* and a probabilistic road map (PRM), plus random
  shortcut path smoothing. Obstacles are circles (PRM takes obstacle points)
  in continuous space, no grid; every tool returns a start→goal list of
  [x, y] waypoints in metres whose segments are checked collision-free. Use
  when a mobile base (or any planar point/disc robot) needs a path through
  open space with round obstacles, or to shorten an existing polyline.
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
---

# sampling-planning

Sampling-based planners from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathPlanning/RRT`, `RRTStar`, `InformedRRTStar`, `ProbabilisticRoadMap`),
repackaged as stateless typed tools. Pure numpy/scipy — no GPU, no weights,
no environment variables.

```bash
uv sync --extra sampling-planning
```

The three tree planners share one call shape; all four planners share one
result shape:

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

## When to use

- A planar robot needs a path through continuous space with circular
  obstacles (object footprints, keep-out discs) and no grid to tune.
- `rrt` for any feasible path, fast. `rrt_star` for a shorter one
  (`search_until_max_iter=True` to keep refining). `informed_rrt_star` when
  path length matters most and iterations are affordable.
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
- Paths that must respect a turning radius or velocity limits — the output
  is a geometric polyline. Follow up with a curve bundle.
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
