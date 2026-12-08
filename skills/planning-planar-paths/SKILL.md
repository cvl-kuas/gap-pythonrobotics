---
name: planning-planar-paths
description: Plans a collision-free 2D path for a planar robot and smooths it.
  Searches an occupancy grid built from obstacle points (A* by default), then
  fits a cubic spline through the route and keeps it only if it still clears
  every obstacle. Use when a mobile base needs a drivable start-to-goal path
  with heading and curvature through a known 2D map.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: planning, tags: [planning, navigation, path-planning, cpu]}
gap:
  requires: {}
  allowed_tools:
    - grid-planning.a_star
    - grid-planning.dijkstra
    - grid-planning.theta_star
    - grid-planning.bidirectional_a_star
    - grid-planning.greedy_best_first
    - grid-planning.breadth_first
    - grid-planning.depth_first
    - curve-paths.cubic_spline
  exit_conditions:
    planned: A collision-free path is bound in the subgraph outputs.
    no_path: No route exists between start and goal on the planning grid.
  produces_outputs:
    path_length: float
  required_inputs: {}
  canonical_scripts:
    - plan_smooth_path: scripts/plan_smooth_path.py
  hard_rules:
    - Never route around a no_path exit by shrinking robot_radius; report it.
  streaming: false
---

# planning-planar-paths

A two-step planar planning strategy built from this registry's tool bundles:
`grid-planning` finds a route, `curve-paths.cubic_spline` turns it into a
path with continuous heading and curvature. It is pure computation — it
needs no connector tool, so it runs anywhere the two bundles do.

## When to use

- A planar robot must get from `start` to `goal` through a map known as
  obstacle points, and the consumer wants more than a polyline: heading and
  curvature along the path (for example as the reference of a
  `path-tracking` controller).

## When NOT to use

- Arm motion or anything in joint space.
- Paths that must honour a minimum turning radius exactly — the spline is
  smooth, not curvature-bounded. Use `curve-paths.dubins` /
  `curve-paths.reeds_shepp` between poses instead.
- Maps that change while the robot moves: this plans once.

## Recommended subgraph state flow

```
START → plan (script: plan_smooth_path) → planned (noop) → END
                 on_error: no_path
```

- `plan` — `scripts/plan_smooth_path.py` with `start`, `goal`, `obstacles`
  and optionally `resolution`, `robot_radius`, `bounds`, `planner`, `ds`.
  It raises `PlanningFailed` when there is no route, which takes the
  subgraph's `on_error: no_path` exit.
- Bind `path_length` from `plan.path_length`. The script also returns
  `path` (`[[x, y], ...]`), `yaw`, `curvature`, `smoothed`, `waypoints` and
  `clearance` for downstream nodes.

## Notes

- `smoothed: false` means the spline came within `robot_radius` of an
  obstacle and the raw grid polyline was returned instead (curvature all
  zero, heading piecewise constant). The path is collision-free either way.
- `planner` chooses the `grid-planning` tool: `a_star` (default),
  `dijkstra`, `theta_star`, `bidirectional_a_star`, `greedy_best_first`,
  `breadth_first`, `depth_first`.
- Without `bounds` the planning area is the bounding box of obstacles,
  start and goal.
