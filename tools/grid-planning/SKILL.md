---
name: grid-planning
description: 2D occupancy-grid path planners ported from PythonRobotics — A*,
  Dijkstra, greedy best-first, breadth-first, depth-first, bidirectional A*,
  any-angle Theta* and a potential-field planner. Obstacles are points
  inflated by a robot radius; every tool returns a start→goal list of [x, y]
  waypoints in metres. Use when a mobile base (or any planar point robot)
  needs a collision-free path through a known 2D map.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: planning, tags: [planning, navigation, path-planning, grid, cpu]}
gap:
  requires: {}
  tools:
    - grid-planning.a_star: Shortest 2D grid path with A* around inflated obstacle points.
    - grid-planning.dijkstra: Shortest 2D grid path with Dijkstra (no heuristic, optimal).
    - grid-planning.greedy_best_first: Fast, non-optimal 2D grid path with greedy best-first search.
    - grid-planning.breadth_first: 2D grid path with breadth-first search (fewest grid moves).
    - grid-planning.depth_first: 2D grid path with depth-first search (any path, usually long).
    - grid-planning.bidirectional_a_star: 2D grid path with A* grown from both start and goal.
    - grid-planning.theta_star: Any-angle 2D grid path with Theta* (few waypoints, straight segments).
    - grid-planning.potential_field: Reactive 2D path by descending an attractive/repulsive potential field.
---

# grid-planning

Grid search planners from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathPlanning/AStar`, `Dijkstra`, `BreadthFirstSearch`, `DepthFirstSearch`,
`GreedyBestFirstSearch`, `BidirectionalAStar`, `ThetaStar`,
`PotentialFieldPlanning`), repackaged as stateless typed tools. Pure
numpy/scipy — no GPU, no weights, no environment variables.

```bash
uv sync --extra grid-planning
```

All tools share one call shape and one result shape:

```python
out = ctx.tool(
    "grid-planning.a_star",
    start=[10.0, 10.0], goal=[50.0, 50.0],
    obstacles=[[x, y], ...],        # points, metres
    resolution=2.0,                 # cell size, metres
    robot_radius=1.0,               # inflation radius, metres
    bounds=[-10, -10, 60, 60],      # optional [min_x, min_y, max_x, max_y]
)
# {"found": True, "path": [[10.0, 10.0], ...], "length": 96.2,
#  "expanded": 412, "reason": "ok"}
```

## When to use

- A planar robot needs a path through a known map given as obstacle points
  (lidar hits, wall samples, object footprints).
- `a_star` is the default. `dijkstra` when no heuristic is wanted;
  `theta_star` for short paths with few turning points;
  `greedy_best_first` / `bidirectional_a_star` when speed matters more than
  optimality; `breadth_first` / `depth_first` mainly for teaching and
  comparison.
- `potential_field` for a cheap reactive path in sparse scenes.

## When NOT to use

- Arm motion planning in joint space — use the connector's motion tools or a
  planner bundle such as `curobo`.
- Paths that must respect a turning radius or velocity limits — the output
  is a geometric polyline. Smooth or re-plan it with a curve bundle.
- Unknown or changing maps: these tools re-plan from scratch on every call.

## Gotchas

- **Unreachable is a clean exit.** `found` is `False` and `reason` explains
  (start/goal inside an inflated obstacle, outside the bounds, or
  disconnected). Nothing is raised for an unsolvable query; a malformed one
  (`resolution <= 0`, bad `bounds`) raises `ValueError`.
- **The grid is bounded.** Without `bounds`, the grid is the bounding box of
  the obstacles plus start and goal, and the planner cannot route outside
  it. Pass `bounds` or wall obstacles for open scenes.
- **Positions snap to cell centres.** The first and last waypoints are the
  cells nearest to `start` and `goal`, up to `resolution / 2` away.
- `resolution` should be at most `robot_radius`, otherwise thin obstacles
  can fall between cell centres.
- `theta_star` returns only turning points; the other planners return every
  cell on the path.
- `potential_field` is not complete. In a local minimum it returns
  `found: False` with the partial descent in `path`. Its `robot_radius` is
  the repulsion range, with a larger default than the search planners.
- `length` is in metres; `expanded` is a search-effort count useful for
  comparing planners.
