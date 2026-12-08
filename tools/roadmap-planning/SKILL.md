---
name: roadmap-planning
description: 2D road-map path planners ported from PythonRobotics — a
  visibility road map (shortest path around polygon obstacles through their
  expanded vertices) and a Voronoi road map (maximum-clearance path between
  obstacle points). Both build a graph once and run Dijkstra on it, and
  return a start→goal list of [x, y] waypoints in metres with few, straight
  segments. Use when a planar robot needs a collision-free path in a known
  map without discretising it into a grid — polygons for the shortest route,
  obstacle points for the safest one.
license: MIT
compatibility: requires gap>=0.1
metadata: {category: planning, tags: [planning, navigation, path-planning, roadmap, cpu]}
gap:
  requires: {}
  tools:
    - roadmap-planning.visibility_road_map: Shortest 2D path around polygon obstacles through a visibility graph of their expanded vertices.
    - roadmap-planning.voronoi_road_map: 2D path that stays far from obstacle points by following their Voronoi diagram.
---

# roadmap-planning

Road-map planners from
[PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
(`PathPlanning/VisibilityRoadMap`, `PathPlanning/VoronoiRoadMap`),
repackaged as stateless typed tools. Pure numpy/scipy — no GPU, no weights,
no environment variables.

```bash
uv sync --extra roadmap-planning
```

Both tools return the same result shape:

```python
out = ctx.tool(
    "roadmap-planning.visibility_road_map",
    start=[10.0, 10.0], goal=[50.0, 50.0],
    obstacles=[                       # polygons, metres
        [[20, 20], [30, 20], [15, 30]],
        [[40, 50], [45, 40], [50, 20], [40, 40]],
    ],
    expand_distance=5.0,              # vertex offset, metres
)
# {"found": True, "path": [[10.0, 10.0], ..., [50.0, 50.0]],
#  "length": 73.4, "n_nodes": 9, "reason": "ok"}

out = ctx.tool(
    "roadmap-planning.voronoi_road_map",
    start=[10.0, 10.0], goal=[50.0, 50.0],
    obstacles=[[x, y], ...],          # points, metres (sample the walls)
    robot_radius=5.0,
)
```

## When to use

- `visibility_road_map`: obstacles are known as polygons and the shortest
  route is wanted. The path hugs obstacle corners at `expand_distance`.
- `voronoi_road_map`: obstacles are points (lidar hits, sampled walls) and a
  route through the middle of free space is wanted — safest, not shortest.
- Scenes where a grid would be wasteful: large, sparse, or needing
  sub-resolution accuracy. The paths have few waypoints and straight
  segments.

## When NOT to use

- Dense or cluttered occupancy maps, or when the shortest path among points
  is needed — use `grid-planning`.
- Paths that must respect a turning radius or velocity limits — the output
  is a geometric polyline. Smooth or re-plan it with a curve bundle.
- Arm motion planning in joint space.

## Gotchas

- **Unreachable is a clean exit.** `found` is `False`, `path` is `[]` and
  `reason` explains (start/goal inside a polygon or within `robot_radius` of
  a point, or the graph does not connect them). Malformed arguments
  (polygon with fewer than 3 vertices, negative distances, unknown
  `collision_check`) raise `ValueError`.
- **`expand_distance` is a vertex offset, not a clearance.** Each polygon
  vertex moves outwards by that distance along its corner bisector; the
  path only must not touch the original polygons, so it can pass closer
  than `expand_distance` to an edge (always so at sharp corners). Pass
  `min_clearance` to reject road-map edges nearer than that to any polygon.
- Polygons may be given in either winding, open or closed. Concave polygons
  work; a path never crosses a polygon edge.
- **The Voronoi road map needs obstacles on all sides.** Its nodes are the
  Voronoi vertices of the obstacle points, so wall the scene in (as the
  upstream demo does) or the map has no nodes where they are needed. Edges
  longer than `max_edge_len` (default 30 m) are never used — scale it with
  the scene. With fewer than four obstacle points only the direct
  start→goal edge exists.
- **Corrected upstream behaviour.** `voronoi_road_map` tests the exact
  distance between a segment and the obstacle points, so the path keeps
  more than `robot_radius` clearance; PythonRobotics samples every
  `robot_radius` and can miss an obstacle between samples
  (`collision_check="upstream"` reproduces it). Both tools match nodes
  exactly, where PythonRobotics merges anything within a hard-coded 0.1 m
  (`node_tolerance=0.1` reproduces it; it breaks sub-metre scenes).
- `length` is in metres; `n_nodes` counts road-map nodes including start
  and goal.
