"""Road-map planners ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT,
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).):

- ``PathPlanning/VisibilityRoadMap/visibility_road_map.py``
- ``PathPlanning/VisibilityRoadMap/geometry.py``
- ``PathPlanning/VoronoiRoadMap/voronoi_road_map.py``
- ``PathPlanning/VoronoiRoadMap/dijkstra_search.py``

The algorithms and default parameters are upstream's. Deliberate deviations:

- The Dijkstra open set is a binary heap with upstream's tie order (first
  node inserted wins) instead of a linear scan over a dict.
- Upstream identifies nodes by position with a hard-coded 0.1 m tolerance
  (start/goal lookup, goal test, and "same node" when building the
  visibility graph), which breaks scenes smaller than a few decimetres.
  Here it is ``node_tolerance`` with default ``0.0`` (exact); ``0.1``
  reproduces upstream.
- Voronoi road map: upstream samples an edge every ``robot_radius`` (and
  rounds the sample count), so an obstacle up to ~0.34 radii *inside* the
  robot's swept disc can be missed. The default here is the exact
  point-to-segment distance; ``collision_check="upstream"`` keeps the
  sampled test. The exact test also works with ``robot_radius == 0``.
- Visibility road map: the segment-intersection test is vectorised, a start
  or goal strictly inside an obstacle polygon is a clean failure (upstream
  would happily join two points inside the same polygon), and
  ``min_clearance`` optionally rejects graph edges that pass too close to a
  polygon (upstream: any non-touching edge is accepted, i.e. ``0.0``).
- When no path exists upstream returns the goal alone; here that is
  ``None``. Fewer than four / degenerate obstacle points give an empty
  Voronoi diagram instead of a Qhull error.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

# --------------------------------------------------------------------------
# Dijkstra on a road map (VoronoiRoadMap/dijkstra_search.py)
# --------------------------------------------------------------------------


def dijkstra(nodes: np.ndarray, edges: list, start, goal, tolerance: float = 0.0):
    """Shortest path over a directed road map.

    ``nodes`` is ``(n, 2)``, ``edges[i]`` the ids reachable from node ``i``.
    The search starts at the first node within ``tolerance`` of ``start`` and
    stops when a node within ``tolerance`` of ``goal`` is settled. Returns
    the path as a list of ``[x, y]`` (ending in ``goal`` itself) or ``None``.
    """
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    near_start = np.flatnonzero(np.hypot(*(nodes - start).T) <= tolerance)
    if len(near_start) == 0:
        return None
    is_goal = np.hypot(*(nodes - goal).T) <= tolerance
    start_id = int(near_start[0])

    cost = {start_id: 0.0}
    parent = {start_id: -1}
    order = {start_id: 0}  # first-insertion rank: upstream's tie-break
    closed = set()
    heap = [(0.0, 0, start_id)]
    while heap:
        c, _, cur = heapq.heappop(heap)
        if cur in closed or c > cost[cur]:
            continue
        closed.add(cur)
        if is_goal[cur]:
            ids = []
            p = parent[cur]
            while p != -1:
                ids.append(p)
                p = parent[p]
            path = [[float(nodes[i, 0]), float(nodes[i, 1])] for i in reversed(ids)]
            if not path:  # start already satisfies the goal test
                path = [[float(nodes[cur, 0]), float(nodes[cur, 1])]]
            path.append([float(goal[0]), float(goal[1])])
            return path
        cx, cy = nodes[cur]
        for n_id in edges[cur]:
            n_id = int(n_id)
            if n_id in closed:
                continue
            new_cost = c + math.hypot(nodes[n_id, 0] - cx, nodes[n_id, 1] - cy)
            if n_id not in cost:
                order[n_id] = len(order)
            elif cost[n_id] <= new_cost:
                continue
            cost[n_id] = new_cost
            parent[n_id] = cur
            heapq.heappush(heap, (new_cost, order[n_id], n_id))
    return None


# --------------------------------------------------------------------------
# Visibility road map
# --------------------------------------------------------------------------


def _clockwise_ring(polygon) -> np.ndarray:
    """Open clockwise vertex ring of a polygon (upstream ``ObstaclePolygon``)."""
    pts = np.asarray(polygon, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("each obstacle must be a polygon [[x, y], ...]")
    if len(pts) > 1 and np.array_equal(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        raise ValueError("each obstacle polygon needs at least 3 vertices")
    nxt = np.roll(pts, -1, axis=0)
    if np.sum((nxt[:, 0] - pts[:, 0]) * (nxt[:, 1] + pts[:, 1])) < 0:
        pts = pts[::-1]
    return pts


def _offset_vertices(ring: np.ndarray, expand_distance: float) -> np.ndarray:
    """Push every vertex outwards by ``expand_distance`` along its bisector."""
    prev = np.roll(ring, 1, axis=0)
    nxt = np.roll(ring, -1, axis=0)
    p_vec = np.arctan2(ring[:, 1] - prev[:, 1], ring[:, 0] - prev[:, 0])
    n_vec = np.arctan2(nxt[:, 1] - ring[:, 1], nxt[:, 0] - ring[:, 0])
    off = np.arctan2(np.sin(p_vec) + np.sin(n_vec),
                     np.cos(p_vec) + np.cos(n_vec)) + math.pi / 2.0
    return ring + expand_distance * np.column_stack([np.cos(off), np.sin(off)])


def _orientation(p, q, r):
    val = (q[..., 1] - p[..., 1]) * (r[..., 0] - q[..., 0]) \
        - (q[..., 0] - p[..., 0]) * (r[..., 1] - q[..., 1])
    return np.sign(val)


def _on_segment(p, q, r):
    """``q`` within the bounding box of ``p``–``r`` (collinearity assumed)."""
    return ((q[..., 0] <= np.maximum(p[..., 0], r[..., 0]))
            & (q[..., 0] >= np.minimum(p[..., 0], r[..., 0]))
            & (q[..., 1] <= np.maximum(p[..., 1], r[..., 1]))
            & (q[..., 1] >= np.minimum(p[..., 1], r[..., 1])))


def _segments_intersect(p1, q1, p2, q2):
    """Upstream ``Geometry.is_seg_intersect`` (touching counts), broadcast."""
    o1 = _orientation(p1, q1, p2)
    o2 = _orientation(p1, q1, q2)
    o3 = _orientation(p2, q2, p1)
    o4 = _orientation(p2, q2, q1)
    return (((o1 != o2) & (o3 != o4))
            | ((o1 == 0) & _on_segment(p1, p2, q1))
            | ((o2 == 0) & _on_segment(p1, q2, q1))
            | ((o3 == 0) & _on_segment(p2, p1, q2))
            | ((o4 == 0) & _on_segment(p2, q1, q2)))


def _point_segment_distance(p, a, b):
    ab = b - a
    denom = np.maximum(np.sum(ab * ab, axis=-1), 1e-300)
    t = np.clip(np.sum((p - a) * ab, axis=-1) / denom, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def _strictly_inside(point, ring: np.ndarray) -> bool:
    """Point strictly inside a polygon ring (boundary counts as outside)."""
    a, b = ring, np.roll(ring, -1, axis=0)
    p = np.asarray(point, dtype=float)
    if np.any(_point_segment_distance(p, a, b) <= 1e-12):
        return False
    straddle = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = a[:, 0] + (p[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool(np.count_nonzero(straddle & (p[0] < x_cross)) % 2)


def visibility_road_map(start, goal, obstacles, expand_distance, *,
                        node_tolerance=0.0, min_clearance=0.0):
    """Returns ``(path or None, n_nodes, reason)``."""
    if expand_distance < 0:
        raise ValueError("expand_distance must be >= 0")
    if node_tolerance < 0 or min_clearance < 0:
        raise ValueError("node_tolerance and min_clearance must be >= 0")
    start = _point(start, "start")
    goal = _point(goal, "goal")
    rings = [_clockwise_ring(o) for o in obstacles]

    nodes = np.vstack([start, goal] + [_offset_vertices(r, expand_distance) for r in rings])
    for name, p in (("start", start), ("goal", goal)):
        if any(_strictly_inside(p, r) for r in rings):
            return None, len(nodes), f"{name} is inside an obstacle polygon"

    n = len(nodes)
    if rings:
        seg_a = np.vstack(rings)
        seg_b = np.vstack([np.roll(r, -1, axis=0) for r in rings])
    edges = []
    for i in range(n):
        valid = np.hypot(*(nodes - nodes[i]).T) > node_tolerance
        valid[i] = False
        if rings:
            p1 = nodes[i][None, None, :]
            q1 = nodes[:, None, :]
            hit = _segments_intersect(p1, q1, seg_a[None], seg_b[None])
            valid &= ~hit.any(axis=1)
            if min_clearance > 0:
                for j in np.flatnonzero(valid):
                    d = min(_point_segment_distance(nodes[i], seg_a, seg_b).min(),
                            _point_segment_distance(nodes[j], seg_a, seg_b).min(),
                            _point_segment_distance(seg_a, nodes[i], nodes[j]).min(),
                            _point_segment_distance(seg_b, nodes[i], nodes[j]).min())
                    valid[j] = d >= min_clearance
        edges.append(np.flatnonzero(valid))

    path = dijkstra(nodes, edges, start, goal, node_tolerance)
    if path is None:
        return None, n, "no path: goal is not connected to start in the visibility graph"
    return path, n, "ok"


# --------------------------------------------------------------------------
# Voronoi road map
# --------------------------------------------------------------------------


def _point(p, name) -> np.ndarray:
    arr = np.asarray(p, dtype=float).reshape(-1)
    if arr.shape != (2,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite [x, y]")
    return arr


def _edge_collides(a, b, radius, max_edge_len, tree, obstacles, exact) -> bool:
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    if d >= max_edge_len:
        return True
    if tree is None:
        return False
    if exact:
        near = tree.query_ball_point((a + b) / 2.0, d / 2.0 + radius + 1e-9)
        if not near:
            return False
        return bool(np.any(_point_segment_distance(obstacles[near], a, b) <= radius))
    # upstream: sample every `radius` from a, then the end point
    n_step = round(d / radius)
    yaw = math.atan2(b[1] - a[1], b[0] - a[0])
    # running sums, exactly as upstream's ``x += D * cos(yaw)``
    xs = np.cumsum(np.concatenate([[a[0]], np.full(max(n_step - 1, 0), radius * math.cos(yaw))]))
    ys = np.cumsum(np.concatenate([[a[1]], np.full(max(n_step - 1, 0), radius * math.sin(yaw))]))
    pts = np.vstack([np.column_stack([xs, ys])[:n_step], b])
    dist, _ = tree.query(pts)
    return bool(np.any(dist <= radius))


def voronoi_road_map(start, goal, obstacles, robot_radius, *, n_neighbors=10,
                     max_edge_len=30.0, collision_check="exact", node_tolerance=0.0):
    """Returns ``(path or None, n_nodes, reason)``."""
    from scipy.spatial import QhullError, Voronoi, cKDTree

    if collision_check not in ("exact", "upstream"):
        raise ValueError('collision_check must be "exact" or "upstream"')
    exact = collision_check == "exact"
    if robot_radius < 0 or (not exact and robot_radius == 0):
        raise ValueError("robot_radius must be > 0 (>= 0 with the exact collision check)")
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be >= 1")
    if max_edge_len <= 0:
        raise ValueError("max_edge_len must be > 0")
    if node_tolerance < 0:
        raise ValueError("node_tolerance must be >= 0")
    start = _point(start, "start")
    goal = _point(goal, "goal")
    obs = np.asarray(obstacles, dtype=float)
    if obs.size == 0:
        obs = obs.reshape(0, 2)
    if obs.ndim != 2 or obs.shape[1] != 2:
        raise ValueError("obstacles must be points [[x, y], ...]")

    vertices = np.zeros((0, 2))
    if len(obs) >= 4:
        try:
            vertices = Voronoi(obs).vertices
        except QhullError:  # collinear / otherwise degenerate input
            pass
    nodes = np.vstack([vertices, start, goal])
    n = len(nodes)
    tree = cKDTree(obs) if len(obs) else None

    if tree is not None:
        for name, p in (("start", start), ("goal", goal)):
            if tree.query(p)[0] <= robot_radius:
                return None, n, f"{name} is within robot_radius of an obstacle"

    node_tree = cKDTree(nodes)
    edges = []
    for i in range(n):
        edge_ids = []
        k = min(n, 4 * n_neighbors + 1)
        done = 1  # neighbour 0 is the node itself
        while len(edge_ids) < n_neighbors and done < n:
            dists, idx = node_tree.query(nodes[i], k=k)
            dists, idx = np.atleast_1d(dists), np.atleast_1d(idx)
            for d, j in zip(dists[done:], idx[done:], strict=True):
                if d >= max_edge_len:  # sorted by distance: nothing further can pass
                    done = n
                    break
                if not _edge_collides(nodes[i], nodes[j], robot_radius, max_edge_len,
                                      tree, obs, exact):
                    edge_ids.append(int(j))
                    if len(edge_ids) >= n_neighbors:
                        break
            else:
                done = k
                k = min(n, 2 * k)
                continue
            break
        edges.append(edge_ids)

    path = dijkstra(nodes, edges, start, goal, node_tolerance)
    if path is None:
        return None, n, "no path: goal is not connected to start in the road map"
    return path, n, "ok"
