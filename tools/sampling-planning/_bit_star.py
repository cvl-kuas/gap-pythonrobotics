"""Batch Informed Trees (BIT*) ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/BatchInformedRRTStar/batch_informed_rrt_star.py``.

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Upstream's variant is kept step for step: batches of samples (the first of
``batch_size``, later ones of ``batch_size / 2`` until a solution exists,
then fresh batches of ``batch_size`` inside the informed ellipse), a vertex
queue ordered by ``g + h`` and an edge queue ordered by ``g + c + h``, one
edge taken from the queue per iteration, connection with a fixed radius, and
an A*-style relaxation of the whole graph after every new edge. Vertices
live on upstream's 0.01 m lattice. Things upstream does that a textbook BIT*
does not, all kept (they cost effort or optimality, never validity):

- The vertex-expansion loop compares the best vertex with the *worst* queued
  edge (``best_edge_queue_value`` sorts in reverse), so vertices are expanded
  more eagerly than necessary.
- ``add_vertex_to_edge_queue`` builds its neighbour list from the vertex's
  own id, so no rewiring edge is ever queued; ``update_graph`` is what
  shortens the tree.
- The informed ellipse uses ``c_min = |goal - start| / 1.5``, a superset of
  the true informed set.
- An edge that hits an obstacle is cut short at the last free sample and its
  end becomes a vertex.

Deliberate deviations:

- Randomness comes from a ``numpy.random.Generator``.
- ``robot_radius`` inflation (upstream: none) and exact segment collision
  checks: an edge is accepted up to the last of upstream's 0.1 m samples
  that is free, and only if the whole segment to it is free.
- Samples outside ``bounds`` are discarded, so the path stays inside.
- Vertices are keyed by lattice cell ``(ix, iy)``. Upstream packs the cell
  into one float id that collides on the upper edge of the area. Start and
  goal keep their exact coordinates instead of the lattice-rounded ones.
- Where upstream raises ``IndexError`` (both queues empty after expanding
  every vertex) the batch ends and the next one starts, and a batch that
  consumed no iteration counts one, so the loop always terminates (upstream
  can spin forever when no first edge can be connected).
"""

from __future__ import annotations

import math

import numpy as np

from ._collision import segment_free

_RESOLUTION = 0.01  # lattice pitch [m] (upstream RTree resolution)
_INF = math.inf


def bit_star(start, goal, centres, radii, bounds, *, max_iter, batch_size, connect_radius,
             rng):
    """Returns ``(path or None, iterations)``; always runs ``max_iter``."""
    x0, y0 = bounds[0], bounds[1]
    start_xy = (float(start[0]), float(start[1]))
    goal_xy = (float(goal[0]), float(goal[1]))

    def key(p):
        return (int(round((p[0] - x0) / _RESOLUTION)), int(round((p[1] - y0) / _RESOLUTION)))

    sid, gid = key(start_xy), key(goal_xy)
    if sid == gid:
        return [list(start_xy), list(goal_xy)], 0
    r2 = radii**2

    def xy(i):
        if i == sid:
            return start_xy
        if i == gid:
            return goal_xy
        return (x0 + _RESOLUTION * i[0], y0 + _RESOLUTION * i[1])

    def dist(a, b):
        pa, pb = xy(a), xy(b)
        return math.hypot(pa[0] - pb[0], pa[1] - pb[1])

    h_cache: dict = {}

    def h(i):  # heuristic cost-to-go
        v = h_cache.get(i)
        if v is None:
            v = h_cache[i] = dist(i, gid)
        return v

    # informed sampling frame (upstream setup_planning)
    c_min = math.hypot(start_xy[0] - goal_xy[0], start_xy[1] - goal_xy[1]) / 1.5
    centre = ((start_xy[0] + goal_xy[0]) / 2.0, (start_xy[1] + goal_xy[1]) / 2.0)
    theta = math.atan2(goal_xy[1] - start_xy[1], goal_xy[0] - start_xy[0])
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    def informed_sample(m, c_max):
        out = {}
        for _ in range(m + 1):
            if c_max < _INF:
                r1 = c_max / 2.0
                r2_ = math.sqrt(max(c_max**2 - c_min**2, 0.0)) / 2.0
                a, b = sorted((rng.random(), rng.random()))
                u, v = (0.0, 0.0) if b == 0.0 else (
                    b * math.cos(2 * math.pi * a / b), b * math.sin(2 * math.pi * a / b))
                p = (centre[0] + cos_t * r1 * u - sin_t * r2_ * v,
                     centre[1] + sin_t * r1 * u + cos_t * r2_ * v)
            else:
                p = (rng.uniform(bounds[0], bounds[2]), rng.uniform(bounds[1], bounds[3]))
            if bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3]:
                out[key(p)] = p
        return out

    def connect(a, b):
        """Last free lattice-independent point from ``a`` towards ``b``."""
        pa, pb = xy(a), xy(b)
        steps = int(dist(a, b) * 10)
        if steps == 0:
            return None
        xs = np.linspace(pa[0], pb[0], num=steps)
        ys = np.linspace(pa[1], pb[1], num=steps)
        if len(centres):
            hit = np.any((centres[:, 0][None, :] - xs[:, None]) ** 2
                         + (centres[:, 1][None, :] - ys[:, None]) ** 2 <= r2[None, :], axis=1)
            bad = np.flatnonzero(hit)
            if len(bad):
                if bad[0] == 0:
                    return None
                steps = int(bad[0])
        return (float(xs[steps - 1]), float(ys[steps - 1]))

    tree: dict = {sid: []}  # vertex -> neighbours (undirected)
    samples: dict = {gid: goal_xy}
    g = {gid: _INF, sid: 0.0}
    f = {gid: 0.0, sid: h(sid)}
    parent: dict = {}
    vertex_queue: list = []
    edge_queue: list = []
    old_vertices: set = set()
    samples.update(informed_sample(batch_size, _INF))

    def update_graph():
        closed = set()
        open_set = [sid]
        while open_set:
            cur = min(open_set, key=lambda i: f[i])
            open_set.remove(cur)
            if cur == gid:
                break
            closed.add(cur)
            for nxt in tree[cur]:
                if nxt in closed:
                    continue
                score = g[cur] + dist(cur, nxt)
                if nxt not in open_set:
                    open_set.append(nxt)
                elif score >= g[nxt]:
                    continue
                g[nxt] = score
                f[nxt] = score + h(nxt)
                parent[nxt] = cur

    def expand_vertex(vid):
        vertex_queue.remove(vid)
        cur = xy(vid)
        ghat = dist(sid, vid)
        for s, p in samples.items():
            if s != vid and math.hypot(p[0] - cur[0], p[1] - cur[1]) <= connect_radius:
                c = dist(vid, s)
                if ghat + h(s) + c < g[gid]:
                    edge_queue.append((vid, s, c + h(s)))
        # upstream add_vertex_to_edge_queue never queues anything (see module
        # docstring), so there is nothing more to do here.

    iterations = 0
    found = False
    counted_since_refill = True
    while iterations < max_iter:
        if not vertex_queue and not edge_queue:  # upstream setup_sample: new batch
            if not counted_since_refill:
                iterations += 1
                if iterations >= max_iter:
                    break
            counted_since_refill = False
            if iterations != 0:
                if found:
                    m = batch_size
                    samples = {gid: goal_xy}
                else:
                    m = batch_size // 2
                samples.update(informed_sample(m, g[gid]))
            old_vertices.update(tree)
            vertex_queue.extend(tree)

        # Expand vertices while the best one is no worse than the worst queued
        # edge (sic, see module docstring). g is constant during this loop.
        worst_edge = max((g[e[0]] + e[2] for e in edge_queue), default=_INF)
        while vertex_queue:
            best_v = min(vertex_queue, key=lambda i: g[i] + h(i))
            if g[best_v] + h(best_v) > worst_edge:
                break
            queued = len(edge_queue)
            expand_vertex(best_v)
            if len(edge_queue) > queued:
                new_worst = max(g[e[0]] + e[2] for e in edge_queue[queued:])
                worst_edge = new_worst if queued == 0 else max(worst_edge, new_worst)
        if not edge_queue:  # upstream raises IndexError here
            vertex_queue.clear()
            continue

        best_e = min(range(len(edge_queue)), key=lambda k: g[edge_queue[k][0]] + edge_queue[k][2])
        a, b, _ = edge_queue.pop(best_e)
        c = dist(a, b)
        f1 = g[a] + c + h(b) < g[gid]
        f2 = dist(sid, a) + c + h(b) < g[gid]
        f3 = g[a] + c < g[gid]
        if f1 and f2 and f3:
            end = connect(a, b)
            if end is None:
                continue
            nid = key(end)
            if nid in tree or not segment_free(xy(a), xy(nid), centres, radii):
                continue
            samples.pop(nid, None)
            tree[nid] = []
            vertex_queue.append(nid)
            if nid == gid:
                found = True
            tree[a].append(nid)
            tree[nid].append(a)
            score = dist(a, nid)
            g[nid] = score + g[a]
            f[nid] = score + h(nid)
            update_graph()
        else:
            edge_queue.clear()
            vertex_queue.clear()
        iterations += 1
        counted_since_refill = True

    # upstream find_final_path
    path = [list(goal_xy)]
    cur = gid
    seen = {gid}
    while cur != sid:
        cur = parent.get(cur)
        if cur is None or cur in seen:
            return None, max_iter
        seen.add(cur)
        path.append(list(xy(cur)))
    path.reverse()
    return path, max_iter
