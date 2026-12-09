"""Batch Informed Trees (BIT*) ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/BatchInformedRRTStar/batch_informed_rrt_star.py``.

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Two algorithms live here, chosen by ``variant``.

``variant="bit_star"`` (default) is BIT* as published (J. D. Gammell,
S. S. Srinivasa, T. D. Barfoot, "Batch Informed Trees (BIT*)", ICRA 2015,
Alg. 1-3) with upstream's fixed connection radius:

- each batch adds ``batch_size`` collision-free samples, drawn from the
  bounds until a path exists and from the informed ellipse (foci start and
  goal, ``c_min = |goal - start|``) afterwards; states that cannot improve
  the current path are pruned between batches;
- the vertex queue is ordered by ``g + h`` and the edge queue by
  ``g + c + h``; vertices are expanded while the best vertex is no worse
  than the *best* queued edge;
- expanding a vertex that joined the tree in the current batch also queues
  edges to tree vertices it could improve, and such an edge *rewires* its
  target (the whole subtree gets cheaper). The goal is a vertex like any
  other, so it is reconnected whenever a cheaper parent turns up;
- an edge is a whole straight segment: it is added when the segment is
  collision-free and dropped otherwise (it is not retried).

One iteration is one edge taken from the queue (or one batch that queued
nothing). The run with ``max_iter = n`` is a prefix of the run with a larger
budget and the tree cost of the goal never increases, so for a fixed seed
the returned length is non-increasing in ``max_iter``.

``variant="upstream"`` keeps upstream's algorithm step for step: batches of
samples (the first of ``batch_size``, later ones of ``batch_size / 2`` until
a solution exists, then fresh batches of ``batch_size`` inside the informed
ellipse), one edge taken from the queue per iteration, connection with a
fixed radius, and an A*-style relaxation of the whole graph after every new
edge. Vertices live on upstream's 0.01 m lattice. What upstream does that
BIT* does not (it costs effort or optimality, never validity):

- The vertex-expansion loop compares the best vertex with the *worst* queued
  edge (``best_edge_queue_value`` sorts in reverse), so vertices are expanded
  more eagerly than necessary.
- ``add_vertex_to_edge_queue`` builds its neighbour list from the vertex's
  own id, so no rewiring edge is ever queued; ``update_graph`` only relaxes
  along edges that exist.
- Nothing ever queues a second edge into a tree vertex, the goal included:
  the first path found is final, whatever the remaining budget.
- The informed ellipse uses ``c_min = |goal - start| / 1.5``, a superset of
  the true informed set.
- An edge that hits an obstacle is cut short at the last free sample and its
  end becomes a vertex.

Deliberate deviations of ``variant="upstream"`` from upstream:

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

import heapq
import math

import numpy as np

from ._collision import point_free, segment_free

_RESOLUTION = 0.01  # lattice pitch [m] (upstream RTree resolution)
_INF = math.inf


def bit_star(start, goal, centres, radii, bounds, *, max_iter, batch_size, connect_radius,
             rng, variant="bit_star"):
    """Returns ``(path or None, iterations)``; always runs ``max_iter``."""
    planner = _bit_star if variant == "bit_star" else _upstream
    return planner(start, goal, centres, radii, bounds, max_iter=max_iter,
                   batch_size=batch_size, connect_radius=connect_radius, rng=rng)


_EPS = 1e-9  # slack on "cannot improve the path" tests, against rounding [m]
_SAMPLE_TRIES = 100  # draws per wanted sample before a batch is left short


def _bit_star(start, goal, centres, radii, bounds, *, max_iter, batch_size, connect_radius,
              rng):
    """BIT* (Gammell et al. 2015) with a fixed connection radius."""
    start_xy = (float(start[0]), float(start[1]))
    goal_xy = (float(goal[0]), float(goal[1]))
    if start_xy == goal_xy:
        return [list(start_xy), list(goal_xy)], 0
    c_min = math.dist(start_xy, goal_xy)
    centre = ((start_xy[0] + goal_xy[0]) / 2.0, (start_xy[1] + goal_xy[1]) / 2.0)
    cos_t = (goal_xy[0] - start_xy[0]) / c_min
    sin_t = (goal_xy[1] - start_xy[1]) / c_min

    # State store: index 0 is the start, 1 the goal; a state is a tree
    # vertex, an unconnected sample, or dead (pruned).
    cap = 2 + 2 * batch_size
    pts = np.zeros((cap, 2))
    pts[0], pts[1] = start_xy, goal_xy
    g_hat = np.zeros(cap)  # straight-line cost from the start
    h_hat = np.zeros(cap)  # straight-line cost to the goal
    g = np.full(cap, _INF)  # cost through the tree (inf off the tree)
    is_sample = np.zeros(cap, dtype=bool)
    is_vertex = np.zeros(cap, dtype=bool)
    g_hat[1] = h_hat[0] = c_min
    g[0] = 0.0
    is_vertex[0] = is_sample[1] = True
    n = 2
    parent: dict = {}
    children: dict = {0: []}
    blocked: set = set()  # edges found in collision
    vertex_queue: set = set()
    heap: list = []  # edge queue: (value, order, v, x, c, g[v] when pushed)
    queued: dict = {}  # v -> [(x, c), ...]: its edges still in the queue
    order = 0
    old_vertices: set = set()

    def add_samples(c_best):
        nonlocal n, cap, pts, g_hat, h_hat, g, is_sample, is_vertex
        if n + batch_size > cap:
            cap = 2 * (n + batch_size)
            pts = np.vstack([pts, np.zeros((cap - len(pts), 2))])
            g_hat, h_hat = (np.concatenate([a, np.zeros(cap - len(a))]) for a in (g_hat, h_hat))
            g = np.concatenate([g, np.full(cap - len(g), _INF)])
            is_sample, is_vertex = (np.concatenate([a, np.zeros(cap - len(a), dtype=bool)])
                                    for a in (is_sample, is_vertex))
        r1 = c_best / 2.0
        r2 = math.sqrt(max(c_best**2 - c_min**2, 0.0)) / 2.0 if c_best < _INF else 0.0
        added = 0
        for _ in range(_SAMPLE_TRIES * batch_size):
            if added == batch_size:
                break
            if c_best < _INF:  # uniform in the informed ellipse
                rad, ang = math.sqrt(rng.random()), 2.0 * math.pi * rng.random()
                u, v = r1 * rad * math.cos(ang), r2 * rad * math.sin(ang)
                p = (centre[0] + cos_t * u - sin_t * v, centre[1] + sin_t * u + cos_t * v)
            else:
                p = (rng.uniform(bounds[0], bounds[2]), rng.uniform(bounds[1], bounds[3]))
            if not (bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3]):
                continue
            if not point_free(p, centres, radii):
                continue
            pts[n] = p
            g_hat[n], h_hat[n] = math.dist(p, start_xy), math.dist(p, goal_xy)
            is_sample[n] = True
            n += 1
            added += 1

    def prune(c_best):
        """Drop every state that cannot be on a path shorter than ``c_best``;
        tree vertices cut off by that go back to the samples."""
        f_hat = g_hat[:n] + h_hat[:n]
        is_sample[:n] &= f_hat < c_best
        stack = [(0, False)]
        while stack:
            v, cut = stack.pop()
            kids = children[v]
            if not cut and f_hat[v] > c_best + _EPS:
                cut = True
            if cut:
                up = parent.pop(v)
                if up in children:  # not cut itself
                    children[up].remove(v)
                del children[v]
                is_vertex[v] = False
                g[v] = _INF
                is_sample[v] = f_hat[v] < c_best
            stack.extend((k, cut) for k in list(kids))

    def push(v, x, c):
        nonlocal order
        heapq.heappush(heap, (g[v] + c + h_hat[x], order, v, x, c, g[v]))
        order += 1

    def best_edge():
        """Cheapest queued edge that can still improve its target, or None.
        Entries queued before their source got cheaper are stale (a fresh
        copy was pushed then); edges that can no longer improve their target
        are dropped, as BIT* does when the target is connected."""
        while heap:
            _, _, v, x, c, g_v = heap[0]
            if g_v == g[v] and g_v + c < g[x]:
                return heap[0]
            heapq.heappop(heap)
            if g_v == g[v]:
                queued[v].remove((x, c))
        return None

    def expand_vertex(v, c_best):
        vertex_queue.discard(v)
        d = np.hypot(pts[:n, 0] - pts[v, 0], pts[:n, 1] - pts[v, 1])
        near = d <= connect_radius
        near[v] = False
        near &= g_hat[v] + d + h_hat[:n] < c_best
        targets = near & is_sample[:n]
        if v not in old_vertices:  # rewiring candidates
            targets |= near & is_vertex[:n] & (g[v] + d < g[:n])
        for x in np.flatnonzero(targets).tolist():
            if (v, x) not in blocked:
                queued.setdefault(v, []).append((x, float(d[x])))
                push(v, x, float(d[x]))

    def vertex_value(v):
        return g[v] + h_hat[v]

    iterations = 0
    while iterations < max_iter:
        c_best = float(g[1])
        best_e = best_edge()
        if not vertex_queue and best_e is None:  # new batch
            if c_best < _INF:
                prune(c_best)
            add_samples(c_best)
            old_vertices = set(children)
            vertex_queue = set(children)
        while vertex_queue:
            best_v = min(vertex_queue, key=vertex_value)
            if best_e is not None and vertex_value(best_v) > best_e[0]:
                break
            expand_vertex(best_v, c_best)
            best_e = best_edge()
        if best_e is None:  # nothing left in this batch
            vertex_queue.clear()
            iterations += 1
            continue
        heapq.heappop(heap)
        value, _, v, x, c, _ = best_e
        queued[v].remove((x, c))
        if value >= c_best:  # no queued edge can improve the path
            heap.clear()
            queued.clear()
            vertex_queue.clear()
            iterations += 1
            continue
        if g_hat[v] + c + h_hat[x] >= c_best:
            continue
        if not segment_free(pts[v], pts[x], centres, radii):
            blocked.add((v, x))
            continue
        iterations += 1
        cost = g[v] + c
        if is_vertex[x]:  # rewire: x and its subtree get cheaper
            children[parent[x]].remove(x)
            delta = cost - g[x]
            stack = [x]
            while stack:
                w = stack.pop()
                g[w] += delta
                for edge in queued.get(w, ()):
                    push(w, *edge)
                stack.extend(children[w])
        else:
            is_sample[x] = False
            is_vertex[x] = True
            children[x] = []
            vertex_queue.add(x)
        g[x] = cost
        parent[x] = v
        children[v].append(x)

    if not is_vertex[1]:
        return None, max_iter
    path = [list(goal_xy)]
    cur = 1
    while cur != 0:
        cur = parent[cur]
        path.append([float(pts[cur, 0]), float(pts[cur, 1])])
    path[-1] = list(start_xy)
    path.reverse()
    return path, max_iter


def _upstream(start, goal, centres, radii, bounds, *, max_iter, batch_size, connect_radius,
              rng):
    """Upstream's simplified BIT*, step for step (see module docstring)."""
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
