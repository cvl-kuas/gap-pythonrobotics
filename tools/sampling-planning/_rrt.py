"""RRT, RRT* and informed RRT* ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT,
Copyright (c) 2016 - now Atsushi Sakai and other contributors):

- ``PathPlanning/RRT/rrt.py``
- ``PathPlanning/RRT/rrt_with_sobol_sampler.py`` (``rrt(sobol=True)``)
- ``PathPlanning/RRTStar/rrt_star.py``
- ``PathPlanning/InformedRRTStar/informed_rrt_star.py``

The algorithms and default parameters are upstream's. Deliberate deviations:

- Randomness comes from a ``numpy.random.Generator`` instead of the global
  ``random`` module, so trees differ from upstream's sample for sample.
- Edges are checked with the exact segment-to-circle distance
  (``_collision.py``) instead of points every ``path_resolution``.
- The sampling area is a rectangle ``[min_x, min_y, max_x, max_y]`` instead
  of one ``[min, max]`` range shared by both axes, and tree nodes outside it
  are rejected (upstream's optional ``play_area``).
- The tree is stored in arrays with child lists; a rewire updates the costs
  of the whole subtree. Upstream's informed RRT* leaves descendants' costs
  stale and only refreshes its best path when a new node lands near the
  goal; here the best cost is re-read from the tree every iteration, so the
  returned path is the best one in the final tree.
- Informed RRT* accepts ``robot_radius`` and ``connect_circle_dist``
  (upstream: none, and a hard-coded 50.0).
- A sample that coincides with its nearest node adds no (duplicate) node.
"""

from __future__ import annotations

import math

import numpy as np

from . import _sobol
from ._collision import segment_free, segments_free


class _Tree:
    """Search tree in flat arrays: positions, parent index, cost-to-come."""

    def __init__(self, root, capacity: int):
        self.xy = np.empty((capacity, 2))
        self.cost = np.zeros(capacity)
        self.xy[0] = root
        self.parent = [-1]
        self.children: list[list[int]] = [[]]
        self.n = 1

    def add(self, p, parent: int, cost: float) -> int:
        i = self.n
        self.xy[i] = p
        self.cost[i] = cost
        self.parent.append(parent)
        self.children.append([])
        self.children[parent].append(i)
        self.n += 1
        return i

    def dist(self, p) -> np.ndarray:
        return np.hypot(self.xy[: self.n, 0] - p[0], self.xy[: self.n, 1] - p[1])

    def nearest(self, p) -> int:
        return int(np.argmin(self.dist(p)))

    def reparent(self, i: int, parent: int, cost: float) -> None:
        self.children[self.parent[i]].remove(i)
        self.parent[i] = parent
        self.children[parent].append(i)
        delta = cost - self.cost[i]
        stack = [i]
        while stack:
            j = stack.pop()
            self.cost[j] += delta
            stack.extend(self.children[j])

    def path_to(self, i: int) -> list[list[float]]:
        out = []
        while i != -1:
            out.append([float(self.xy[i, 0]), float(self.xy[i, 1])])
            i = self.parent[i]
        out.reverse()
        return out


def _in_bounds(p, bounds) -> bool:
    return bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3]


def _sample(rng, bounds, goal, goal_sample_rate):
    # Same goal bias as upstream: randint(0, 100) > rate → explore.
    if rng.integers(0, 101) > goal_sample_rate:
        return np.array([rng.uniform(bounds[0], bounds[2]), rng.uniform(bounds[1], bounds[3])])
    return goal.copy()


def _steer(src, dst, extend_length, path_resolution):
    """Upstream ``RRT.steer``: whole ``path_resolution`` steps towards
    ``dst``, at most ``extend_length`` far, snapping onto ``dst`` when the
    remainder is within one step."""
    dx, dy = dst[0] - src[0], dst[1] - src[1]
    d = math.hypot(dx, dy)
    if d == 0.0:
        return None
    step = math.floor(min(extend_length, d) / path_resolution) * path_resolution
    new = np.array([src[0] + step * dx / d, src[1] + step * dy / d])
    if math.hypot(dst[0] - new[0], dst[1] - new[1]) <= path_resolution:
        new = np.array([dst[0], dst[1]], dtype=float)
    elif step == 0.0:
        return None
    return new


def _insert(tree: _Tree, new, nearest: int, radius: float, centres, radii) -> int:
    """RRT* insertion: cheapest collision-free parent in the ball, then rewire."""
    dist = tree.dist(new)
    near = np.flatnonzero(dist <= radius)
    free = segments_free(tree.xy[near], new, centres, radii)
    near, d_near = near[free], dist[near][free]
    parent, cost = nearest, tree.cost[nearest] + dist[nearest]
    if len(near):
        via = tree.cost[near] + d_near
        k = int(np.argmin(via))
        parent, cost = int(near[k]), float(via[k])
    idx = tree.add(new, parent, float(cost))
    for j, d in zip(near.tolist(), d_near.tolist(), strict=True):
        if tree.cost[j] > cost + d:
            tree.reparent(j, idx, cost + d)
    return idx


def _sample_sobol(rng, points, bounds, goal, goal_sample_rate):
    """Upstream ``RRTSobol.get_random_node``: random goal bias, but the
    exploring samples are the successive points of the 2D Sobol sequence."""
    if rng.integers(0, 101) > goal_sample_rate:
        u, v = next(points)
        return np.array([bounds[0] + u * (bounds[2] - bounds[0]),
                         bounds[1] + v * (bounds[3] - bounds[1])])
    return goal.copy()


def rrt(start, goal, centres, radii, bounds, *, expand_dis, path_resolution,
        goal_sample_rate, max_iter, rng, sobol=False):
    """Plain RRT. Returns ``(path or None, iterations)``.

    ``sobol=True`` is ``PathPlanning/RRT/rrt_with_sobol_sampler.py``: the
    same loop with low-discrepancy samples (``_sobol.py``).
    """
    tree = _Tree(start, max_iter + 1)
    points = _sobol.sequence() if sobol else None
    for i in range(max_iter):
        if sobol:
            rnd = _sample_sobol(rng, points, bounds, goal, goal_sample_rate)
        else:
            rnd = _sample(rng, bounds, goal, goal_sample_rate)
        near = tree.nearest(rnd)
        new = _steer(tree.xy[near], rnd, expand_dis, path_resolution)
        if (new is not None and _in_bounds(new, bounds)
                and segment_free(tree.xy[near], new, centres, radii)):
            d = math.hypot(*(new - tree.xy[near]))
            tree.add(new, near, tree.cost[near] + d)
        last = tree.n - 1
        if (math.hypot(*(tree.xy[last] - goal)) <= expand_dis
                and segment_free(tree.xy[last], goal, centres, radii)):
            return tree.path_to(last) + [goal.tolist()], i + 1
    return None, max_iter


def _best_goal_node(tree: _Tree, goal, reach, centres, radii, strict=False):
    """Cheapest node that can be joined to the goal by a free segment."""
    dist = tree.dist(goal)
    cand = np.flatnonzero(dist < reach if strict else dist <= reach)
    cand = cand[segments_free(tree.xy[cand], goal, centres, radii)]
    if len(cand) == 0:
        return None
    return int(cand[np.argmin(tree.cost[cand] + dist[cand])])


def rrt_star(start, goal, centres, radii, bounds, *, expand_dis, path_resolution,
             goal_sample_rate, max_iter, connect_circle_dist, search_until_max_iter, rng):
    """RRT*. Returns ``(path or None, iterations)``."""
    tree = _Tree(start, max_iter + 1)
    for i in range(max_iter):
        rnd = _sample(rng, bounds, goal, goal_sample_rate)
        near = tree.nearest(rnd)
        new = _steer(tree.xy[near], rnd, expand_dis, path_resolution)
        if (new is not None and _in_bounds(new, bounds)
                and segment_free(tree.xy[near], new, centres, radii)):
            n = tree.n + 1
            radius = min(connect_circle_dist * math.sqrt(math.log(n) / n), expand_dis)
            _insert(tree, new, near, radius, centres, radii)
        if not search_until_max_iter:
            best = _best_goal_node(tree, goal, expand_dis, centres, radii)
            if best is not None:
                return tree.path_to(best) + [goal.tolist()], i + 1
    best = _best_goal_node(tree, goal, expand_dis, centres, radii)
    if best is None:
        return None, max_iter
    return tree.path_to(best) + [goal.tolist()], max_iter


def _unit_ball(rng):
    """Upstream ``sample_unit_ball``: uniform point in the unit disc."""
    a, b = sorted((rng.random(), rng.random()))
    if b == 0.0:
        return 0.0, 0.0
    return b * math.cos(2 * math.pi * a / b), b * math.sin(2 * math.pi * a / b)


def informed_rrt_star(start, goal, centres, radii, bounds, *, expand_dis,
                      goal_sample_rate, max_iter, connect_circle_dist, rng):
    """Informed RRT*. Always runs ``max_iter`` iterations.

    Once a first solution of length ``c_best`` exists, samples are drawn from
    the ellipse with foci start and goal that contains every shorter path.
    """
    tree = _Tree(start, max_iter + 1)
    c_min = math.hypot(*(goal - start))
    centre = (start + goal) / 2.0
    theta = math.atan2(goal[1] - start[1], goal[0] - start[0])
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    c_best, best = math.inf, None
    for _ in range(max_iter):
        if c_best < math.inf:
            r1 = c_best / 2.0
            r2 = math.sqrt(max(c_best**2 - c_min**2, 0.0)) / 2.0
            u, v = _unit_ball(rng)
            rnd = np.array([centre[0] + cos_t * r1 * u - sin_t * r2 * v,
                            centre[1] + sin_t * r1 * u + cos_t * r2 * v])
        else:
            rnd = _sample(rng, bounds, goal, goal_sample_rate)
        near = tree.nearest(rnd)
        d = math.hypot(*(rnd - tree.xy[near]))
        if d == 0.0:
            continue
        # Upstream ``get_new_node``: always a full expand_dis step.
        new = tree.xy[near] + expand_dis * (rnd - tree.xy[near]) / d
        if _in_bounds(new, bounds) and segment_free(tree.xy[near], new, centres, radii):
            n = tree.n
            radius = connect_circle_dist * math.sqrt(math.log(n) / n)
            _insert(tree, new, near, radius, centres, radii)
        best = _best_goal_node(tree, goal, expand_dis, centres, radii, strict=True)
        if best is not None:
            c_best = float(tree.cost[best] + math.hypot(*(tree.xy[best] - goal)))
    if best is None:
        return None, max_iter
    return tree.path_to(best) + [goal.tolist()], max_iter
