"""RRT / RRT* with a steering function (Dubins, Reeds-Shepp, LQR).

Ported from PythonRobotics (https://github.com/AtsushiSakai/PythonRobotics):

- ``PathPlanning/RRTDubins/rrt_dubins.py``
- ``PathPlanning/RRTStarDubins/rrt_star_dubins.py``
- ``PathPlanning/RRTStarReedsShepp/rrt_star_reeds_shepp.py``
- ``PathPlanning/LQRRRTStar/lqr_rrt_star.py``
- ``PathPlanning/RRTStar/rrt_star.py`` (``choose_parent``, ``rewire``)

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

All four upstream planners are one loop: sample a pose, steer the nearest
node (Euclidean) all the way to it with the curve family, keep the edge when
it is collision-free; the RRT* variants then pick the cheapest parent in a
ball of radius ``connect_circle_dist * sqrt(log(n) / n)`` and rewire.
Reeds-Shepp additionally tries to join every new node to the goal instead of
sampling the goal. Deliberate deviations from upstream:

- Randomness comes from a ``numpy.random.Generator``.
- An edge is collision-free when every segment of its sampled polyline
  clears the inflated circles (upstream tests the sample points only) and,
  unless ``confine=False``, when it stays inside ``bounds`` (upstream: no
  check; with the same random draws and ``confine=False`` the Dubins RRT
  returns upstream's path).
- When confined, a sample is not lost just because the curve from its
  nearest node swings out of the bounds: if that curve hits no obstacle, the
  next-nearest nodes (up to ``_FALLBACK_NEAREST`` in all) are tried in order
  of distance and the first whose curve is free and inside is used as the
  "nearest" node. On upstream's Dubins demo this recovers most of the
  success rate the bounds test costs (see SKILL.md); with ``confine=False``
  it never triggers.
- Parents are tried in order of increasing cost and only the first
  collision-free one is steered; rewiring steers only when the cost would
  improve. Same result as upstream's "steer everything" at a fraction of the
  cost. The nearest node is always a parent candidate (upstream drops the
  sample when its ball is empty), and a rewire shifts the costs of the whole
  subtree by the saving instead of re-steering every descendant.
- Upstream bug, kept selectable (``upstream_near=True``, used by the
  closed-loop planner's ``candidates="upstream"``): ``find_near_nodes``
  builds its list with ``dist_list.index(d)``, so of several nodes at exactly
  the same distance from the new node only the first is ever a parent or
  rewiring candidate. Nodes share a distance when they share a position,
  which is what every node that ``try_goal`` (Reeds-Shepp) or a goal sample
  (Dubins) puts on the goal pose does: upstream re-routes the first goal
  node through each cheaper new node and leaves the later ones on the route
  they were created with. Here every near node is a candidate, so all goal
  nodes end up on the cheapest route. The cheapest goal node, and with it
  the returned path, is the same either way on every seed compared.
- Upstream bug, kept selectable: the goal test compares headings with
  ``abs(node.yaw - goal.yaw)`` without wrapping, so a goal heading of
  ``pi`` (node headings live in ``[-pi, pi)``) or any goal heading outside
  that range is never reached. ``wrap_yaw=True`` wraps the difference.
- The last hop from a node within ``goal_xy_th`` onto the goal position is
  collision-checked (upstream appends the goal unchecked).
- LQR: upstream's rewire replaces the rewired node by the end of the new LQR
  path, which stops up to ``goal_dist`` short of it and leaves the children's
  paths starting from the old position. Here the new path is closed onto the
  node's position, so the tree stays connected. A failed LQR roll-out is "no
  edge" (upstream raises ``IndexError``), as is an edge of zero length.
- ``upstream_tree=True`` (``lqr_rrt_star(variant="upstream")``) undoes the
  corrections that change which tree is grown, for comparison with upstream
  node for node: edges are tested at their sample points only, the last hop
  onto the goal is not tested, a sample whose ball is empty is dropped,
  ``find_near_nodes`` is upstream's (previous item but one) and so is the
  rewire: the rewired node moves to the end of the new roll-out, its
  children keep paths that start where it used to be, and the costs below
  are recomputed as fresh roll-out lengths between node positions. Such a
  path can cross an obstacle between samples; the tool re-checks it.
"""

from __future__ import annotations

import math

import numpy as np

from . import _dubins, _lqr, _reeds_shepp
from ._collision import polyline_free, segment_free

_GOAL_YAW_TH = math.radians(1.0)  # upstream goal_yaw_th
_FALLBACK_NEAREST = 10  # nodes tried for a sample whose curve leaves the bounds


class _Edge:
    __slots__ = ("xy", "yaw", "dirs", "cost")

    def __init__(self, xy, yaw, dirs, cost):
        self.xy = xy  # (k, 2) samples, parent pose first
        self.yaw = yaw  # (k,) headings [rad]
        self.dirs = dirs  # (k,) +1 forward / -1 reverse
        self.cost = cost  # curve length [m]


class DubinsSteer:
    """Forward-only curves of bounded curvature."""

    exact = True  # an edge ends exactly on the pose it was steered to
    has_yaw = True

    def __init__(self, curvature: float, step_size: float):
        self.curvature, self.step_size = curvature, step_size

    def cost(self, a, b) -> float:
        sol = _dubins.solve(a, b, self.curvature)
        if sol is None:
            return math.inf
        return sum(abs(v) for v in sol[0]) / self.curvature

    def path(self, a, b):
        out = _dubins.plan(a, b, self.curvature, self.step_size)
        if out is None or len(out[0]) <= 1:
            return None
        xy, yaw, _, lengths = out
        return _Edge(xy, np.asarray(yaw, dtype=float), np.ones(len(xy), dtype=int),
                     sum(abs(v) for v in lengths))


class ReedsSheppSteer:
    """Curves of bounded curvature with reversing."""

    exact = True
    has_yaw = True

    def __init__(self, curvature: float, step_size: float):
        self.curvature, self.step_size = curvature, step_size

    def cost(self, a, b) -> float:
        sol = _reeds_shepp.solve(a, b, self.curvature, self.step_size)
        if isinstance(sol, str):
            return math.inf
        return sum(abs(v) for v in sol[0]) / self.curvature

    def path(self, a, b):
        out = _reeds_shepp.plan(a, b, self.curvature, self.step_size)
        if isinstance(out, str):
            return None
        xy, yaw, dirs, _, lengths = out
        return _Edge(xy, np.asarray(yaw, dtype=float), np.asarray(dirs, dtype=int),
                     sum(abs(v) for v in lengths))


class LqrSteer:
    """Upstream ``LQRRRTStar.steer``: an LQR roll-out resampled every
    ``step_size`` (a fraction of each roll-out step)."""

    exact = False
    has_yaw = False

    def __init__(self, step_size: float, dt: float, max_time: float, goal_dist: float,
                 riccati: str):
        self.acl = _lqr.closed_loop(dt, _lqr.gain(dt, riccati))
        self.dt, self.max_time, self.goal_dist = dt, max_time, goal_dist
        self.fractions = np.arange(0.0, 1.0, step_size)[:, None]

    def _sample(self, a, b):
        way = _lqr.rollout(a[0], a[1], b[0], b[1], self.acl, self.max_time, self.dt,
                           self.goal_dist)
        if way is None:
            return None
        w = np.asarray(way)
        # upstream sample_path: t * w[i + 1] + (1 - t) * w[i], t in arange(0, 1, step)
        seg = w[:-1, None, :] + self.fractions[None, :, :] * (w[1:, None, :] - w[:-1, None, :])
        return seg.reshape(-1, 2)

    def cost(self, a, b) -> float:
        xy = self._sample(a, b)
        if xy is None:
            return math.inf
        return float(np.hypot(*np.diff(xy, axis=0).T).sum())

    def path(self, a, b):
        xy = self._sample(a, b)
        if xy is None:
            return None
        cost = float(np.hypot(*np.diff(xy, axis=0).T).sum())
        if cost == 0.0:
            return None
        return _Edge(xy, np.zeros(len(xy)), np.ones(len(xy), dtype=int), cost)


def _close(edge: _Edge, pose) -> _Edge:
    """``edge`` extended by a straight hop onto ``pose`` (inexact steering)."""
    hop = math.hypot(pose[0] - edge.xy[-1, 0], pose[1] - edge.xy[-1, 1])
    if hop == 0.0:
        return edge
    return _Edge(np.vstack([edge.xy, [pose[0], pose[1]]]), np.append(edge.yaw, pose[2]),
                 np.append(edge.dirs, 1), edge.cost + hop)


class Tree:
    """Tree of poses; every node stores the sampled edge from its parent."""

    def __init__(self, start, goal, centres, radii, bounds, steer, goal_xy_th, goal_yaw_th,
                 wrap_yaw, upstream_tree=False):
        self.start, self.goal = start, goal
        self.upstream_tree = upstream_tree
        self.centres, self.radii, self.bounds = centres, radii, bounds
        self.steer = steer
        self.goal_xy_th, self.goal_yaw_th, self.wrap_yaw = goal_xy_th, goal_yaw_th, wrap_yaw
        self.pose = [tuple(start)]
        self.parent = [-1]
        self.cost = [0.0]
        self.edge: list[_Edge | None] = [None]
        self.children: list[list[int]] = [[]]
        # (node, edge): every collision-free edge from a tree node onto the
        # goal pose that ``try_goal`` found, and the goal nodes they created.
        self.goal_links: list[tuple[int, _Edge]] = []
        self.goal_link_nodes: set[int] = set()

    def free(self, edge: _Edge) -> bool:
        if self.upstream_tree:  # upstream check_collision: the samples only
            b, c = self.bounds, self.centres
            if b is not None and not np.all((edge.xy >= b[:2]) & (edge.xy <= b[2:])):
                return False
            d2 = (edge.xy[:, None, 0] - c[None, :, 0]) ** 2 + (edge.xy[:, None, 1]
                                                               - c[None, :, 1]) ** 2
            return bool(np.all(d2 > (self.radii**2)[None, :]))
        return polyline_free(edge.xy, self.centres, self.radii, self.bounds)

    def only_leaves_bounds(self, edge: _Edge) -> bool:
        """True iff ``edge`` hits no obstacle but leaves the bounds."""
        if self.bounds is None or self.upstream_tree:
            return False
        return (polyline_free(edge.xy, self.centres, self.radii, None)
                and not polyline_free(edge.xy, self.centres, self.radii, self.bounds))

    def add(self, parent: int, edge: _Edge) -> int:
        self.pose.append((float(edge.xy[-1, 0]), float(edge.xy[-1, 1]), float(edge.yaw[-1])))
        self.parent.append(parent)
        self.cost.append(self.cost[parent] + edge.cost)
        self.edge.append(edge)
        self.children.append([])
        self.children[parent].append(len(self.pose) - 1)
        return len(self.pose) - 1

    def reparent(self, i: int, parent: int, edge: _Edge) -> None:
        self.children[self.parent[i]].remove(i)
        self.parent[i] = parent
        self.children[parent].append(i)
        self.edge[i] = edge
        delta = self.cost[parent] + edge.cost - self.cost[i]
        stack = [i]
        while stack:
            j = stack.pop()
            self.cost[j] += delta
            stack.extend(self.children[j])

    def reparent_upstream(self, i: int, parent: int, edge: _Edge) -> None:
        """Upstream LQR ``rewire``: node ``i`` *becomes* the end of ``edge``
        (which stops short of it) while its children keep the paths that
        start at its old position, and every cost below is recomputed as a
        fresh steering cost between the node positions."""
        self.children[self.parent[i]].remove(i)
        self.parent[i] = parent
        self.children[parent].append(i)
        self.edge[i] = edge
        self.pose[i] = (float(edge.xy[-1, 0]), float(edge.xy[-1, 1]), float(edge.yaw[-1]))
        self.cost[i] = self.cost[parent] + edge.cost
        self._propagate_upstream(i)

    def _propagate_upstream(self, i: int) -> None:  # propagate_cost_to_leaves
        for j in sorted(self.children[i]):
            self.cost[j] = self.cost[i] + self.steer.cost(self.pose[i], self.pose[j])
            self._propagate_upstream(j)

    def yaw_error(self, yaw: float, goal_yaw: float | None = None) -> float:
        d = yaw - (self.goal[2] if goal_yaw is None else goal_yaw)
        if self.wrap_yaw:
            d = (d + math.pi) % (2.0 * math.pi) - math.pi
        return abs(d)

    def goal_indices(self, xy_th: float, yaw_th: float) -> list[int]:
        """Nodes within ``xy_th`` [m] and ``yaw_th`` [rad] of the goal pose
        whose straight hop onto the goal position is collision-free."""
        gx, gy = self.goal[0], self.goal[1]
        out = []
        for i, p in enumerate(self.pose):
            if math.hypot(p[0] - gx, p[1] - gy) > xy_th:
                continue
            if self.steer.has_yaw and self.yaw_error(p[2]) > yaw_th:
                continue
            if not self.upstream_tree and (p[0], p[1]) != (gx, gy) and not segment_free(
                    p[:2], (gx, gy), self.centres, self.radii):
                continue
            out.append(i)
        return out

    def best_goal_node(self) -> int | None:
        """Upstream ``search_best_goal_node``: cheapest node at the goal."""
        idx = self.goal_indices(self.goal_xy_th, self.goal_yaw_th)
        return min(idx, key=lambda i: self.cost[i]) if idx else None

    def course(self, i: int, tail: _Edge | None = None):
        """Upstream ``generate_final_course``, start → goal: ``(xy, yaw,
        dirs)`` arrays made of the start pose, every edge down to node ``i``
        (then ``tail``, an edge from node ``i``, when given) and the goal
        pose (consecutive duplicates included)."""
        chain = [] if tail is None else [tail]
        while self.parent[i] != -1:
            chain.append(self.edge[i])
            i = self.parent[i]
        chain.reverse()
        first_dir = int(chain[0].dirs[0]) if chain else 1
        last_dir = int(chain[-1].dirs[-1]) if chain else 1
        xy = [np.array([self.start[:2]])] + [e.xy for e in chain] + [np.array([self.goal[:2]])]
        yaw = [[self.start[2]]] + [e.yaw for e in chain] + [[self.goal[2]]]
        dirs = [[first_dir]] + [e.dirs for e in chain] + [[last_dir]]
        return np.vstack(xy), np.concatenate(yaw), np.concatenate(dirs)


def simplify(xy, yaw, dirs, start, goal):
    """Drop consecutive duplicate positions; pin the exact end positions.

    Returns plain lists ``(path, yaw, directions)``; headings are wrapped to
    ``[-pi, pi)``.
    """
    xy = np.array(xy, dtype=float)
    # Steering reaches the goal up to rounding; treat that as the goal itself.
    for k in range(len(xy)):
        if math.hypot(xy[k, 0] - goal[0], xy[k, 1] - goal[1]) < 1e-9:
            xy[k] = goal[:2]
        if math.hypot(xy[k, 0] - start[0], xy[k, 1] - start[1]) < 1e-9:
            xy[k] = start[:2]
    keep = np.ones(len(xy), dtype=bool)
    keep[1:] = np.any(xy[1:] != xy[:-1], axis=1)
    yaw = (np.asarray(yaw, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi
    return (xy[keep].tolist(), yaw[keep].tolist(),
            [int(d) for d in np.asarray(dirs)[keep]])


def grow(start, goal, centres, radii, bounds, steer, *, rng, max_iter, goal_sample_rate,
         star, connect_circle_dist=50.0, try_goal=False, search_until_max_iter=True,
         goal_xy_th=0.5, goal_yaw_th=_GOAL_YAW_TH, wrap_yaw=True, confine=True,
         upstream_near=False, upstream_tree=False):
    """Grow the tree. Returns ``(tree, goal node or None, iterations)``.

    ``goal_sample_rate=None`` never samples the goal (Reeds-Shepp RRT*);
    ``try_goal`` steers every new node to the goal instead. ``confine=False``
    lets edges leave ``bounds`` (upstream: it is the sampling area only).
    ``upstream_near`` reproduces upstream's ``find_near_nodes`` and
    ``upstream_tree`` its unchecked tree (both: see module docstring).
    """
    tree = Tree(start, goal, centres, radii, np.asarray(bounds) if confine else None, steer,
                goal_xy_th, goal_yaw_th, wrap_yaw, upstream_tree)
    goal_pose = tuple(goal)
    xy = np.empty((2 * max_iter + 1, 2))  # node positions (try_goal adds a second node)
    xy[0] = start[:2]
    n = 1

    def register(i):
        nonlocal n
        xy[i] = tree.pose[i][:2]
        n = i + 1

    for it in range(max_iter):
        if goal_sample_rate is None or rng.integers(0, 101) > goal_sample_rate:
            rnd = (rng.uniform(bounds[0], bounds[2]), rng.uniform(bounds[1], bounds[3]),
                   rng.uniform(-math.pi, math.pi) if steer.has_yaw else 0.0)
        else:
            rnd = goal_pose
        d2 = (xy[:n, 0] - rnd[0]) ** 2 + (xy[:n, 1] - rnd[1]) ** 2
        nearest = int(np.argmin(d2))
        edge = steer.path(tree.pose[nearest], rnd)
        added = None
        if edge is not None and not tree.free(edge):
            outside, edge = tree.only_leaves_bounds(edge), None
            if outside:
                # The curve from the nearest node is collision-free but swings
                # out of the bounds: try the next-nearest nodes instead of
                # losing the sample (never happens with confine=False).
                for j in np.argsort(d2, kind="stable")[1:_FALLBACK_NEAREST].tolist():
                    e = steer.path(tree.pose[j], rnd)
                    if e is not None and tree.free(e):
                        nearest, edge = j, e
                        break
        if edge is not None:
            if not star:
                added = tree.add(nearest, edge)
                register(added)
            else:
                added = _insert_star(tree, xy, n, nearest, edge, connect_circle_dist,
                                     upstream_near)
                if added is not None:
                    register(added)
                    if try_goal:
                        to_goal = steer.path(tree.pose[added], goal_pose)
                        if to_goal is not None and tree.free(to_goal):
                            tree.goal_links.append((added, to_goal))
                            tree.goal_link_nodes.add(tree.add(added, to_goal))
                            register(len(tree.pose) - 1)
        if not search_until_max_iter and added is not None:
            best = tree.best_goal_node()
            if best is not None:
                return tree, best, it + 1
    return tree, tree.best_goal_node(), max_iter


def _insert_star(tree: Tree, xy, n, nearest, edge, connect_circle_dist, upstream_near=False):
    """Upstream ``choose_parent`` + ``rewire`` for the node ``edge`` ends on."""
    steer = tree.steer
    new = (float(edge.xy[-1, 0]), float(edge.xy[-1, 1]), float(edge.yaw[-1]))
    count = n + 1
    radius = connect_circle_dist * math.sqrt(math.log(count) / count)
    d2 = (xy[:n, 0] - new[0]) ** 2 + (xy[:n, 1] - new[1]) ** 2
    near = np.flatnonzero(d2 <= radius**2).tolist()
    if upstream_near:
        # ``[dist_list.index(d) for d in dist_list if d <= r**2]``: a node at
        # exactly the same distance as an earlier one is replaced by it.
        first: dict = {}
        for j, d in enumerate(d2.tolist()):
            first.setdefault(d, j)
        near = list(dict.fromkeys(first[d] for d in d2[near].tolist()))
    candidates = near if nearest in near or tree.upstream_tree else near + [nearest]
    costs = [(tree.cost[j] + steer.cost(tree.pose[j], new), j) for j in candidates]
    costs.sort()
    idx = None
    for cost, j in costs:
        if not math.isfinite(cost):
            break
        e = steer.path(tree.pose[j], new)
        if e is not None and tree.free(e):
            idx = tree.add(j, e)
            break
    if idx is None:
        return None
    new = tree.pose[idx]
    for j in near:
        if j == tree.parent[idx] or j == 0:
            continue
        if tree.cost[idx] + steer.cost(new, tree.pose[j]) >= tree.cost[j]:
            continue
        e = steer.path(new, tree.pose[j])
        if e is None:
            continue
        if tree.upstream_tree:
            if tree.free(e):
                tree.reparent_upstream(j, idx, e)
                xy[j] = tree.pose[j][:2]
            continue
        if not steer.exact:
            e = _close(e, tree.pose[j])
        if tree.cost[idx] + e.cost < tree.cost[j] and tree.free(e):
            tree.reparent(j, idx, e)
    return idx
