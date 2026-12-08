"""RRT* in the joint space of a DH-parameter arm among spheres, from PythonRobotics.

Source: ``ArmNavigation/rrt_star_seven_joint_arm_control/
rrt_star_seven_joint_arm_control.py``
(https://github.com/AtsushiSakai/PythonRobotics).
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Nodes are joint vectors, edges straight joint-space segments sampled every
``path_resolution`` rad, obstacles spheres ``[x, y, z, radius]`` in the base
frame. The arm is the chain of DH frame origins from ``_dh.frames``.

``variant="upstream"`` follows upstream statement for statement and, fed
the same random numbers, returns the same path. It keeps these upstream
defects, which ``variant="standard"`` (the default) fixes:

- **collision** is tested on the DH frame origins only, so a link can pass
  straight through a sphere between two joints; standard tests every link
  segment;
- **steer** advances in whole ``path_resolution`` steps and never moves the
  node the last fraction, so a node sits up to one step short of where its
  cost says it is (and ``floor(0.3 / 0.1) == 2`` makes the default
  ``expand_dis`` step 0.2 rad); standard moves exactly
  ``min(expand_dis, distance)``;
- **rewire** replaces the rewired node by a new object, so its children keep
  pointing at the stale one and their costs are never updated, and it
  propagates costs from the wrong node; standard re-parents in place and
  propagates through the subtree;
- a new node is dropped when no tree node lies within the near radius;
  with exact steering the nearest node sits on the rim of that ball, so
  standard always keeps it as a parent candidate;
- the goal is connected through the lowest-cost node near it rather than
  the one giving the shortest total path; near nodes are looked up by
  distance value, which returns the first of several equidistant nodes.

Both variants return the path start → goal (upstream builds it goal →
start and discards its ``reversed`` call), draw from
``numpy.random.default_rng(seed)`` (upstream: the global ``random`` and
``numpy.random``), sample each joint within its own limits (upstream: one
scalar range for all joints), and report a colliding or out-of-limits start
or goal instead of planning from it.
"""

from __future__ import annotations

import math

import numpy as np

from . import _dh


def check_spheres(obstacles):
    obs = np.asarray(obstacles, dtype=float)
    if obs.size == 0:
        return np.zeros((0, 4))
    if obs.ndim != 2 or obs.shape[1] != 4 or not np.all(np.isfinite(obs)):
        raise ValueError("obstacles must be a list of [x, y, z, radius]")
    if np.any(obs[:, 3] <= 0):
        raise ValueError("obstacle radii must be > 0")
    return obs


def arm_points(table, q):
    """``(N + 1, 3)`` origins of the DH frames at joint vector ``q`` (upstream ``get_points``)."""
    table = table.copy()
    table[:, 0] = q
    return np.array([t[:3, 3] for t in _dh.frames(table)])


def configuration_free(table, q, spheres, links=True):
    """True iff the arm at ``q`` touches no sphere.

    ``links=False`` is upstream's test: only the frame origins are checked.
    """
    if len(spheres) == 0:
        return True
    pts = arm_points(table, q)
    centres, radii = spheres[:, :3], spheres[:, 3]
    if links:
        a, b = pts[:-1, None, :], pts[1:, None, :]
        ab = b - a
        denom = np.sum(ab * ab, axis=2)
        t = np.sum((centres[None] - a) * ab, axis=2) / np.where(denom > 0, denom, 1.0)
        closest = a + np.clip(t, 0.0, 1.0)[..., None] * ab
        d2 = np.sum((closest - centres[None]) ** 2, axis=2)
    else:
        d2 = np.sum((pts[:, None, :] - centres[None]) ** 2, axis=2)
    return bool(np.all(d2 > radii[None] ** 2))


class _Node:
    __slots__ = ("x", "path_x", "parent", "cost")

    def __init__(self, x):
        self.x = x
        self.path_x = []
        self.parent = None
        self.cost = 0.0


def _dist(a, b):
    return float(np.sqrt(np.sum((np.asarray(b, dtype=float) - np.asarray(a, dtype=float)) ** 2)))


class _Planner:
    def __init__(self, table, spheres, limits, goal, expand_dis, path_resolution,
                 goal_sample_rate, connect_circle_dist, upstream, rng):
        self.table = table
        self.spheres = spheres
        self.lo, self.hi = limits[:, 0], limits[:, 1]
        self.goal = goal
        self.expand_dis = expand_dis
        self.path_resolution = path_resolution
        self.goal_sample_rate = goal_sample_rate
        self.connect_circle_dist = connect_circle_dist
        self.upstream = upstream
        self.rng = rng
        self.nodes = []

    # -- primitives ---------------------------------------------------------

    def sample(self):
        if int(self.rng.integers(0, 101)) > self.goal_sample_rate:
            return self.lo + (self.hi - self.lo) * self.rng.random(len(self.goal))
        return self.goal

    def steer(self, from_node, to_x, extend_length=math.inf):
        start = np.array(from_node.x, dtype=float)
        end = np.asarray(to_x, dtype=float)
        d = _dist(start, end)
        extend_length = min(extend_length, d)
        n_expand = math.floor(extend_length / self.path_resolution)
        new = _Node(start)
        new.path_x = [start]
        if d > 0:
            u = (end - start) / d
            x = start
            for _ in range(n_expand):
                x = x + u * self.path_resolution
                new.path_x.append(x)
            if self.upstream:
                new.x = x
                if _dist(x, end) <= self.path_resolution:
                    new.path_x.append(end)
            else:
                new.x = end if extend_length >= d else start + u * extend_length
                new.path_x.append(new.x)
        new.parent = from_node
        return new

    def edge_free(self, node):
        return all(configuration_free(self.table, q, self.spheres, links=not self.upstream)
                   for q in node.path_x)

    def near_indices(self, new):
        nnode = len(self.nodes) + 1
        r = min(self.connect_circle_dist * math.sqrt(math.log(nnode) / nnode), self.expand_dis)
        dist_list = [float(np.sum((n.x - new.x) ** 2)) for n in self.nodes]
        if self.upstream:  # first index holding each distance value, repeats kept
            return [dist_list.index(d) for d in dist_list if d <= r ** 2]
        return [i for i, d in enumerate(dist_list) if d <= r ** 2]

    # -- RRT* steps -----------------------------------------------------------

    def choose_parent(self, new, near_inds):
        if not near_inds:
            return None
        costs = []
        for i in near_inds:
            near = self.nodes[i]
            edge = self.steer(near, new.x)
            costs.append(near.cost + _dist(near.x, new.x) if self.edge_free(edge) else math.inf)
        min_cost = min(costs)
        if min_cost == math.inf:
            return None
        parent = self.nodes[near_inds[costs.index(min_cost)]]
        new = self.steer(parent, new.x)
        new.cost = min_cost
        return new

    def rewire(self, new, near_inds):
        for i in near_inds:
            near = self.nodes[i]
            edge = self.steer(new, near.x)
            edge.cost = new.cost + _dist(new.x, near.x)
            if not (self.edge_free(edge) and near.cost > edge.cost):
                continue
            if self.upstream:
                self.nodes[i] = edge
                self._propagate(new)
            else:
                near.parent, near.cost, near.path_x = new, edge.cost, edge.path_x
                self._propagate(near)

    def _propagate(self, parent):
        if self.upstream:  # depth-first in node order, as upstream's recursion
            def visit(p):
                for node in self.nodes:
                    if node.parent is p:
                        node.cost = p.cost + _dist(p.x, node.x)
                        visit(node)
            visit(parent)
            return
        stack = [parent]
        while stack:
            p = stack.pop()
            for node in self.nodes:
                if node.parent is p:
                    node.cost = p.cost + _dist(p.x, node.x)
                    stack.append(node)

    def best_goal_index(self):
        dists = [float(np.linalg.norm(n.x - self.goal)) for n in self.nodes]
        if self.upstream:
            candidates = [dists.index(d) for d in dists if d <= self.expand_dis]
        else:
            candidates = [i for i, d in enumerate(dists) if d <= self.expand_dis]
        safe = [i for i in candidates if self.edge_free(self.steer(self.nodes[i], self.goal))]
        if not safe:
            return None
        if self.upstream:
            min_cost = min(self.nodes[i].cost for i in safe)
            return next(i for i in safe if self.nodes[i].cost == min_cost)
        return min(safe, key=lambda i: self.nodes[i].cost + dists[i])

    def final_course(self, index):
        path = [self.goal]
        node = self.nodes[index]
        while node.parent is not None:
            path.append(node.x)
            node = node.parent
        path.append(node.x)
        path.reverse()
        if not self.upstream and _dist(path[-2], path[-1]) == 0.0:
            path.pop()  # the tree already holds the goal itself
        return path


def plan(table, start, goal, spheres, limits, expand_dis, path_resolution, goal_sample_rate,
         connect_circle_dist, max_iter, search_until_max_iter, variant, seed):
    """Returns ``(found, path, iterations, reason)``; ``path`` is a list of arrays."""
    upstream = variant == "upstream"
    for name, q in (("start", start), ("goal", goal)):
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            return False, [], 0, f"{name} configuration is outside the joint limits"
        if not configuration_free(table, q, spheres, links=not upstream):
            return False, [], 0, f"{name} configuration collides with an obstacle"

    planner = _Planner(table, spheres, limits, goal, expand_dis, path_resolution,
                       goal_sample_rate, connect_circle_dist, upstream,
                       np.random.default_rng(seed))
    planner.nodes = [_Node(start)]
    iterations = 0
    for _ in range(max_iter):
        iterations += 1
        rnd = planner.sample()
        dlist = [float(np.sum((n.x - rnd) ** 2)) for n in planner.nodes]
        nearest_ind = dlist.index(min(dlist))
        new = planner.steer(planner.nodes[nearest_ind], rnd, expand_dis)
        if planner.edge_free(new):
            near_inds = planner.near_indices(new)
            if not upstream and nearest_ind not in near_inds:
                # A full-length step puts the nearest node on the rim of the near ball,
                # where rounding decides; it is always a valid parent.
                near_inds.append(nearest_ind)
            new = planner.choose_parent(new, near_inds)
            if new is not None:
                planner.nodes.append(new)
                planner.rewire(new, near_inds)
        if not search_until_max_iter and new is not None:
            index = planner.best_goal_index()
            if index is not None:
                return True, planner.final_course(index), iterations, "ok"
    index = planner.best_goal_index()
    if index is not None:
        return True, planner.final_course(index), iterations, "ok"
    return False, [], iterations, f"no path found within {max_iter} iterations"
