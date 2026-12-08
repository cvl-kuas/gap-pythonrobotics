"""Hybrid A* for a car-like robot, ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/HybridAStar/hybrid_a_star.py``, ``car.py`` and
``dynamic_programming_heuristic.py``.

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Same search as upstream: nodes are ``(x, y, yaw)`` grid cells holding a
continuous pose, expanded with ``n_steer + 1`` steering angles forward and
backward, a holonomic-with-obstacles Dijkstra heuristic, and a Reeds-Shepp
analytic expansion tried from every expanded node. Costs, motion order and
heap tie-breaking follow upstream, so the demo is reproduced sample for
sample.

Differences from upstream:

* Every resolution is an argument. Upstream's node expansion reads the
  module constants ``XY_GRID_RESOLUTION`` / ``YAW_GRID_RESOLUTION`` even when
  other values are passed to ``hybrid_a_star_planning``; here the arguments
  are used throughout (identical at the defaults).
* Open/closed sets are keyed by the ``(x, y, yaw)`` cell instead of
  upstream's flattened index, which aliases cells on the maximum-x border
  with the next row. The flattened index is still used to break heap ties,
  so the expansion order is upstream's wherever the index is unique.
* The collision check is vectorised (one KD-tree query per batch of poses)
  and Reeds-Shepp candidates are checked cheapest first, so only the ones
  that matter are sampled. The result is the same path upstream selects.
* A start or goal pose in collision, coincident start and goal, an exhausted
  open set and ``max_expansions`` are clean ``found: False`` exits (upstream
  never checks the start pose and has no expansion limit).
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from scipy.spatial import cKDTree

from . import _reeds_shepp as rs

_COLLISION_COST = 999999999  # upstream's heuristic for cells the DP never reached

#: 8-connected motion of the heuristic grid: (dx, dy, cost in cells).
_MOTION = (
    (1, 0, 1), (0, 1, 1), (-1, 0, 1), (0, -1, 1),
    (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
    (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
)


def pi_2_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class Car:
    """Rectangular car footprint, measured from the rear axle centre."""

    def __init__(self, wheelbase, width, front_length, rear_length, max_steer):
        if not wheelbase > 0.0:
            raise ValueError("wheelbase must be > 0")
        if not width > 0.0:
            raise ValueError("width must be > 0")
        if not front_length + rear_length > 0.0:
            raise ValueError("front_length + rear_length must be > 0")
        if not 0.0 < max_steer < math.pi / 2.0:
            raise ValueError("max_steer must be in (0, pi/2)")
        self.wb = float(wheelbase)
        self.w = float(width)
        self.lf = float(front_length)
        self.lb = float(rear_length)
        self.max_steer = float(max_steer)
        self.bubble_dist = (self.lf - self.lb) / 2.0  # rear axle → footprint centre
        self.bubble_r = float(np.hypot((self.lf + self.lb) / 2.0, self.w / 2.0))
        self.max_curvature = math.tan(self.max_steer) / self.wb


class CollisionChecker:
    """Upstream's ``check_car_collision`` for many poses at once."""

    def __init__(self, obstacles: np.ndarray, car: Car):
        self.obs = obstacles
        self.tree = cKDTree(obstacles)
        self.car = car

    def colliding(self, x, y, yaw) -> np.ndarray:
        """Boolean per pose: True when an obstacle point is inside the footprint."""
        x, y, yaw = (np.asarray(v, dtype=float) for v in (x, y, yaw))
        car = self.car
        c, s = np.cos(yaw), np.sin(yaw)
        centres = np.column_stack([x + car.bubble_dist * c, y + car.bubble_dist * s])
        hit = np.zeros(len(x), dtype=bool)
        # Cheap reject: poses with no obstacle anywhere near the bounding bubble.
        nearest, _ = self.tree.query(centres, k=1)
        near = np.nonzero(nearest <= car.bubble_r * (1.0 + 1e-9))[0]
        if len(near) == 0:
            return hit
        ids = self.tree.query_ball_point(centres[near], car.bubble_r)
        counts = np.fromiter((len(i) for i in ids), dtype=int, count=len(ids))
        if counts.sum() == 0:
            return hit
        pose = np.repeat(near, counts)
        obs = self.obs[np.concatenate([np.asarray(i, dtype=int) for i in ids])]
        tx, ty = obs[:, 0] - x[pose], obs[:, 1] - y[pose]
        rx = tx * c[pose] + ty * s[pose]  # obstacle in the base-link frame
        ry = -tx * s[pose] + ty * c[pose]
        inside = ~((rx > car.lf) | (rx < -car.lb) | (ry > car.w / 2.0) | (ry < -car.w / 2.0))
        hit[pose[inside]] = True
        return hit

    def free(self, x, y, yaw) -> bool:
        return not bool(self.colliding(x, y, yaw).any())


def distance_heuristic(gx, gy, obstacles, resolution, robot_radius):
    """Obstacle-aware 2D cost-to-goal in cells (upstream ``calc_distance_heuristic``).

    Returns ``({(ix, iy): cost}, n_cells_expanded)``. The Dijkstra below keeps
    upstream's motion order and update rule so the float sums are identical.
    """
    obs = obstacles / resolution
    min_x, min_y = round(float(obs[:, 0].min())), round(float(obs[:, 1].min()))
    max_x, max_y = round(float(obs[:, 0].max())), round(float(obs[:, 1].max()))
    x_w, y_w = round(max_x - min_x), round(max_y - min_y)
    if x_w <= 0 or y_w <= 0:
        return {}, min_x, min_y, x_w
    gxs, gys = np.meshgrid(np.arange(x_w) + min_x, np.arange(y_w) + min_y, indexing="ij")
    dist, _ = cKDTree(obs).query(np.column_stack([gxs.ravel(), gys.ravel()]).astype(float))
    blocked = (dist <= robot_radius / resolution).reshape(x_w, y_w).tolist()

    start = (round(gx / resolution), round(gy / resolution))
    open_set = {start: 0.0}
    closed: dict[tuple[int, int], float] = {}
    queue = [(0, (start[1] - min_y) * x_w + (start[0] - min_x), start)]
    while queue:
        _, _, cell = heapq.heappop(queue)
        if cell not in open_set:
            continue
        cost = open_set.pop(cell)
        closed[cell] = cost
        for dx, dy, dc in _MOTION:
            nx, ny = cell[0] + dx, cell[1] + dy
            nxt = (nx, ny)
            if nxt in closed:
                continue
            if nx < min_x or ny < min_y or nx >= max_x or ny >= max_y:
                continue
            if blocked[nx - min_x][ny - min_y]:
                continue
            ncost = cost + dc
            if nxt not in open_set or open_set[nxt] >= ncost:
                open_set[nxt] = ncost
                heapq.heappush(queue, (ncost, (ny - min_y) * x_w + (nx - min_x), nxt))
    return closed, min_x, min_y, x_w


class _Node:
    __slots__ = ("key", "direction", "xs", "ys", "yaws", "dirs", "steer", "parent", "cost")

    def __init__(self, key, direction, xs, ys, yaws, dirs, steer, parent, cost):
        self.key = key  # (x index, y index, yaw index)
        self.direction = direction  # True = forward
        self.xs, self.ys, self.yaws, self.dirs = xs, ys, yaws, dirs
        self.steer = steer
        self.parent = parent
        self.cost = cost


def _rs_course(lengths, modes, maxc, step, sx, sy, syaw):
    """Sample one Reeds-Shepp word (upstream ``generate_local_course`` + transform)."""
    ox = oy = oyaw = 0.0
    xs, ys, yaws, dirs = [], [], [], []
    for length, mode in zip(lengths, modes, strict=True):
        d = np.append(np.arange(0.0, length, step if length >= 0.0 else -step), length)
        if mode == "S":
            x = ox + d / maxc * math.cos(oyaw)
            y = oy + d / maxc * math.sin(oyaw)
            yaw = np.full(len(d), oyaw)
        else:
            ldx = np.sin(d) / maxc
            ldy = (1.0 - np.cos(d)) / (maxc if mode == "L" else -maxc)
            x = ox + math.cos(-oyaw) * ldx + math.sin(-oyaw) * ldy
            y = oy - math.sin(-oyaw) * ldx + math.cos(-oyaw) * ldy
            yaw = oyaw + (d if mode == "L" else -d)
        xs.append(x)
        ys.append(y)
        yaws.append(yaw)
        dirs.append(np.full(len(d), length > 0.0))
        ox, oy, oyaw = float(x[-1]), float(y[-1]), float(yaw[-1])
    lx, ly = np.concatenate(xs), np.concatenate(ys)
    c, s = math.cos(-syaw), math.sin(-syaw)
    yaw = (np.concatenate(yaws) + syaw + math.pi) % (2.0 * math.pi) - math.pi
    return c * lx + s * ly + sx, -s * lx + c * ly + sy, yaw, np.concatenate(dirs)


class Planner:
    def __init__(self, obstacles, xy_resolution, yaw_resolution, motion_resolution, n_steer,
                 car: Car, switch_back_cost, back_cost, steer_change_cost, steer_cost,
                 heuristic_weight):
        self.obs = obstacles
        self.xy_res = float(xy_resolution)
        self.yaw_res = float(yaw_resolution)
        self.step = float(motion_resolution)
        self.car = car
        self.sb_cost = float(switch_back_cost)
        self.back_cost = float(back_cost)
        self.steer_change_cost = float(steer_change_cost)
        self.steer_cost = float(steer_cost)
        self.h_cost = float(heuristic_weight)
        self.checker = CollisionChecker(obstacles, car)

        # upstream Config
        self.min_x = round(float(obstacles[:, 0].min()) / self.xy_res)
        self.min_y = round(float(obstacles[:, 1].min()) / self.xy_res)
        self.max_x = round(float(obstacles[:, 0].max()) / self.xy_res)
        self.max_y = round(float(obstacles[:, 1].max()) / self.xy_res)
        self.x_w = round(self.max_x - self.min_x)
        self.y_w = round(self.max_y - self.min_y)
        self.min_yaw = round(-math.pi / self.yaw_res) - 1

        steers = np.concatenate((np.linspace(-car.max_steer, car.max_steer, n_steer), [0.0]))
        self.inputs = [(float(st), d) for st in steers for d in (1, -1)]
        self.arc_l = self.xy_res * 1.5
        self.n_arc = len(np.arange(0, self.arc_l, self.step))

    # -- indices and costs -------------------------------------------------
    def _flat(self, key) -> int:
        """Upstream's ``calc_index`` (only used to order equal-cost heap entries)."""
        return ((key[2] - self.min_yaw) * self.x_w * self.y_w
                + (key[1] - self.min_y) * self.x_w + (key[0] - self.min_x))

    def _priority(self, node: _Node, h_dp) -> float:
        h = h_dp.get(node.key[:2])
        if h is None:
            return node.cost + _COLLISION_COST
        return node.cost + self.h_cost * h

    def _rs_cost(self, lengths, modes) -> float:
        car = self.car
        cost = 0.0
        for length in lengths:
            cost += length if length >= 0 else abs(length) * self.back_cost
        for a, b in zip(lengths, lengths[1:], strict=False):
            if a * b < 0.0:
                cost += self.sb_cost
        for mode in modes:
            if mode != "S":
                cost += self.steer_cost * abs(car.max_steer)
        u = [-car.max_steer if m == "R" else car.max_steer if m == "L" else 0.0 for m in modes]
        for a, b in zip(u, u[1:], strict=False):
            cost += self.steer_change_cost * abs(b - a)
        return cost

    # -- expansions --------------------------------------------------------
    def _analytic(self, current: _Node, goal):
        """Cheapest collision-free Reeds-Shepp connection to the goal, or None."""
        sx, sy, syaw = current.xs[-1], current.ys[-1], current.yaws[-1]
        maxc = self.car.max_curvature
        c, s = math.cos(syaw), math.sin(syaw)
        dx, dy = goal[0] - sx, goal[1] - sy
        try:
            cands = rs._candidates((c * dx + s * dy) * maxc, (-s * dx + c * dy) * maxc,
                                   goal[2] - syaw, self.step * maxc)
        except rs.StepTooLarge:
            return None
        costed = [(self._rs_cost([v / maxc for v in lengths], modes), i, lengths, modes)
                  for i, (lengths, modes) in enumerate(cands)]
        for cost, _, lengths, modes in sorted(costed, key=lambda t: (t[0], t[1])):
            x, y, yaw, dirs = _rs_course(lengths, modes, maxc, self.step * maxc, sx, sy, syaw)
            if self.checker.free(x, y, yaw):
                return _Node(current.key, current.direction, x[1:].tolist(), y[1:].tolist(),
                             yaw[1:].tolist(), dirs[1:].tolist(), 0.0, current.key,
                             current.cost + cost)
        return None

    def _neighbours(self, current: _Node):
        x0, y0, yaw0 = current.xs[-1], current.ys[-1], current.yaws[-1]
        wb, step, n = self.car.wb, self.step, self.n_arc
        prims = []
        for steer, d in self.inputs:
            x, y, yaw = x0, y0, yaw0
            dist = step * d
            turn = dist * math.tan(steer) / wb
            xs, ys, yaws = [], [], []
            for _ in range(n):
                x += dist * math.cos(yaw)
                y += dist * math.sin(yaw)
                yaw = pi_2_pi(yaw + turn)
                xs.append(x)
                ys.append(y)
                yaws.append(yaw)
            prims.append((xs, ys, yaws))
        flat = np.array(prims)  # (n_inputs, 3, n)
        hit = self.checker.colliding(flat[:, 0].ravel(), flat[:, 1].ravel(),
                                     flat[:, 2].ravel()).reshape(len(prims), n).any(axis=1)
        for (steer, d), (xs, ys, yaws), collides in zip(self.inputs, prims, hit, strict=True):
            if collides:
                continue
            xi, yi = round(xs[-1] / self.xy_res), round(ys[-1] / self.xy_res)
            if not (self.min_x <= xi <= self.max_x and self.min_y <= yi <= self.max_y):
                continue
            forward = d == 1
            added = 0.0
            if forward != current.direction:
                added += self.sb_cost
            added += self.steer_cost * abs(steer)
            added += self.steer_change_cost * abs(current.steer - steer)
            yield _Node((xi, yi, round(yaws[-1] / self.yaw_res)), forward, xs, ys, yaws,
                        [forward] * n, steer, current.key, current.cost + added + self.arc_l)

    # -- search ------------------------------------------------------------
    def plan(self, start, goal, max_expansions=None):
        """Returns ``(x, y, yaw, directions, cost, expanded, reason)``; x is None on failure."""
        start = [float(start[0]), float(start[1]), pi_2_pi(float(start[2]))]
        goal = [float(goal[0]), float(goal[1]), pi_2_pi(float(goal[2]))]
        if not self.checker.free([start[0]], [start[1]], [start[2]]):
            return None, None, None, None, 0.0, 0, "start pose is in collision"
        if not self.checker.free([goal[0]], [goal[1]], [goal[2]]):
            return None, None, None, None, 0.0, 0, "goal pose is in collision"
        if start == goal:
            return [start[0]], [start[1]], [start[2]], [True], 0.0, 0, "ok"

        def key_of(pose):
            return (round(pose[0] / self.xy_res), round(pose[1] / self.xy_res),
                    round(pose[2] / self.yaw_res))

        h_dp, *_ = distance_heuristic(goal[0], goal[1], self.obs, self.xy_res, self.car.bubble_r)
        start_node = _Node(key_of(start), True, [start[0]], [start[1]], [start[2]], [True],
                           0.0, None, 0)
        open_set = {start_node.key: start_node}
        closed: dict[tuple[int, int, int], _Node] = {}
        queue = [(self._priority(start_node, h_dp), self._flat(start_node.key), start_node.key)]
        expanded = 0
        final = None
        while True:
            if not open_set:
                return None, None, None, None, 0.0, expanded, "no path: open set exhausted"
            _, _, key = heapq.heappop(queue)
            if key not in open_set:
                continue
            if max_expansions is not None and expanded >= max_expansions:
                return (None, None, None, None, 0.0, expanded,
                        f"no path within max_expansions={max_expansions}")
            current = open_set.pop(key)
            closed[key] = current
            expanded += 1

            final = self._analytic(current, goal)
            if final is not None:
                break

            for nb in self._neighbours(current):
                if nb.key in closed:
                    continue
                known = open_set.get(nb.key)
                if known is None or known.cost > nb.cost:
                    heapq.heappush(queue, (self._priority(nb, h_dp), self._flat(nb.key), nb.key))
                    open_set[nb.key] = nb

        chain = [final]
        parent = final.parent
        while parent is not None:
            node = closed[parent]
            chain.append(node)
            parent = node.parent
        xs, ys, yaws, dirs = [], [], [], []
        for node in reversed(chain):
            xs.extend(node.xs)
            ys.extend(node.ys)
            yaws.extend(node.yaws)
            dirs.extend(node.dirs)
        dirs[0] = dirs[1]  # upstream: the start sample takes the first motion's direction
        return xs, ys, yaws, dirs, float(final.cost), expanded, "ok"
