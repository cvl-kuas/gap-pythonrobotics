"""Probabilistic road map (PRM) planner ported from PythonRobotics.

Source: ``PathPlanning/ProbabilisticRoadMap/probabilistic_road_map.py``
(https://github.com/AtsushiSakai/PythonRobotics).
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Same pipeline as upstream: rejection-sample free points in a box, link each
to its nearest collision-free neighbours (at most ``n_neighbors``, each
shorter than ``max_edge_len``), run Dijkstra from start to goal. Samples are
drawn from the generator in upstream's order (x then y), so with the default
bounds the same seed yields the same sample points as upstream.

Deliberate deviations:

- Edges are checked with the exact point-to-segment distance. Upstream
  probes the edge every ``robot_radius``, which lets an edge pass an
  obstacle point at ~0.87 robot radii.
- The road map is undirected (an edge found from either end is usable from
  both); upstream's is directed.
- Exactly ``n_samples`` points are sampled (upstream: ``N_SAMPLE + 1``), the
  sampling box can be passed as ``bounds``, Dijkstra uses a heap, and
  sampling gives up cleanly when the box has (almost) no free space.
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from scipy.spatial import cKDTree

from ._collision import segments_free


def _sample_free(rng, bounds, n_samples, obstacle_tree, robot_radius):
    min_x, min_y, max_x, max_y = bounds
    accepted = np.empty((0, 2))
    drawn = 0
    budget = 200 * n_samples + 1000
    while len(accepted) < n_samples and drawn < budget:
        batch = rng.random((max(n_samples - len(accepted), 16), 2))
        drawn += len(batch)
        pts = batch * [max_x - min_x, max_y - min_y] + [min_x, min_y]
        if obstacle_tree is not None:
            dist, _ = obstacle_tree.query(pts)
            pts = pts[dist > robot_radius]
        accepted = np.vstack([accepted, pts])
    return accepted[:n_samples] if len(accepted) >= n_samples else None


def _road_map(nodes, centres, radii, n_neighbors, max_edge_len):
    n = len(nodes)
    tree = cKDTree(nodes)
    adjacency: list[dict[int, float]] = [{} for _ in range(n)]
    for i in range(n):
        k, checked, found = min(n, 2 * n_neighbors + 1), 1, 0
        while True:
            dist, idx = tree.query(nodes[i], k=k)
            cand, cd = idx[checked:k], dist[checked:k]
            short = cd < max_edge_len
            free = segments_free(nodes[cand[short]], nodes[i], centres, radii)
            for j, d in zip(cand[short][free].tolist(), cd[short][free].tolist(), strict=True):
                if found >= n_neighbors:
                    break
                found += 1
                adjacency[i][j] = d
                adjacency[j][i] = d
            if found >= n_neighbors or k == n or not short.all():
                break
            checked, k = k, min(n, 2 * k)
    return adjacency


def _dijkstra(adjacency, start: int, goal: int):
    cost = {start: 0.0}
    parent = {start: -1}
    closed = set()
    heap = [(0.0, start)]
    while heap:
        c, current = heapq.heappop(heap)
        if current in closed:
            continue
        closed.add(current)
        if current == goal:
            path = []
            while current != -1:
                path.append(current)
                current = parent[current]
            return path[::-1], len(closed)
        for nxt, d in adjacency[current].items():
            if nxt not in closed and c + d < cost.get(nxt, math.inf):
                cost[nxt] = c + d
                parent[nxt] = current
                heapq.heappush(heap, (c + d, nxt))
    return None, len(closed)


def prm(start, goal, centres, radii, bounds, *, robot_radius, n_samples, n_neighbors,
        max_edge_len, rng):
    """Returns ``(path or None, expanded road-map nodes, reason)``."""
    obstacle_tree = cKDTree(centres) if len(centres) else None
    samples = _sample_free(rng, bounds, n_samples, obstacle_tree, robot_radius)
    if samples is None:
        return None, 0, "could not sample enough free points inside the bounds"
    nodes = np.vstack([samples, start, goal])
    adjacency = _road_map(nodes, centres, radii, n_neighbors, max_edge_len)
    idx, expanded = _dijkstra(adjacency, len(nodes) - 2, len(nodes) - 1)
    if idx is None:
        return None, expanded, "no path: the road map does not connect start and goal"
    return nodes[idx].tolist(), expanded, "ok"
