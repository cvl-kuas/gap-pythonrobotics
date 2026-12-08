"""Bug planners ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/BugPlanning/bug.py`` (Sarim Mehdi).
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The three planners are upstream's, move for move: the robot steps one cell
towards the goal (diagonally while both coordinates differ) until it lands
on a boundary cell, i.e. a free cell 8-adjacent to an obstacle; it then
walks the boundary with 4-connected moves, preferring +x, +y, -x, -y and
never revisiting a cell, until the variant's leave condition holds.

Differences from upstream: obstacle and boundary cells are sets instead of
lists; a walk that upstream would repeat forever (boundary dead end, goal
never reached) ends with a reason, as does one longer than ``max_steps``;
a step towards the goal that would enter an obstacle cell ends the walk too
(upstream's bug1 takes it, straight through the wall, when the cell it
leaves the boundary from faces the obstacle, e.g. a goal inside a closed box);
Bug1's path keeps the lap around the obstacle by default (see ``bug1``).
"""

from __future__ import annotations

import math

from ._grid import Grid

VARIANTS = ("bug0", "bug1", "bug2")
LAPS = ("driven", "upstream")

_RING = ((1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0))
_FOLLOW = ((1, 0), (0, 1), (-1, 0), (0, -1))
STUCK = "stuck: dead end while following an obstacle boundary"
BLOCKED = "stuck: the step towards the goal enters an obstacle"
LIMIT = "max_steps reached"


def _sign(v: int) -> int:
    return (v > 0) - (v < 0)


class _Bug:
    def __init__(self, grid: Grid, start, goal, max_steps):
        occ = grid.occupied
        self.obstacles = {(int(x), int(y)) for x, y in zip(*occ.nonzero(), strict=True)}
        self.boundary = set()
        for x, y in self.obstacles:
            for dx, dy in _RING:
                cell = (x + dx, y + dy)
                if grid.is_free(cell):
                    self.boundary.add(cell)
        self.goal = goal
        self.path = [start]
        self.max_steps = max_steps

    def toward_goal(self, cell=None):
        x, y = self.path[-1] if cell is None else cell
        return (x + _sign(self.goal[0] - x), y + _sign(self.goal[1] - y))

    def next_boundary(self, visited):
        """Next unvisited boundary cell, or the current cell and ``True``."""
        x, y = self.path[-1]
        for dx, dy in _FOLLOW:
            cell = (x + dx, y + dy)
            if cell in self.boundary and cell not in visited:
                return cell, False
        return (x, y), True


def bug0(grid: Grid, start, goal, max_steps=10000):
    """Leave the boundary as soon as the step towards the goal is free."""
    b = _Bug(grid, start, goal, max_steps)
    following = start in b.boundary
    visited = set()
    for _ in range(max_steps):
        if b.path[-1] == goal:
            return b.path, True, "ok"
        if not following:
            cand = b.toward_goal()
            if cand in b.obstacles:
                return b.path, False, BLOCKED
            b.path.append(cand)
            if cand in b.boundary:
                visited = {cand}
                following = True
        elif b.toward_goal() not in b.obstacles:
            following = False
        else:
            cand, dead_end = b.next_boundary(visited)
            if dead_end:
                return b.path, False, STUCK
            b.path.append(cand)
            visited.add(cand)
    return b.path, b.path[-1] == goal, "ok" if b.path[-1] == goal else LIMIT


def bug1(grid: Grid, start, goal, max_steps=10000, lap="driven"):
    """Circle the obstacle, then leave from the boundary cell nearest the goal.

    Upstream erases the first lap from its path once the lap is complete,
    which leaves a jump from the cell before the obstacle to the last cell
    of the lap. ``lap="driven"`` keeps every cell the robot drove over;
    ``lap="upstream"`` reproduces upstream's path.
    """
    b = _Bug(grid, start, goal, max_steps)
    following = start in b.boundary
    visited: list = []
    exit_cell, best = None, math.inf
    second_round = False
    for _ in range(max_steps):
        if b.path[-1] == goal:
            return b.path, True, "ok"
        if not following:
            cand = b.toward_goal()
            if cand in b.obstacles:
                return b.path, False, BLOCKED
            b.path.append(cand)
            if cand in b.boundary:
                visited = [cand]
                following = True
                best, second_round = math.inf, False
            continue
        cand, dead_end = b.next_boundary(set(visited))
        d = math.dist(cand, goal)
        if d < best and not second_round:
            exit_cell, best = cand, d
        if dead_end and second_round and cand != exit_cell:
            return b.path, False, STUCK
        if dead_end and not second_round:
            # Lap complete: go round again, this time only as far as the exit.
            second_round = True
            if lap == "upstream" and visited:
                del b.path[-len(visited):]
            visited = []
        if cand != b.path[-1]:
            b.path.append(cand)
        visited.append(cand)
        if cand == exit_cell and second_round:
            following = False
    return b.path, b.path[-1] == goal, "ok" if b.path[-1] == goal else LIMIT


def bug2(grid: Grid, start, goal, max_steps=10000):
    """Leave the boundary where it meets the start-goal line again."""
    b = _Bug(grid, start, goal, max_steps)
    hits = []
    cell = start
    while cell != goal:
        cell = b.toward_goal(cell)
        if cell in b.boundary:
            hits.append(cell)
    following = start in b.boundary
    visited = set()
    for _ in range(max_steps):
        if b.path[-1] == goal:
            return b.path, True, "ok"
        if not following:
            cand = b.toward_goal()
            if cand in b.obstacles:
                return b.path, False, BLOCKED
            b.path.append(cand)
            if cand in b.boundary:
                visited = {cand}
                if hits:
                    del hits[0]
                following = True
            continue
        cand, dead_end = b.next_boundary(visited)
        if dead_end and cand not in hits:
            return b.path, False, STUCK
        if not dead_end:
            b.path.append(cand)
            visited.add(cand)
        if cand in hits:
            hits.remove(cand)
            following = False
    return b.path, b.path[-1] == goal, "ok" if b.path[-1] == goal else LIMIT
