"""spacetime-planning tool bundle — grid planning with time as a dimension.

Thin typed ``@tool`` wrappers; the algorithms (space-time A*, safe-interval
path planning, prioritised multi-robot planning) live in ``_spacetime.py``.
Pure numpy, CPU only.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _spacetime as st

_TAGS = ("planning", "navigation", "multi-robot", "cpu")


class SpaceTimePath(TypedDict):
    found: bool  # True iff the path reaches the goal cell by max_time
    path: list[list[int]]  # [[x, y, t], ...] one entry per time step t = 0 .. arrival_time (waits repeat the cell); [] when not found
    arrival_time: int  # time step at which the goal cell is reached (0 when not found)
    expanded: int  # number of search nodes expanded
    reason: str  # "ok", or why no path was returned


class MultiRobotPaths(TypedDict):
    found: bool  # True iff every robot has a path
    paths: list[list[list[int]]]  # paths[i] = [[x, y, t], ...] for robots[i] (input order); [] for a robot that was not planned
    arrival_times: list[int]  # arrival step of each robot (input order; -1 if not planned)
    order: list[int]  # robot indices in the order they were planned (highest priority first)
    makespan: int  # latest arrival step over all robots (0 when not found)
    sum_of_costs: int  # sum of the arrival steps (0 when not found)
    expanded: int  # search nodes expanded over all robots
    reason: str  # "ok", or "robot <i>: <why its search failed>"


class ObstacleTrajectories(TypedDict):
    trajectories: list[list[list[int]]]  # one [[x, y], ...] per obstacle, cell at t = 0 .. t_max
    count: int  # number of obstacles generated


def _single(search, grid_size, start, goal, static_obstacles, dynamic_obstacles,
            max_time, after_end, **kwargs) -> SpaceTimePath:
    size = st.as_grid_size(grid_size)
    max_time = st.check_max_time(max_time)
    s, g = st.as_cell(start, "start"), st.as_cell(goal, "goal")
    table = st.build_reservations(size, max_time + 2, static_obstacles or [],
                                  dynamic_obstacles or [], after_end)
    path, expanded, reason = search(table, s, g, max_time, **kwargs)
    if path is None:
        return {"found": False, "path": [], "arrival_time": 0, "expanded": expanded,
                "reason": reason}
    return {"found": True, "path": [list(p) for p in path], "arrival_time": path[-1][2],
            "expanded": expanded, "reason": "ok"}


@tool(name="spacetime-planning.space_time_a_star",
      summary="Time-optimal path on a 2D grid among moving obstacles with space-time A*.",
      tags=_TAGS)
def space_time_a_star(
    grid_size: list[int],
    start: list[int],
    goal: list[int],
    static_obstacles: list[list[int]] | None = None,
    dynamic_obstacles: list[list[list[int]]] | None = None,
    max_time: int = 100,
    after_end: str = "stay",
    hold_goal: bool = False,
) -> SpaceTimePath:
    """A* over (x, y, t): 4-connected moves or a wait, one cell per time step.

    Args:
        grid_size: ``[nx, ny]`` number of cells; valid cells are
            ``0 <= x < nx``, ``0 <= y < ny``.
        start: ``[x, y]`` start cell (occupied by the robot at ``t = 0``).
        goal: ``[x, y]`` goal cell.
        static_obstacles: ``[[x, y], ...]`` cells blocked at every time step.
        dynamic_obstacles: One trajectory per obstacle, ``[[x, y], ...]``
            giving its cell at ``t = 0, 1, 2, ...`` [steps]. Trajectories may
            have different lengths.
        max_time: Latest allowed arrival time [steps]. Upstream's
            ``time_limit = T`` is ``max_time = T - 2``.
        after_end: What an obstacle does after its trajectory ends:
            ``"stay"`` on its last cell forever, or ``"vanish"`` (upstream).
        hold_goal: If True the goal only counts once it stays unreserved from
            the arrival step on, so the robot can park there.

    The robot may be in a cell at step ``t >= 1`` only if no obstacle is in it
    at ``t`` or ``t + 1`` and none was in it at ``t - 1``; this rules out
    vertex conflicts, swaps and following directly behind an obstacle.
    """
    return _single(st.space_time_a_star, grid_size, start, goal, static_obstacles,
                   dynamic_obstacles, max_time, after_end, hold_goal=hold_goal)


@tool(name="spacetime-planning.safe_interval",
      summary="Time-optimal path on a 2D grid among moving obstacles with safe-interval planning (SIPP).",
      tags=_TAGS)
def safe_interval(
    grid_size: list[int],
    start: list[int],
    goal: list[int],
    static_obstacles: list[list[int]] | None = None,
    dynamic_obstacles: list[list[list[int]]] | None = None,
    max_time: int = 100,
    after_end: str = "stay",
    hold_goal: bool = False,
    variant: str = "corrected",
) -> SpaceTimePath:
    """Safe-interval path planning; same arrival time as space-time A*, fewer expansions.

    Arguments as for ``spacetime-planning.space_time_a_star``, plus:

    Args:
        variant: ``"corrected"`` lets the robot leave a cell on the last step
            of the cell's safe interval, which makes the result time-optimal
            under the shared conflict rule. ``"upstream"`` reproduces
            PythonRobotics, which requires one spare step and may arrive
            later or find no path.
    """
    return _single(st.safe_interval, grid_size, start, goal, static_obstacles,
                   dynamic_obstacles, max_time, after_end, hold_goal=hold_goal,
                   variant=variant)


def _robot(entry, i) -> tuple[tuple[int, int], tuple[int, int]]:
    if isinstance(entry, dict):
        if "start" not in entry or "goal" not in entry:
            raise ValueError(f'robots[{i}] needs "start" and "goal"')
        start, goal = entry["start"], entry["goal"]
    else:
        if len(entry) != 2:
            raise ValueError(f"robots[{i}] must be {{start, goal}} or [[sx, sy], [gx, gy]]")
        start, goal = entry
    return st.as_cell(start, f"robots[{i}] start"), st.as_cell(goal, f"robots[{i}] goal")


@tool(name="spacetime-planning.priority_based",
      summary="Collision-free grid paths for several robots by prioritised space-time planning.",
      tags=_TAGS)
def priority_based(
    grid_size: list[int],
    robots: list,
    static_obstacles: list[list[int]] | None = None,
    dynamic_obstacles: list[list[list[int]]] | None = None,
    planner: str = "space_time_a_star",
    max_time: int = 100,
    priority: str = "given",
    at_goal: str = "stay",
    start_hold: int = 10,
    after_end: str = "stay",
    variant: str = "corrected",
) -> MultiRobotPaths:
    """Plan robots one at a time; each treats the earlier paths as moving obstacles.

    Args:
        grid_size: ``[nx, ny]`` number of cells.
        robots: One entry per robot, ``{"start": [x, y], "goal": [x, y]}`` or
            ``[[sx, sy], [gx, gy]]``, highest priority first.
        static_obstacles: ``[[x, y], ...]`` cells blocked at every time step.
        dynamic_obstacles: Obstacle trajectories, as for ``space_time_a_star``.
        planner: Single-robot planner, ``"space_time_a_star"`` or
            ``"safe_interval"``.
        max_time: Latest allowed arrival time of any robot [steps].
        priority: ``"given"`` plans in list order; ``"longest_first"``
            (upstream) plans the robots with the largest straight-line
            start-goal distance first. ``paths`` stay in input order.
        at_goal: ``"stay"`` keeps an arrived robot on its goal cell as an
            obstacle; ``"vanish"`` (upstream) frees the cell one step after
            arrival.
        start_hold: Steps ``0 .. start_hold`` during which the start cells of
            robots that have not planned yet are kept clear [steps, >= 1].
        after_end: Obstacle behaviour after its trajectory ends.
        variant: Passed to the ``safe_interval`` planner.

    Robots never share a cell, never swap cells and never enter a cell in the
    step right after another robot left it. Prioritised planning is not
    complete: a solvable instance can fail for one priority order.
    """
    size = st.as_grid_size(grid_size)
    max_time = st.check_max_time(max_time)
    pairs = [_robot(entry, i) for i, entry in enumerate(robots)]
    table = st.build_reservations(size, max_time + 2, static_obstacles or [],
                                  dynamic_obstacles or [], after_end)
    extra = {"variant": variant} if planner == "safe_interval" else {}
    paths, order, expanded, reason = st.priority_based(
        table, pairs, max_time, planner=planner, priority=priority, at_goal=at_goal,
        start_hold=start_hold, **extra)
    found = reason == "ok"
    arrivals = [p[-1][2] if p else -1 for p in paths]
    return {"found": found,
            "paths": [[list(c) for c in p] if p else [] for p in paths],
            "arrival_times": arrivals,
            "order": order,
            "makespan": max(arrivals, default=0) if found else 0,
            "sum_of_costs": sum(arrivals) if found else 0,
            "expanded": expanded,
            "reason": reason}


@tool(name="spacetime-planning.random_dynamic_obstacles",
      summary="Generate moving-obstacle trajectories on a grid (random walk, sweeping column or corridor wall).",
      tags=_TAGS)
def random_dynamic_obstacles(
    grid_size: list[int],
    n: int = 40,
    t_max: int = 98,
    seed: int | None = None,
    arrangement: str = "random",
    avoid_points: list[list[int]] | None = None,
) -> ObstacleTrajectories:
    """Obstacle trajectories in the format the planners take as ``dynamic_obstacles``.

    Args:
        grid_size: ``[nx, ny]`` number of cells.
        n: Number of obstacles requested.
        t_max: Last time step of every trajectory [steps]; each has
            ``t_max + 1`` cells. Upstream's ``time_limit = T`` is
            ``t_max = T - 2``.
        seed: Seed for ``"random"``; the other arrangements are deterministic.
        arrangement: ``"random"`` — random start, then each step stay with
            probability 0.8 or move to a 4-neighbour. ``"side_to_side"``
            (upstream ``ARRANGEMENT1``) — one obstacle per row
            ``y = 0 .. min(n, ny) - 1`` starting at ``x = nx // 2``, moving
            one cell in x every other step and bouncing off the walls.
            ``"narrow_corridor"`` — standing obstacles at ``x = nx // 2`` on
            rows ``y <= n`` except ``y = ny // 2``.
        avoid_points: ``[[x, y], ...]`` cells the ``"random"`` obstacles never
            enter (robot starts and goals).
    """
    size = st.as_grid_size(grid_size)
    if int(n) != n or n < 0:
        raise ValueError("n must be a non-negative integer")
    if n > size[0] * size[1]:
        raise ValueError("more obstacles than grid cells")
    if int(t_max) != t_max or t_max < 0:
        raise ValueError("t_max must be a non-negative integer")
    n, t_max = int(n), int(t_max)
    if arrangement == "random":
        avoid = set(st.as_cells(avoid_points or [], "avoid_points"))
        cells = st.random_walk_obstacles(size, n, t_max, np.random.default_rng(seed), avoid)
    elif arrangement == "side_to_side":
        cells = st.side_to_side_obstacles(size, n, t_max)
    elif arrangement == "narrow_corridor":
        cells = st.narrow_corridor_obstacles(size, n, t_max)
    else:
        raise ValueError('arrangement must be "random", "side_to_side" or "narrow_corridor"')
    return {"trajectories": [[list(c) for c in path] for path in cells], "count": len(cells)}
