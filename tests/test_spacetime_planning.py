"""Unit tests for the spacetime-planning tool bundle (CPU-only)."""

import pytest

A_STAR = "spacetime-planning.space_time_a_star"
SIPP = "spacetime-planning.safe_interval"
PRIORITY = "spacetime-planning.priority_based"
OBSTACLES = "spacetime-planning.random_dynamic_obstacles"
SINGLE = [A_STAR, SIPP]

# --- measured by running PythonRobotics PathPlanning/TimeBasedPathPlanning ---
# All upstream grids are 21x21 with time_limit=100, i.e. max_time=98 and
# obstacle trajectories of 99 cells that then vanish.
UPSTREAM = dict(max_time=98, after_end="vanish")
#: SpaceTimeAStar.py main(): (1,5)→(19,19), ARRANGEMENT1 with 40 obstacles.
UPSTREAM_A_STAR_DEMO_ARRIVAL = 32
#: SafeInterval.py main(): (1,18)→(19,19), ARRANGEMENT1 with 250 obstacles.
UPSTREAM_SIPP_DEMO_ARRIVAL = 37
UPSTREAM_SIPP_DEMO_CELLS = [
    [1, 18], [2, 18], [2, 17], [2, 16], [2, 15], [2, 14], [2, 13], [2, 12], [2, 11], [2, 10],
    [3, 10], [3, 9], [4, 9], [5, 9], [5, 10], [6, 10], [7, 10], [7, 11], [7, 12], [7, 13],
    [7, 14], [8, 14], [8, 15], [8, 16], [8, 17], [8, 18], [9, 18], [10, 18], [11, 18],
    [12, 18], [13, 18], [14, 18], [14, 19], [15, 19], [16, 19], [17, 19], [18, 19], [19, 19]]
#: PriorityBasedPlanner.py main(): 15 robots (1,i)→(19,19-i), i=1..15, SIPP,
#: ARRANGEMENT1 with 250 obstacles. Arrival step per robot, in input order.
UPSTREAM_PRIORITY_DEMO_ARRIVALS = [35, 36, 35, 36, 27, 28, 34, 37, 19, 41, 40, 39, 40, 39, 38]
#: Same planner, first 6 robots, NARROW_CORRIDOR with num_obstacles=20.
UPSTREAM_PRIORITY_CORRIDOR_ARRIVALS = [35, 36, 37, 38, 39, 40]
#: Grid 5x5, time_limit=14, RANDOM arrangement drawn after np.random.seed(45):
#: the three obstacle paths upstream generated, and what its planners return
#: for (2,0)→(2,4).
SEED45_OBSTACLES = [
    [[3, 3], [3, 3], [3, 3], [3, 2], [3, 2], [3, 2], [3, 2], [3, 3], [3, 3], [3, 3], [3, 4],
     [3, 4], [3, 4]],
    [[1, 2], [1, 1], [1, 1], [2, 1], [2, 1], [2, 1], [2, 1], [1, 1], [1, 1], [1, 1], [1, 1],
     [1, 1], [1, 1]],
    [[1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 1], [1, 1], [1, 1],
     [1, 1], [1, 1]]]
SEED45 = dict(grid_size=[5, 5], start=[2, 0], goal=[2, 4], dynamic_obstacles=SEED45_OBSTACLES,
              max_time=12, after_end="vanish")
UPSTREAM_SEED45_A_STAR_ARRIVAL = 4
UPSTREAM_SEED45_SIPP_PATH = [[2, 0, 0], [3, 0, 1], [3, 1, 2], [4, 1, 3], [4, 2, 4], [4, 3, 5],
                             [4, 4, 6], [3, 4, 7], [2, 4, 8]]


# --- independent helpers ------------------------------------------------------


def _obstacle_cell(trajectory, t, after_end="stay"):
    if t < len(trajectory):
        return tuple(trajectory[t])
    return tuple(trajectory[-1]) if after_end == "stay" else None


def _assert_legal(path, start, goal, grid_size):
    assert path[0] == [*start, 0] and path[-1][:2] == list(goal)
    for (x0, y0, t0), (x1, y1, t1) in zip(path, path[1:], strict=False):
        assert t1 == t0 + 1
        assert abs(x1 - x0) + abs(y1 - y0) <= 1  # a wait or one 4-connected step
    assert all(0 <= x < grid_size[0] and 0 <= y < grid_size[1] for x, y, _ in path)


def _assert_no_collision(path, static=(), dynamic=(), after_end="stay"):
    blocked = {tuple(c) for c in static}
    for i, (x, y, t) in enumerate(path):
        assert (x, y) not in blocked
        for trajectory in dynamic:
            here = _obstacle_cell(trajectory, t, after_end)
            assert here != (x, y), f"vertex conflict at t={t}"
            if i > 0 and here == tuple(path[i - 1][:2]):  # swap: it took our old cell ...
                assert _obstacle_cell(trajectory, t - 1, after_end) != (x, y), f"swap at t={t}"


def _reserved(cell, t, static, dynamic, after_end):
    """The bundle's documented reservation rule, written out independently."""
    if cell in static:
        return True
    return any(cell in (_obstacle_cell(tr, t, after_end),
                        _obstacle_cell(tr, t - 1, after_end) if 0 < t < len(tr) else None)
               for tr in dynamic)


def _bfs_arrival(grid_size, start, goal, static, dynamic, max_time, after_end="stay"):
    """Earliest arrival by exhaustive breadth-first search over (cell, t)."""
    static = {tuple(c) for c in static}
    frontier = {tuple(start)}
    for t in range(max_time + 1):
        if tuple(goal) in frontier:
            return t
        nxt = set()
        for x, y in frontier:
            for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                c = (x + dx, y + dy)
                if 0 <= c[0] < grid_size[0] and 0 <= c[1] < grid_size[1] \
                        and not _reserved(c, t + 1, static, dynamic, after_end) \
                        and not _reserved(c, t + 2, static, dynamic, after_end):
                    nxt.add(c)
        frontier = nxt
    return None


def _position(path, t):
    return tuple(path[min(t, len(path) - 1)][:2])


def _assert_mutually_free(paths, parked=True):
    horizon = max(len(p) for p in paths)
    for t in range(horizon):
        alive = [i for i, p in enumerate(paths) if parked or t < len(p)]
        cells = [_position(paths[i], t) for i in alive]
        assert len(set(cells)) == len(cells), f"vertex conflict at t={t}"
        if t == 0:
            continue
        for a in alive:
            for b in alive:
                if a < b and _position(paths[a], t) == _position(paths[b], t - 1) \
                        and _position(paths[b], t) == _position(paths[a], t - 1):
                    raise AssertionError(f"swap conflict at t={t}")


def _sweeping(tool_registry, n):
    return tool_registry.invoke(OBSTACLES, None, grid_size=[21, 21], n=n, t_max=98,
                                arrangement="side_to_side")["trajectories"]


# --- registration -------------------------------------------------------------


@pytest.mark.parametrize("name", SINGLE)
def test_single_agent_tools_registered(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert {"grid_size", "start", "goal", "static_obstacles", "dynamic_obstacles",
            "max_time"} <= set(desc.schema.inputs)
    assert {"found", "path", "arrival_time", "expanded", "reason"} <= set(desc.schema.outputs)


def test_other_tools_registered(tool_registry):
    desc = tool_registry.get(PRIORITY)
    assert {"grid_size", "robots", "planner"} <= set(desc.schema.inputs)
    assert {"found", "paths", "makespan", "sum_of_costs", "reason"} <= set(desc.schema.outputs)
    desc = tool_registry.get(OBSTACLES)
    assert {"grid_size", "n", "t_max", "seed"} <= set(desc.schema.inputs)
    assert {"trajectories", "count"} <= set(desc.schema.outputs)


# --- comparison with upstream ---------------------------------------------------


@pytest.mark.parametrize("name", SINGLE)
def test_a_star_demo_matches_upstream(tool_registry, name):
    obstacles = _sweeping(tool_registry, 40)
    out = tool_registry.invoke(name, None, grid_size=[21, 21], start=[1, 5], goal=[19, 19],
                               dynamic_obstacles=obstacles, **UPSTREAM)
    assert out["found"] and out["reason"] == "ok"
    assert out["arrival_time"] == UPSTREAM_A_STAR_DEMO_ARRIVAL == len(out["path"]) - 1
    _assert_legal(out["path"], [1, 5], [19, 19], [21, 21])
    _assert_no_collision(out["path"], dynamic=obstacles, after_end="vanish")


def test_sipp_demo_matches_upstream_path(tool_registry):
    obstacles = _sweeping(tool_registry, 250)
    assert len(obstacles) == 21  # one per row, as upstream
    kw = dict(grid_size=[21, 21], start=[1, 18], goal=[19, 19], dynamic_obstacles=obstacles,
              **UPSTREAM)
    out = tool_registry.invoke(SIPP, None, variant="upstream", **kw)
    assert out["arrival_time"] == UPSTREAM_SIPP_DEMO_ARRIVAL
    assert [p[:2] for p in out["path"]] == UPSTREAM_SIPP_DEMO_CELLS
    _assert_no_collision(out["path"], dynamic=obstacles, after_end="vanish")
    for name in SINGLE:  # the default variants are no slower than upstream here
        assert tool_registry.invoke(name, None, **kw)["arrival_time"] == 37


def test_sipp_variants_on_upstream_random_scene(tool_registry):
    """Upstream's SIPP needs 8 steps where its own A* needs 4; the default fixes that."""
    a_star = tool_registry.invoke(A_STAR, None, **SEED45)
    assert a_star["arrival_time"] == UPSTREAM_SEED45_A_STAR_ARRIVAL
    upstream = tool_registry.invoke(SIPP, None, variant="upstream", **SEED45)
    assert upstream["path"] == UPSTREAM_SEED45_SIPP_PATH and upstream["arrival_time"] == 8
    corrected = tool_registry.invoke(SIPP, None, **SEED45)
    assert corrected["arrival_time"] == UPSTREAM_SEED45_A_STAR_ARRIVAL
    truth = _bfs_arrival([5, 5], [2, 0], [2, 4], [], SEED45_OBSTACLES, 12, "vanish")
    assert truth == 4
    for out in (a_star, upstream, corrected):
        _assert_legal(out["path"], [2, 0], [2, 4], [5, 5])
        _assert_no_collision(out["path"], dynamic=SEED45_OBSTACLES, after_end="vanish")


@pytest.mark.parametrize("arrangement,n,n_robots,arrivals", [
    ("side_to_side", 250, 15, UPSTREAM_PRIORITY_DEMO_ARRIVALS),
    ("narrow_corridor", 20, 6, UPSTREAM_PRIORITY_CORRIDOR_ARRIVALS),
])
def test_priority_demo_matches_upstream(tool_registry, arrangement, n, n_robots, arrivals):
    obstacles = tool_registry.invoke(OBSTACLES, None, grid_size=[21, 21], n=n, t_max=98,
                                     arrangement=arrangement)["trajectories"]
    robots = [{"start": [1, i], "goal": [19, 19 - i]} for i in range(1, n_robots + 1)]
    out = tool_registry.invoke(
        PRIORITY, None, grid_size=[21, 21], robots=robots, dynamic_obstacles=obstacles,
        planner="safe_interval", variant="upstream", priority="longest_first",
        at_goal="vanish", **UPSTREAM)
    assert out["found"] and out["reason"] == "ok"
    assert out["arrival_times"] == arrivals
    assert out["makespan"] == max(arrivals) and out["sum_of_costs"] == sum(arrivals)
    assert sorted(out["order"]) == list(range(n_robots))
    for robot, path in zip(robots, out["paths"], strict=True):
        _assert_legal(path, robot["start"], robot["goal"], [21, 21])
        _assert_no_collision(path, dynamic=obstacles, after_end="vanish")
    _assert_mutually_free(out["paths"], parked=False)


# --- behaviour -------------------------------------------------------------------


@pytest.mark.parametrize("name", SINGLE)
def test_empty_grid_is_manhattan(tool_registry, name):
    out = tool_registry.invoke(name, None, grid_size=[6, 4], start=[0, 0], goal=[5, 3])
    assert out["found"] and out["arrival_time"] == 8
    _assert_legal(out["path"], [0, 0], [5, 3], [6, 4])
    same = tool_registry.invoke(name, None, grid_size=[6, 4], start=[2, 2], goal=[2, 2])
    assert same["found"] and same["path"] == [[2, 2, 0]] and same["arrival_time"] == 0


@pytest.mark.parametrize("name", SINGLE)
@pytest.mark.parametrize("seed", range(8))
def test_optimal_against_brute_force(tool_registry, name, seed):
    size, start, goal = [5, 5], [0, 0], [4, 4]
    static = [[2, 1], [2, 2], [2, 3]]
    dynamic = tool_registry.invoke(OBSTACLES, None, grid_size=size, n=4, t_max=6 + seed,
                                   seed=seed, avoid_points=[start])["trajectories"]
    for after_end in ("stay", "vanish"):
        out = tool_registry.invoke(name, None, grid_size=size, start=start, goal=goal,
                                   static_obstacles=static, dynamic_obstacles=dynamic,
                                   max_time=25, after_end=after_end)
        truth = _bfs_arrival(size, start, goal, static, dynamic, 25, after_end)
        assert out["found"] == (truth is not None)
        if out["found"]:
            assert out["arrival_time"] == truth
            _assert_legal(out["path"], start, goal, size)
            _assert_no_collision(out["path"], static, dynamic, after_end)
        else:
            assert out["path"] == [] and "not reachable" in out["reason"]


@pytest.mark.parametrize("name", SINGLE)
def test_waits_for_a_crossing_obstacle(tool_registry, name):
    # A 1-cell-wide corridor; an obstacle walks across the middle cell.
    static = [[x, y] for x in range(5) for y in (0, 2) if x != 2]
    crossing = [[2, 0], [2, 1], [2, 2]]
    out = tool_registry.invoke(name, None, grid_size=[5, 3], start=[0, 1], goal=[4, 1],
                               static_obstacles=static, dynamic_obstacles=[crossing],
                               after_end="stay")
    assert out["found"] and out["arrival_time"] > 4  # had to wait
    assert any(a[:2] == b[:2] for a, b in zip(out["path"], out["path"][1:], strict=False))
    _assert_no_collision(out["path"], static, [crossing])
    # An obstacle that parks in the corridor for good blocks it.
    out = tool_registry.invoke(name, None, grid_size=[5, 3], start=[0, 1], goal=[4, 1],
                               static_obstacles=static, dynamic_obstacles=[crossing[:2]],
                               max_time=30)
    assert out == {"found": False, "path": [], "arrival_time": 0, "expanded": out["expanded"],
                   "reason": "no path: goal is not reachable by t=30"}
    assert out["expanded"] > 0
    # ... unless obstacles vanish when their trajectory ends.
    out = tool_registry.invoke(name, None, grid_size=[5, 3], start=[0, 1], goal=[4, 1],
                               static_obstacles=static, dynamic_obstacles=[crossing[:2]],
                               max_time=30, after_end="vanish")
    assert out["found"]


@pytest.mark.parametrize("name", SINGLE)
def test_never_swaps_with_an_obstacle(tool_registry, name):
    # Head-on in a dead-end corridor: no way to pass, and swapping is illegal.
    oncoming = [[4, 0], [3, 0], [2, 0], [1, 0], [0, 0]]
    out = tool_registry.invoke(name, None, grid_size=[5, 1], start=[1, 0], goal=[4, 0],
                               dynamic_obstacles=[oncoming], max_time=20)
    assert not out["found"]
    # With a side pocket the robot steps aside and lets it pass.
    walls = [[0, 1], [2, 1], [3, 1], [4, 1]]
    out = tool_registry.invoke(name, None, grid_size=[5, 2], start=[1, 0], goal=[4, 0],
                               static_obstacles=walls, dynamic_obstacles=[oncoming],
                               max_time=20)
    assert out["found"] and [1, 1] in [p[:2] for p in out["path"]]
    assert out["arrival_time"] == _bfs_arrival([5, 2], [1, 0], [4, 0], walls, [oncoming], 20)
    _assert_no_collision(out["path"], walls, [oncoming])


@pytest.mark.parametrize("name", SINGLE)
def test_hold_goal_waits_until_goal_stays_free(tool_registry, name):
    passing = [[4, 2], [4, 2], [4, 2], [4, 2], [4, 2], [4, 2], [4, 1], [4, 0], [3, 0]]
    kw = dict(grid_size=[5, 3], start=[0, 0], goal=[4, 0], dynamic_obstacles=[passing])
    quick = tool_registry.invoke(name, None, **kw)
    assert quick["arrival_time"] == 4
    parked = tool_registry.invoke(name, None, hold_goal=True, **kw)
    assert parked["found"] and parked["arrival_time"] == 9  # goal reserved through t=8
    _assert_no_collision(parked["path"], dynamic=[passing])


@pytest.mark.parametrize("name", SINGLE)
def test_clean_failures(tool_registry, name):
    kw = dict(grid_size=[4, 4], static_obstacles=[[1, 0], [0, 1], [1, 1]])
    out = tool_registry.invoke(name, None, start=[0, 0], goal=[3, 3], max_time=12, **kw)
    assert not out["found"] and "not reachable" in out["reason"] and out["path"] == []
    out = tool_registry.invoke(name, None, start=[1, 1], goal=[3, 3], **kw)
    assert not out["found"] and "start is occupied" in out["reason"]
    out = tool_registry.invoke(name, None, start=[2, 2], goal=[9, 3], **kw)
    assert not out["found"] and "outside" in out["reason"]
    # Reachable, but not within the time budget.
    out = tool_registry.invoke(name, None, grid_size=[6, 1], start=[0, 0], goal=[5, 0],
                               max_time=4)
    assert not out["found"]
    out = tool_registry.invoke(name, None, grid_size=[6, 1], start=[0, 0], goal=[5, 0],
                               max_time=5)
    assert out["found"] and out["arrival_time"] == 5


@pytest.mark.parametrize("name", SINGLE)
def test_invalid_arguments_raise(tool_registry, name):
    ok = dict(grid_size=[4, 4], start=[0, 0], goal=[3, 3])
    for bad in (dict(grid_size=[4, 0]), dict(grid_size=[4]), dict(start=[0.5, 0]),
                dict(goal=[1, 2, 3]), dict(max_time=-1), dict(after_end="bounce"),
                dict(static_obstacles=[[7, 7]]), dict(dynamic_obstacles=[[]]),
                dict(dynamic_obstacles=[[[0, 9]]])):
        with pytest.raises(ValueError):
            tool_registry.invoke(name, None, **{**ok, **bad})


def test_sipp_rejects_unknown_variant(tool_registry):
    with pytest.raises(ValueError):
        tool_registry.invoke(SIPP, None, grid_size=[4, 4], start=[0, 0], goal=[3, 3],
                             variant="fast")


# --- multi-robot -----------------------------------------------------------------


@pytest.mark.parametrize("planner", ["space_time_a_star", "safe_interval"])
def test_priority_paths_are_mutually_collision_free(tool_registry, planner):
    size = [7, 7]
    static = [[3, y] for y in range(7) if y != 3]  # a wall with one door
    robots = [[[0, 1], [6, 5]], [[6, 1], [0, 5]], [[0, 5], [6, 1]], [[6, 5], [0, 1]]]
    dynamic = [[[1, 3], [2, 3], [3, 3], [4, 3], [5, 3], [5, 2], [5, 1]]]
    out = tool_registry.invoke(PRIORITY, None, grid_size=size, robots=robots,
                               static_obstacles=static, dynamic_obstacles=dynamic,
                               planner=planner, max_time=60)
    assert out["found"] and out["reason"] == "ok" and out["order"] == [0, 1, 2, 3]
    assert out["arrival_times"] == [p[-1][2] for p in out["paths"]]
    assert out["makespan"] == max(out["arrival_times"])
    assert out["sum_of_costs"] == sum(out["arrival_times"])
    assert out["arrival_times"][0] >= 10 and out["makespan"] > 10  # the door is a bottleneck
    for (start, goal), path in zip(robots, out["paths"], strict=True):
        _assert_legal(path, start, goal, size)
        _assert_no_collision(path, static, dynamic)
    _assert_mutually_free(out["paths"], parked=True)


def test_priority_order_and_robot_formats(tool_registry):
    robots = [{"start": [0, 0], "goal": [1, 0]}, {"start": [0, 2], "goal": [5, 2]}]
    given = tool_registry.invoke(PRIORITY, None, grid_size=[6, 3], robots=robots)
    longest = tool_registry.invoke(PRIORITY, None, grid_size=[6, 3], robots=robots,
                                   priority="longest_first")
    assert given["order"] == [0, 1] and longest["order"] == [1, 0]
    assert given["arrival_times"] == longest["arrival_times"] == [1, 5]  # input order
    pairs = tool_registry.invoke(PRIORITY, None, grid_size=[6, 3],
                                 robots=[[[0, 0], [1, 0]], [[0, 2], [5, 2]]])
    assert pairs["paths"] == given["paths"]


def test_parked_robot_blocks_unless_it_vanishes(tool_registry):
    # One-row corridor: robot 0 parks at x=2, robot 1 has to get past it.
    kw = dict(grid_size=[5, 1], robots=[[[1, 0], [2, 0]], [[0, 0], [4, 0]]], max_time=20)
    stay = tool_registry.invoke(PRIORITY, None, **kw)
    assert not stay["found"] and stay["reason"].startswith("robot 1: no path")
    assert stay["paths"][0] and stay["paths"][1] == [] and stay["arrival_times"] == [1, -1]
    assert stay["makespan"] == 0 and stay["sum_of_costs"] == 0
    vanish = tool_registry.invoke(PRIORITY, None, at_goal="vanish", **kw)
    assert vanish["found"]
    _assert_mutually_free(vanish["paths"], parked=False)


def test_priority_invalid_arguments_raise(tool_registry):
    ok = dict(grid_size=[4, 4], robots=[[[0, 0], [3, 3]], [[3, 0], [0, 3]]])
    for bad in (dict(planner="rrt"), dict(priority="random"), dict(at_goal="hover"),
                dict(start_hold=0), dict(robots=[[[0, 0], [3, 3]], [[0, 0], [1, 1]]]),
                dict(robots=[{"start": [0, 0]}]), dict(robots=[[[0, 0], [9, 9]]]),
                dict(robots=[[[0, 0]]])):
        with pytest.raises(ValueError):
            tool_registry.invoke(PRIORITY, None, **{**ok, **bad})


# --- obstacle generator ----------------------------------------------------------


def test_random_obstacles_are_seeded_legal_walks(tool_registry):
    kw = dict(grid_size=[6, 5], n=12, t_max=40, avoid_points=[[0, 0], [5, 4]])
    a = tool_registry.invoke(OBSTACLES, None, seed=3, **kw)
    assert a == tool_registry.invoke(OBSTACLES, None, seed=3, **kw)
    assert a != tool_registry.invoke(OBSTACLES, None, seed=4, **kw)
    assert a["count"] == 12 == len(a["trajectories"])
    moves = stays = 0
    for trajectory in a["trajectories"]:
        assert len(trajectory) == 41
        assert all(0 <= x < 6 and 0 <= y < 5 and [x, y] not in kw["avoid_points"]
                   for x, y in trajectory)
        for p, q in zip(trajectory, trajectory[1:], strict=False):
            assert abs(p[0] - q[0]) + abs(p[1] - q[1]) <= 1
            moves += p != q
            stays += p == q
    assert stays > 2 * moves > 0  # mostly stationary (upstream weights 0.8 / 4 x 0.05)


def test_deterministic_arrangements(tool_registry):
    out = tool_registry.invoke(OBSTACLES, None, grid_size=[5, 4], n=3, t_max=9,
                               arrangement="side_to_side")
    assert out["count"] == 3
    # Rows below the middle start to the right, the rest to the left; one cell
    # every other step, bouncing off the walls.
    assert [c[0] for c in out["trajectories"][0]] == [2, 3, 3, 4, 4, 3, 3, 2, 2, 1]
    assert [c[0] for c in out["trajectories"][2]] == [2, 1, 1, 0, 0, 1, 1, 2, 2, 3]
    assert all(c[1] == y for y, tr in enumerate(out["trajectories"]) for c in tr)
    wall = tool_registry.invoke(OBSTACLES, None, grid_size=[5, 5], n=10, t_max=3,
                                arrangement="narrow_corridor")
    assert [tr[0] for tr in wall["trajectories"]] == [[2, 0], [2, 1], [2, 3], [2, 4]]
    assert all(tr == [tr[0]] * 4 for tr in wall["trajectories"])


def test_obstacle_generator_invalid_arguments_raise(tool_registry):
    for bad in (dict(n=26), dict(n=-1), dict(t_max=-1), dict(arrangement="spiral"),
                dict(grid_size=[0, 5])):
        with pytest.raises(ValueError):
            tool_registry.invoke(OBSTACLES, None, **{"grid_size": [5, 5], "n": 2, "t_max": 5,
                                                     **bad})
