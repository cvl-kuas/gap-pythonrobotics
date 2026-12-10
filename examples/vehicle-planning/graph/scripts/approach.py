"""Receding-horizon local planner: one ``state_lattice`` fan per step.

At every step the fan of feasible trajectories is requested in the vehicle
frame, biased towards the bearing of the waypoint, moved into the world
frame and checked against the obstacle points with two circles (rear axle
and a point ``front_offset`` ahead of it). Candidates whose steering angles
``km`` / ``kf`` exceed ``max_steer`` are dropped: the lattice tool does not
bound them. The collision-free candidate that
ends nearest the waypoint is driven to its end; its final steering angle
``kf`` is the next step's ``k0``.
"""

from __future__ import annotations

import math
from typing import TypedDict


class Output(TypedDict):
    reached: bool  # True iff the vehicle ended within arrive_within of the waypoint
    steps: int  # lattice fans requested
    pose: list[float]  # final [x, y, yaw] of the rear axle, world frame
    steer: float  # final steering angle [rad]
    path: list[list[float]]  # driven rear-axle positions [[x, y], ...]
    yaw: list[float]  # heading at each driven position [rad]
    fans: list[list[list[list[float]]]]  # per step: every converged candidate, world frame
    n_free: list[int]  # per step: candidates within max_steer that are collision-free
    reason: str


def _to_world(pose: list[float], path: list[list[float]], yaw: list[float]):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    xy = [[pose[0] + c * x - s * y, pose[1] + s * x + c * y] for x, y in path]
    return xy, [pose[2] + a for a in yaw]


def _free(xy, yaw, obstacles, clearance, front_offset) -> bool:
    for (x, y), a in zip(xy, yaw, strict=True):
        fx, fy = x + front_offset * math.cos(a), y + front_offset * math.sin(a)
        for ox, oy in obstacles:
            if math.hypot(ox - x, oy - y) < clearance or math.hypot(ox - fx, oy - fy) < clearance:
                return False
    return True


def run(ctx, *, start: list[float], waypoint: list[float], obstacles: list[list[float]],
        lookup_table: list[list[float]], wheelbase: float, horizon: float = 8.0,
        max_steer: float = 0.6, clearance: float = 1.4, front_offset: float = 2.0,
        arrive_within: float = 3.0, max_steps: int = 12) -> Output:
    pose, steer = list(start), 0.0
    path, yaws = [start[:2]], [start[2]]
    fans: list = []
    n_free: list[int] = []
    reason = "max_steps reached"
    while len(fans) < max_steps:
        gap = math.dist(pose[:2], waypoint)
        if gap <= arrive_within:
            return {"reached": True, "steps": len(fans), "pose": pose, "steer": steer,
                    "path": path, "yaw": yaws, "fans": fans, "n_free": n_free, "reason": "ok"}
        bearing = math.atan2(waypoint[1] - pose[1], waypoint[0] - pose[0]) - pose[2]
        bearing = math.atan2(math.sin(bearing), math.cos(bearing))
        fan = ctx.tool("vehicle-planning.state_lattice", mode="biased_polar",
                       goal_angle=max(-0.8, min(0.8, bearing)), k0=steer,
                       d=min(horizon, gap), nxy=9, nh=3, a_min=-0.8, a_max=0.8,
                       p_min=-0.6, p_max=0.6, wheelbase=wheelbase, lookup_table=lookup_table)
        world, best, free = [], None, 0
        for cand in fan["paths"]:
            xy, yaw = _to_world(pose, cand["path"], cand["yaw"])
            world.append(xy)
            _, km, kf = cand["params"]             # steering angles: nothing bounds them
            if max(abs(km), abs(kf)) > max_steer:
                continue
            if not _free(xy, yaw, obstacles, clearance, front_offset):
                continue
            free += 1
            left = math.dist(xy[-1], waypoint)
            if best is None or left < best[0]:
                best = (left, xy, yaw, cand["params"][2])
        fans.append(world)
        n_free.append(free)
        if best is None:
            reason = f"step {len(fans)}: none of {len(world)} candidates is drivable"
            break
        _, xy, yaw, steer = best
        path += xy[1:]
        yaws += yaw[1:]
        pose = [xy[-1][0], xy[-1][1], math.atan2(math.sin(yaw[-1]), math.cos(yaw[-1]))]
    return {"reached": False, "steps": len(fans), "pose": pose, "steer": steer, "path": path,
            "yaw": yaws, "fans": fans, "n_free": n_free, "reason": reason}
