"""Particle-swarm goal seeking among circular obstacles.

Ported from PythonRobotics
(https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``PathPlanning/ParticleSwarmOptimization/particle_swarm_optimization.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The fitness (distance to the target plus obstacle penalties), the inertia
schedule, the velocity clamp and the "slow down when the next step crosses
an obstacle" rule are upstream's. Deliberate deviations:

- Random numbers come from ``numpy.random.default_rng(seed)`` instead of the
  global RNG, drawn in upstream's order (so upstream run on the same stream
  gives the same numbers); the swarm update is vectorised.
- Upstream spawns particles in a rectangle and has no start point; here the
  spawn area is the square of half-width ``spawn_radius`` around ``start``.
- The path is ``start`` followed by upstream's history of global-best
  positions with consecutive repeats dropped, and it is checked: ``found``
  needs the best position within ``goal_tolerance`` of the goal and no path
  segment crossing an obstacle.
- Coefficients, penalties and the velocity limit are arguments.
"""

from __future__ import annotations

import numpy as np


def fitness(pos: np.ndarray, target: np.ndarray, obstacles: np.ndarray,
            penalty: float, margin: float, gain: float) -> np.ndarray:
    """Upstream ``fitness`` for positions ``(N, 2)``."""
    value = np.linalg.norm(pos - target, axis=1)
    if len(obstacles):
        dist = np.linalg.norm(pos[:, None, :] - obstacles[None, :, :2], axis=2)
        r = obstacles[None, :, 2]
        near = (dist >= r) & (dist < r + margin)
        value = value + penalty * np.sum(dist < r, axis=1) \
            + np.sum(np.where(near, gain / (dist - r + 0.1), 0.0), axis=1)
    return value


def segments_hit(start: np.ndarray, end: np.ndarray, obstacles: np.ndarray) -> np.ndarray:
    """Upstream ``check_collision`` for segments ``(N, 2)`` → ``(N,)`` bool."""
    if not len(obstacles):
        return np.zeros(len(start), dtype=bool)
    d = (end - start)[:, None, :]
    f = start[:, None, :] - obstacles[None, :, :2]
    r = obstacles[None, :, 2]
    a = np.sum(d * d, axis=2)
    b = 2.0 * np.sum(f * d, axis=2)
    c = np.sum(f * f, axis=2) - r * r
    disc = b * b - 4.0 * a * c
    tiny = a < 1e-10
    safe_a = np.where(tiny, 1.0, a)
    root = np.sqrt(np.maximum(disc, 0.0))
    t1 = (-b - root) / (2.0 * safe_a)
    t2 = (-b + root) / (2.0 * safe_a)
    crossing = (disc >= 0.0) & (((t1 >= 0.0) & (t1 <= 1.0)) | ((t2 >= 0.0) & (t2 <= 1.0)))
    inside = np.linalg.norm(f, axis=2) <= r
    return np.any(np.where(tiny, inside, crossing), axis=1)


def optimise(start, goal, obstacles, bounds, n_particles, max_iterations, spawn_radius,
             w_start, w_end, c1, c2, max_velocity_fraction, penalty, margin, gain, seed):
    """Run the swarm → ``(gbest history (K, 2), best position, best value, value history)``."""
    rng = np.random.default_rng(seed)
    lower, upper = bounds[:2], bounds[2:]
    max_velocity = (upper - lower) * max_velocity_fraction
    position = np.empty((n_particles, 2))
    velocity = np.empty((n_particles, 2))
    for i in range(n_particles):  # upstream's draw order: x, y, then the velocity pair
        position[i, 0] = rng.uniform(start[0] - spawn_radius, start[0] + spawn_radius)
        position[i, 1] = rng.uniform(start[1] - spawn_radius, start[1] + spawn_radius)
        velocity[i] = rng.standard_normal(2) * 0.1
    pbest = position.copy()
    pbest_value = np.full(n_particles, np.inf)
    gbest, gbest_value = None, np.inf
    trail, history = [], []

    for it in range(max_iterations):
        w = w_start - (w_start - w_end) * (it / max_iterations)
        value = fitness(position, goal, obstacles, penalty, margin, gain)
        better = value < pbest_value
        pbest_value = np.where(better, value, pbest_value)
        pbest[better] = position[better]
        k = int(np.argmin(value))
        if value[k] < gbest_value:
            gbest_value, gbest = float(value[k]), position[k].copy()
        trail.append(gbest.copy())
        history.append(gbest_value)

        r = rng.random((n_particles, 2, 2))
        velocity = w * velocity + c1 * r[:, 0] * (pbest - position) + c2 * r[:, 1] * (gbest - position)
        velocity = np.clip(velocity, -max_velocity, max_velocity)
        blocked = segments_hit(position, position + velocity, obstacles)
        velocity[blocked] *= 0.2
        position = np.clip(position + velocity, lower, upper)
    return np.array(trail).reshape(-1, 2), gbest, gbest_value, history
