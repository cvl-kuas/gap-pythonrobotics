"""Linear-inverted-pendulum walking pattern, ported from PythonRobotics.

Source: ``Bipedal/bipedal_planner/bipedal_planner.py``
(https://github.com/AtsushiSakai/PythonRobotics).
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Kajita's 3D linear inverted pendulum walking pattern: for each support
phase the centre of mass (CoM) is integrated about the current foot
placement, then the next placement is chosen to minimise
``a*(final position error)^2 + b*(final velocity error)^2`` of the following
step, which shifts ("modifies") the designated footsteps.

Upstream bug: the terminal velocity of the walk primitive is
``R(heading) @ [(C+1)/(Tc*S) * x, (C-1)/(Tc*S) * y]`` with ``[x, y]`` the
half step in the foot frame. Upstream feeds it the half step that is already
rotated into the world frame, so the velocity is rotated twice and the
forward/lateral gains are applied along the wrong axes whenever the heading
is not zero. The default here rotates once; ``walk_primitive="upstream"``
reproduces upstream.

Upstream inaccuracy: the CoM is integrated by explicit Euler with
``time_split`` sub-steps, while the foot placement is derived from the
exact pendulum solution over a support phase (the ``cosh``/``sinh`` terms),
so the simulated CoM lags the motion the placement was planned for
(``(1 + h)^n < e^(n*h)``). The default evaluates the closed-form solution
``x(t) = p + (x0 - p)*cosh(t/Tc) + Tc*v0*sinh(t/Tc)`` at the same sample
times; ``com_integration="upstream"`` keeps the Euler loop.

Other deviations from upstream: the planner class and its accumulating lists are
one pure function; the initial CoM state, the initial support foot and
gravity are arguments (upstream: ``[0, 0, 0.01, 0]``, the origin, 9.8); the
CoM is also returned with its time stamps and its state at the end of the
last support phase, sampled every ``sample_every`` sub-steps.
"""

from __future__ import annotations

import math

import numpy as np


def walk(footsteps, com_state, z_c, t_sup, a, b, gravity, time_split, sample_every,
         initial_foot, walk_primitive="corrected", com_integration="analytic"):
    """Returns ``(times, com, final_state, reference_footsteps, modified_footsteps)``."""
    steps = np.asarray(footsteps, dtype=float)
    if steps.ndim != 2 or steps.shape[0] == 0 or steps.shape[1] != 3 \
            or not np.all(np.isfinite(steps)):
        raise ValueError("footsteps must be a non-empty list of [step_x, step_y, heading]")
    state = np.asarray(com_state, dtype=float)
    if state.shape != (4,) or not np.all(np.isfinite(state)):
        raise ValueError("com_state must be [x, x_dot, y, y_dot]")
    foot = np.asarray(initial_foot, dtype=float)
    if foot.shape != (2,) or not np.all(np.isfinite(foot)):
        raise ValueError("initial_foot must be [x, y]")
    for name, value in (("z_c", z_c), ("t_sup", t_sup), ("gravity", gravity)):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be > 0")
    if a < 0 or b < 0 or a + b <= 0:
        raise ValueError("a and b must be >= 0 and not both zero")
    if int(time_split) != time_split or time_split < 1:
        raise ValueError("time_split must be an integer >= 1")
    if int(sample_every) != sample_every or sample_every < 1:
        raise ValueError("sample_every must be an integer >= 1")
    if walk_primitive not in ("corrected", "upstream"):
        raise ValueError('walk_primitive must be "corrected" or "upstream"')
    if com_integration not in ("analytic", "upstream"):
        raise ValueError('com_integration must be "analytic" or "upstream"')
    upstream_primitive = walk_primitive == "upstream"
    euler = com_integration == "upstream"
    time_split, sample_every = int(time_split), int(sample_every)

    px, py = float(foot[0]), float(foot[1])  # reference footstep position
    px_star, py_star = px, py  # modified footstep position
    xi, xi_dot, yi, yi_dot = (float(v) for v in state)
    reference = [[px, py, 0.0]]
    modified = [[px, py, 0.0]]
    times, com = [], []
    delta_time = t_sup / time_split
    tc = math.sqrt(z_c / gravity)
    c = math.cosh(t_sup / tc)
    s = math.sinh(t_sup / tc)
    d = a * (c - 1) ** 2 + b * (s / tc) ** 2

    n_steps = len(steps)
    for n in range(1, n_steps + 1):
        # Simulate the pendulum about the current (modified) foot placement.
        x0, x0_dot, y0, y0_dot = xi, xi_dot, yi, yi_dot
        for i in range(time_split):
            if not euler:  # exact pendulum state at the end of sub-step i
                ch = math.cosh((i + 1) * delta_time / tc)
                sh = math.sinh((i + 1) * delta_time / tc)
                xi = px_star + (x0 - px_star) * ch + tc * x0_dot * sh
                xi_dot = (x0 - px_star) / tc * sh + x0_dot * ch
                yi = py_star + (y0 - py_star) * ch + tc * y0_dot * sh
                yi_dot = (y0 - py_star) / tc * sh + y0_dot * ch
                if i % sample_every == 0:
                    times.append((n - 1) * t_sup + (i + 1) * delta_time)
                    com.append([xi, yi])
                continue
            x_dot2 = gravity / z_c * (xi - px_star)
            xi += xi_dot * delta_time
            xi_dot += x_dot2 * delta_time
            y_dot2 = gravity / z_c * (yi - py_star)
            yi += yi_dot * delta_time
            yi_dot += y_dot2 * delta_time
            if i % sample_every == 0:
                times.append((n - 1) * t_sup + (i + 1) * delta_time)
                com.append([xi, yi])

        f_x, f_y, f_theta = steps[n - 1]
        f_x_next, f_y_next, f_theta_next = (0.0, 0.0, 0.0) if n == n_steps else steps[n]
        sign = -1.0 if n % 2 else 1.0  # (-1)^n

        # Next reference foot placement and the walk primitive that follows it.
        px += math.cos(f_theta) * f_x - math.sin(f_theta) * (-sign * f_y)
        py += math.sin(f_theta) * f_x + math.cos(f_theta) * (-sign * f_y)
        bx, by = f_x_next / 2.0, sign * f_y_next / 2.0
        cn, sn = math.cos(f_theta_next), math.sin(f_theta_next)
        x_, y_ = cn * bx - sn * by, sn * bx + cn * by
        if upstream_primitive:  # gains applied to the already rotated offsets
            bvx, bvy = (1 + c) / (tc * s) * x_, (c - 1) / (tc * s) * y_
        else:
            bvx, bvy = (1 + c) / (tc * s) * bx, (c - 1) / (tc * s) * by
        vx_, vy_ = cn * bvx - sn * bvy, sn * bvx + cn * bvy
        reference.append([px, py, float(f_theta)])

        # Target CoM state at the end of the next support phase.
        xd, xd_dot = px + x_, vx_
        yd, yd_dot = py + y_, vy_

        # Modified foot placement.
        px_star = -a * (c - 1) / d * (xd - c * xi - tc * s * xi_dot) \
            - b * s / (tc * d) * (xd_dot - s / tc * xi - c * xi_dot)
        py_star = -a * (c - 1) / d * (yd - c * yi - tc * s * yi_dot) \
            - b * s / (tc * d) * (yd_dot - s / tc * yi - c * yi_dot)
        modified.append([px_star, py_star, float(f_theta)])

    return times, com, [xi, xi_dot, yi, yi_dot], reference, modified
