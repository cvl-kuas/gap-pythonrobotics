"""Model predictive trajectory generator and state lattice sampling.

Ported from PythonRobotics (https://github.com/AtsushiSakai/PythonRobotics, MIT):
``PathPlanning/ModelPredictiveTrajectoryGenerator/trajectory_generator.py``,
``motion_model.py``, ``lookup_table_generator.py`` and
``PathPlanning/StateLatticePlanner/state_lattice_planner.py``.

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

A trajectory is the bicycle model driven for an arc length ``s`` by a
steering profile that is the parabola through ``k0`` (start), ``km``
(middle) and ``kf`` (end). ``[s, km, kf]`` is found by Newton iteration on
the terminal pose error with a central-difference Jacobian, exactly as
upstream (same integration order, same step selection), so numbers match
upstream to float precision.

Differences from upstream:

* The model constants (wheelbase, ``ds``, ``v``) and the optimiser constants
  are arguments, and nothing is plotted or printed.
* **Yaw row of the Jacobian.** Upstream differences two yaw errors that were
  each wrapped to [-pi, pi) and does not re-wrap, so a perturbation that
  crosses the +-pi seam yields a derivative of about ``2 pi / (2 h)``.
  ``yaw_jacobian="wrapped"`` (default) wraps the difference;
  ``"upstream"`` keeps upstream's. Both agree unless the seam is crossed.
* **Single heading sample.** With ``nh == 1`` upstream's ``sample_states``
  uses ``(p_max - p_min) / 2`` as the heading offset, which is the half
  width, not the centre. ``single_heading="centre"`` (default) uses
  ``(p_max + p_min) / 2``; ``"upstream"`` keeps upstream's.
* A singular Jacobian, non-finite or exploding parameters and hitting
  ``max_iter`` are clean "did not converge" results. (Upstream catches
  ``np.linalg.linalg.LinAlgError``, an attribute removed in numpy 2, so a
  singular Jacobian crashes it.)
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import make_interp_spline

_MAX_SAMPLES = 20_000  # a path this long means the iteration has diverged


def pi_2_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class _Diverged(Exception):
    """The parameters left the range in which the model can be integrated."""


class Model:
    """Bicycle model constants and optimiser settings."""

    def __init__(self, wheelbase=1.0, ds=0.1, v=10.0 / 3.6, max_iter=100, cost_threshold=0.1,
                 sampling_distance=(0.5, 0.02, 0.02), yaw_jacobian="wrapped"):
        if not wheelbase > 0.0:
            raise ValueError("wheelbase must be > 0")
        if not ds > 0.0:
            raise ValueError("ds must be > 0")
        if not v > 0.0:
            raise ValueError("v must be > 0")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        if not cost_threshold > 0.0:
            raise ValueError("cost_threshold must be > 0")
        h = np.asarray(sampling_distance, dtype=float).ravel()
        if h.shape != (3,) or not np.all(h > 0.0):
            raise ValueError("sampling_distance must be three positive numbers [ds, dkm, dkf]")
        if yaw_jacobian not in ("wrapped", "upstream"):
            raise ValueError('yaw_jacobian must be "wrapped" or "upstream"')
        self.L = float(wheelbase)
        self.ds = float(ds)
        self.v = float(v)
        self.max_iter = int(max_iter)
        self.cost_th = float(cost_threshold)
        self.h = h
        self.wrap_jacobian = yaw_jacobian == "wrapped"

    # -- motion model ------------------------------------------------------
    def _steer_profile(self, s, km, kf, k0):
        """Steering samples and the time step (upstream's interp1d "quadratic")."""
        if not all(math.isfinite(val) for val in (s, km, kf)) or s / self.ds > _MAX_SAMPLES:
            raise _Diverged
        if not s > 0.0:
            return [], 0.0
        n = s / self.ds
        time = s / self.v
        t = np.arange(0.0, time, time / n)
        spline = make_interp_spline(np.array([0.0, time / 2.0, time]),
                                    np.array([k0, km, kf]), k=2)
        return spline(t).tolist(), float(time / n)

    def trajectory(self, s, km, kf, k0):
        """Integrate the model; returns lists ``x, y, yaw`` starting at the origin."""
        kp, dt = self._steer_profile(float(s), float(km), float(kf), float(k0))
        v, wb = self.v, self.L
        x = y = yaw = 0.0
        xs, ys, yaws = [x], [y], [yaw]
        for k in kp:
            x = x + v * math.cos(yaw) * dt
            y = y + v * math.sin(yaw) * dt
            yaw = pi_2_pi(yaw + v / wb * math.tan(k) * dt)
            xs.append(x)
            ys.append(y)
            yaws.append(yaw)
        return xs, ys, yaws

    def last_state(self, s, km, kf, k0):
        xs, ys, yaws = self.trajectory(s, km, kf, k0)
        return xs[-1], ys[-1], yaws[-1]

    # -- optimiser ---------------------------------------------------------
    @staticmethod
    def _diff(target, x, y, yaw):
        return np.array([target[0] - x, target[1] - y, pi_2_pi(target[2] - yaw)])

    def _jacobian(self, target, p, k0):
        cols = []
        for i in range(3):
            plus, minus = list(p), list(p)
            plus[i] += self.h[i]
            minus[i] -= self.h[i]
            diff = self._diff(target, *self.last_state(*plus, k0)) \
                - self._diff(target, *self.last_state(*minus, k0))
            if self.wrap_jacobian and abs(diff[2]) > math.pi:
                diff[2] = pi_2_pi(diff[2])
            cols.append((diff / (2.0 * self.h[i])).reshape(3, 1))
        return np.hstack(cols)

    def _step_scale(self, dp, p, k0, target):
        best, scale = float("inf"), 1.0
        for a in np.arange(1.0, 2.0, 0.5):
            tp = p + a * dp
            cost = np.linalg.norm(self._diff(target, *self.last_state(tp[0, 0], tp[1, 0],
                                                                      tp[2, 0], k0)))
            if cost <= best and a != 0.0:
                scale, best = a, cost
        return scale

    def optimize(self, target, k0, init_p):
        """Newton iteration on ``[s, km, kf]``.

        Returns ``(converged, p, (x, y, yaw), error, iterations, reason)``;
        ``p`` and the trajectory are those of the last evaluated iterate.
        """
        target = [float(t) for t in target]
        p = np.array(init_p, dtype=float).reshape(3, 1)
        cost = float("inf")
        traj = ([], [], [])
        diverged = "did not converge: parameters diverged"
        for i in range(self.max_iter):
            try:
                traj = self.trajectory(p[0, 0], p[1, 0], p[2, 0], k0)
                dc = self._diff(target, traj[0][-1], traj[1][-1], traj[2][-1]).reshape(3, 1)
                cost = float(np.linalg.norm(dc))
                if cost <= self.cost_th:
                    return True, p, traj, cost, i, "ok"
                jac = self._jacobian(target, p[:, 0], k0)
                try:
                    dp = -np.linalg.inv(jac) @ dc
                except np.linalg.LinAlgError:
                    return False, p, traj, cost, i, "did not converge: singular Jacobian"
                if not np.all(np.isfinite(dp)):
                    return False, p, traj, cost, i, diverged
                p = p + self._step_scale(dp, p, k0, target) * dp
            except _Diverged:
                return False, p, traj, cost, i, diverged
        return False, p, traj, cost, self.max_iter, f"did not converge in max_iter={self.max_iter}"


# -- lookup table ----------------------------------------------------------
def nearest_row(x, y, yaw, table):
    """Row of ``table`` nearest to the pose (ties go to the last, as upstream)."""
    best, best_d = None, float("inf")
    for row in table:
        d = math.sqrt((x - row[0]) ** 2 + (y - row[1]) ** 2 + (yaw - row[2]) ** 2)
        if d <= best_d:
            best, best_d = row, d
    return best


def check_table(table):
    arr = np.asarray(table, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 6 or len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("lookup_table must be a non-empty list of [x, y, yaw, s, km, kf] rows")
    return arr.tolist()


def solve_states(model: Model, states, k0, table, grow_table=False):
    """Optimise one trajectory per target state, seeded from the lookup table.

    Returns ``[(state, p, (x, y, yaw))]`` for the states that converged. With
    ``grow_table`` each solution is appended to ``table`` in place (lookup
    table generation); otherwise the table is only read (state lattice).
    """
    solved = []
    for state in states:
        seed = nearest_row(state[0], state[1], state[2], table)
        init_p = [float(np.hypot(state[0], state[1])), seed[4], seed[5]]
        ok, p, traj, _, _, _ = model.optimize(state, k0, init_p)
        if not ok:
            continue
        solved.append((state, p, traj))
        if grow_table:
            table.append([traj[0][-1], traj[1][-1], traj[2][-1],
                          float(p[0, 0]), float(p[1, 0]), float(p[2, 0])])
    return solved


# -- terminal state sampling -------------------------------------------------
def _sample_states(fractions, a_min, a_max, d, p_max, p_min, nh, single_heading):
    states = []
    for i in fractions:
        a = a_min + (a_max - a_min) * i
        for j in range(nh):
            xf = d * math.cos(a)
            yf = d * math.sin(a)
            if nh == 1:
                if single_heading == "upstream":
                    yawf = (p_max - p_min) / 2 + a
                else:
                    yawf = (p_max + p_min) / 2 + a
            else:
                yawf = p_min + (p_max - p_min) * j / (nh - 1) + a
            states.append([xf, yf, yawf])
    return states


def uniform_polar_states(nxy, nh, d, a_min, a_max, p_min, p_max, single_heading="centre"):
    fractions = [i / (nxy - 1) for i in range(nxy)]
    return _sample_states(fractions, a_min, a_max, d, p_max, p_min, nh, single_heading)


def biased_polar_states(goal_angle, ns, nxy, nh, d, a_min, a_max, p_min, p_max,
                        single_heading="centre"):
    asi = [a_min + (a_max - a_min) * i / (ns - 1) for i in range(ns - 1)]
    cnav = [math.pi - abs(i - goal_angle) for i in asi]
    cnav_sum, cnav_max = sum(cnav), max(cnav)
    norm = cnav_max * ns - cnav_sum
    if norm == 0.0:
        raise ValueError("biased sampling is undefined for these angles (zero bias weight)")
    cnav = [(cnav_max - c) / norm for c in cnav]
    csumnav = np.cumsum(cnav)
    fractions = []
    li = 0
    for i in range(nxy):
        for ii in range(li, ns - 1):
            if ii / ns >= i / (nxy - 1):
                fractions.append(float(csumnav[ii]))
                li = ii - 1
                break
    return _sample_states(fractions, a_min, a_max, d, p_max, p_min, nh, single_heading)


def lane_states(l_center, l_heading, l_width, v_width, d, nxy):
    states = []
    for i in range(nxy):
        delta = -0.5 * (l_width - v_width) + (l_width - v_width) * i / (nxy - 1)
        states.append([d - delta * math.sin(l_heading), l_center + delta * math.cos(l_heading),
                       l_heading])
    return states
