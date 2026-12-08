"""Iterative linear MPC for speed and steering, ported from PythonRobotics.

Source: ``PathTracking/model_predictive_speed_and_steer_control/
model_predictive_speed_and_steer_control.py``
(https://github.com/AtsushiSakai/PythonRobotics).
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

One receding-horizon step: reference selection, iterative linearisation and
the QP are upstream's, with the same weights. cvxpy is imported inside
``mpc_step`` so that loading the bundle does not need it. Deviations:

- stateless: the previous target index and the previous optimal input
  sequences are arguments / results instead of loop variables;
- with no previous target index the nearest point is searched over the whole
  path (upstream searches the first 10 points);
- the vehicle yaw is shifted by a multiple of 2*pi next to the (unwrapped)
  reference yaw on every call, upstream does this once before its loop;
- a solver failure is a clean ``ok: False`` result (upstream crashes on the
  next iteration).
"""

from __future__ import annotations

import math

import numpy as np

from ._common import angle_mod

NX = 4  # state: x, y, v, yaw
NU = 2  # input: accel, steer
R = np.diag([0.01, 0.01])  # input cost
RD = np.diag([0.01, 1.0])  # input difference cost
Q = np.diag([1.0, 1.0, 0.5, 0.5])  # state cost (also the terminal cost)
N_IND_SEARCH = 10  # nearest-point search window [points]


def forward_speed_profile(cx, cy, cyaw, target_speed: float) -> list[float]:
    """Upstream ``calc_speed_profile``: negative speed where the path runs
    against its yaw, zero at the last point."""
    profile = [target_speed] * len(cx)
    direction = 1.0
    for i in range(len(cx) - 1):
        dx, dy = cx[i + 1] - cx[i], cy[i + 1] - cy[i]
        if dx != 0.0 and dy != 0.0:
            dangle = abs(angle_mod(math.atan2(dy, dx) - cyaw[i]))
            direction = -1.0 if dangle >= math.pi / 4.0 else 1.0
        profile[i] = target_speed if direction == 1.0 else -target_speed
    profile[-1] = 0.0
    return profile


def smooth_yaw(yaw) -> np.ndarray:
    yaw = np.array(yaw, dtype=float)
    for i in range(len(yaw) - 1):
        while yaw[i + 1] - yaw[i] >= math.pi / 2.0:
            yaw[i + 1] -= 2.0 * math.pi
        while yaw[i + 1] - yaw[i] <= -math.pi / 2.0:
            yaw[i + 1] += 2.0 * math.pi
    return yaw


def _linear_model(v, phi, delta, dt, wheelbase):
    A = np.eye(NX)
    A[0, 2] = dt * math.cos(phi)
    A[0, 3] = -dt * v * math.sin(phi)
    A[1, 2] = dt * math.sin(phi)
    A[1, 3] = dt * v * math.cos(phi)
    A[3, 2] = dt * math.tan(delta) / wheelbase
    B = np.zeros((NX, NU))
    B[2, 0] = dt
    B[3, 1] = dt * v / (wheelbase * math.cos(delta) ** 2)
    C = np.zeros(NX)
    C[0] = dt * v * math.sin(phi) * phi
    C[1] = -dt * v * math.cos(phi) * phi
    C[3] = -dt * v * delta / (wheelbase * math.cos(delta) ** 2)
    return A, B, C


def _predict(x0, oa, od, p):
    """Roll the nonlinear model forward: the operating points of the QP."""
    xbar = np.zeros((NX, p["horizon"] + 1))
    xbar[:, 0] = x0
    x, y, v, yaw = x0
    for i, (a, d) in enumerate(zip(oa, od, strict=True), start=1):
        d = min(max(d, -p["max_steer"]), p["max_steer"])
        x = x + v * math.cos(yaw) * p["dt"]
        y = y + v * math.sin(yaw) * p["dt"]
        yaw = yaw + v / p["wheelbase"] * math.tan(d) * p["dt"]
        v = min(max(v + a * p["dt"], p["min_speed"]), p["max_speed"])
        xbar[:, i] = (x, y, v, yaw)
    return xbar


def _solve(cvxpy, solver, xref, xbar, x0, p):
    T = p["horizon"]
    x = cvxpy.Variable((NX, T + 1))
    u = cvxpy.Variable((NU, T))
    cost = 0.0
    constraints = []
    for t in range(T):
        cost += cvxpy.quad_form(u[:, t], R)
        if t != 0:
            cost += cvxpy.quad_form(xref[:, t] - x[:, t], Q)
        # The steer operating point is always zero upstream.
        A, B, C = _linear_model(xbar[2, t], xbar[3, t], 0.0, p["dt"], p["wheelbase"])
        constraints += [x[:, t + 1] == A @ x[:, t] + B @ u[:, t] + C]
        if t < T - 1:
            cost += cvxpy.quad_form(u[:, t + 1] - u[:, t], RD)
            constraints += [cvxpy.abs(u[1, t + 1] - u[1, t]) <= p["max_steer_rate"] * p["dt"]]
    cost += cvxpy.quad_form(xref[:, T] - x[:, T], Q)
    constraints += [x[:, 0] == x0,
                    x[2, :] <= p["max_speed"], x[2, :] >= p["min_speed"],
                    cvxpy.abs(u[0, :]) <= p["max_accel"],
                    cvxpy.abs(u[1, :]) <= p["max_steer"]]
    problem = cvxpy.Problem(cvxpy.Minimize(cost), constraints)
    try:
        problem.solve(solver=solver, verbose=False)
    except cvxpy.error.SolverError as exc:
        return None, f"solver error: {exc}"
    if problem.status not in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE) or u.value is None:
        return None, f"solver status: {problem.status}"
    return (np.asarray(x.value), np.asarray(u.value)), "ok"


def mpc_step(state, cx, cy, cyaw, speed_profile, last_target_index, prev_accel, prev_steer,
             path_step, p):
    """Returns ``(ok, reason, target_index, accel_seq, steer_seq, predicted)``.

    ``predicted`` is an ``(horizon + 1, 4)`` array of ``[x, y, yaw, v]``.
    """
    import cvxpy  # lazy: heavy, and only this tool needs it

    solver = next((s for s in ("CLARABEL", "OSQP", "SCS") if s in cvxpy.installed_solvers()), None)
    T = p["horizon"]
    n = len(cx)
    x, y, yaw, v = state
    cyaw = smooth_yaw(cyaw)

    # Target index: nearest point in a window ahead of the previous target.
    lo = 0 if last_target_index is None else last_target_index
    hi = n if last_target_index is None else min(lo + N_IND_SEARCH, n)
    ind = lo + int(np.argmin((x - cx[lo:hi]) ** 2 + (y - cy[lo:hi]) ** 2))

    # Reference over the horizon: walk along the path at the current speed.
    xref = np.zeros((NX, T + 1))
    travel = 0.0
    for i in range(T + 1):
        if i > 0:
            travel += abs(v) * p["dt"]
        j = min(ind + int(round(travel / path_step)), n - 1)
        xref[:, i] = (cx[j], cy[j], speed_profile[j], cyaw[j])

    yaw = yaw + 2.0 * math.pi * round((cyaw[ind] - yaw) / (2.0 * math.pi))
    x0 = [x, y, v, yaw]
    oa = np.zeros(T) if prev_accel is None else np.asarray(prev_accel, dtype=float)
    od = np.zeros(T) if prev_steer is None else np.asarray(prev_steer, dtype=float)

    states = None
    for _ in range(p["max_iterations"]):
        xbar = _predict(x0, oa, od, p)
        solution, reason = _solve(cvxpy, solver, xref, xbar, x0, p)
        if solution is None:
            return False, reason, ind, [], [], np.zeros((0, 4))
        states, inputs = solution
        change = float(np.abs(inputs[0] - oa).sum() + np.abs(inputs[1] - od).sum())
        oa, od = inputs[0], inputs[1]
        if change <= p["du_threshold"]:
            break
    predicted = np.column_stack([states[0], states[1], states[3], states[2]])
    return True, "ok", ind, oa.tolist(), od.tolist(), predicted
