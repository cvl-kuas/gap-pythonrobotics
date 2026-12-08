"""C/GMRES nonlinear model-predictive control of a two-wheeled vehicle.

Ported from PythonRobotics ``PathTracking/cgmres_nmpc/cgmres_nmpc.py``
(https://github.com/AtsushiSakai/PythonRobotics), itself after
Shunichi09/PythonLinearNonlinearControl.
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The plant is ``x' = v cos(yaw)``, ``y' = v sin(yaw)``,
``yaw' = v / wheelbase * sin(steer)``, ``v' = accel``. The controller keeps a
horizon of ``N`` stages; each stage holds ``[accel, steer, dummy_accel,
dummy_steer, mu_accel, mu_steer]`` (inputs, the slack ("dummy") inputs that
turn ``|u| <= u_max`` into ``u^2 + dummy^2 = u_max^2``, and the multipliers
of those two equalities). One update integrates that ``N x 6`` solution over
one control period with the continuation method, solving the linear system
for its time derivative matrix-free with GMRES.

Differences from upstream:

- stateless: the ``N x 6`` solution is an argument and a result instead of
  the attributes of ``NMPCControllerCGMRES``; :func:`initial_solution` is
  upstream's start (inputs and dummies 1, multipliers 0);
- the terminal cost is ``0.5 |x_N - reference|^2`` for any reference
  ``[x, y, yaw, v]``; upstream hard-codes the origin at rest;
- wheel base, input limits, dummy weights, horizon and gains are arguments
  (upstream's module constants are the defaults), and the control period
  ``dt`` over which the solution is integrated is separate from the
  finite-difference tick (upstream uses one number, 0.01, for both);
- a solution that turns non-finite or leaves ``|value| <= DIVERGED`` is a
  clean ``ok = False`` exit (the continuation method has no globalisation;
  upstream runs on with astronomically large inputs).

Upstream bugs, corrected by default and selectable for comparison:

- ``steer_gradient``: the stationarity condition dH/d(steer) contains
  d/d(steer) sin(steer) = cos(steer); upstream has ``cos(steer)**2`` (a
  left-over of the ``tan`` steering model the code was derived for);
- ``gmres_update``: upstream solves the GMRES least-squares problem with one
  Krylov column too few (``pinv(hs[:i+1, :i])``), builds the update from the
  *previous* iteration's coefficients on ``i - 1`` basis vectors, drops the
  initial guess it formed the residual with and adds ``difference_step``
  times the last basis vector instead. ``"exact"`` is textbook GMRES from a
  zero initial guess: minimise ``|beta e1 - H y|`` over all columns built so
  far, ``dU = V y``. ``"upstream"`` reproduces upstream number for number
  (when its residual test passes on the very first iteration upstream
  crashes on ``None``; the port then applies upstream's update with zero
  coefficients).
"""

from __future__ import annotations

import math

import numpy as np

STAGE = 6  # [accel, steer, dummy_accel, dummy_steer, mu_accel, mu_steer]
STEER_GRADIENTS = ("exact", "upstream")
GMRES_UPDATES = ("exact", "upstream")
#: Inputs, dummies and multipliers are O(1) for a working controller.
DIVERGED = 1e3


def is_sane(solution: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(solution)) and np.abs(solution).max() <= DIVERGED)


def initial_solution(horizon: int) -> np.ndarray:
    """Upstream's start: inputs and dummy inputs 1, multipliers 0."""
    sol = np.ones((horizon, STAGE))
    sol[:, 4:] = 0.0
    return sol


def plant_step(state, accel, steer, dt, wheelbase):
    """One Euler step of the two-wheeled model (``TwoWheeledSystem.update_state``)."""
    x, y, yaw, v = state
    return [x + dt * math.cos(yaw) * v, y + dt * math.sin(yaw) * v,
            yaw + dt * (v / wheelbase * math.sin(steer)), v + dt * accel]


def predict(state, u1, u2, dt, wheelbase):
    """Euler rollout over the horizon: ``N + 1`` states, the given one first."""
    xs, ys, yaws, vs = [state[0]], [state[1]], [state[2]], [state[3]]
    for a, d in zip(u1, u2, strict=True):
        x, y, yaw, v = xs[-1], ys[-1], yaws[-1], vs[-1]
        xs.append(x + dt * (math.cos(yaw) * v))
        ys.append(y + dt * (math.sin(yaw) * v))
        yaws.append(yaw + dt * (v / wheelbase * math.sin(d)))
        vs.append(v + dt * a)
    return xs, ys, yaws, vs


class Problem:
    """Constants of one controller update."""

    def __init__(self, reference, dt_horizon, wheelbase, max_accel, max_steer, phi_accel,
                 phi_steer, steer_gradient):
        self.ref = reference
        self.dt = dt_horizon
        self.wb = wheelbase
        self.a2 = max_accel ** 2
        self.s2 = max_steer ** 2
        self.phi_a = phi_accel
        self.phi_s = phi_steer
        self.cos_power = 1 if steer_gradient == "exact" else 2

    def residual(self, state, sol: np.ndarray) -> np.ndarray:
        """Optimality residual ``F(U, x)``: per stage dH/du (4) and the constraints (2)."""
        u1, u2, d1, d2, r1, r2 = sol.T.tolist()
        n, dt, wb = len(u1), self.dt, self.wb
        xs, ys, yaws, vs = predict(state, u1, u2, dt, wb)
        # Adjoint (costate) recursion from the terminal cost gradient; lam[i]
        # is the costate at stage i + 1, as upstream.
        l1, l2 = xs[-1] - self.ref[0], ys[-1] - self.ref[1]
        l3, l4 = yaws[-1] - self.ref[2], vs[-1] - self.ref[3]
        lam3, lam4 = [0.0] * n, [0.0] * n
        lam3[-1], lam4[-1] = l3, l4
        for i in range(n - 1, 0, -1):
            yaw, v = yaws[i], vs[i]
            tmp1 = - l1 * math.sin(yaw) * v + l2 * math.cos(yaw) * v
            tmp2 = l1 * math.cos(yaw) + l2 * math.sin(yaw) + l3 * math.sin(u2[i]) / wb
            l3, l4 = l3 + dt * tmp1, l4 + dt * tmp2
            lam3[i - 1], lam4[i - 1] = l3, l4
        out = np.empty(n * STAGE)
        for i in range(n):
            k = i * STAGE
            out[k] = u1[i] + lam4[i] + 2.0 * r1[i] * u1[i]
            out[k + 1] = (u2[i] + lam3[i] * vs[i] / wb * math.cos(u2[i]) ** self.cos_power
                          + 2.0 * r2[i] * u2[i])
            out[k + 2] = -self.phi_a + 2.0 * r1[i] * d1[i]
            out[k + 3] = -self.phi_s + 2.0 * r2[i] * d2[i]
            out[k + 4] = u1[i] ** 2 + d1[i] ** 2 - self.a2
            out[k + 5] = u2[i] ** 2 + d2[i] ** 2 - self.s2
        return out


def _gmres_upstream(matvec, right, guess, ht, threshold, m):
    """Upstream's GMRES bookkeeping, kept verbatim. Returns ``(dU, iterations, converged)``."""
    r0 = right - matvec(guess)
    r0_norm = np.linalg.norm(r0)
    vs = np.zeros((m, m + 1))
    vs[:, 0] = r0 / r0_norm
    hs = np.zeros((m + 1, m + 1))
    e = np.zeros((m + 1, 1))
    e[0] = 1.0
    ys_pre = None
    for i in range(m):
        av = matvec(vs[:, i])
        sum_av = np.zeros(m)
        for j in range(i + 1):
            hs[j, i] = np.dot(av, vs[:, j])
            sum_av = sum_av + hs[j, i] * vs[:, j]
        v_est = av - sum_av
        hs[i + 1, i] = np.linalg.norm(v_est)
        vs[:, i + 1] = v_est / hs[i + 1, i]
        ys = np.dot(np.linalg.pinv(hs[:i + 1, :i]), r0_norm * e[:i + 1])
        judge = r0_norm * e[:i + 1] - np.dot(hs[:i + 1, :i], ys[:i])
        converged = bool(np.linalg.norm(judge) < threshold)
        if converged or i == m - 1:
            if ys_pre is None:  # upstream: TypeError
                update = np.zeros(m)
            else:
                update = np.dot(vs[:, :i - 1], ys_pre[:i - 1]).flatten()
            return vs[:, i] * ht + update, i + 1, converged
        ys_pre = ys
    raise AssertionError("unreachable")


def _gmres_exact(matvec, right, threshold, m):
    """GMRES from a zero initial guess (modified Gram-Schmidt Arnoldi, Givens rotations)."""
    beta = float(np.linalg.norm(right))
    if beta < threshold:
        return np.zeros(m), 0, True
    vs = np.zeros((m, m + 1))
    vs[:, 0] = right / beta
    hs = np.zeros((m + 1, m))  # Hessenberg matrix, rotated to upper triangular in place
    cs, sn = np.zeros(m), np.zeros(m)
    g = np.zeros(m + 1)  # rotated right-hand side; |g[k]| is the residual norm
    g[0] = beta
    k, converged = 0, False
    for i in range(m):
        w = matvec(vs[:, i])
        for j in range(i + 1):
            hs[j, i] = np.dot(w, vs[:, j])
            w = w - hs[j, i] * vs[:, j]
        h_next = float(np.linalg.norm(w))
        for j in range(i):
            hs[j, i], hs[j + 1, i] = (cs[j] * hs[j, i] + sn[j] * hs[j + 1, i],
                                      -sn[j] * hs[j, i] + cs[j] * hs[j + 1, i])
        r = math.hypot(hs[i, i], h_next)
        if r == 0.0:  # singular Jacobian in this direction: keep the columns before it
            break
        cs[i], sn[i] = hs[i, i] / r, h_next / r
        hs[i, i] = r
        g[i + 1] = -sn[i] * g[i]
        g[i] = cs[i] * g[i]
        k = i + 1
        converged = abs(g[k]) < threshold
        if converged or h_next <= 1e-12 * beta:
            break
        vs[:, i + 1] = w / h_next
    if k == 0:
        return np.zeros(m), 0, False
    y = np.linalg.solve(np.triu(hs[:k, :k]), g[:k])
    return vs[:, :k] @ y, k, bool(converged)


def cgmres_step(state, reference, solution, time, *, dt, zeta, difference_step, horizon_time,
                horizon_gain, threshold, max_iterations, wheelbase, max_accel, max_steer,
                phi_accel, phi_steer, steer_gradient, gmres_update):
    """One C/GMRES update (``NMPCControllerCGMRES.calc_input``).

    Returns ``(solution, f_norm, iterations, converged, horizon_dt)``; the
    command is ``solution[0, :2]``.
    """
    n = len(solution)
    ht = difference_step
    # The horizon grows from zero to horizon_time as time passes.
    horizon_dt = horizon_time * (1.0 - float(np.exp(-horizon_gain * time))) / float(n)
    problem = Problem(reference, horizon_dt, wheelbase, max_accel, max_steer, phi_accel,
                      phi_steer, steer_gradient)
    x, y, yaw, v = state
    u1, u2 = float(solution[0, 0]), float(solution[0, 1])
    ahead = [x + math.cos(yaw) * v * ht, y + math.sin(yaw) * v * ht,
             yaw + v / wheelbase * math.sin(u2) * ht, v + u1 * ht]

    f_xt = problem.residual(ahead, solution)  # F(U, x + h x', t + h)
    f = problem.residual(state, solution)  # F(U, x, t)
    right = -zeta * f - ((f_xt - f) / ht)

    def matvec(direction):  # forward-difference Jacobian-vector product dF/dU . direction
        return (problem.residual(ahead, solution + (direction * ht).reshape(n, STAGE))
                - f_xt) / ht

    size = n * STAGE
    m = size if max_iterations is None else min(max_iterations, size)
    with np.errstate(all="ignore"):
        if gmres_update == "upstream":
            du, iterations, converged = _gmres_upstream(matvec, right, solution.reshape(size),
                                                        ht, threshold, m)
        else:
            du, iterations, converged = _gmres_exact(matvec, right, threshold, m)
        new = solution + du.reshape(n, STAGE) * dt
        f_norm = float(np.linalg.norm(problem.residual(state, new)))
    return new, f_norm, iterations, converged, horizon_dt


def simulate(state, reference, steps, dt, time_scale, params):
    """Closed loop of upstream ``main``: update the controller, apply the first input.

    Returns ``(states, commands, f_norms, solution, ok)``; ``states`` has one
    more row than ``commands``. Stops early when the solution diverges.
    """
    solution = initial_solution(params.pop("horizon"))
    states, commands, f_norms = [list(state)], [], []
    tick = dt * time_scale
    for i in range(1, steps + 1):
        new, f_norm, _, _, _ = cgmres_step(state, reference, solution, float(i) * tick, dt=dt,
                                           **params)
        if not (is_sane(new) and math.isfinite(f_norm)):
            return states, commands, f_norms, solution, False
        solution = new
        accel, steer = float(solution[0, 0]), float(solution[0, 1])
        state = plant_step(state, accel, steer, dt, wheelbase=params["wheelbase"])
        states.append(state)
        commands.append([accel, steer])
        f_norms.append(f_norm)
    return states, commands, f_norms, solution, True
