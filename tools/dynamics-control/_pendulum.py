"""Cart-pole (inverted pendulum) LQR and MPC, ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``InvertedPendulum/inverted_pendulum_lqr_control.py``
- ``InvertedPendulum/inverted_pendulum_mpc_control.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

State ``[x, x_dot, theta, theta_dot]`` (cart position, pole angle from the
upright), input the horizontal force on the cart. The model is upstream's:
the cart-pole linearised about the upright and discretised by forward Euler,
``x[k+1] = (I + dt*Ac) x[k] + dt*Bc u[k]``. The same linear model is the
plant of the closed-loop simulation, as upstream.

Deviations from upstream:

- model parameters, weights and horizon are arguments instead of globals;
- the LQR Riccati iteration runs to convergence by default. Upstream stops
  as soon as the largest change of ``P`` in one sweep is below 0.01 (or
  after 150 sweeps), which leaves the gain slightly off the LQR gain (about
  3e-5 relative with the default model); ``riccati="upstream"`` reproduces
  it;
- the MPC takes optional force and angle bounds (none by default, as
  upstream) and reports a solver failure as ``ok: False`` (upstream crashes
  on the ``None`` it returns). The QP is built once per simulation with the
  initial state as a parameter (upstream rebuilds it every step). cvxpy is
  imported inside the MPC class so that loading the bundle does not need it.
"""

from __future__ import annotations

import math

import numpy as np

NX = 4
NU = 1
_SOLVERS = ("CLARABEL", "OSQP", "SCS")


def check_state(state, name="state"):
    x = np.asarray(state, dtype=float)
    if x.shape != (NX,) or not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be [x, x_dot, theta, theta_dot]")
    return x


def check_weights(q_diag, r):
    q = np.asarray(q_diag, dtype=float)
    if q.shape != (NX,) or not np.all(np.isfinite(q)) or np.any(q < 0):
        raise ValueError("q_diag must be four non-negative state weights")
    if not (math.isfinite(r) and r > 0):
        raise ValueError("r must be > 0")
    return np.diag(q), np.array([[float(r)]])


def model_matrices(bar_length, cart_mass, ball_mass, gravity, dt):
    """Upstream ``get_model_matrix``: Euler-discretised linear cart-pole."""
    for name, value in (("bar_length", bar_length), ("cart_mass", cart_mass),
                        ("ball_mass", ball_mass), ("gravity", gravity), ("dt", dt)):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be > 0")
    a = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, ball_mass * gravity / cart_mass, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, gravity * (cart_mass + ball_mass) / (bar_length * cart_mass), 0.0],
    ])
    b = np.array([[0.0], [1.0 / cart_mass], [0.0], [1.0 / (bar_length * cart_mass)]])
    return np.eye(NX) + dt * a, dt * b


def lqr_gain(a, b, q, r, riccati="converged"):
    """Discrete LQR gain ``K`` (``u = -K x``) by iterating the Riccati recursion."""
    if riccati == "upstream":
        max_iter, eps = 150, 0.01
    elif riccati == "converged":
        max_iter, eps = 100000, 0.0
    else:
        raise ValueError('riccati must be "converged" or "upstream"')
    p = q
    pn = q
    for _ in range(max_iter):
        pn = a.T @ p @ a - a.T @ p @ b @ np.linalg.inv(r + b.T @ p @ b) @ b.T @ p @ a + q
        change = np.abs(pn - p).max()
        if riccati == "upstream":
            if change < eps:
                break
        elif change <= 1e-13 * max(1.0, np.abs(pn).max()):
            break
        p = pn
    return np.linalg.inv(b.T @ pn @ b + r) @ (b.T @ pn @ a)


class MpcProblem:
    """Upstream ``mpc_control`` as a QP parametrised by the initial state."""

    def __init__(self, a, b, q, r, horizon, max_force=None, max_angle=None):
        import cvxpy  # lazy: heavy, and only the MPC tools need it

        if int(horizon) != horizon or horizon < 1:
            raise ValueError("horizon must be an integer >= 1")
        for name, bound in (("max_force", max_force), ("max_angle", max_angle)):
            if bound is not None and not (math.isfinite(bound) and bound > 0):
                raise ValueError(f"{name} must be > 0")
        horizon = int(horizon)
        self.cvxpy = cvxpy
        self.x0 = cvxpy.Parameter(NX)
        self.x = x = cvxpy.Variable((NX, horizon + 1))
        self.u = u = cvxpy.Variable((NU, horizon))
        cost = 0.0
        constraints = []
        for t in range(horizon):
            cost += cvxpy.quad_form(x[:, t + 1], q)
            cost += cvxpy.quad_form(u[:, t], r)
            constraints += [x[:, t + 1] == a @ x[:, t] + b @ u[:, t]]
        constraints += [x[:, 0] == self.x0]
        if max_force is not None:
            constraints += [cvxpy.abs(u[0, :]) <= max_force]
        if max_angle is not None:
            constraints += [cvxpy.abs(x[2, 1:]) <= max_angle]
        self.problem = cvxpy.Problem(cvxpy.Minimize(cost), constraints)
        self.solver = next((s for s in _SOLVERS if s in cvxpy.installed_solvers()), None)

    def solve(self, x0):
        """Returns ``(ok, reason, states (T+1, 4), inputs (T,))``."""
        cvxpy = self.cvxpy
        self.x0.value = x0
        try:
            self.problem.solve(solver=self.solver, verbose=False)
        except cvxpy.error.SolverError as exc:
            return False, f"solver error: {exc}", None, None
        if self.problem.status not in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE) \
                or self.u.value is None:
            return False, f"solver status: {self.problem.status}", None, None
        return True, "ok", np.asarray(self.x.value).T, np.asarray(self.u.value)[0]


def simulate(controller, x0, a, b, q, r, sim_time, dt, horizon, riccati, max_force, max_angle,
             time_loop="exact"):
    """Upstream ``main`` loop. Returns ``(ok, reason, times, states, inputs)``.

    ``time_loop="upstream"`` steps ``while sim_time > time`` with ``time += dt``
    accumulated in floating point, which takes one step too many whenever the
    sum falls just short of ``sim_time`` (51 steps for 5 s at 0.1 s). The
    default takes ``ceil(sim_time / dt)`` steps and stamps them ``k * dt``.
    """
    if controller not in ("lqr", "mpc"):
        raise ValueError('controller must be "lqr" or "mpc"')
    if not (math.isfinite(sim_time) and sim_time > 0):
        raise ValueError("sim_time must be > 0")
    if time_loop not in ("exact", "upstream"):
        raise ValueError('time_loop must be "exact" or "upstream"')
    steps = max(1, math.ceil(sim_time / dt - 1e-9))
    gain = lqr_gain(a, b, q, r, riccati) if controller == "lqr" else None
    mpc = MpcProblem(a, b, q, r, horizon, max_force, max_angle) if controller == "mpc" else None
    x = x0.copy()
    time = 0.0
    times, states, inputs = [0.0], [x.copy()], []
    while (sim_time > time) if time_loop == "upstream" else (len(inputs) < steps):
        time = time + dt if time_loop == "upstream" else (len(inputs) + 1) * dt
        if controller == "lqr":
            u = float((-gain @ x)[0])
        else:
            ok, reason, _, seq = mpc.solve(x)
            if not ok:
                return False, f"MPC failed at t = {time - dt:.3f} s: {reason}", times, states, inputs
            u = float(seq[0])
        x = a @ x + b[:, 0] * u
        times.append(time)
        states.append(x.copy())
        inputs.append(u)
    return True, "ok", times, states, inputs
