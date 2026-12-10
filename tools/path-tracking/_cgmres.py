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
  the attributes of ``NMPCControllerCGMRES``;
- the reference ``[x, y, yaw, v]`` and the weight ``w`` of the quadratic
  state error (``terminal_weight``, default 1) are arguments; upstream
  hard-codes the origin at rest and ``w = 1``;
- the default cost is not upstream's (``cost``, below);
- wheel base, input limits, dummy weights, horizon and gains are arguments
  (upstream's module constants are the defaults), and the control period
  ``dt`` over which the solution is integrated is separate from the
  finite-difference tick (upstream uses one number, 0.01, for both);
- a solution that turns non-finite or leaves ``|value| <= DIVERGED`` is a
  clean ``ok = False`` exit (upstream runs on with astronomically large
  inputs).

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

The continuation method on its own has no globalisation: upstream starts it
from a guess that does not satisfy the optimality condition, integrates with
``zeta * dt = 1`` (a full Newton step per tick) and nothing stops a dummy
input from crossing zero, after which the multiplier has the wrong sign and
the solution runs away. ``gmres_update="exact"`` (the default) is therefore
:func:`robust_step`, Ohtsuka's scheme with its safeguards, and
``gmres_update="upstream"`` is upstream's whole solver (its start, its update,
no safeguards), :func:`cgmres_step`:

- start: the optimality condition is *solved* before the first prediction.
  For a horizon of length zero it decouples into one scalar problem per input
  (:meth:`Problem.stage_solution`, bisection); Newton-GMRES carries that to
  the horizon of the first call;
- order: the command is the first stage of the solution for the *measured*
  state (``F`` about 0 there) and the solution handed back is that solution
  predicted one period ahead; upstream applies the predicted solution one
  period early, where its ``F`` is not small;
- the prediction ``F(U, x + h x', t + h)`` uses the horizon at ``t + h`` (it
  is growing), which upstream leaves out;
- GMRES is restarted on the true residual when ``max_iterations`` is smaller
  than the system, instead of stopping with a truncated solve;
- step limit: the update is shortened so that no dummy input or multiplier
  loses more than ``BOUNDARY`` of its value (the fraction-to-the-boundary
  rule of interior-point methods), which keeps ``dummy > 0`` and ``mu > 0``;
- monitoring: when the optimality error ``|F|`` of the incoming solution at
  the measured state exceeds ``residual_limit`` it is corrected first by
  damped Newton-GMRES (backtracking on ``|F|``) and, if that stalls, by a
  descent on the cost itself with the inputs written as
  ``u = u_max sin(theta)`` (L-BFGS-B, which cannot end in a saddle), from the
  current solution and then from the closed-form start. Only when all of
  that fails is the update a clean failure;
- plan search: the continuation method follows one local solution. At rest
  with zero inputs ``F = 0`` whenever the remaining error is abeam, however
  large (steering does nothing at standstill), and upstream's controller
  stays there. Every ``SEARCH_PERIOD`` of controller time a vehicle that
  stands (speed error and first acceleration below ``SLOW``) has its plan
  compared with the minima a descent reaches from the cheapest of
  ``4 x 2 x 5`` go-and-stop manoeuvres (three that start forward, three
  backward) and takes the cheapest (:func:`escape`).

The cost (``cost``). Upstream's is ``0.5 w |x_N - ref|^2 + 0.5 int(accel^2 +
steer^2)`` and with it the vehicle parks beside the reference; that is the
optimum of the problem, not a solver defect (checked with scipy on the same
discretised problem: at rest 1 m abeam the global optimum is to stay, and
still is 0.5 m abeam with ``w = 10`` and 0.05 m abeam with ``w = 100``):

- a car cannot move sideways. The cheapest inputs that remove a lateral
  offset ``e`` within one horizon cost ``2.72 e^(2/3)`` and those that remove
  a heading error ``th`` cost ``0.73 th`` (measured, see ``LATERAL_TO_GO``),
  against ``0.5 w e^2`` and ``0.5 w th^2`` for leaving them: below some size
  no quadratic weight makes the manoeuvre worth it;
- no cost accrues while the vehicle waits, so a plan whose best duration is
  shorter than the horizon starts with zero inputs, and a receding horizon
  then waits for ever (seen with the lateral and heading terms charged at
  the end only; that too is the optimum, checked with scipy).

``cost="arrival"`` (the default) therefore charges the state error
``E(x) = 0.5 w |x - ref|^2 + k |lateral|^(2/3) + k' |heading|`` at the end of
the horizon and, weighted ``1 / horizon_time``, at every stage in between,
with ``k``, ``k'`` twice those costs to go (scaled with the horizon time and
wheel base) and both terms quadratic inside ``LATERAL_CORE`` /``YAW_CORE``.
"Lateral" is across the reference heading. These terms bend within
centimetres, so the finite differences of the safeguarded update are then
taken over ``ARRIVAL_DIFFERENCES`` at most instead of ``difference_step``.
``cost="upstream"`` keeps upstream's cost (upstream's solver always has it).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

STAGE = 6  # [accel, steer, dummy_accel, dummy_steer, mu_accel, mu_steer]
STEER_GRADIENTS = ("exact", "upstream")
GMRES_UPDATES = ("exact", "upstream")
#: Inputs, dummies and multipliers are O(1) for a working controller.
DIVERGED = 1e3
#: Share of a dummy input or multiplier that one update may remove.
BOUNDARY = 0.9
#: Relative forward-difference step of the Newton Jacobian-vector products.
NEWTON_DIFFERENCE = 1e-7
#: Smallest dummy input of the closed-form start.
TINY = 1e-12
#: Speed error [m/s] and first acceleration [m/s^2] below which the vehicle
#: counts as standing and its plan is compared with other manoeuvres.
SLOW = 0.02
#: Controller time [s] between two such comparisons.
SEARCH_PERIOD = 0.5
#: Manoeuvres per direction (forward first, backward first) the descent starts from.
SEARCH_STARTS = 3
#: Cost a manoeuvre must save before a standing vehicle is set in motion again.
ESCAPE_GAIN = 1e-3
#: Input levels (share of the limits) of the probed manoeuvres.
ESCAPE_AMPLITUDES = (0.9, 0.6, 0.3, 0.15)
COSTS = ("arrival", "upstream")
#: Cheapest ``0.5 int(accel^2 + steer^2)`` that removes a lateral offset ``e``
#: [m] within one horizon is ``LATERAL_TO_GO * e^(2/3)``, a heading error
#: ``th`` [rad] ``YAW_TO_GO * th`` (measured with scipy for horizon_time 3 s,
#: wheelbase 0.25 m; they scale as ``T^(-5/3) L^(2/3)`` and ``L / T``).
LATERAL_TO_GO = 2.72
YAW_TO_GO = 0.73
LATERAL_POWER = 2.0 / 3.0
#: The "arrival" cost charges this many times the cost to go.
ARRIVAL_MARGIN = 2.0
#: Errors [m], [rad] below which the "arrival" terms are quadratic.
LATERAL_CORE = 0.05
YAW_CORE = 0.05
#: Largest forward-difference increments with the "arrival" cost: the tick [s]
#: of the state/time difference and the step of the Jacobian-vector products.
ARRIVAL_DIFFERENCES = (1e-5, 1e-6)
RECOVERIES = ("none", "cold_start", "newton", "descent", "escape")


def is_sane(solution: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(solution)) and np.abs(solution).max() <= DIVERGED)


def is_interior(solution: np.ndarray) -> bool:
    """On the branch ``dummy > 0``, ``mu = phi / (2 dummy) > 0`` of the optimality condition."""
    return bool(is_sane(solution) and np.all(solution[:, 2:] > 0.0))


def initial_solution(horizon: int) -> np.ndarray:
    """Upstream's start: inputs and dummy inputs 1, multipliers 0."""
    sol = np.ones((horizon, STAGE))
    sol[:, 4:] = 0.0
    return sol


def horizon_step(time, horizon_time, horizon_gain, n) -> float:
    """Prediction step [s]: the horizon grows from zero to ``horizon_time``."""
    return horizon_time * (1.0 - float(np.exp(-horizon_gain * time))) / float(n)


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


def _core_tail(e, k, delta, p):
    """``k |e|^p``, quadratic inside ``|e| <= delta`` with value and slope
    continuous: ``(value, slope)``."""
    a = abs(e)
    if a <= delta:
        c = k * p * delta ** (p - 2.0)
        return 0.5 * c * e * e, c * e
    return (k * a ** p - k * delta ** p * (1.0 - 0.5 * p),
            math.copysign(k * p * a ** (p - 1.0), e))


def arrival_shape(horizon_time, wheelbase):
    """Constants ``(k_lateral, k_yaw, stage weight)`` of the ``"arrival"`` cost."""
    return (ARRIVAL_MARGIN * LATERAL_TO_GO * (3.0 / horizon_time) ** (5.0 / 3.0)
            * (wheelbase / 0.25) ** (2.0 / 3.0),
            ARRIVAL_MARGIN * YAW_TO_GO * (3.0 / horizon_time) * (wheelbase / 0.25),
            1.0 / horizon_time)


class Problem:
    """Constants of one controller update."""

    def __init__(self, reference, dt_horizon, wheelbase, max_accel, max_steer, phi_accel,
                 phi_steer, steer_gradient, terminal_weight=1.0, shape=None):
        self.ref = reference
        self.w = terminal_weight
        self.shape = shape  # None (upstream's cost) or arrival_shape()
        self.q = 0.0 if shape is None else shape[2]
        self.cr, self.sr = math.cos(reference[2]), math.sin(reference[2])
        self.dt = dt_horizon
        self.wb = wheelbase
        self.a_max = max_accel
        self.s_max = max_steer
        self.a2 = max_accel ** 2
        self.s2 = max_steer ** 2
        self.phi_a = phi_accel
        self.phi_s = phi_steer
        self.cos_power = 1 if steer_gradient == "exact" else 2

    def _adjoint(self, state, u1, u2, dt):
        """Rollout and costates: ``(end state, vs, lam3, lam4)``; ``lam[i]`` is the
        costate at stage ``i + 1``, as upstream."""
        n, wb = len(u1), self.wb
        xs, ys, yaws, vs = predict(state, u1, u2, dt, wb)
        end = (xs[-1], ys[-1], yaws[-1], vs[-1])
        self.terminal, (l1, l2, l3, l4) = self.penalty(end)
        lam3, lam4 = [0.0] * n, [0.0] * n
        lam3[-1], lam4[-1] = l3, l4
        q, running = self.q, 0.0
        for i in range(n - 1, 0, -1):
            yaw, v = yaws[i], vs[i]
            tmp1 = - l1 * math.sin(yaw) * v + l2 * math.cos(yaw) * v
            tmp2 = l1 * math.cos(yaw) + l2 * math.sin(yaw) + l3 * math.sin(u2[i]) / wb
            if q:
                value, (g1, g2, g3, g4) = self.penalty((xs[i], ys[i], yaw, v))
                running += q * value
                l1, l2 = l1 + dt * q * g1, l2 + dt * q * g2
                tmp1, tmp2 = tmp1 + q * g3, tmp2 + q * g4
            l3, l4 = l3 + dt * tmp1, l4 + dt * tmp2
            lam3[i - 1], lam4[i - 1] = l3, l4
        self.running = running
        return end, vs, lam3, lam4

    def penalty(self, at):
        """State cost at ``at`` and its gradient: upstream's quadratic and, for
        the ``"arrival"`` cost, the lateral and heading terms."""
        w = self.w
        ex, ey, eyaw, ev = (a - r for a, r in zip(at, self.ref, strict=True))
        value = 0.5 * w * (ex * ex + ey * ey + eyaw * eyaw + ev * ev)
        l1, l2, l3, l4 = w * ex, w * ey, w * eyaw, w * ev
        if self.shape is not None:
            extra, g = _core_tail(-self.sr * ex + self.cr * ey, self.shape[0], LATERAL_CORE,
                                  LATERAL_POWER)
            value += extra
            l1, l2 = l1 - self.sr * g, l2 + self.cr * g
            extra, g = _core_tail(eyaw, self.shape[1], YAW_CORE, 1.0)
            value += extra
            l3 += g
        return value, (l1, l2, l3, l4)

    def residual(self, state, sol: np.ndarray, dt: float | None = None) -> np.ndarray:
        """Optimality residual ``F(U, x)``: per stage dH/du (4) and the constraints (2).

        ``dt`` is the prediction step (default: the one of this update).
        """
        u1, u2, d1, d2, r1, r2 = sol.T.tolist()
        n, wb = len(u1), self.wb
        _, vs, lam3, lam4 = self._adjoint(state, u1, u2, self.dt if dt is None else dt)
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

    def stage_solution(self, state, n: int) -> np.ndarray:
        """Exact solution for a horizon of length zero.

        The costate is then the terminal gradient at ``state`` and every stage
        is the same pair of scalar problems, solved in ``u = u_max sin(th)``,
        ``dummy = u_max cos(th) > 0``, ``mu = phi / (2 dummy)``.
        """
        _, (_, _, l3, l4) = self.penalty(state)
        c = l3 * state[3] / self.wb
        row = np.empty(STAGE)
        for k, (limit, phi) in enumerate(((self.a_max, self.phi_a), (self.s_max, self.phi_s))):
            lo, hi = -0.5 * math.pi, 0.5 * math.pi
            for _ in range(200):  # dummy * dH/du goes from -phi u_max to +phi u_max
                mid = 0.5 * (lo + hi)
                if mid in (lo, hi):
                    break
                u = limit * math.sin(mid)
                slope = l4 if k == 0 else c * math.cos(u) ** self.cos_power
                if limit * math.cos(mid) * (u + slope) + phi * u > 0.0:
                    hi = mid
                else:
                    lo = mid
            th = 0.5 * (lo + hi)
            dummy = max(limit * math.cos(th), TINY)
            row[k], row[2 + k], row[4 + k] = limit * math.sin(th), dummy, phi / (2.0 * dummy)
        return np.tile(row, (n, 1))

    def from_angles(self, theta: np.ndarray) -> np.ndarray:
        """Solution with ``u = u_max sin(theta)``: constraints and dummy rows hold exactly."""
        th = theta.reshape(-1, 2)
        sol = np.empty((len(th), STAGE))
        sol[:, 0], sol[:, 1] = self.a_max * np.sin(th[:, 0]), self.s_max * np.sin(th[:, 1])
        sol[:, 2], sol[:, 3] = self.a_max * np.cos(th[:, 0]), self.s_max * np.cos(th[:, 1])
        sol[:, 4], sol[:, 5] = self.phi_a / (2.0 * sol[:, 2]), self.phi_s / (2.0 * sol[:, 3])
        return sol

    def cost(self, state, theta: np.ndarray, dt: float):
        """Cost per unit prediction step and its gradient in ``theta``:
        ``0.5 |x_N - ref|^2 / dt + sum(0.5 u^2 - phi dummy)``."""
        sol = self.from_angles(theta)
        u1, u2 = sol[:, 0].tolist(), sol[:, 1].tolist()
        end, vs, lam3, lam4 = self._adjoint(state, u1, u2, dt)
        value = self.terminal / dt + self.running + float(np.sum(0.5 * (sol[:, 0] ** 2 + sol[:, 1] ** 2)
                                             - self.phi_a * sol[:, 2] - self.phi_s * sol[:, 3]))
        slope_a = sol[:, 0] + np.asarray(lam4)
        slope_s = sol[:, 1] + np.asarray(lam3) * np.asarray(vs[:-1]) / self.wb * np.cos(sol[:, 1])
        grad = np.empty((len(sol), 2))
        grad[:, 0] = slope_a * sol[:, 2] + self.phi_a * sol[:, 0]
        grad[:, 1] = slope_s * sol[:, 3] + self.phi_s * sol[:, 1]
        return value, grad.ravel()


def _gmres_upstream(matvec, right, guess, ht, threshold, m):
    """Upstream's GMRES bookkeeping, kept verbatim. Returns ``(dU, iterations, converged)``."""
    r0 = right - matvec(guess)
    r0_norm = np.linalg.norm(r0)
    size = len(right)
    vs = np.zeros((size, m + 1))
    vs[:, 0] = r0 / r0_norm
    hs = np.zeros((m + 1, m + 1))
    e = np.zeros((m + 1, 1))
    e[0] = 1.0
    ys_pre = None
    for i in range(m):
        av = matvec(vs[:, i])
        sum_av = np.zeros(size)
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
                update = np.zeros(size)
            else:
                update = np.dot(vs[:, :i - 1], ys_pre[:i - 1]).flatten()
            return vs[:, i] * ht + update, i + 1, converged
        ys_pre = ys
    raise AssertionError("unreachable")


def _gmres_exact(matvec, right, threshold, m):
    """GMRES from a zero initial guess (modified Gram-Schmidt Arnoldi, Givens rotations)."""
    beta = float(np.linalg.norm(right))
    size = len(right)
    if beta < threshold:
        return np.zeros(size), 0, True
    vs = np.zeros((size, m + 1))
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
        return np.zeros(size), 0, False
    y = np.linalg.solve(np.triu(hs[:k, :k]), g[:k])
    return vs[:, :k] @ y, k, bool(converged)


def _gmres_restarted(matvec, right, threshold, m):
    """GMRES(m), restarted on the true residual until it converges, stalls or
    has spent as many iterations as there are unknowns (one cycle is full GMRES
    when ``m`` is the size of the system). ``matvec`` takes unit vectors."""
    x, total = np.zeros(len(right)), 0
    r, r_norm = right, float(np.linalg.norm(right))
    while True:
        dx, k, converged = _gmres_exact(matvec, r, threshold, m)
        x, total = x + dx, total + k
        if converged or k == 0 or total >= len(right):
            return x, total, converged
        x_norm = float(np.linalg.norm(x))
        r = right - matvec(x / x_norm) * x_norm
        new_norm = float(np.linalg.norm(r))
        if not new_norm < r_norm:  # no progress (or not finite): keep what there is
            return x, total, False
        r_norm = new_norm


def _step_fraction(solution, step) -> float:
    """Largest ``alpha <= 1`` for which no dummy input or multiplier loses more
    than ``BOUNDARY`` of its (positive) value."""
    current, change = solution[:, 2:], step[:, 2:]
    shrinking = change < 0.0
    if not shrinking.any():
        return 1.0
    return min(1.0, float(np.min(BOUNDARY * current[shrinking] / -change[shrinking])))


def newton(problem, state, solution, tol, m, max_newton=20):
    """Damped Newton-GMRES on ``F(U, x) = 0`` at a fixed state and horizon:
    full GMRES for the step, the fraction-to-the-boundary rule and backtracking
    on ``|F|``. Returns ``(solution, f_norm, gmres_iterations)``."""
    n = len(solution)
    f = problem.residual(state, solution)
    fn = float(np.linalg.norm(f))
    total = 0
    for _ in range(max_newton):
        if not fn > tol:  # solved, or not finite
            break
        eps = NEWTON_DIFFERENCE * (1.0 + float(np.linalg.norm(solution)))

        def matvec(direction, solution=solution, f=f, eps=eps):
            return (problem.residual(state, solution + (direction * eps).reshape(n, STAGE))
                    - f) / eps

        du, k, _ = _gmres_restarted(matvec, -f, min(0.1 * tol, 1e-3 * fn), m)
        total += k
        du = du.reshape(n, STAGE)
        if not np.all(np.isfinite(du)):
            break
        alpha = _step_fraction(solution, du)
        while alpha > 1e-6:
            cand = solution + alpha * du
            fc = problem.residual(state, cand)
            fcn = float(np.linalg.norm(fc))
            if fcn <= (1.0 - 1e-4 * alpha) * fn:
                break
            alpha *= 0.5
        else:
            break
        solution, f, fn = cand, fc, fcn
    return solution, fn, total


def _angles(problem, solution) -> np.ndarray:
    limits = np.array([problem.a_max, problem.s_max])
    return np.arcsin(np.clip(solution[:, :2] / limits, -1.0, 1.0)).ravel()


def descend(problem, state, solution):
    """Minimise the cost itself from ``solution`` with the inputs written as
    ``u = u_max sin(theta)`` (L-BFGS-B): a descent method ends in a minimum of
    the cost, where ``F = 0``, never in a saddle or on the branch ``dummy < 0``."""
    theta = _angles(problem, solution)
    edge = 0.5 * math.pi - 1e-9
    try:
        result = minimize(lambda th: problem.cost(state, th, problem.dt),
                          np.clip(theta, -edge, edge), jac=True, method="L-BFGS-B",
                          bounds=[(-edge, edge)] * theta.size,
                          options={"maxiter": 500, "ftol": 1e-15, "gtol": 1e-10})
    except ArithmeticError:  # the cost overflows
        return solution
    return problem.from_angles(result.x)


def _patterns(n):
    """Unit manoeuvres ``(m, n, 2)``: go-and-stop either way at four input levels,
    with a constant turn, an S-curve or straight."""
    go_stop = np.where(np.arange(n) < (n + 1) // 2, 1.0, -1.0)
    rows = []
    for amplitude in ESCAPE_AMPLITUDES:
        for accel in (go_stop, -go_stop):
            for steer in (np.ones(n), -np.ones(n), go_stop, -go_stop, np.zeros(n)):
                rows.append(amplitude * np.column_stack([accel, steer]))
    return np.array(rows)


_PATTERN_CACHE = {}


def probe(problem, state, n):
    """Cost per unit step of every probed manoeuvre and their angles ``(m, 2 n)``."""
    if n not in _PATTERN_CACHE:
        _PATTERN_CACHE[n] = _patterns(n)
    pat = _PATTERN_CACHE[n]
    a, d = pat[:, :, 0] * problem.a_max, pat[:, :, 1] * problem.s_max
    m, dt = len(pat), problem.dt
    x, y = np.full(m, state[0]), np.full(m, state[1])
    yaw, v = np.full(m, state[2]), np.full(m, state[3])
    sin_d = np.sin(d)
    def penalties(x, y, yaw, v):
        return np.array([problem.penalty(at)[0] for at in zip(x, y, yaw, v, strict=True)])

    running = np.zeros(m)
    for i in range(n):
        if i and problem.q:
            running += problem.q * penalties(x, y, yaw, v)
        x, y, yaw, v = (x + dt * np.cos(yaw) * v, y + dt * np.sin(yaw) * v,
                        yaw + dt * v / problem.wb * sin_d[:, i], v + dt * a[:, i])
    value = running + penalties(x, y, yaw, v) / dt + np.sum(
        0.5 * (a * a + d * d) - problem.phi_a * np.sqrt(problem.a2 - a * a)
        - problem.phi_s * np.sqrt(problem.s2 - d * d), axis=1)
    return value, np.arcsin(pat).reshape(m, -1), pat[:, 0, 0] > 0.0


def escape(problem, state, solution, tol, limit, m):
    """Leave a solution that is not the minimum (see the module docstring).
    Returns ``(solution | None, f_norm, iterations)``."""
    n = len(solution)
    here = problem.cost(state, _angles(problem, solution), problem.dt)[0]
    bound = here - ESCAPE_GAIN / problem.dt
    costs, thetas, forward = probe(problem, state, n)
    order = np.argsort(costs)
    picks = [int(i) for i in order if forward[i]][:SEARCH_STARTS] + \
            [int(i) for i in order if not forward[i]][:SEARCH_STARTS]
    best, best_cost = None, bound
    for i in picks:
        cand = descend(problem, state, problem.from_angles(thetas[i]))
        cost = problem.cost(state, _angles(problem, cand), problem.dt)[0]
        if cost < best_cost:
            best, best_cost = cand, cost
    if best is None:
        return None, math.inf, 0
    cand, fc, k = newton(problem, state, best, tol, m)
    if fc <= limit and is_interior(cand):
        return cand, fc, k
    return None, math.inf, k


def recover(problem, state, solution, n, tol, limit, m):
    """Find a solution with ``|F| <= limit`` at ``state``: Newton from the
    incoming solution, a descent on the cost from it, then both from the
    closed-form start. Returns ``(solution | None, f_norm, iterations, how)``."""
    starts = []
    if solution is not None and is_interior(solution):
        starts.append((solution, "newton"))
    starts.append((problem.stage_solution(state, n), "cold_start"))
    total, best = 0, math.inf
    for start, how in starts:
        cand, fc, k = newton(problem, state, start, tol, m)
        total += k
        if fc <= limit and is_interior(cand):
            return cand, fc, total, how
        if problem.cos_power == 1 and problem.dt > 0.0:  # F is the gradient of the cost
            bases = [start]
            if math.isfinite(fc) and is_interior(cand):
                bases.insert(0, cand)
            for base in bases:
                cand, fc, k = newton(problem, state, descend(problem, state, base), tol, m)
                total += k
                if fc <= limit and is_interior(cand):
                    return cand, fc, total, "descent" if how == "newton" else how
        if math.isfinite(fc):
            best = min(best, fc)
    return None, best, total, "none"


def robust_step(state, reference, solution, time, *, horizon, horizon_time, horizon_gain,
                **params):
    """One safeguarded C/GMRES update; ``solution`` is ``None`` on a cold start.
    Keywords as :func:`_robust_step`; arithmetic that leaves the floats (a state
    of 1e200, say) is the clean failure too.
    """
    try:
        return _robust_step(state, reference, solution, time, horizon=horizon,
                            horizon_time=horizon_time, horizon_gain=horizon_gain, **params)
    except (ArithmeticError, ValueError) as error:  # x ** 2 overflows, math.cos(inf)
        if isinstance(error, ValueError) and "math domain" not in str(error):
            raise
        return (None, None, None, math.inf, 0, False,
                horizon_step(time, horizon_time, horizon_gain, horizon), "none",
                "the optimality condition is not finite at this state")


def _robust_step(state, reference, solution, time, *, horizon, dt, time_rate, residual_limit,
                 zeta, difference_step, horizon_time, horizon_gain, threshold, max_iterations,
                 wheelbase, max_accel, max_steer, phi_accel, phi_steer, steer_gradient,
                 terminal_weight, cost):
    """The update behind :func:`robust_step`.

    Returns ``(solution, command, current, f_norm, iterations, converged,
    horizon_dt, recovery, reason)``. ``current`` solves the optimality
    condition at ``state`` to ``f_norm <= residual_limit`` and ``command`` is
    its first stage; ``solution`` is ``current`` predicted ``dt`` ahead, for
    the next call. All three are ``None`` when no solution was found.
    """
    n, ht = horizon, difference_step
    hdt = horizon_step(time, horizon_time, horizon_gain, n)
    problem = Problem(reference, hdt, wheelbase, max_accel, max_steer, phi_accel, phi_steer,
                      steer_gradient, terminal_weight,
                      arrival_shape(horizon_time, wheelbase) if cost == "arrival" else None)
    size = n * STAGE
    m = size if max_iterations is None else min(max_iterations, size)
    recovery, total = "none", 0
    with np.errstate(all="ignore"):
        usable = solution is not None and is_interior(solution)
        f = problem.residual(state, solution) if usable else None
        fn = float(np.linalg.norm(f)) if usable else math.inf
        if not fn <= residual_limit:
            solution, fn, total, recovery = recover(
                problem, state, solution if math.isfinite(fn) else None, n, threshold,
                residual_limit, m)
            if solution is None:
                return (None, None, None, fn, total, False, hdt, recovery,
                        "no solution of the optimality condition was found at this state")
            f = problem.residual(state, solution)
        before = time - dt * time_rate
        if (problem.cos_power == 1 and hdt > 0.0
                and math.floor(time / SEARCH_PERIOD) != math.floor(before / SEARCH_PERIOD)
                and abs(state[3] - reference[3]) <= SLOW and abs(solution[0, 0]) <= SLOW):
            cand, fc, k = escape(problem, state, solution, threshold, residual_limit, m)
            total += k
            if cand is not None:
                solution, fn, recovery = cand, fc, "escape"
                f = problem.residual(state, solution)
        current = solution
        x, y, yaw, v = state
        u1, u2 = float(current[0, 0]), float(current[0, 1])
        # The "arrival" cost bends within centimetres: its differences are taken
        # over increments that stay inside that range.
        hj = min(ht, ARRIVAL_DIFFERENCES[1]) if cost == "arrival" else ht
        ht = min(ht, ARRIVAL_DIFFERENCES[0]) if cost == "arrival" else ht
        ahead = [x + math.cos(yaw) * v * ht, y + math.sin(yaw) * v * ht,
                 yaw + v / wheelbase * math.sin(u2) * ht, v + u1 * ht]
        hdt_ahead = horizon_step(time + ht * time_rate, horizon_time, horizon_gain, n)
        f_xt = problem.residual(ahead, current, hdt_ahead)  # F(U, x + h x', t + h)
        right = -zeta * f - ((f_xt - f) / ht)

        def matvec(direction):  # forward-difference Jacobian-vector product dF/dU . direction
            return (problem.residual(ahead, current + (direction * hj).reshape(n, STAGE),
                                     hdt_ahead) - f_xt) / hj

        du, iterations, converged = _gmres_restarted(matvec, right, threshold, m)
        step = du.reshape(n, STAGE) * dt
        new = current
        if np.all(np.isfinite(step)):
            new = current + _step_fraction(current, step) * step
            if not is_interior(new):
                new = current  # no prediction this time; the next call corrects
    command = [min(max(u1, -max_accel), max_accel), min(max(u2, -max_steer), max_steer)]
    return new, command, current, fn, total + iterations, converged, hdt, recovery, "ok"


def cgmres_step(state, reference, solution, time, *, dt, zeta, difference_step, horizon_time,
                horizon_gain, threshold, max_iterations, wheelbase, max_accel, max_steer,
                phi_accel, phi_steer, steer_gradient, gmres_update, terminal_weight=1.0,
                cost="upstream"):
    """One C/GMRES update without safeguards (``NMPCControllerCGMRES.calc_input``).

    Returns ``(solution, f_norm, iterations, converged, horizon_dt)``; the
    command is ``solution[0, :2]``.
    """
    n = len(solution)
    ht = difference_step
    horizon_dt = horizon_step(time, horizon_time, horizon_gain, n)
    problem = Problem(reference, horizon_dt, wheelbase, max_accel, max_steer, phi_accel,
                      phi_steer, steer_gradient, terminal_weight,
                      arrival_shape(horizon_time, wheelbase) if cost == "arrival" else None)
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
    """Closed loop of upstream ``main``: update the controller, apply its input.

    Returns ``(states, commands, f_norms, solution, reason, counts)``;
    ``states`` has one more row than ``commands``, ``reason`` is ``"ok"`` or
    why the rollout stopped early and ``counts`` the recoveries by kind.
    """
    params = dict(params)
    n = params.pop("horizon")
    limit = params.pop("residual_limit")
    upstream = params["gmres_update"] == "upstream"
    if not upstream:
        del params["gmres_update"]
    solution = initial_solution(n) if upstream else None
    states, commands, f_norms = [list(state)], [], []
    counts = dict.fromkeys(RECOVERIES[1:], 0)
    tick = dt * time_scale
    for i in range(1, steps + 1):
        if upstream:
            new, f_norm, _, _, _ = cgmres_step(state, reference, solution, float(i) * tick,
                                               dt=dt, **params)
            if not (is_sane(new) and math.isfinite(f_norm)):
                return states, commands, f_norms, solution, "the controller diverged", counts
            command = [float(new[0, 0]), float(new[0, 1])]
        else:
            new, command, _, f_norm, _, _, _, recovery, reason = robust_step(
                state, reference, solution, float(i) * tick, horizon=n, dt=dt,
                time_rate=time_scale, residual_limit=limit, **params)
            if new is None:
                return states, commands, f_norms, solution, reason, counts
            if recovery != "none":
                counts[recovery] += 1
        solution = new
        state = plant_step(state, command[0], command[1], dt, wheelbase=params["wheelbase"])
        states.append(state)
        commands.append(command)
        f_norms.append(f_norm)
    return states, commands, f_norms, solution, "ok", counts
