"""6-DoF rocket powered landing by successive convexification, from PythonRobotics.

Source: ``AerialNavigation/rocket_powered_landing/rocket_powered_landing.py``
(https://github.com/AtsushiSakai/PythonRobotics), itself after Szmuk and
Acikmese, "Successive Convexification for 6-DoF Mars Rocket Powered Landing
with Free-Final-Time".
Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

State ``[m, r (3), v (3), q (4), w (3)]``: mass, inertial position and
velocity, body←inertial unit quaternion (scalar first), body angular
velocity. Input: the thrust vector in the body frame. The inertial x axis
points up and the body x axis is the rocket's long axis, as upstream.

Each iteration linearises the dynamics about the previous trajectory
(first-order hold on the input, time-of-flight ``sigma`` as a variable),
solves a second-order cone programme with trust-region and virtual-control
penalties, and repeats until the trajectory stops changing. The model
functions, the discretisation (``scipy.integrate.odeint`` on the stacked
sensitivity system), the constraints, the weights and the convergence test
are upstream's. cvxpy and scipy are imported inside ``solve``.

Deviations from upstream:

- the boundary states and the model parameters are arguments (upstream
  draws a random initial state and hard-codes gravity, fuel rate, thrust
  arm and inertia into the dynamics); angles are in radians;
- the glide-slope cone has its apex at the final position (upstream: the
  origin, which is its final position);
- the initial attitude is free by default, as upstream, and can be pinned;
- a solver failure is a clean ``ok: False`` carrying the last good iterate
  (upstream crashes on the ``None`` it reads back).
"""

from __future__ import annotations

import math
import warnings

import numpy as np

N_X = 14
N_U = 3
_SOLVERS = ("CLARABEL", "SCS")


class Model:
    """Upstream ``Rocket_Model_6DoF`` with its constants as attributes."""

    def __init__(self, x_init, x_final, p):
        self.x_init = x_init
        self.x_final = x_final
        self.m_dry = p["dry_mass"]
        self.t_max = p["max_thrust"]
        self.t_min = p["min_thrust"]
        self.tan_delta_max = math.tan(p["max_gimbal"])
        self.cos_theta_max = math.cos(p["max_tilt"])
        self.tan_gamma_gs = math.tan(p["glideslope"])
        self.w_b_max = p["max_angular_rate"]
        self.g = p["gravity"]  # along -x (inertial)
        self.alpha_m = p["fuel_rate"]
        self.lever = p["thrust_arm"] / p["inertia"]  # torque per unit lateral thrust / J
        self.free_initial_attitude = p["free_initial_attitude"]

    def f(self, x, u):
        m, vx, vy, vz = x[0], x[4], x[5], x[6]
        q0, q1, q2, q3, wx, wy, wz = x[7:14]
        ux, uy, uz = u
        return np.array([
            -self.alpha_m * np.sqrt(ux ** 2 + uy ** 2 + uz ** 2),
            vx,
            vy,
            vz,
            (-self.g * m - ux * (2 * q2 ** 2 + 2 * q3 ** 2 - 1) - 2 * uy * (q0 * q3 - q1 * q2)
             + 2 * uz * (q0 * q2 + q1 * q3)) / m,
            (2 * ux * (q0 * q3 + q1 * q2) - uy * (2 * q1 ** 2 + 2 * q3 ** 2 - 1)
             - 2 * uz * (q0 * q1 - q2 * q3)) / m,
            (-2 * ux * (q0 * q2 - q1 * q3) + 2 * uy * (q0 * q1 + q2 * q3)
             - uz * (2 * q1 ** 2 + 2 * q2 ** 2 - 1)) / m,
            -0.5 * q1 * wx - 0.5 * q2 * wy - 0.5 * q3 * wz,
            0.5 * q0 * wx + 0.5 * q2 * wz - 0.5 * q3 * wy,
            0.5 * q0 * wy - 0.5 * q1 * wz + 0.5 * q3 * wx,
            0.5 * q0 * wz + 0.5 * q1 * wy - 0.5 * q2 * wx,
            0.0,
            self.lever * uz,
            -self.lever * uy,
        ])

    def a(self, x, u):
        m = x[0]
        q0, q1, q2, q3, wx, wy, wz = x[7:14]
        ux, uy, uz = u
        out = np.zeros((N_X, N_X))
        out[1, 4] = out[2, 5] = out[3, 6] = 1.0
        out[4, 0] = (ux * (2 * q2 ** 2 + 2 * q3 ** 2 - 1) + 2 * uy * (q0 * q3 - q1 * q2)
                     - 2 * uz * (q0 * q2 + q1 * q3)) / m ** 2
        out[4, 7:11] = (2 * (q2 * uz - q3 * uy) / m, 2 * (q2 * uy + q3 * uz) / m,
                        2 * (q0 * uz + q1 * uy - 2 * q2 * ux) / m,
                        2 * (-q0 * uy + q1 * uz - 2 * q3 * ux) / m)
        out[5, 0] = (-2 * ux * (q0 * q3 + q1 * q2) + uy * (2 * q1 ** 2 + 2 * q3 ** 2 - 1)
                     + 2 * uz * (q0 * q1 - q2 * q3)) / m ** 2
        out[5, 7:11] = (2 * (-q1 * uz + q3 * ux) / m, 2 * (-q0 * uz - 2 * q1 * uy + q2 * ux) / m,
                        2 * (q1 * ux + q3 * uz) / m, 2 * (q0 * ux + q2 * uz - 2 * q3 * uy) / m)
        out[6, 0] = (2 * ux * (q0 * q2 - q1 * q3) - 2 * uy * (q0 * q1 + q2 * q3)
                     + uz * (2 * q1 ** 2 + 2 * q2 ** 2 - 1)) / m ** 2
        out[6, 7:11] = (2 * (q1 * uy - q2 * ux) / m, 2 * (q0 * uy - 2 * q1 * uz + q3 * ux) / m,
                        2 * (-q0 * ux - 2 * q2 * uz + q3 * uy) / m, 2 * (q1 * ux + q2 * uy) / m)
        out[7, 8:14] = (-0.5 * wx, -0.5 * wy, -0.5 * wz, -0.5 * q1, -0.5 * q2, -0.5 * q3)
        out[8, 7:14] = (0.5 * wx, 0.0, 0.5 * wz, -0.5 * wy, 0.5 * q0, -0.5 * q3, 0.5 * q2)
        out[9, 7:14] = (0.5 * wy, -0.5 * wz, 0.0, 0.5 * wx, 0.5 * q3, 0.5 * q0, -0.5 * q1)
        out[10, 7:14] = (0.5 * wz, 0.5 * wy, -0.5 * wx, 0.0, -0.5 * q2, 0.5 * q1, 0.5 * q0)
        return out

    def b(self, x, u):
        m = x[0]
        q0, q1, q2, q3 = x[7:11]
        ux, uy, uz = u
        norm = np.sqrt(ux ** 2 + uy ** 2 + uz ** 2)
        out = np.zeros((N_X, N_U))
        out[0] = (-self.alpha_m * ux / norm, -self.alpha_m * uy / norm, -self.alpha_m * uz / norm)
        out[4] = ((-2 * q2 ** 2 - 2 * q3 ** 2 + 1) / m, 2 * (-q0 * q3 + q1 * q2) / m,
                  2 * (q0 * q2 + q1 * q3) / m)
        out[5] = (2 * (q0 * q3 + q1 * q2) / m, (-2 * q1 ** 2 - 2 * q3 ** 2 + 1) / m,
                  2 * (-q0 * q1 + q2 * q3) / m)
        out[6] = (2 * (-q0 * q2 + q1 * q3) / m, 2 * (q0 * q1 + q2 * q3) / m,
                  (-2 * q1 ** 2 - 2 * q2 ** 2 + 1) / m)
        out[12, 2] = self.lever
        out[13, 1] = -self.lever
        return out

    def initialize_trajectory(self, k_nodes):
        """Straight-line guess: hover thrust, identity attitude."""
        x = np.empty((N_X, k_nodes))
        u = np.empty((N_U, k_nodes))
        for k in range(k_nodes):
            alpha1 = (k_nodes - k) / k_nodes
            alpha2 = k / k_nodes
            x[:, k] = alpha1 * self.x_init + alpha2 * self.x_final
            x[7:11, k] = (1.0, 0.0, 0.0, 0.0)
            u[:, k] = x[0, k] * np.array([self.g, 0.0, 0.0])
        return x, u

    def constraints(self, cvxpy, x_v, u_v, u_last_p):
        r_final = self.x_final[1:4]
        constraints = [
            x_v[0, 0] == self.x_init[0],
            x_v[1:4, 0] == self.x_init[1:4],
            x_v[4:7, 0] == self.x_init[4:7],
            x_v[11:14, 0] == self.x_init[11:14],
            x_v[1:, -1] == self.x_final[1:],  # final mass is free
            u_v[1:3, -1] == 0,
        ]
        if not self.free_initial_attitude:
            constraints += [x_v[7:11, 0] == self.x_init[7:11]]
        constraints += [
            x_v[0, :] >= self.m_dry,
            cvxpy.norm(x_v[2:4, :] - r_final[1:3, None], axis=0)
            <= (x_v[1, :] - r_final[0]) / self.tan_gamma_gs,  # glide slope
            cvxpy.norm(x_v[9:11, :], axis=0) <= np.sqrt((1 - self.cos_theta_max) / 2),  # tilt
            cvxpy.norm(x_v[11:14, :], axis=0) <= self.w_b_max,
            cvxpy.norm(u_v[1:3, :], axis=0) <= self.tan_delta_max * u_v[0, :],  # gimbal
            cvxpy.norm(u_v, axis=0) <= self.t_max,
        ]
        # Lower thrust bound, linearised about the previous input.
        rhs = [u_last_p[:, k] / cvxpy.norm(u_last_p[:, k]) @ u_v[:, k]
               for k in range(x_v.shape[1])]
        constraints += [self.t_min <= cvxpy.vstack(rhs)]
        return constraints


class Integrator:
    """Upstream ``Integrator``: first-order-hold discretisation of the linearisation."""

    def __init__(self, model, k_nodes):
        from scipy.integrate import odeint

        self._odeint = odeint
        self.m = model
        self.k_nodes = k_nodes
        n_x, n_u = N_X, N_U
        self.a_bar = np.zeros([n_x * n_x, k_nodes - 1])
        self.b_bar = np.zeros([n_x * n_u, k_nodes - 1])
        self.c_bar = np.zeros([n_x * n_u, k_nodes - 1])
        self.s_bar = np.zeros([n_x, k_nodes - 1])
        self.z_bar = np.zeros([n_x, k_nodes - 1])
        ends = np.cumsum([n_x, n_x * n_x, n_x * n_u, n_x * n_u, n_x, n_x])
        self.x_ind = slice(0, ends[0])
        self.a_ind = slice(ends[0], ends[1])
        self.b_ind = slice(ends[1], ends[2])
        self.c_ind = slice(ends[2], ends[3])
        self.s_ind = slice(ends[3], ends[4])
        self.z_ind = slice(ends[4], ends[5])
        self.v0 = np.zeros(ends[5])
        self.v0[self.a_ind] = np.eye(n_x).reshape(-1)
        self.dt = 1.0 / (k_nodes - 1)

    def discretize(self, x, u, sigma):
        for k in range(self.k_nodes - 1):
            self.v0[self.x_ind] = x[:, k]
            v = np.array(self._odeint(self._dvdt, self.v0, (0, self.dt),
                                      args=(u[:, k], u[:, k + 1], sigma))[1, :])
            phi = v[self.a_ind].reshape((N_X, N_X))
            self.a_bar[:, k] = phi.flatten(order="F")
            self.b_bar[:, k] = (phi @ v[self.b_ind].reshape((N_X, N_U))).flatten(order="F")
            self.c_bar[:, k] = (phi @ v[self.c_ind].reshape((N_X, N_U))).flatten(order="F")
            self.s_bar[:, k] = phi @ v[self.s_ind]
            self.z_bar[:, k] = phi @ v[self.z_ind]
        return self.a_bar, self.b_bar, self.c_bar, self.s_bar, self.z_bar

    def _dvdt(self, v, t, u_t0, u_t1, sigma):
        alpha = (self.dt - t) / self.dt
        beta = t / self.dt
        x = v[self.x_ind]
        u = u_t0 + beta * (u_t1 - u_t0)
        phi_a_xi = np.linalg.inv(v[self.a_ind].reshape((N_X, N_X)))
        a_subs = sigma * self.m.a(x, u)
        b_subs = sigma * self.m.b(x, u)
        f_subs = self.m.f(x, u)
        dvdt = np.zeros_like(v)
        dvdt[self.x_ind] = sigma * f_subs
        dvdt[self.a_ind] = (a_subs @ v[self.a_ind].reshape((N_X, N_X))).reshape(-1)
        dvdt[self.b_ind] = (phi_a_xi @ b_subs).reshape(-1) * alpha
        dvdt[self.c_ind] = (phi_a_xi @ b_subs).reshape(-1) * beta
        dvdt[self.s_ind] = phi_a_xi @ f_subs
        dvdt[self.z_ind] = phi_a_xi @ (-(a_subs @ x) - b_subs @ u)
        return dvdt


class Problem:
    """Upstream ``SCProblem``: the convex sub-problem, parametrised by the linearisation."""

    def __init__(self, cvxpy, model, k_nodes):
        self.cvxpy = cvxpy
        self.var = {
            "X": cvxpy.Variable((N_X, k_nodes)),
            "U": cvxpy.Variable((N_U, k_nodes)),
            "sigma": cvxpy.Variable(nonneg=True),
            "nu": cvxpy.Variable((N_X, k_nodes - 1)),
            "delta_norm": cvxpy.Variable(nonneg=True),
            "sigma_norm": cvxpy.Variable(nonneg=True),
        }
        self.par = {
            "A_bar": cvxpy.Parameter((N_X * N_X, k_nodes - 1)),
            "B_bar": cvxpy.Parameter((N_X * N_U, k_nodes - 1)),
            "C_bar": cvxpy.Parameter((N_X * N_U, k_nodes - 1)),
            "S_bar": cvxpy.Parameter((N_X, k_nodes - 1)),
            "z_bar": cvxpy.Parameter((N_X, k_nodes - 1)),
            "X_last": cvxpy.Parameter((N_X, k_nodes)),
            "U_last": cvxpy.Parameter((N_U, k_nodes)),
            "sigma_last": cvxpy.Parameter(nonneg=True),
            "weight_sigma": cvxpy.Parameter(nonneg=True),
            "weight_delta": cvxpy.Parameter(nonneg=True),
            "weight_delta_sigma": cvxpy.Parameter(nonneg=True),
            "weight_nu": cvxpy.Parameter(nonneg=True),
        }
        var, par = self.var, self.par
        constraints = model.constraints(cvxpy, var["X"], var["U"], par["U_last"])
        constraints += [
            var["X"][:, k + 1]
            == cvxpy.reshape(par["A_bar"][:, k], (N_X, N_X), order="F") @ var["X"][:, k]
            + cvxpy.reshape(par["B_bar"][:, k], (N_X, N_U), order="F") @ var["U"][:, k]
            + cvxpy.reshape(par["C_bar"][:, k], (N_X, N_U), order="F") @ var["U"][:, k + 1]
            + par["S_bar"][:, k] * var["sigma"]
            + par["z_bar"][:, k]
            + var["nu"][:, k]
            for k in range(k_nodes - 1)
        ]
        # Trust regions.
        dx = cvxpy.sum(cvxpy.square(var["X"] - par["X_last"]), axis=0)
        du = cvxpy.sum(cvxpy.square(var["U"] - par["U_last"]), axis=0)
        ds = var["sigma"] - par["sigma_last"]
        constraints += [cvxpy.norm(dx + du, 1) <= var["delta_norm"]]
        constraints += [cvxpy.norm(ds, "inf") <= var["sigma_norm"]]
        constraints += [var["sigma"] >= 0.1]
        objective = cvxpy.Minimize(
            par["weight_sigma"] * var["sigma"]
            + par["weight_nu"] * cvxpy.norm(var["nu"], "inf")
            + par["weight_delta"] * var["delta_norm"]
            + par["weight_delta_sigma"] * var["sigma_norm"])
        self.prob = cvxpy.Problem(objective, constraints)

    def solve(self, solver, **parameters):
        """Returns ``"ok"`` or the reason the sub-problem has no usable solution."""
        cvxpy = self.cvxpy
        for key, value in parameters.items():
            self.par[key].value = value
        try:
            with warnings.catch_warnings():  # the problem is not DPP; cvxpy says so
                warnings.simplefilter("ignore")
                self.prob.solve(verbose=False, solver=solver)
        except cvxpy.error.SolverError as exc:
            return f"solver error: {exc}"
        if self.prob.status not in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE) \
                or self.var["X"].value is None:
            return f"solver status: {self.prob.status}"
        return "ok"


def solve(x_init, x_final, p):
    """Upstream ``main`` loop.

    Returns a dict with ``ok``, ``converged``, ``reason``, ``X`` ``(14, K)``,
    ``U`` ``(3, K)``, ``sigma``, ``iterations`` and the last ``delta_norm``,
    ``sigma_norm``, ``nu_norm``.
    """
    import cvxpy  # lazy: heavy, and only this tool needs it

    k_nodes = p["nodes"]
    model = Model(x_init, x_final, p)
    x, u = model.initialize_trajectory(k_nodes)
    sigma = float(p["time_guess"])
    out = {"ok": False, "converged": False, "reason": "", "X": x, "U": u, "sigma": sigma,
           "iterations": 0, "delta_norm": math.inf, "sigma_norm": math.inf, "nu_norm": math.inf}
    if p["max_iterations"] == 0:
        out["reason"] = "no iterations were run"
        return out

    solver = next((s for s in _SOLVERS if s in cvxpy.installed_solvers()), None)
    integrator = Integrator(model, k_nodes)
    problem = Problem(cvxpy, model, k_nodes)
    w_delta = p["weight_delta"]
    for it in range(p["max_iterations"]):
        a_bar, b_bar, c_bar, s_bar, z_bar = integrator.discretize(x, u, sigma)
        if not all(np.all(np.isfinite(m)) for m in (a_bar, b_bar, c_bar, s_bar, z_bar)):
            out["reason"] = f"iteration {it + 1}: the linearisation is not finite"
            return out
        status = problem.solve(
            solver, A_bar=a_bar, B_bar=b_bar, C_bar=c_bar, S_bar=s_bar, z_bar=z_bar,
            X_last=x, U_last=u, sigma_last=sigma, weight_sigma=p["weight_sigma"],
            weight_nu=p["weight_nu"], weight_delta=w_delta,
            weight_delta_sigma=p["weight_delta_sigma"])
        if status != "ok":
            out["reason"] = f"iteration {it + 1}: {status}"
            return out
        x = np.array(problem.var["X"].value)
        u = np.array(problem.var["U"].value)
        sigma = float(problem.var["sigma"].value)
        out.update(ok=True, X=x, U=u, sigma=sigma, iterations=it + 1,
                   delta_norm=float(problem.var["delta_norm"].value),
                   sigma_norm=float(problem.var["sigma_norm"].value),
                   nu_norm=float(np.linalg.norm(problem.var["nu"].value, np.inf)))
        if out["delta_norm"] < p["delta_tolerance"] and out["sigma_norm"] < p["sigma_tolerance"] \
                and out["nu_norm"] < p["nu_tolerance"]:
            out.update(converged=True, reason="ok")
            return out
        w_delta *= 1.5
    out["reason"] = f"did not converge within {p['max_iterations']} iterations"
    return out
