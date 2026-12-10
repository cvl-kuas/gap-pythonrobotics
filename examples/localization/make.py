"""Figures, animations and the GaP graph of the localization examples.

    python examples/localization/make.py

Every tool of the bundle is one filter step, so this script simulates a
drive (seeded noise) and calls the step tool once per cycle through
``ex.call``, exactly as a graph's script node would with ``ctx.tool``.
Nothing is drawn from made-up data.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import ex  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from gap.builder import Ref, Subgraph, Workflow  # noqa: E402

IMG = ex.out_dir(__file__)
DT = 0.1
#: Beacons of PythonRobotics' particle_filter.py.
LANDMARKS = [[10.0, 0.0], [10.0, 10.0], [0.0, 15.0], [-5.0, 20.0]]
#: Upstream's demo noise: odometry [v, yaw_rate] and GPS per axis.
INPUT_STD = (1.0, math.radians(30.0))
GPS_STD = 0.5


# --------------------------------------------------------------------------
# Simulation (the "robot"); the motion itself comes from localization.motion_model
# --------------------------------------------------------------------------

def simulate(steps: int, seed: int, input_std=INPUT_STD):
    """Constant [1 m/s, 0.1 rad/s] command with noisy odometry (upstream's demo).

    Returns the rng (for sensor noise), true states, dead-reckoning states and
    the measured controls.
    """
    rng = np.random.default_rng(seed)
    x_true, x_dr = [0.0] * 4, [0.0] * 4
    truth, dead, controls = [], [], []
    for _ in range(steps):
        u = [1.0, 0.1]
        ud = (np.array(u) + rng.standard_normal(2) * input_std).tolist()
        x_true = ex.call("localization.motion_model", x=x_true, u=u, dt=DT)["x"]
        x_dr = ex.call("localization.motion_model", x=x_dr, u=ud, dt=DT)["x"]
        truth.append(x_true)
        dead.append(x_dr)
        controls.append(ud)
    return rng, np.array(truth), np.array(dead), controls


def gps_fixes(truth, rng, std=GPS_STD):
    return (truth[:, :2] + rng.standard_normal((len(truth), 2)) * std).tolist()


def landmark_rows(xt, rng, range_std, max_range, bearing_std=None):
    """``[range, lm_x, lm_y]`` rows, or ``[range, bearing, lm_x, lm_y]`` with ``bearing_std``."""
    rows = []
    for lx, ly in LANDMARKS:
        d = math.hypot(lx - xt[0], ly - xt[1])
        if d > max_range:
            continue
        r = d + rng.standard_normal() * range_std
        if bearing_std is None:
            rows.append([r, lx, ly])
        else:
            b = math.atan2(ly - xt[1], lx - xt[0]) - xt[2] + rng.standard_normal() * bearing_std
            rows.append([r, b, lx, ly])
    return rows


def err(est, truth):
    """Position error [m] at every step."""
    return np.hypot(*(np.asarray(est)[:, :2] - np.asarray(truth)[:, :2]).T)


def rmse(est, truth):
    return float(np.sqrt(np.mean(err(est, truth) ** 2)))


def ellipse(mean, cov, n_sigma=3.0):
    """Outline of the ``n_sigma`` ellipse of a 2x2 covariance."""
    vals, vecs = np.linalg.eigh(np.asarray(cov)[:2, :2])
    t = np.linspace(0.0, 2.0 * math.pi, 40)
    pts = vecs @ (n_sigma * np.sqrt(np.maximum(vals, 0.0))[:, None] * np.array([np.cos(t), np.sin(t)]))
    return mean[0] + pts[0], mean[1] + pts[1]


def run_gaussian(tool, controls, fixes, **kwargs):
    """Thread ``x``/``P`` through one of the Gaussian step tools."""
    n = 5 if tool == "ekf_velocity_correction_step" else 4
    x, P = [0.0] * 4 + [1.0] * (n - 4), np.eye(n).tolist()
    xs, Ps = [], []
    for u, z in zip(controls, fixes, strict=True):
        out = ex.call(f"localization.{tool}", x=x, P=P, u=u, z=z, dt=DT, **kwargs)
        x, P = out["x"], out["P"]
        xs.append(x)
        Ps.append(P)
    return np.array(xs), np.array(Ps)


def limits(ax, *series, pad=2.0):
    pts = np.vstack([np.asarray(s)[:, :2] for s in series])
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)


# --------------------------------------------------------------------------
# One drive, every filter
# --------------------------------------------------------------------------

def drive_all(steps=500, seed=12):
    """Run the six filters on one simulated drive and keep what the figures need."""
    rng, truth, dead, controls = simulate(steps, seed)
    fixes = gps_fixes(truth, rng)
    ranges = [landmark_rows(xt, rng, 0.2, 20.0) for xt in truth]
    range_bearing = [landmark_rows(xt, rng, 0.2, 20.0, math.radians(1.0)) for xt in truth]
    run = {"truth": truth, "dead": dead, "controls": controls, "fixes": np.array(fixes),
           "ranges": ranges}

    for name in ("ekf_step", "ukf_step", "ckf_step"):
        run[name], run[name + "_P"] = run_gaussian(name, controls, fixes)

    # Particle filter: 100 particles at the origin, ranges only.
    particles, weights = np.zeros((100, 4)).tolist(), None
    est, clouds, resampled = [], [], 0
    for k, (u, obs) in enumerate(zip(controls, ranges, strict=True)):
        out = ex.call("localization.particle_filter_step", particles=particles, weights=weights,
                      u=u, observations=obs, dt=DT, seed=k)
        particles, weights = out["particles"], out["weights"]
        est.append(out["x"])
        clouds.append(np.array(particles)[:, :2])
        resampled += out["resampled"]
    run["particle_filter_step"], run["pf_clouds"], run["pf_resampled"] = np.array(est), clouds, resampled

    # Ensemble Kalman filter: 20 members, range and bearing.
    ensemble = np.zeros((20, 4)).tolist()
    est, clouds = [], []
    for k, (u, obs) in enumerate(zip(controls, range_bearing, strict=True)):
        out = ex.call("localization.enkf_step", ensemble=ensemble, u=u, observations=obs,
                      dt=DT, seed=k)
        ensemble = out["ensemble"]
        est.append(out["x"])
        clouds.append(np.array(ensemble)[:, :2])
    run["enkf_step"], run["enkf_clouds"] = np.array(est), clouds

    # Histogram filter: unknown start, known heading (compass), and upstream's
    # harsher range sensor: 10 m reach, 2 m noise.
    short_ranges = [landmark_rows(xt, rng, 2.0, 10.0) for xt in truth]
    grid = ex.call("localization.histogram_filter_init", bounds=[-15.0, -5.0, 15.0, 25.0],
                   resolution=0.5)
    belief, residual = grid["belief"], grid["residual"]
    est, beliefs, yaw = [], [], 0.0
    for k, (u, obs) in enumerate(zip(controls, short_ranges, strict=True)):
        out = ex.call("localization.histogram_filter_step", belief=belief, bounds=grid["bounds"],
                      resolution=grid["resolution"], residual=residual, u=u, yaw=yaw,
                      observations=obs, dt=DT)
        belief, residual = out["belief"], out["residual"]
        yaw = truth[k, 2]                      # compass: heading during the next step
        est.append(out["x_mean"])
        if k < 150:
            beliefs.append(np.array(belief))
    run["histogram_filter_step"], run["beliefs"], run["grid"] = np.array(est), beliefs, grid
    run["short_ranges"] = short_ranges
    return run


def scene(ax, run, landmarks=False):
    if landmarks:
        ax.plot(*ex.xy(LANDMARKS), "*", color="black", ms=10, label="landmark")
    ex.equal(ax)
    limits(ax, run["truth"], run["dead"])
    ax.set_ylim(ax.get_ylim()[0] - 6.0, ax.get_ylim()[1])      # room for the legend


def anim_ekf(run):
    """Truth, dead reckoning, GPS fixes and the EKF belief with its 3-sigma ellipse."""
    truth, dead, est, P = run["truth"], run["dead"], run["ekf_step"], run["ekf_step_P"]
    idx = ex.frame_indices(len(truth), 50)
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    scene(ax, run)
    fix, = ax.plot([], [], ".", color=ex.GREY, ms=3, alpha=0.6, label="GPS fix")
    lt, = ax.plot([], [], color="black", lw=1.5, label="ground truth")
    ld, = ax.plot([], [], color=ex.ORANGE, lw=1.2, label="dead reckoning")
    le, = ax.plot([], [], color=ex.BLUE, lw=1.5, label="ekf_step estimate")
    el, = ax.plot([], [], color=ex.RED, lw=1.2, label="3-sigma ellipse")
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    title = ax.set_title("")

    def update(i):
        k = idx[i]
        fix.set_data(run["fixes"][:k + 1, 0], run["fixes"][:k + 1, 1])
        lt.set_data(truth[:k + 1, 0], truth[:k + 1, 1])
        ld.set_data(dead[:k + 1, 0], dead[:k + 1, 1])
        le.set_data(est[:k + 1, 0], est[:k + 1, 1])
        el.set_data(*ellipse(est[k], P[k]))
        title.set_text(f"ekf_step: t = {(k + 1) * DT:4.1f} s, error {err(est, truth)[k]:.2f} m")

    ex.save_gif(fig, update, len(idx), IMG / "ekf.gif", fps=10)


def anim_landmark_filters(run):
    """Particle cloud and EnKF ensemble around the robot: overview and a close-up."""
    truth, dead = run["truth"], run["dead"]
    pf, enkf = run["particle_filter_step"], run["enkf_step"]
    idx = ex.frame_indices(len(truth), 30)
    half = 1.2
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9))
    ax = axes[0]
    scene(ax, run, landmarks=True)
    rays = [ax.plot([], [], color=ex.GREEN, lw=0.7, alpha=0.7)[0] for _ in LANDMARKS]
    lt, = ax.plot([], [], color="black", lw=1.5, label="ground truth")
    ld, = ax.plot([], [], color=ex.ORANGE, lw=1.2, label="dead reckoning")
    lp, = ax.plot([], [], color=ex.RED, lw=1.2, label="particle_filter_step")
    le, = ax.plot([], [], color=ex.BLUE, lw=1.2, ls="--", label="enkf_step")
    box, = ax.plot([], [], color=ex.GREY, lw=1)
    ax.legend(loc="lower left", fontsize=7, frameon=True, ncol=2)
    ax.set_title("overview (green: ranges measured)")
    zoom = axes[1]
    zoom.set_aspect("equal", adjustable="box")
    zoom.set_title(f"close-up: {2 * half:.1f} m window on the true position")
    zoom.tick_params(labelbottom=False, labelleft=False)
    cp, = zoom.plot([], [], ".", color=ex.RED, ms=5, alpha=0.6, label="100 particles")
    ce, = zoom.plot([], [], "s", color=ex.BLUE, ms=4, alpha=0.8, label="20 ensemble members")
    mp, = zoom.plot([], [], "x", color=ex.RED, ms=11, mew=2.5, label="particle filter estimate")
    me, = zoom.plot([], [], "+", color=ex.BLUE, ms=13, mew=2.5, label="EnKF estimate")
    mt, = zoom.plot([], [], "o", color="black", ms=7, label="ground truth")
    zoom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), fontsize=7, ncol=2)
    sup = fig.suptitle("")

    def update(i):
        k = idx[i]
        x, y = truth[k, :2]
        lt.set_data(truth[:k + 1, 0], truth[:k + 1, 1])
        ld.set_data(dead[:k + 1, 0], dead[:k + 1, 1])
        lp.set_data(pf[:k + 1, 0], pf[:k + 1, 1])
        le.set_data(enkf[:k + 1, 0], enkf[:k + 1, 1])
        box.set_data([x - half, x + half, x + half, x - half, x - half],
                     [y - half, y - half, y + half, y + half, y - half])
        seen = {(r[1], r[2]) for r in run["ranges"][k]}
        for ray, lm in zip(rays, LANDMARKS, strict=True):
            ray.set_data(([x, lm[0]], [y, lm[1]]) if tuple(lm) in seen else ([], []))
        cp.set_data(run["pf_clouds"][k][:, 0], run["pf_clouds"][k][:, 1])
        ce.set_data(run["enkf_clouds"][k][:, 0], run["enkf_clouds"][k][:, 1])
        mp.set_data([pf[k, 0]], [pf[k, 1]])
        me.set_data([enkf[k, 0]], [enkf[k, 1]])
        mt.set_data([x], [y])
        zoom.set_xlim(x - half, x + half)
        zoom.set_ylim(y - half, y + half)
        sup.set_text(f"t = {(k + 1) * DT:4.1f} s")

    ex.save_gif(fig, update, len(idx), IMG / "landmark_filters.gif", fps=6)


def anim_histogram(run):
    """The grid belief: uniform at first, then ring intersections, then one peak."""
    truth, beliefs = run["truth"], run["beliefs"]
    b = run["grid"]["bounds"]
    res = run["grid"]["resolution"]
    ext = [b[0] - res / 2, b[2] - res / 2, b[1] - res / 2, b[3] - res / 2]
    steps = [0, 1, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30] + list(range(35, 150, 6))
    fig, ax = plt.subplots(figsize=(4.3, 4.1))
    im = ax.imshow(beliefs[0].T, origin="lower", extent=ext, cmap="viridis")
    ax.plot(*ex.xy(LANDMARKS), "*", color="white", mec="black", ms=11, label="landmark")
    lt, = ax.plot([], [], color="white", lw=1.2, label="ground truth")
    pt, = ax.plot([], [], "o", color=ex.RED, ms=6, label="x_mean")
    ax.grid(False)
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    ex.equal(ax)
    title = ax.set_title("")

    def update(i):
        k = steps[i]
        im.set_data(beliefs[k].T)
        im.set_clim(0.0, beliefs[k].max())
        lt.set_data(truth[:k + 1, 0], truth[:k + 1, 1])
        est = run["histogram_filter_step"][k]
        pt.set_data([est[0]], [est[1]])
        title.set_text(f"step {k + 1}: error {err([est], [truth[k]])[0]:.2f} m, "
                       f"p_max {beliefs[k].max():.3f}")

    ex.save_gif(fig, update, len(steps), IMG / "histogram_filter.gif", fps=6)

    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.5), sharey=True)
    for ax, k in zip(axes, (0, 30, 80, 149), strict=True):
        est = run["histogram_filter_step"][k]
        seen = len(run["short_ranges"][k])
        ax.imshow(beliefs[k].T, origin="lower", extent=ext, cmap="viridis")
        ax.plot(*ex.xy(LANDMARKS), "*", color="white", mec="black", ms=10)
        ax.plot(truth[:k + 1, 0], truth[:k + 1, 1], color="white", lw=1.2)
        ax.plot(truth[k, 0], truth[k, 1], "o", color="white", mec="black", ms=6, label="ground truth")
        ax.plot(est[0], est[1], "o", color=ex.RED, ms=5, label="x_mean")
        ax.grid(False)
        ex.equal(ax, f"step {k + 1}: {seen} landmark(s) in reach\n"
                     f"error {err([est], [truth[k]])[0]:.2f} m, p_max {beliefs[k].max():.3f}")
    axes[0].legend(loc="lower left", fontsize=7, frameon=True)
    for ax in axes[1:]:
        ax.set_ylabel("")
    ex.savefig(fig, IMG / "histogram_filter.png")


FILTERS = [("ekf_step", ex.BLUE, "-"), ("ukf_step", ex.GREEN, "--"), ("ckf_step", ex.PURPLE, ":"),
           ("enkf_step", ex.RED, "-"), ("particle_filter_step", "#56B4E9", "-"),
           ("histogram_filter_step", ex.GREY, "-")]


def fig_comparison(run):
    """All six filters on the same drive: paths and error over time."""
    truth, dead = run["truth"], run["dead"]
    t = (np.arange(len(truth)) + 1) * DT
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    ax.plot(truth[:, 0], truth[:, 1], color="black", lw=2, label="ground truth")
    ax.plot(dead[:, 0], dead[:, 1], color=ex.ORANGE, lw=1.2, label="dead reckoning")
    for name, color, ls in FILTERS:
        ax.plot(run[name][:, 0], run[name][:, 1], color=color, ls=ls, lw=1.1)
    ax.plot(*ex.xy(LANDMARKS), "*", color="black", ms=10, label="landmark")
    ex.equal(ax, "one drive, 50 s (filter colours as on the right)")
    limits(ax, truth, dead)
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    ax = axes[1]

    def smooth(e, w=20):                       # RMS over a sliding 2 s window
        return np.sqrt(np.convolve(e ** 2, np.ones(w) / w, mode="valid"))

    ts = t[19:]
    ax.plot(ts, smooth(err(dead, truth)), color=ex.ORANGE, lw=1.2,
            label=f"dead reckoning (RMSE {rmse(dead, truth):.2f} m)")
    for name, color, ls in FILTERS:
        ax.plot(ts, smooth(err(run[name], truth)), color=color, ls=ls, lw=1.4,
                label=f"{name} (RMSE {rmse(run[name], truth):.2f} m)")
        print(f"  {name}: RMSE {rmse(run[name], truth):.3f} m, "
              f"after 10 s {rmse(run[name][100:], truth[100:]):.3f} m")
    print(f"  dead reckoning: RMSE {rmse(dead, truth):.3f} m; "
          f"particle filter re-sampled on {run['pf_resampled']} of {len(truth)} steps")
    ax.set_yscale("log")
    ax.set_ylim(0.05, 150)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [m]")
    ax.set_title("position error, RMS over a sliding 2 s window (log scale)")
    ax.legend(fontsize=7, ncol=2, loc="upper left", frameon=True)
    ex.savefig(fig, IMG / "comparison.png")


# --------------------------------------------------------------------------
# Default vs "upstream" Jacobian
# --------------------------------------------------------------------------

def fig_ekf_jacobian(seeds=20, steps=500):
    """ekf_step(jacobian="exact") against "upstream" on the same seeded drives,
    for three GPS noise levels (the filter's R stays at its default, 1 m)."""
    levels = [(0.25, ex.GREEN), (0.5, ex.BLUE), (1.0, ex.RED)]
    scores, trace = {}, {}
    for gps_std, _ in levels:
        for seed in range(seeds):
            rng, truth, _, controls = simulate(steps, seed)
            fixes = gps_fixes(truth, rng, gps_std)
            for mode in ("exact", "upstream"):
                est, P = run_gaussian("ekf_step", controls, fixes, jacobian=mode)
                scores.setdefault((gps_std, mode), []).append(rmse(est, truth))
                if seed == 0:
                    trace[gps_std, mode] = (rmse(est[100:], truth[100:]),
                                            float(np.sqrt(P[-1, 0, 0] + P[-1, 1, 1])))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    ax.plot([0.15, 0.7], [0.15, 0.7], color=ex.GREY, lw=1)
    ax.text(0.52, 0.5, "equal", color=ex.GREY, fontsize=7, rotation=45, ha="center", va="top")
    for gps_std, color in levels:
        exact, upstream = np.array(scores[gps_std, "exact"]), np.array(scores[gps_std, "upstream"])
        better = int((exact < upstream).sum())
        print(f"  ekf jacobian, GPS std {gps_std}: exact {exact.mean():.3f} m, upstream "
              f"{upstream.mean():.3f} m, exact better in {better} of {seeds} runs; seed 0 "
              f"1-sigma exact {trace[gps_std, 'exact'][1]:.3f} upstream "
              f"{trace[gps_std, 'upstream'][1]:.3f}")
        ax.plot(upstream, exact, "o", color=color, ms=4,
                label=f"GPS noise {gps_std} m: {exact.mean():.2f} vs {upstream.mean():.2f} m")
    ax.set_xlim(0.15, 0.7)
    ax.set_ylim(0.15, 0.7)
    ax.set_aspect("equal")
    ax.set_xlabel('position RMSE, jacobian="upstream" [m]')
    ax.set_ylabel('position RMSE, jacobian="exact" [m]')
    ax.set_title(f"{seeds} seeded runs per noise level\n(mean exact vs upstream)")
    ax.legend(loc="upper left", fontsize=7, frameon=True)

    ax = axes[1]
    xs = np.arange(len(levels))
    for off, mode, color in ((-0.2, "exact", ex.BLUE), (0.2, "upstream", ex.ORANGE)):
        ax.bar(xs + off, [trace[g, mode][1] for g, _ in levels], 0.36, color=color, alpha=0.35,
               label=f'reported sqrt(Pxx + Pyy), "{mode}"')
        ax.plot(xs + off, [trace[g, mode][0] for g, _ in levels], "D", color=color, ms=7,
                label=f'actual RMSE after 10 s, "{mode}"')
    ax.set_xticks(xs, [f"GPS noise {g} m" for g, _ in levels])
    ax.set_ylabel("[m]")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="x", visible=False)
    ax.set_title("seed 0: what the filter reports vs what it achieves")
    ax.legend(fontsize=7, loc="upper left", frameon=True)
    ex.savefig(fig, IMG / "ekf_jacobian.png")


# --------------------------------------------------------------------------
# Speed scale factor
# --------------------------------------------------------------------------

def fig_velocity_correction(steps=400, seed=3, true_scale=0.9):
    """The robot really moves at 0.9 v; the 5-state EKF finds the factor."""
    rng = np.random.default_rng(seed)
    x_true, x_dr = [0.0] * 4, [0.0] * 4
    truth, dead, controls, fixes = [], [], [], []
    for _ in range(steps):
        u = [1.0, 0.1]
        ud = (np.array(u) + rng.standard_normal(2) * (0.1, math.radians(5.0))).tolist()
        x_true = ex.call("localization.motion_model", x=x_true, u=[true_scale * u[0], u[1]],
                         dt=DT)["x"]
        x_dr = ex.call("localization.motion_model", x=x_dr, u=ud, dt=DT)["x"]
        truth.append(x_true)
        dead.append(x_dr)
        controls.append(ud)
        fixes.append((np.array(x_true[:2]) + rng.standard_normal(2) * 0.1).tolist())
    truth, dead = np.array(truth), np.array(dead)
    est = {m: run_gaussian("ekf_velocity_correction_step", controls, fixes, jacobian=m)[0]
           for m in ("exact", "upstream")}
    plain = run_gaussian("ekf_step", controls, fixes, R=(np.eye(2) * 0.01).tolist())[0]
    for m, e in est.items():
        print(f"  scale factor {m}: mean s after 10 s {e[100:, 4].mean():.3f}, "
              f"RMSE {rmse(e, truth):.3f} m")
    print(f"  dead reckoning RMSE {rmse(dead, truth):.3f} m, plain ekf_step {rmse(plain, truth):.3f} m")

    t = (np.arange(steps) + 1) * DT
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    ax.plot(truth[:, 0], truth[:, 1], color="black", lw=2, label="ground truth (moves at 0.9 v)")
    ax.plot(dead[:, 0], dead[:, 1], color=ex.ORANGE, lw=1.2, label="dead reckoning")
    ax.plot(est["exact"][:, 0], est["exact"][:, 1], color=ex.BLUE, lw=1.2,
            label="ekf_velocity_correction_step")
    ex.equal(ax, f"dead reckoning RMSE {rmse(dead, truth):.2f} m, "
                 f"filter {rmse(est['exact'], truth):.2f} m")
    ax.legend(fontsize=7, loc="lower left", frameon=True)
    ax = axes[1]
    ax.axhline(true_scale, color="black", lw=1, label="true factor 0.9")
    for m, color in (("exact", ex.BLUE), ("upstream", ex.ORANGE)):
        ax.plot(t, est[m][:, 4], color=color, lw=1,
                label=f'jacobian="{m}": mean after 10 s {est[m][100:, 4].mean():.2f}')
    ax.set_xlabel("time [s]")
    ax.set_ylabel("estimated scale factor s")
    ax.set_title("speed scale factor estimate (starts at 1.0)")
    ax.legend(fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "velocity_correction.png")


# --------------------------------------------------------------------------
# GPS / IMU fusion
# --------------------------------------------------------------------------

def figure_eight(t):
    """``reference_motion`` of upstream's gps_imu_fusion.py: true state and ideal IMU sample."""
    pos = np.array([20.0 * np.sin(0.1 * t), 10.0 * np.sin(0.2 * t)])
    vel = np.array([2.0 * np.cos(0.1 * t), 2.0 * np.cos(0.2 * t)])
    acc = np.array([-0.2 * np.sin(0.1 * t), -0.4 * np.sin(0.2 * t)])
    yaw = np.arctan2(vel[1], vel[0])
    yaw_rate = (vel[0] * acc[1] - vel[1] * acc[0]) / (vel @ vel)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.concatenate((pos, vel, [yaw])), np.concatenate((np.array([[c, s], [-s, c]]) @ acc,
                                                              [yaw_rate]))


def fig_gps_imu():
    """Upstream's simulation: IMU at 20 Hz with biases, GPS at 1 Hz, outage 20-30 s."""
    dt, gps_std = 0.05, 0.8
    imu_std = np.array([0.1, 0.1, np.deg2rad(0.3)])
    true_bias = np.array([0.04, -0.03, math.radians(0.4)])
    rng = np.random.default_rng(0)
    times = np.arange(1001) * dt
    truth = np.array([figure_eight(t)[0] for t in times])
    start = dict(position=truth[0, :2].tolist(), velocity=truth[0, 2:4].tolist(),
                 yaw=float(truth[0, 4]))
    beliefs = {"bias": ex.call("localization.gps_imu_fusion_init", **start),
               "no_bias": ex.call("localization.gps_imu_fusion_init", estimate_bias=False, **start)}
    beliefs["dead"] = beliefs["no_bias"]
    hist = {k: [b["x"]] for k, b in beliefs.items()}
    bias_std = [np.sqrt(np.diag(beliefs["bias"]["P"]))[5:8]]
    fixes = []
    for i in range(1, len(times)):
        imu = figure_eight(times[i - 1])[1] + true_bias + rng.normal(size=3) * imu_std
        gps = None
        if i % 20 == 0:
            fix = truth[i, :2] + rng.normal(size=2) * gps_std
            if not 20.0 <= times[i] < 30.0:
                gps = fix.tolist()
                fixes.append(gps)
        for key, b in beliefs.items():
            beliefs[key] = ex.call("localization.gps_imu_fusion_step", x=b["x"], P=b["P"],
                                   imu=imu.tolist(), gps=None if key == "dead" else gps, dt=dt)
            hist[key].append(beliefs[key]["x"])
        bias_std.append(np.sqrt(np.diag(beliefs["bias"]["P"]))[5:8])
    hist = {k: np.array(v) for k, v in hist.items()}
    bias_std = np.array(bias_std)
    names = {"bias": ("8 states (with biases)", ex.BLUE), "no_bias": ("5 states (no biases)", ex.GREEN),
             "dead": ("IMU only (gps=None)", ex.ORANGE)}
    for k in names:
        print(f"  gps_imu {k}: RMSE {rmse(hist[k], truth):.3f} m, "
              f"max error in outage {err(hist[k], truth)[400:600].max():.2f} m")
    print("  final bias estimate", np.round(hist["bias"][-1, 5:8], 4), "true", np.round(true_bias, 4))

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    ax.plot(truth[:, 0], truth[:, 1], color="black", lw=2, label="ground truth")
    ax.plot(*ex.xy(fixes), ".", color=ex.GREY, ms=5, label="GPS fix (1 Hz)")
    for k, (label, color) in names.items():
        ax.plot(hist[k][:, 0], hist[k][:, 1], color=color, lw=1.2, label=label)
    ex.equal(ax, "gps_imu_fusion_step, 50 s figure-eight")
    ax.set_ylim(-48, 14)
    ax.legend(fontsize=7, loc="lower right", frameon=True)
    ax = axes[1]
    ax.axvspan(20, 30, color=ex.GREY, alpha=0.2, label="GPS outage")
    for k, (label, color) in names.items():
        ax.plot(times, err(hist[k], truth), color=color, lw=1.2,
                label=f"{label}: RMSE {rmse(hist[k], truth):.2f} m")
    ax.set_yscale("log")
    ax.set_ylim(0.01, 60)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [m]")
    ax.set_title("position error (log scale)")
    ax.legend(fontsize=7, loc="lower right", frameon=True)
    ax = axes[2]
    for j, (label, color, scale) in enumerate((("accel x [m/s^2]", ex.BLUE, 1.0),
                                               ("accel y [m/s^2]", ex.GREEN, 1.0),
                                               ("gyro [deg/s]", ex.RED, math.degrees(1.0)))):
        est = hist["bias"][:, 5 + j] * scale
        ax.plot(times, est, color=color, lw=1.2, label=label)
        ax.fill_between(times, est - bias_std[:, j] * scale, est + bias_std[:, j] * scale,
                        color=color, alpha=0.15, lw=0)
        ax.axhline(true_bias[j] * scale, color=color, lw=1, ls="--")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("bias estimate")
    ax.set_title("bias states, 1-sigma band (dashed: true bias)")
    ax.legend(fontsize=7, loc="upper right", frameon=True)
    ex.savefig(fig, IMG / "gps_imu_fusion.png")


# --------------------------------------------------------------------------
# GaP graph: EKF on GPS; when its belief is too wide, redo with landmark ranges
# --------------------------------------------------------------------------

MAX_STD = 1.0   # accept the EKF when sqrt(Pxx + Pyy) at the end is below this [m]


def build_graph(out: Path) -> Path:
    """``log`` simulates the sensor log, ``ekf`` loops ``ekf_step`` over it and
    reports ``confident``; the conditional edge sends an unconfident run to
    ``particle_filter``, which loops ``particle_filter_step`` over the ranges."""
    sg = Subgraph(name="localize_sg")
    sg.add_node("log", type="script", script="scripts/drive_log.py",
                inputs={"steps": 200, "gps_until": 80, "seed": 5, "landmarks": LANDMARKS})
    sg.add_node("ekf", type="script", script="scripts/run_ekf.py",
                inputs={"controls": Ref("log.controls"), "fixes": Ref("log.fixes"),
                        "max_std": MAX_STD})
    sg.add_node("particle_filter", type="script", script="scripts/run_pf.py",
                inputs={"controls": Ref("log.controls"), "ranges": Ref("log.ranges"),
                        "n_particles": 100, "seed": 0})
    sg.add_exit("gps_ok")
    sg.add_exit("used_landmarks")
    sg.set_on_error("error")
    sg.add_edge("START", "log")
    sg.add_edge("log", "ekf")
    sg.add_conditional_edges("ekf", {"True": "gps_ok", "False": "particle_filter"},
                             router_field="confident")
    for src, dst in [("particle_filter", "used_landmarks"), ("gps_ok", "END"),
                     ("used_landmarks", "END")]:
        sg.add_edge(src, dst)

    wf = Workflow(name="localize_with_fallback",
                  description="EKF over a GPS log; when the final belief is wider than "
                              "max_std, a particle filter over landmark ranges instead.")
    wf.add_subgraph(sg)
    wf.add_node("localize", type="subgraph", ref="localize_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "localize")
    wf.add_conditional_edges("localize", {"gps_ok": "done", "used_landmarks": "done",
                                          "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "localize_with_fallback", wf_json)

    log = ex.node_output(trace, "localize_sg.log")
    ekf = ex.node_output(trace, "localize_sg.ekf")
    pf = ex.node_output(trace, "localize_sg.particle_filter")
    truth = np.array(log["truth"])
    t = (np.arange(len(truth)) + 1) * DT
    gps_end = sum(f is not None for f in log["fixes"]) * DT
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    ax.plot(*ex.xy([f for f in log["fixes"] if f is not None]), ".", color=ex.GREY, ms=4,
            label="GPS fix (first 8 s only)")
    ax.plot(*ex.xy(LANDMARKS), "*", color="black", ms=10, label="landmark")
    ax.plot(truth[:, 0], truth[:, 1], color="black", lw=2, label="log: ground truth")
    ax.plot(*ex.xy(log["dead_reckoning"]), color=ex.ORANGE, lw=1.2, label="log: dead reckoning")
    ax.plot(*ex.xy(ekf["path"]), color=ex.BLUE, lw=1.4, label="ekf")
    ax.plot(*ex.xy(pf["path"]), color=ex.RED, lw=1.4, label="particle_filter")
    ex.equal(ax, f"ekf: confident={ekf['confident']} (final std {ekf['final_std']:.2f} m "
                 f"> {MAX_STD} m)")
    ax.legend(fontsize=7, loc="lower left", frameon=True)
    ax = axes[1]
    ax.axvspan(gps_end, t[-1], color=ex.GREY, alpha=0.2, label="no GPS")
    for out, color, name in ((ekf, ex.BLUE, "ekf"), (pf, ex.RED, "particle_filter")):
        ax.plot(t, err(out["path"], truth), color=color, lw=1.2,
                label=f"{name}: error (RMSE {rmse(out['path'], truth):.2f} m)")
        ax.plot(t, out["position_std"], color=color, lw=1.6, ls="--",
                label=f"{name}: sqrt(Pxx + Pyy)")
    ax.axhline(MAX_STD, color="black", lw=1, ls=":", label="max_std")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("[m]")
    ax.set_title("position error and reported 1-sigma")
    ax.legend(fontsize=7, ncol=2, loc="upper left", frameon=True)
    ex.savefig(fig, IMG / "graph_result.png")
    print("  nodes that ran:", ran)
    print(f"  ekf final_std {ekf['final_std']:.3f}, rmse {rmse(ekf['path'], truth):.3f}; "
          f"pf final_std {pf['final_std']:.3f}, rmse {rmse(pf['path'], truth):.3f}, "
          f"resamplings {pf['resamplings']}; dead rmse {rmse(log['dead_reckoning'], truth):.3f}")


if __name__ == "__main__":
    run = drive_all()
    fig_comparison(run)
    anim_ekf(run)
    anim_landmark_filters(run)
    anim_histogram(run)
    fig_ekf_jacobian()
    fig_velocity_correction()
    fig_gps_imu()
    graph_example()
