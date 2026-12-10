"""Figures, animations and the GaP graph of the slam examples.

    python examples/slam/make.py

The filters are step tools, so this script simulates a drive (seeded noise)
and calls the step tool once per cycle through ``ex.call``, exactly as a
graph's script node would with ``ctx.tool``. The scans for ICP come from a
small ray-casting lidar. Nothing is drawn from made-up data.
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
LANDMARKS = np.array([[10.0, -2.0], [15.0, 10.0], [3.0, 15.0], [-5.0, 20.0], [-5.0, 5.0],
                      [15.0, 15.0], [10.0, 20.0], [-10.0, 15.0]])
#: Noise the simulated robot really has, and what the filters are told.
ODOMETRY_STD = [0.3, math.radians(10.0)]          # [v, yaw_rate]
SENSOR_STD = [0.1, math.radians(1.0)]             # [range, bearing]
EKF_NOISE = dict(motion_noise_std=[0.03, 0.03, math.radians(1.0)],
                 observation_noise_std=[0.2, math.radians(2.0)], mahalanobis_gate=13.8)
FAST_NOISE = dict(motion_noise_std=ODOMETRY_STD, observation_noise_std=[0.2, math.radians(2.0)])


# --------------------------------------------------------------------------
# Simulation (the "robot")
# --------------------------------------------------------------------------

def simulate(steps, seed, landmarks=LANDMARKS, max_range=12.0):
    """Arc at [1 m/s, 0.1 rad/s] with noisy odometry and range-bearing sightings.

    Returns true poses, dead-reckoning poses, measured controls and, per step,
    ``[[range, bearing, landmark_id], ...]`` taken after the motion.
    """
    rng = np.random.default_rng(seed)
    xt, xd = np.zeros(3), np.zeros(3)
    truth, dead, controls, sightings = [], [], [], []
    for _ in range(steps):
        xt = xt + DT * np.array([math.cos(xt[2]), math.sin(xt[2]), 0.1])
        u = np.array([1.0, 0.1]) + rng.normal(0.0, ODOMETRY_STD)
        xd = xd + DT * np.array([u[0] * math.cos(xd[2]), u[0] * math.sin(xd[2]), u[1]])
        z = []
        for i, (lx, ly) in enumerate(landmarks):
            d = math.hypot(lx - xt[0], ly - xt[1])
            if d <= max_range:
                z.append([d + rng.normal(0.0, SENSOR_STD[0]),
                          math.atan2(ly - xt[1], lx - xt[0]) - xt[2]
                          + rng.normal(0.0, SENSOR_STD[1]), i])
        truth.append(xt.copy())
        dead.append(xd.copy())
        controls.append(u.tolist())
        sightings.append(z)
    return np.array(truth), np.array(dead), controls, sightings


def err(est, truth):
    """Position error [m] at every step."""
    return np.hypot(*(np.asarray(est)[:, :2] - np.asarray(truth)[:, :2]).T)


def rmse(est, truth):
    return float(np.sqrt(np.mean(err(est, truth) ** 2)))


def ellipse(mean, cov, n_sigma=3.0):
    """Outline of the ``n_sigma`` ellipse of a 2x2 covariance."""
    vals, vecs = np.linalg.eigh(np.asarray(cov)[:2, :2])
    t = np.linspace(0.0, 2.0 * math.pi, 30)
    pts = vecs @ (n_sigma * np.sqrt(np.maximum(vals, 0.0))[:, None] * np.array([np.cos(t), np.sin(t)]))
    return mean[0] + pts[0], mean[1] + pts[1]


def run_ekf(controls, sightings, mode="textbook", keep=()):
    """Thread ``x``/``P`` through slam.ekf_slam_step; keep full beliefs at ``keep``."""
    x, P = [0.0, 0.0, 0.0], (np.eye(3) * 1e-6).tolist()
    poses, stds, kept = [], [], {}
    for k, (u, z) in enumerate(zip(controls, sightings, strict=True)):
        out = ex.call("slam.ekf_slam_step", x=x, P=P, u=u, observations=z, dt=DT,
                      covariance_prediction=mode, **EKF_NOISE)
        x, P = out["x"], out["P"]
        poses.append(out["pose"])
        stds.append(math.sqrt(P[0][0] + P[1][1]))
        if k in keep:
            kept[k] = (np.array(out["landmarks"]), np.array(P))
    return np.array(poses), np.array(stds), kept, out


def run_fastslam(version, controls, sightings, n_particles=100, keep=(), **options):
    particles = ex.call("slam.init_particles", n_particles=n_particles)["particles"]
    poses, n_eff, kept, resampled = [], [], {}, 0
    for k, (u, z) in enumerate(zip(controls, sightings, strict=True)):
        out = ex.call(f"slam.fastslam{version}_step", particles=particles, u=u, observations=z,
                      dt=DT, seed=1000 + k, **FAST_NOISE, **options)
        particles = out["particles"]
        poses.append(out["pose"])
        n_eff.append(out["n_eff"])
        resampled += out["resampled"]
        if k in keep:
            kept[k] = (np.array([[p["x"], p["y"]] for p in particles]),
                       np.array([lm for p in particles for lm in p["landmarks"] if lm is not None]),
                       [lm for lm in out["landmarks"] if lm is not None])
    return np.array(poses), np.array(n_eff), kept, out, resampled


# --------------------------------------------------------------------------
# One drive: EKF SLAM, FastSLAM 1.0 / 2.0 and graph SLAM
# --------------------------------------------------------------------------

def drive_all(steps=500, seed=0, frames=40, stride=20):
    truth, dead, controls, sightings = simulate(steps, seed)
    idx = ex.frame_indices(steps, frames)
    run = {"truth": truth, "dead": dead, "sightings": sightings, "idx": idx}
    run["ekf"], run["ekf_std"], run["ekf_kept"], run["ekf_out"] = run_ekf(controls, sightings,
                                                                           keep=set(idx))
    for v in (1, 2):
        (run[f"fs{v}"], run[f"fs{v}_neff"], run[f"fs{v}_kept"], run[f"fs{v}_out"],
         run[f"fs{v}_resampled"]) = run_fastslam(v, controls, sightings, keep=set(idx))
    # FastSLAM 2.0 again with the textbook proposal.
    run["fs2m"], run["fs2m_neff"], _, run["fs2m_out"], run["fs2m_resampled"] = run_fastslam(
        2, controls, sightings, proposal_covariance="motion")
    # Graph SLAM is a batch smoother: every 20th pose (2 s) of the recorded drive,
    # with upstream's soft anchor and with the first pose held fixed (the default).
    sub = list(range(0, steps, stride))
    run["sub"] = sub
    for anchor in ("soft", "fixed"):
        g = ex.call("slam.graph_slam", poses=dead[sub].tolist(),
                    observations=[sightings[i] for i in sub], anchor=anchor)
        run[f"graph_{anchor}_out"], run[f"graph_{anchor}"] = g, np.array(g["poses"])
    return run


def scene(ax, run, pad=2.0):
    ax.plot(LANDMARKS[:, 0], LANDMARKS[:, 1], "*", color="black", ms=10, label="true landmark")
    ex.equal(ax)
    pts = np.vstack([run["truth"][:, :2], run["dead"][:, :2], LANDMARKS])
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ax.set_ylim(pts[:, 1].min() - pad - 7.0, pts[:, 1].max() + pad)     # room for the legend


def anim_ekf_slam(run):
    """Pose and landmark estimates with their 3-sigma ellipses while the map grows."""
    truth, dead, est, idx = run["truth"], run["dead"], run["ekf"], run["idx"]
    fig, ax = plt.subplots(figsize=(4.7, 4.7))
    scene(ax, run)
    rays = [ax.plot([], [], color=ex.GREEN, lw=0.7, alpha=0.7)[0] for _ in LANDMARKS]
    lt, = ax.plot([], [], color="black", lw=1.5, label="ground truth")
    ld, = ax.plot([], [], color=ex.ORANGE, lw=1.2, label="dead reckoning")
    le, = ax.plot([], [], color=ex.BLUE, lw=1.5, label="ekf_slam_step pose")
    lm, = ax.plot([], [], "x", color=ex.RED, ms=7, mew=2, label="estimated landmark")
    el, = ax.plot([], [], color=ex.RED, lw=1.0, label="3-sigma ellipses")
    ax.legend(loc="lower left", fontsize=7, frameon=True, ncol=2)
    title = ax.set_title("")

    def update(i):
        k = idx[i]
        marks, P = run["ekf_kept"][k]
        lt.set_data(truth[:k + 1, 0], truth[:k + 1, 1])
        ld.set_data(dead[:k + 1, 0], dead[:k + 1, 1])
        le.set_data(est[:k + 1, 0], est[:k + 1, 1])
        lm.set_data(marks[:, 0], marks[:, 1]) if len(marks) else lm.set_data([], [])
        xs, ys = list(ellipse(est[k], P[:2, :2]))
        xs, ys = [list(xs)], [list(ys)]
        for j, mark in enumerate(marks):
            ex_, ey = ellipse(mark, P[3 + 2 * j:5 + 2 * j, 3 + 2 * j:5 + 2 * j])
            xs.append([np.nan, *ex_])
            ys.append([np.nan, *ey])
        el.set_data(np.concatenate(xs), np.concatenate(ys))
        seen = {int(z[2]) for z in run["sightings"][k]}
        for j, ray in enumerate(rays):
            ray.set_data(([truth[k, 0], LANDMARKS[j, 0]], [truth[k, 1], LANDMARKS[j, 1]])
                         if j in seen else ([], []))
        title.set_text(f"ekf_slam_step: t = {(k + 1) * DT:4.1f} s, {len(marks)} landmarks, "
                       f"error {err(est, truth)[k]:.2f} m")

    ex.save_gif(fig, update, len(idx), IMG / "ekf_slam.gif", fps=8)


def anim_fastslam(run):
    """Particle poses and every particle's own landmark estimates, FastSLAM 1.0 and 2.0."""
    truth, dead = run["truth"], run["dead"]
    idx = run["idx"][::2] + [run["idx"][-1]]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.6), sharey=True)
    parts = []
    for ax, v in zip(axes, (1, 2), strict=True):
        scene(ax, run)
        lt, = ax.plot([], [], color="black", lw=1.5, label="ground truth")
        ld, = ax.plot([], [], color=ex.ORANGE, lw=1.2, label="dead reckoning")
        le, = ax.plot([], [], color=ex.BLUE, lw=1.5, label="pose estimate")
        cl, = ax.plot([], [], ".", color=ex.RED, ms=2, alpha=0.5, label="landmarks, per particle")
        cp, = ax.plot([], [], ".", color=ex.PURPLE, ms=4, label="particle poses")
        parts.append((v, lt, ld, le, cl, cp, ax))
    axes[1].set_ylabel("")
    axes[0].legend(loc="lower left", fontsize=7, frameon=True, ncol=2)

    def update(i):
        k = idx[i]
        for v, lt, ld, le, cl, cp, ax in parts:
            est = run[f"fs{v}"]
            poses, marks, _ = run[f"fs{v}_kept"][k]
            lt.set_data(truth[:k + 1, 0], truth[:k + 1, 1])
            ld.set_data(dead[:k + 1, 0], dead[:k + 1, 1])
            le.set_data(est[:k + 1, 0], est[:k + 1, 1])
            cl.set_data(marks[:, 0], marks[:, 1]) if len(marks) else cl.set_data([], [])
            cp.set_data(poses[:, 0], poses[:, 1])
            ax.set_title(f"fastslam{v}_step: t = {(k + 1) * DT:4.1f} s, "
                         f"error {err(est, truth)[k]:.2f} m")

    ex.save_gif(fig, update, len(idx), IMG / "fastslam.gif", fps=6)


def fig_comparison(run):
    """The four SLAM tools on one drive: final maps and error over time."""
    truth, dead, sub = run["truth"], run["dead"], run["sub"]
    t = (np.arange(len(truth)) + 1) * DT
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.45]})
    ax = axes[0]
    scene(ax, run)
    ax.plot(truth[:, 0], truth[:, 1], color="black", lw=2, label="ground truth")
    ax.plot(dead[:, 0], dead[:, 1], color=ex.ORANGE, lw=1.2, label="dead reckoning")
    ax.plot(run["ekf"][:, 0], run["ekf"][:, 1], color=ex.BLUE, lw=1.2)
    ax.plot(run["fs1"][:, 0], run["fs1"][:, 1], color=ex.RED, lw=1.2)
    ax.plot(run["fs2"][:, 0], run["fs2"][:, 1], color=ex.PURPLE, lw=1.2, ls="--")
    ax.plot(run["fs2m"][:, 0], run["fs2m"][:, 1], color="#56B4E9", lw=1.2)
    ax.plot(*ex.xy(run["ekf_out"]["landmarks"]), "x", color=ex.BLUE, ms=8, mew=2,
            label="map: ekf_slam_step")
    ax.plot(*ex.xy([m for m in run["fs1_out"]["landmarks"] if m]), "+", color=ex.RED, ms=10, mew=2,
            label="map: fastslam1_step")
    ax.plot(*ex.xy([m for m in run["fs2m_out"]["landmarks"] if m]), "1", color="#56B4E9", ms=10,
            mew=2, label='map: fastslam2_step, "motion"')
    ax.set_title("one drive, 50 s (pose colours as on the right)")
    ax.legend(loc="lower left", fontsize=7, frameon=True, ncol=2)

    ax = axes[1]
    ax.plot(t, err(dead, truth), color=ex.ORANGE, lw=1.2,
            label=f"dead reckoning (RMSE {rmse(dead, truth):.2f} m)")
    for key, name, color, ls in (("ekf", "ekf_slam_step", ex.BLUE, "-"),
                                 ("fs1", "fastslam1_step", ex.RED, "-"),
                                 ("fs2", "fastslam2_step (default)", ex.PURPLE, "--"),
                                 ("fs2m", 'fastslam2_step, "motion"', "#56B4E9", "-")):
        ax.plot(t, err(run[key], truth), color=color, ls=ls, lw=1.2,
                label=f"{name} (RMSE {rmse(run[key], truth):.2f} m)")
    ts = t[sub]
    ax.plot(ts, err(run["graph_soft"], truth[sub]), "o:", color=ex.GREY, ms=4, lw=1,
            label=f'graph_slam, anchor="soft" (RMSE '
                  f"{rmse(run['graph_soft'], truth[sub]):.2f} m)")
    ax.plot(ts, err(run["graph_fixed"], truth[sub]), "o-", color=ex.GREEN, ms=4, lw=1,
            label=f"graph_slam (default) (RMSE {rmse(run['graph_fixed'], truth[sub]):.2f} m)")
    ax.set_yscale("log")
    ax.set_ylim(0.002, 60)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [m]")
    ax.set_title("position error over time (log scale)")
    ax.legend(fontsize=7, loc="lower right", frameon=True, ncol=2)
    ex.savefig(fig, IMG / "comparison.png")

    def map_error(marks):
        return max(min(math.dist(m, lm) for lm in LANDMARKS) for m in marks)

    print(f"  dead reckoning RMSE {rmse(dead, truth):.3f} m")
    print(f"  ekf_slam_step RMSE {rmse(run['ekf'], truth):.3f} m, {run['ekf_out']['n_landmarks']} "
          f"landmarks, worst landmark {map_error(run['ekf_out']['landmarks']):.2f} m")
    for v in ("1", "2", "2m"):
        marks = [m for m in run[f"fs{v}_out"]["landmarks"] if m]
        print(f"  fastslam {v} RMSE {rmse(run[f'fs{v}'], truth):.3f} m, worst landmark "
              f"{map_error(marks):.2f} m, resampled on {run[f'fs{v}_resampled']} steps, "
              f"mean n_eff {run[f'fs{v}_neff'].mean():.1f}")


def fig_fastslam_proposal(seeds=8, steps=300, n_particles=30):
    """FastSLAM 1.0 against 2.0 with either proposal, on the same seeded drives."""
    variants = [("fastslam1_step", 1, {}, ex.RED),
                ('fastslam2_step, "upstream" (default)', 2, {}, ex.PURPLE),
                ('fastslam2_step, "motion"', 2, {"proposal_covariance": "motion"}, "#56B4E9")]
    scores = {name: [] for name, *_ in variants}
    for seed in range(seeds):
        truth, _, controls, sightings = simulate(steps, seed)
        for name, version, options, _ in variants:
            est = run_fastslam(version, controls, sightings, n_particles, **options)[0]
            scores[name].append(rmse(est, truth))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    xs = np.arange(seeds)
    for off, (name, _, _, color) in zip((-0.27, 0.0, 0.27), variants, strict=True):
        vals = np.array(scores[name])
        ax.bar(xs + off, vals, 0.26, color=color, label=f"{name}: mean {vals.mean():.2f} m")
        print(f"  {name}: mean {vals.mean():.3f} m, median {np.median(vals):.3f} m, per seed "
              f"{np.round(vals, 2).tolist()}")
    best = np.argmin([scores[name] for name, *_ in variants], axis=0)
    print("  best variant per seed:", best.tolist())
    ax.set_xticks(xs, [f"seed {i}" for i in xs])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("position RMSE [m]")
    ax.set_title(f"{seeds} drives of {steps} steps, {n_particles} particles")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "fastslam_proposal.png")


def fig_graph_slam(run):
    truth, dead, sub = run["truth"], run["dead"], run["sub"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    ax.plot(LANDMARKS[:, 0], LANDMARKS[:, 1], "*", color="black", ms=10, label="true landmark")
    ax.plot(truth[sub, 0], truth[sub, 1], "o-", color="black", ms=3, lw=1.5, label="ground truth")
    ax.plot(dead[sub, 0], dead[sub, 1], "o-", color=ex.ORANGE, ms=3, lw=1.2,
            label=f"input: dead reckoning ({rmse(dead[sub], truth[sub]):.2f} m)")
    for anchor, color, ls in (("soft", ex.GREY, ":"), ("fixed", ex.GREEN, "-")):
        g, poses = run[f"graph_{anchor}_out"], run[f"graph_{anchor}"]
        drift = math.degrees(poses[0, 2] - dead[sub[0], 2])
        print(f"  graph_slam anchor={anchor}: {len(sub)} poses, {g['n_edges']} edges, "
              f"{g['iterations']} iterations, converged={g['converged']}, cost "
              f"{g['cost_history'][0]:.0f} -> {g['final_cost']:.0f}; RMSE "
              f"{rmse(poses, truth[sub]):.3f} (dead {rmse(dead[sub], truth[sub]):.3f}); first "
              f"pose yaw moved {drift:.2f} deg, position "
              f"{math.dist(poses[0, :2], dead[sub[0], :2]):.4f} m")
        ax.plot(poses[:, 0], poses[:, 1], "o", ls=ls, color=color, ms=3, lw=1.2,
                label=f'anchor="{anchor}"{" (default)" if anchor == "fixed" else " (upstream)"}: '
                      f"{rmse(poses, truth[sub]):.2f} m, first yaw moved {drift:.1f} deg")
        axes[1].plot(range(len(g["cost_history"])), g["cost_history"], "o", ls=ls, color=color,
                     label=f'anchor="{anchor}": {g["iterations"]} iterations, '
                           f'converged={g["converged"]}')
    n_edges = run["graph_soft_out"]["n_edges"]
    ex.equal(ax, f"graph_slam: {len(sub)} poses, {n_edges} edges (position RMSE in legend)")
    ax.set_ylim(ax.get_ylim()[0] - 9.0, ax.get_ylim()[1])
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    ax = axes[1]
    ax.set_yscale("log")
    ax.set_xlabel("Gauss-Newton iteration")
    ax.set_ylabel("cost before the update")
    ax.set_title("cost_history")
    ax.legend(fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "graph_slam.png")


# --------------------------------------------------------------------------
# covariance_prediction: "textbook" (default) vs "upstream"
# --------------------------------------------------------------------------

def fig_covariance_prediction(seeds=30, steps=300):
    """Four landmarks always in view (the scene of tests/test_slam.py)."""
    four = LANDMARKS[:4]
    scores = {"textbook": [], "upstream": []}
    first = {}
    for seed in range(seeds):
        truth, _, controls, sightings = simulate(steps, seed, four, max_range=1e9)
        for mode in ("textbook", "upstream"):
            est, stds, _, _ = run_ekf(controls, sightings, mode)
            scores[mode].append(rmse(est, truth))
            if seed == 0:
                first[mode] = (err(est, truth), stds)
    tb, up = np.array(scores["textbook"]), np.array(scores["upstream"])
    print(f"  covariance_prediction over {seeds} runs: textbook {tb.mean():.3f} m, upstream "
          f"{up.mean():.3f} m, textbook better in {int((tb < up).sum())} runs")
    for mode in ("textbook", "upstream"):
        e, s = first[mode]
        print(f"    seed 0 {mode}: rmse {np.sqrt(np.mean(e ** 2)):.3f} m, "
              f"mean reported 1-sigma {s.mean():.3f} m")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    hi = max(tb.max(), up.max()) + 0.05
    ax.plot([0, hi], [0, hi], color=ex.GREY, lw=1, label="equal")
    ax.plot(up, tb, "o", color=ex.BLUE, ms=4, label="one seeded run")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel('pose RMSE, "upstream" [m]')
    ax.set_ylabel('pose RMSE, "textbook" [m]')
    ax.set_title(f"{seeds} runs of {steps} steps\nmean {tb.mean():.2f} m vs {up.mean():.2f} m")
    ax.legend(loc="upper left", fontsize=7)
    ax = axes[1]
    t = (np.arange(steps) + 1) * DT
    for mode, color in (("textbook", ex.BLUE), ("upstream", ex.ORANGE)):
        e, s = first[mode]
        ax.plot(t, e, color=color, lw=1, label=f'position error, "{mode}"')
        ax.plot(t, s, color=color, lw=1.8, ls="--", label=f'reported sqrt(Pxx + Pyy), "{mode}"')
    ax.set_xlabel("time [s]")
    ax.set_ylabel("[m]")
    ax.set_ylim(0, 0.55)
    ax.set_title("seed 0: error against the filter's own 1-sigma")
    ax.legend(fontsize=7, ncol=2, loc="upper left", frameon=True)
    ex.savefig(fig, IMG / "covariance_prediction.png")


# --------------------------------------------------------------------------
# ICP scan matching
# --------------------------------------------------------------------------

#: An L-shaped room with a square pillar, as wall segments [m].
WALLS = [((-4, -3), (5, -3)), ((5, -3), (5, 1)), ((5, 1), (2, 1)), ((2, 1), (2, 4)),
         ((2, 4), (-4, 4)), ((-4, 4), (-4, -3)), ((-2.2, 0.6), (-1.4, 0.6)),
         ((-1.4, 0.6), (-1.4, 1.4)), ((-1.4, 1.4), (-2.2, 1.4)), ((-2.2, 1.4), (-2.2, 0.6))]


def lidar(pose, beams, rng, noise=0.02):
    """2D lidar scan ``[[x, y], ...]`` in the sensor frame (ray casting against WALLS)."""
    px, py, yaw = pose
    pts = []
    for a in np.arange(beams) * 2.0 * math.pi / beams:
        dx, dy = math.cos(yaw + a), math.sin(yaw + a)
        hits = []
        for (x1, y1), (x2, y2) in WALLS:
            wx, wy = x2 - x1, y2 - y1
            den = dx * wy - dy * wx
            if abs(den) < 1e-12:
                continue
            t = ((x1 - px) * wy - (y1 - py) * wx) / den
            s = ((x1 - px) * dy - (y1 - py) * dx) / den
            if t > 0.0 and 0.0 <= s <= 1.0:
                hits.append(t)
        r = min(hits) + rng.normal(0.0, noise)
        pts.append([round(r * math.cos(a), 3), round(r * math.sin(a), 3)])
    return pts


def scan_pair(pose, beams=180, seed=0):
    """Scan at the origin and scan at ``pose``; the true current -> previous
    transform is rotation ``pose[2]`` and translation ``pose[:2]``."""
    rng = np.random.default_rng(seed)
    return lidar([0.0, 0.0, 0.0], beams, rng), lidar(pose, beams, rng)


def yaw_of(transform):
    return math.atan2(transform[1][0], transform[0][0])


def icp_examples():
    pose = [0.6, 0.4, 0.5]
    prev, cur = scan_pair(pose)
    full = ex.call("slam.icp_matching", previous_points=prev, current_points=cur)
    print(f"  icp 2D: converged={full['converged']} ({full['reason']}), {full['iterations']} "
          f"iterations, mean residual {full['error'] / len(cur):.3f} m, yaw {yaw_of(full['R']):.3f} "
          f"(true {pose[2]}), t {np.round(full['t'], 3)} (true {pose[:2]})")

    # Animation: the transform after k iterations is what max_iter=k returns.
    steps = [ex.call("slam.icp_matching", previous_points=prev, current_points=cur, max_iter=k)
             for k in range(1, full["iterations"] + 1)]
    clouds = [cur] + [ex.call("slam.transform_points", points=cur, transform=s["transform"])["points"]
                      for s in steps]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot(*ex.xy(prev), ".", color="black", ms=4, label="previous scan")
    moving, = ax.plot([], [], ".", color=ex.RED, ms=4, label="current scan, transformed")
    ex.equal(ax)
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-6.5, 5.5)
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    title = ax.set_title("")
    order = [0, 0] + list(range(len(clouds))) + [len(clouds) - 1] * 4

    def update(i):
        k = order[i]
        moving.set_data(*ex.xy(clouds[k]))
        title.set_text("icp_matching: before" if k == 0 else
                       f"icp_matching: max_iter={k}, mean residual "
                       f"{steps[k - 1]['error'] / len(cur):.3f} m")

    ex.save_gif(fig, update, len(order), IMG / "icp.gif", fps=5)

    # 3D: a seeded random cloud (as upstream's 3D demo) seen from a moved viewpoint.
    rng = np.random.default_rng(1)
    surf = rng.uniform(-1.0, 1.0, (120, 3)) * [1.0, 1.0, 0.5]
    a, b = 0.25, -0.15                       # yaw, pitch of the second viewpoint
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rot, trans = rz @ ry, np.array([0.15, -0.1, 0.2])
    prev3 = surf.tolist()
    cur3 = ((surf + rng.normal(0.0, 0.005, surf.shape) - trans) @ rot).tolist()
    m3 = ex.call("slam.icp_matching", previous_points=prev3, current_points=cur3)
    aligned3 = ex.call("slam.transform_points", points=cur3, R=m3["R"], t=m3["t"])["points"]
    rot_err = math.degrees(math.acos(min(1.0, (np.trace(np.array(m3["R"]).T @ rot) - 1) / 2)))
    print(f"  icp 3D: converged={m3['converged']}, {m3['iterations']} iterations, mean residual "
          f"{m3['error'] / len(cur3):.4f} m, rotation error {rot_err:.2f} deg, translation error "
          f"{np.linalg.norm(np.array(m3['t']) - trans):.4f} m")

    aligned = clouds[-1]
    fig = plt.figure(figsize=(12.5, 4.0))
    ax = fig.add_subplot(1, 3, 1)
    ax.plot(*ex.xy(prev), ".", color="black", ms=3, label="previous scan")
    ax.plot(*ex.xy(cur), ".", color=ex.ORANGE, ms=3, label="current scan (own frame)")
    ex.equal(ax, "2D lidar scans before matching")
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    ax = fig.add_subplot(1, 3, 2)
    ax.plot(*ex.xy(prev), ".", color="black", ms=3, label="previous scan")
    ax.plot(*ex.xy(aligned), ".", color=ex.BLUE, ms=3, label="transform_points(current)")
    ex.equal(ax, f"after icp_matching: {full['iterations']} iterations\n"
                 f"yaw {yaw_of(full['R']):.3f} rad, t = ({full['t'][0]:.2f}, {full['t'][1]:.2f}) m")
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    p3, c3, a3 = np.array(prev3), np.array(cur3), np.array(aligned3)
    ax.scatter(p3[:, 0], p3[:, 1], p3[:, 2], s=5, color="black", label="previous cloud")
    ax.scatter(c3[:, 0], c3[:, 1], c3[:, 2], s=5, color=ex.ORANGE, label="current cloud")
    ax.scatter(a3[:, 0], a3[:, 1], a3[:, 2], s=14, facecolors="none", edgecolors=ex.BLUE,
               label="current, aligned")
    ax.set_title(f"3D: {m3['iterations']} iterations, mean residual "
                 f"{m3['error'] / len(cur3) * 1000:.0f} mm")
    ax.view_init(elev=25, azim=-60)
    ax.tick_params(labelsize=6)
    ax.legend(loc="upper left", fontsize=7)
    ex.savefig(fig, IMG / "icp.png")


def fig_icp_basin():
    """How far apart two scans may be: sweep the rotation between them."""
    yaws = np.radians(np.arange(0, 181, 5))
    rows = []
    for yaw in yaws:
        prev, cur = scan_pair([0.6, 0.4, float(yaw)])
        out = ex.call("slam.icp_matching", previous_points=prev, current_points=cur)
        d = yaw_of(out["R"]) - yaw
        rows.append((math.degrees(abs((d + math.pi) % (2 * math.pi) - math.pi)),
                     out["error"] / len(cur), out["converged"]))
    yaw_err, resid, conv = (np.array(c) for c in zip(*rows, strict=True))
    conv = conv.astype(bool)
    good = yaw_err < 3.0
    print(f"  icp basin: aligned (yaw error < 3 deg) up to {np.degrees(yaws[good]).max():.0f} deg; "
          f"good & converged {int((good & conv).sum())}, good & not converged "
          f"{int((good & ~conv).sum())}, wrong & converged {int((~good & conv).sum())}, wrong & "
          f"not converged {int((~good & ~conv).sum())}; residual good max "
          f"{resid[good].max():.3f}, wrong min {resid[~good].min():.3f}")
    deg = np.degrees(yaws)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, vals, label in ((axes[0], yaw_err, "rotation error of the result [deg]"),
                            (axes[1], resid, "mean residual, error / n_points [m]")):
        ax.plot(deg, vals, color=ex.GREY, lw=1)
        ax.plot(deg[conv], vals[conv], "o", color=ex.BLUE, ms=6, label="converged: True")
        ax.plot(deg[~conv], vals[~conv], "o", mfc="white", color=ex.RED, ms=6,
                label="converged: False")
        ax.set_xlabel("true rotation between the two scans [deg]")
        ax.set_ylabel(label)
    axes[0].set_title("icp_matching is local: it fails beyond a certain rotation")
    axes[1].set_title("the residual, not the flag, separates good from wrong")
    axes[0].legend(loc="upper left", fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "icp_basin.png")


# --------------------------------------------------------------------------
# GaP graph: scan matching with a residual check and a multi-start fallback
# --------------------------------------------------------------------------

MAX_RESIDUAL = 0.25     # [m] mean nearest-neighbour distance accepted as "aligned"
GRAPH_POSE = [0.6, 0.4, 2.0]


def build_graph(out: Path) -> Path:
    """``icp`` aligns directly and ``check`` judges the residual. A bad match
    goes to ``restart``, a script that loops ``icp_matching`` over initial
    headings with ``ctx.tool``; whichever transform is good is applied."""
    prev, cur = scan_pair(GRAPH_POSE, beams=60)
    sg = Subgraph(name="match_sg")
    sg.add_node("icp", type="tool", tool="slam.icp_matching",
                inputs={"previous_points": prev, "current_points": cur})
    sg.add_node("check", type="script", script="scripts/check.py",
                inputs={"error": Ref("icp.error"), "n_points": len(cur),
                        "max_residual": MAX_RESIDUAL})
    sg.add_node("apply", type="tool", tool="slam.transform_points",
                inputs={"points": cur, "transform": Ref("icp.transform")})
    sg.add_node("restart", type="script", script="scripts/restart.py",
                inputs={"previous_points": prev, "current_points": cur,
                        "max_residual": MAX_RESIDUAL, "n_starts": 8})
    sg.add_node("apply_restart", type="tool", tool="slam.transform_points",
                inputs={"points": cur, "transform": Ref("restart.transform")})
    sg.add_exit("aligned")
    sg.add_exit("aligned_after_restart")
    sg.add_exit("no_match")
    sg.set_on_error("error")
    sg.add_edge("START", "icp")
    sg.add_edge("icp", "check")
    sg.add_conditional_edges("check", {"True": "apply", "False": "restart"}, router_field="good")
    sg.add_conditional_edges("restart", {"True": "apply_restart", "False": "no_match"},
                             router_field="good")
    for src, dst in [("apply", "aligned"), ("apply_restart", "aligned_after_restart"),
                     ("aligned", "END"), ("aligned_after_restart", "END"), ("no_match", "END")]:
        sg.add_edge(src, dst)

    wf = Workflow(name="scan_match_with_restart",
                  description="ICP scan matching judged by its residual, with a multi-start "
                              "retry when the direct match is wrong.")
    wf.add_subgraph(sg)
    wf.add_node("match", type="subgraph", ref="match_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "match")
    wf.add_conditional_edges("match", {"aligned": "done", "aligned_after_restart": "done",
                                       "no_match": "abort", "error": "abort"},
                             router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "scan_match_with_restart", wf_json)

    prev, cur = scan_pair(GRAPH_POSE, beams=60)
    icp = ex.node_output(trace, "match_sg.icp")
    check = ex.node_output(trace, "match_sg.check")
    restart = ex.node_output(trace, "match_sg.restart")
    final = ex.node_output(trace, "match_sg.apply_restart")
    direct = ex.call("slam.transform_points", points=cur, transform=icp["transform"])["points"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1, 1, 1]})
    ax = axes[0]
    ax.plot(*ex.xy(prev), ".", color="black", ms=4, label="previous scan")
    ax.plot(*ex.xy(direct), ".", color=ex.ORANGE, ms=4, label="current scan after icp")
    ex.equal(ax, f"icp: converged={icp['converged']}\ncheck: mean residual "
                 f"{check['mean_residual']:.2f} m, good={check['good']}")
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    ax = axes[1]
    att = np.array(restart["attempts"])
    ax.bar(np.degrees(att[:, 0]), att[:, 1], width=26,
           color=[ex.BLUE if c else ex.GREY for c in att[:, 2]])
    ax.bar([0], [check["mean_residual"]], width=26, color=ex.ORANGE)
    ax.axhline(MAX_RESIDUAL, color="black", lw=1, ls=":")
    ax.text(112, MAX_RESIDUAL + 0.015, "max_residual", fontsize=7, ha="center")
    ax.set_xticks(np.arange(0, 360, 45))
    ax.set_xlabel("initial heading given to the current scan [deg]")
    ax.set_ylabel("mean residual after ICP [m]")
    ax.set_title("restart: one icp_matching call per heading\n"
                 "(orange: icp node, blue: converged, grey: not)")
    ax = axes[2]
    ax.plot(*ex.xy(prev), ".", color="black", ms=4, label="previous scan")
    ax.plot(*ex.xy(final["points"]), ".", color=ex.BLUE, ms=4, label="apply_restart: points")
    t = restart["transform"]
    ex.equal(ax, f"restart: mean residual {restart['mean_residual']:.2f} m, good={restart['good']}"
                 f"\nyaw {yaw_of(t):.2f} rad, t = ({t[0][2]:.2f}, {t[1][2]:.2f}) m")
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "graph_result.png")
    print("  nodes that ran:", ran)
    print(f"  icp converged={icp['converged']} ({icp['reason']}), residual "
          f"{check['mean_residual']:.3f}; restart best start "
          f"{math.degrees(restart['best_initial_yaw']):.0f} deg, residual "
          f"{restart['mean_residual']:.3f}, yaw {yaw_of(t):.3f}, t {t[0][2]:.3f} {t[1][2]:.3f} "
          f"(true {GRAPH_POSE}); attempts {np.round(att, 2).tolist()}")


if __name__ == "__main__":
    run = drive_all()
    fig_comparison(run)
    fig_graph_slam(run)
    anim_ekf_slam(run)
    anim_fastslam(run)
    fig_fastslam_proposal()
    fig_covariance_prediction()
    icp_examples()
    fig_icp_basin()
    graph_example()
