"""Figures, animations and the GaP graph of the arm-kinematics examples.

    python examples/arm-kinematics/make.py

Every arm pose is produced by calling the registered tools (``ex.call``) or
by running the graph with ``gap run``; nothing is drawn from made-up data.
The tools return final results only, so the intermediate iterates of the two
iterative solvers are obtained by calling them with ``max_iter=k`` for
increasing ``k`` from the same initial angles.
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
from matplotlib.patches import Circle  # noqa: E402

IMG = ex.out_dir(__file__)
A = "arm-kinematics."

#: DH table [theta, alpha, a, d] of the 7-joint arm of PythonRobotics'
#: rrt_star_seven_joint_arm_control.py (Franka Panda).
PANDA = [[0.0, math.pi / 2, 0.0, 0.333], [0.0, -math.pi / 2, 0.0, 0.0],
         [0.0, math.pi / 2, 0.0825, 0.316], [0.0, -math.pi / 2, -0.0825, 0.0],
         [0.0, math.pi / 2, 0.0, 0.384], [0.0, math.pi / 2, 0.088, 0.0],
         [0.0, 0.0, 0.0, 0.107]]
#: The two scenes of PythonRobotics' arm_obstacle_navigation demos.
SCENE_1 = dict(link_lengths=[1.0, 1.0],
               obstacles=[[1.75, 0.75, 0.6], [0.55, 1.5, 0.5], [0.0, -1.0, 0.25]])
SCENE_2 = dict(link_lengths=[0.5, 1.5],
               obstacles=[[1.75, 0.75, 0.6], [0.55, 1.5, 0.5], [0.0, -1.0, 0.7]])


def fk(angles, lengths):
    return ex.call(A + "planar_fk", joint_angles=list(angles), link_lengths=list(lengths))["points"]


def draw_arm(ax, points, color=ex.BLUE, lw=3, alpha=1.0, label=None):
    ax.plot(*ex.xy(points), "-", color=color, lw=lw, alpha=alpha, solid_capstyle="round",
            label=label)
    ax.plot(*ex.xy(points[:-1]), "o", color="black", ms=4, alpha=alpha)
    ax.plot(*points[-1], "o", color=color, ms=5, alpha=alpha)


def draw_circles(ax, obstacles):
    for x, y, r in obstacles:
        ax.add_patch(Circle((x, y), r, color=ex.GREY, alpha=0.55, lw=0))


# --------------------------------------------------------------------------
# two_link_ik + planar_fk
# --------------------------------------------------------------------------

def two_link():
    lengths = [1.0, 1.0]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.1), sharey=True)
    target = [1.2, 0.8]
    auto = ex.call(A + "two_link_ik", target=target, link_lengths=lengths)
    for elbow, color in (("positive", ex.ORANGE), ("negative", ex.BLUE)):
        out = ex.call(A + "two_link_ik", target=target, link_lengths=lengths, elbow=elbow)
        same = np.allclose(out["joint_angles"], auto["joint_angles"])
        draw_arm(axes[0], fk(out["joint_angles"], lengths), color,
                 label=f'elbow="{elbow}"' + (' (= "auto")' if same else "")
                       + f": [{out['joint_angles'][0]:.2f}, {out['joint_angles'][1]:.2f}] rad")
    axes[0].plot(*target, "*", color=ex.RED, ms=13, zorder=5)
    axes[0].set_title("two_link_ik: the two solutions for target [1.2, 0.8]")
    far = [1.9, 1.6]
    out = ex.call(A + "two_link_ik", target=far, link_lengths=lengths)
    draw_arm(axes[1], fk(out["joint_angles"], lengths), ex.GREY,
             label=f"returned pose (reachable={out['reachable']})")
    axes[1].plot(*far, "*", color=ex.RED, ms=13, zorder=5)
    axes[1].set_title(f"target [1.9, 1.6]: reachable={out['reachable']}\n{out['reason']}",
                      fontsize=8)
    for ax in axes:
        ax.add_patch(Circle((0, 0), 2.0, fill=False, ls="--", color=ex.GREY))
        ax.set_xlim(-0.6, 2.3)
        ax.set_ylim(-0.9, 2.3)
        ex.equal(ax)
        ax.legend(loc="lower left", fontsize=7, frameon=True)
    axes[1].set_ylabel("")
    ex.savefig(fig, IMG / "two_link_ik.png")

    # Animation: the target runs round a circle that leaves the reach of the arm.
    n = 48
    targets = [[0.9 + 1.25 * math.cos(2 * math.pi * i / n), 0.7 + 1.25 * math.sin(2 * math.pi * i / n)]
               for i in range(n)]
    sols = [ex.call(A + "two_link_ik", target=t, link_lengths=lengths, elbow="positive")
            for t in targets]
    poses = [fk(s["joint_angles"], lengths) for s in sols]
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.add_patch(Circle((0, 0), 2.0, fill=False, ls="--", color=ex.GREY))
    ax.plot(*ex.xy(targets + targets[:1]), ":", color=ex.RED, lw=1)
    arm, = ax.plot([], [], "-", lw=3, solid_capstyle="round")
    joints, = ax.plot([], [], "o", color="black", ms=4)
    star, = ax.plot([], [], "*", color=ex.RED, ms=13)
    ax.set_xlim(-1.3, 2.4)
    ax.set_ylim(-1.3, 2.4)
    ex.equal(ax)
    title = ax.set_title("")

    def update(i):
        arm.set_data(*ex.xy(poses[i]))
        arm.set_color(ex.BLUE if sols[i]["reachable"] else ex.GREY)
        joints.set_data(*ex.xy(poses[i][:-1]))
        star.set_data([targets[i][0]], [targets[i][1]])
        title.set_text(f"two_link_ik: reachable={sols[i]['reachable']}")

    ex.save_gif(fig, update, n, IMG / "two_link_ik.gif", fps=12)
    print("two_link auto:", auto, "| unreachable:", out)


# --------------------------------------------------------------------------
# planar_ik (N links)
# --------------------------------------------------------------------------

def planar_iterates(target, lengths, start, jacobian="exact", tolerance=0.01, counts=None):
    """Results after ``k`` Jacobian updates for each ``k`` in ``counts`` (default
    0, 1, 2, ... until converged). Every entry is its own tool call from the
    same initial angles with ``max_iter=k``."""
    def after(k):
        return ex.call(A + "planar_ik", target=target, link_lengths=lengths, joint_angles=start,
                       max_iter=k, tolerance=tolerance, jacobian=jacobian)
    if counts is not None:
        return [after(k) for k in counts], list(counts)
    hist = [after(0)]
    while not hist[-1]["converged"]:
        hist.append(after(len(hist)))
    return hist, list(range(len(hist)))


def planar():
    lengths = [1.0] * 10
    target, start = [-4.0, 5.0], [0.0] * 10
    whole = {j: ex.call(A + "planar_ik", target=target, link_lengths=lengths, joint_angles=start,
                        tolerance=0.01, jacobian=j) for j in ("exact", "upstream")}
    # The upstream Jacobian needs thousands of updates here: sample its error at
    # log-spaced update counts instead of at every one.
    last = whole["upstream"]["iterations"]
    counts = sorted({int(round(k)) for k in np.geomspace(1, last, 70)} | {last})
    runs = {"exact": planar_iterates(target, lengths, start, "exact"),
            "upstream": planar_iterates(target, lengths, start, "upstream", counts=counts)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw={"width_ratios": [1.5, 1]})
    draw_arm(axes[0], fk(start, lengths), ex.GREY, lw=2, alpha=0.6, label="initial angles (all 0)")
    for j, color in (("upstream", ex.ORANGE), ("exact", ex.BLUE)):
        draw_arm(axes[0], fk(whole[j]["joint_angles"], lengths), color, lw=2.5,
                 label=f'jacobian="{j}": {whole[j]["iterations"]} updates')
        hist, n = runs[j]
        axes[1].loglog(n[1:], [h["error"] for h in hist[1:]], "-", color=color,
                       marker="o" if j == "exact" else None, ms=3, label=f'jacobian="{j}"')
    axes[0].plot(*target, "*", color=ex.RED, ms=13, zorder=5)
    axes[0].set_xlim(-6.0, 10.6)
    axes[0].set_ylim(-1.2, 6.6)
    axes[0].legend(loc="upper right", fontsize=7, frameon=True)
    ex.equal(axes[0], "planar_ik: 10 links, target [-4, 5]")
    axes[1].axhline(0.01, color=ex.GREY, ls="--", lw=1)
    axes[1].text(1.0, 0.011, "tolerance = 0.01 m", fontsize=7, color=ex.GREY, va="bottom")
    axes[1].set_xlabel("Jacobian updates")
    axes[1].set_ylabel("tip error [m]")
    axes[1].set_title("error after each update")
    axes[1].legend(fontsize=7)
    ex.savefig(fig, IMG / "planar_ik.png")
    for j in runs:
        print(f"planar_ik {j}: {whole[j]['iterations']} updates, error {whole[j]['error']:.4f},"
              f" last sampled call: {runs[j][1][-1]} updates, converged={runs[j][0][-1]['converged']}")

    # Animation: an 8-link arm chases four targets, each solve warm-started
    # from the previous solution. One frame per Jacobian update.
    lengths = [1.0] * 8
    q = [0.3] * 8
    frames = []                                  # (points, target index, update, error)
    targets = [[5.0, 3.0], [-2.0, 5.5], [-5.0, -1.5], [2.0, -4.0]]
    for ti, tgt in enumerate(targets):
        hist, _ = planar_iterates(tgt, lengths, q)
        for k, h in enumerate(hist):
            frames += [(fk(h["joint_angles"], lengths), ti, k, h["error"])] * 2
        frames += [frames[-1]] * 4               # hold on the solution
        q = hist[-1]["joint_angles"]
        print(f"planar_ik gif: target {tgt} reached in {len(hist) - 1} updates")
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.add_patch(Circle((0, 0), 8.0, fill=False, ls="--", color=ex.GREY))
    ax.plot(*ex.xy(targets), "*", color=ex.GREY, ms=9, alpha=0.5)
    arm, = ax.plot([], [], "-o", color=ex.BLUE, lw=2.5, ms=4, mfc="black", mec="black")
    star, = ax.plot([], [], "*", color=ex.RED, ms=14)
    ax.set_xlim(-8.3, 8.3)
    ax.set_ylim(-8.3, 8.3)
    ex.equal(ax)
    title = ax.set_title("")

    def update(i):
        pts, ti, k, err = frames[i]
        arm.set_data(*ex.xy(pts))
        star.set_data([targets[ti][0]], [targets[ti][1]])
        title.set_text(f"planar_ik: target {ti + 1}, update {k}, error {err:.2f} m")

    ex.save_gif(fig, update, len(frames), IMG / "planar_ik.gif", fps=8)


# --------------------------------------------------------------------------
# dh_fk, dh_jacobian, dh_ik (3D arm from a DH table)
# --------------------------------------------------------------------------

def ax3d(fig, spec, lim=((-0.5, 0.7), (-0.6, 0.6), (0.0, 1.1)), elev=22, azim=-58):
    ax = fig.add_subplot(spec, projection="3d")
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.set_zlim(*lim[2])
    ax.set_box_aspect([lim[0][1] - lim[0][0], lim[1][1] - lim[1][0], lim[2][1] - lim[2][0]])
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.view_init(elev=elev, azim=azim)
    ax.tick_params(labelsize=7, pad=0)
    return ax


def arm3d(ax, pts, color=ex.BLUE, lw=3, alpha=1.0, label=None):
    pts = np.asarray(pts)
    return ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", color=color, lw=lw, ms=3.5,
                   mfc="black", mec="black", alpha=alpha, label=label)[0]


def dh():
    q = [0.1, -0.4, 0.3, -1.2, 0.5, 0.9, -0.2]
    pose = ex.call(A + "dh_fk", dh_params=PANDA, joint_angles=q)
    jac = np.array(ex.call(A + "dh_jacobian", dh_params=PANDA, joint_angles=q)["jacobian"])
    tip = np.array(pose["position"])
    colors = [ex.BLUE, ex.ORANGE, ex.GREEN, ex.RED, ex.PURPLE, ex.GREY, "black"]
    fig = plt.figure(figsize=(10, 4.4))
    ax = ax3d(fig, 121, lim=((0.0, 0.8), (-0.2, 0.6), (0.0, 0.8)), elev=28, azim=-115)
    arm3d(ax, pose["joint_positions"], color=ex.GREY)
    for i in range(6):                            # the last joint axis passes through the tip
        end = tip + 0.5 * jac[:3, i]              # tip velocity of joint i, drawn 0.5 s long
        ax.plot(*zip(tip, end, strict=True), "-", color=colors[i], lw=2.2)
        ax.text(*end, f" {i + 1}", color=colors[i], fontsize=9, weight="bold")
    ax.set_title("dh_fk: frame origins (grey).  dh_jacobian: tip velocity\n"
                 "per joint (coloured, numbered; 1 rad/s drawn 0.5 s long)", fontsize=8)
    bars = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(wspace=0.35)
    lin = np.linalg.norm(jac[:3], axis=0)
    bars.bar(range(1, 8), lin, color=colors)
    bars.set_xlabel("joint")
    bars.set_ylabel("tip speed per 1 rad/s  [m/s]")
    bars.set_title("norm of the linear rows of each Jacobian column")
    ex.savefig(fig, IMG / "dh_fk_jacobian.png")
    print("dh_fk position", np.round(pose["position"], 4), "euler", np.round(pose["euler"], 4))
    print("dh_jacobian linear column norms", np.round(lin, 3))

    # dh_ik: error against the number of updates for three step sizes.
    start = [0.0, -0.2, 0.0, -1.0, 0.0, 1.0, 0.0]
    target = [0.4, 0.1, 0.5, 0.2, 1.0, -0.3]

    def iterates(step, every):
        """dh_ik results after 0, every, 2 * every, ... updates: one call per
        entry, each from the same start with ``max_iter=k``."""
        hist, n = [], []
        for k in range(0, 501, every):
            hist.append(ex.call(A + "dh_ik", dh_params=PANDA, target=target, joint_angles=start,
                                max_iter=k, step=step))
            n.append(hist[-1]["iterations"])
            if hist[-1]["converged"]:
                break
        return n, hist

    whole = {s: ex.call(A + "dh_ik", dh_params=PANDA, target=target, joint_angles=start, step=s)
             for s in (0.01, 0.1, 0.5)}
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for step, color in ((0.01, ex.ORANGE), (0.1, ex.GREEN), (0.5, ex.BLUE)):
        n, hist = iterates(step, 25 if step == 0.01 else 1)
        w = whole[step]
        note = (f"converged after {w['iterations']}" if w["converged"]
                else f"not converged after {w['iterations']}")
        ax.semilogy(n, [h["error"] for h in hist], "-", color=color,
                    label=f"step={step}" + (" (default)" if step == 0.01 else "") + f": {note}")
        print(f"dh_ik step={step}: converged={w['converged']} iterations={w['iterations']}"
              f" error={w['error']:.4f}")
    ax.axhline(0.01, color=ex.GREY, ls="--", lw=1)
    ax.text(250, 0.0105, "tolerance = 0.01", fontsize=7, color=ex.GREY, va="bottom")
    ax.set_xlabel("updates")
    ax.set_ylabel("pose error (m and rad mixed)")
    ax.set_title("dh_ik: error per update for three step sizes")
    ax.legend(fontsize=7, frameon=True)
    ex.savefig(fig, IMG / "dh_ik.png")

    # Animation of the step=0.1 run, one frame per update.
    n, hist = iterates(0.1, 1)
    poses = [ex.call(A + "dh_fk", dh_params=PANDA, joint_angles=h["joint_angles"]) for h in hist]
    goal = ex.call(A + "dh_fk", dh_params=PANDA, joint_angles=whole[0.5]["joint_angles"])
    idx = ex.frame_indices(len(hist), 40)
    fig = plt.figure(figsize=(4.2, 4.0))
    ax = ax3d(fig, 111, lim=((-0.2, 0.8), (-0.5, 0.5), (0.0, 1.0)))
    arm3d(ax, poses[0]["joint_positions"], color=ex.GREY, lw=2, alpha=0.5)
    ax.plot(*[[v] for v in target[:3]], "*", color=ex.RED, ms=13)
    line = arm3d(ax, poses[0]["joint_positions"])
    trail, = ax.plot([], [], [], "-", color=ex.ORANGE, lw=1.2)
    title = ax.set_title("")

    def update(i):
        k = idx[i]
        pts = np.array(poses[k]["joint_positions"])
        line.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        tr = np.array([p["position"] for p in poses[:k + 1]])
        trail.set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])
        title.set_text(f"dh_ik (step=0.1): update {n[k]}, error {hist[k]['error']:.3f}")

    ex.save_gif(fig, update, len(idx), IMG / "dh_ik.gif", fps=10)
    print("dh_ik reached", np.round(goal["position"], 3), "for target", target[:3])


# --------------------------------------------------------------------------
# joint_space_plan (2 links among circles) and its configuration space
# --------------------------------------------------------------------------

def cspace(scene, m=100):
    """Occupancy of the m x m joint grid: ``planar_fk`` at every cell centre,
    then the distance of both links to every circle. ``grid[i, j]`` is True
    when the arm at ``(theta1_i, theta2_j)`` touches an obstacle."""
    angles = [2 * math.pi * i / m - math.pi for i in range(m)]
    obs = np.array(scene["obstacles"])
    grid = np.zeros((m, m), dtype=bool)
    for i, t1 in enumerate(angles):
        for j, t2 in enumerate(angles):
            p = np.array(fk([t1, t2], scene["link_lengths"]))
            for a, b in ((p[0], p[1]), (p[1], p[2])):
                d = b - a
                s = np.clip(((obs[:, :2] - a) @ d) / (d @ d), 0.0, 1.0)
                near = a + s[:, None] * d
                if np.any(np.linalg.norm(near - obs[:, :2], axis=1) <= obs[:, 2]):
                    grid[i, j] = True
    return grid


def wrap(path):
    """Path angles folded into [-pi, pi), split where the route crosses the seam."""
    p = (np.array(path) + math.pi) % (2 * math.pi) - math.pi
    cuts = np.where(np.abs(np.diff(p, axis=0)).max(axis=1) > math.pi)[0] + 1
    return np.split(p, cuts)


def draw_cspace(ax, grid, title=None):
    ax.imshow(grid.T, origin="lower", cmap="Greys", vmin=0, vmax=2.2,
              extent=[-math.pi, math.pi, -math.pi, math.pi])
    ax.set_xlabel("theta1 [rad]")
    ax.set_ylabel("theta2 [rad]")
    ax.set_aspect("equal")
    ax.grid(False)
    if title:
        ax.set_title(title)


def joint_space():
    grid1, grid2 = cspace(SCENE_1), cspace(SCENE_2)
    cell = lambda i: 2 * math.pi * i / 100 - math.pi     # noqa: E731

    # Scene 2 (upstream's second demo): a shortest route against upstream's greedy one.
    start, goal = [cell(10), cell(50)], [cell(58), cell(56)]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1))
    routes = {s: ex.call(A + "joint_space_plan", start=start, goal=goal, search=s, **SCENE_2)
              for s in ("a_star", "greedy")}
    draw_circles(axes[0], SCENE_2["obstacles"])
    lengths = SCENE_2["link_lengths"]
    draw_arm(axes[0], fk(start, lengths), ex.GREEN, label="start")
    draw_arm(axes[0], fk(goal, lengths), ex.RED, label="goal")
    for s, color in (("greedy", ex.ORANGE), ("a_star", ex.BLUE)):
        tips = [fk(q, lengths)[-1] for q in routes[s]["path"]]
        axes[0].plot(*ex.xy(tips), "-", color=color, lw=1.3, label=f"tip, {s}")
    axes[0].set_xlim(-2.2, 2.6)
    axes[0].set_ylim(-2.2, 2.2)
    axes[0].legend(loc="lower left", fontsize=7, frameon=True)
    ex.equal(axes[0], "workspace (links 0.5 m and 1.5 m)")
    for ax, s, color in ((axes[1], "a_star", ex.BLUE), (axes[2], "greedy", ex.ORANGE)):
        draw_cspace(ax, grid2, f'search="{s}": {len(routes[s]["path"])} configurations')
        for piece in wrap(routes[s]["path"]):
            ax.plot(piece[:, 0], piece[:, 1], "-", color=color, lw=2)
        ax.plot(*start, "o", color=ex.GREEN, ms=7)
        ax.plot(*goal, "*", color=ex.RED, ms=12)
    ex.savefig(fig, IMG / "joint_space_search.png")
    print("joint_space_plan scene 2:", {s: len(r["path"]) for s, r in routes.items()})

    # Scene 1, animated: the arm in the workspace beside the same motion in joint space.
    start, goal = [cell(10), cell(50)], [cell(59), cell(56)]
    plan = ex.call(A + "joint_space_plan", start=start, goal=goal, **SCENE_1)
    path, lengths = plan["path"], SCENE_1["link_lengths"]
    poses = [fk(q, lengths) for q in path]
    wrapped = (np.array(path) + math.pi) % (2 * math.pi) - math.pi
    idx = ex.frame_indices(len(path), 45)
    fig, (wsp, csp) = plt.subplots(1, 2, figsize=(7.4, 3.8))
    draw_circles(wsp, SCENE_1["obstacles"])
    draw_arm(wsp, poses[0], ex.GREEN, lw=2, alpha=0.4)
    draw_arm(wsp, fk(goal, lengths), ex.RED, lw=2, alpha=0.4)
    arm, = wsp.plot([], [], "-o", color=ex.BLUE, lw=3, ms=4, mfc="black", mec="black")
    trail, = wsp.plot([], [], "-", color=ex.BLUE, lw=1, alpha=0.6)
    wsp.set_xlim(-2.3, 2.6)
    wsp.set_ylim(-2.3, 2.3)
    ex.equal(wsp, "workspace")
    draw_cspace(csp, grid1, "configuration space (dark = collision)")
    for piece in wrap(path):
        csp.plot(piece[:, 0], piece[:, 1], "-", color=ex.BLUE, lw=1, alpha=0.5)
    csp.plot(*start, "o", color=ex.GREEN, ms=7)
    csp.plot(*goal, "*", color=ex.RED, ms=12)
    dot, = csp.plot([], [], "o", color=ex.BLUE, ms=8)
    sup = fig.suptitle("")

    def update(i):
        k = idx[i]
        arm.set_data(*ex.xy(poses[k]))
        trail.set_data(*ex.xy([p[-1] for p in poses[:k + 1]]))
        dot.set_data([wrapped[k, 0]], [wrapped[k, 1]])
        sup.set_text(f"joint_space_plan: configuration {k + 1} of {len(path)}")

    ex.save_gif(fig, update, len(idx), IMG / "joint_space_plan.gif", fps=10)
    print("joint_space_plan scene 1:", len(path), "configurations, last", np.round(path[-1], 3))


# --------------------------------------------------------------------------
# rrt_star_joint_plan (7-joint arm among spheres)
# --------------------------------------------------------------------------

SPHERES = [[-0.3, -0.3, 0.7, 0.1], [0.0, -0.3, 0.7, 0.1], [0.2, -0.1, 0.3, 0.15]]
RRT = dict(dh_params=PANDA, start=[0.0] * 7, goal=[1.5] * 7, joint_limits=[0.0, 2.0],
           obstacles=SPHERES)


def densify(path, step=0.05):
    """Joint configurations every ``step`` rad along the straight path edges."""
    out, at = [list(path[0])], [0.0]
    for a, b in zip(path, path[1:], strict=False):
        a, b = np.array(a), np.array(b)
        dist = float(np.linalg.norm(b - a))
        n = max(1, math.ceil(dist / step))
        for i in range(1, n + 1):
            out.append((a + (b - a) * i / n).tolist())
            at.append(at[-1] + dist / n)
    return out, at


def clearance(points):
    """Smallest (distance - radius) from the link segments to any sphere."""
    pts, worst = np.asarray(points), math.inf
    for x, y, z, r in SPHERES:
        c = np.array([x, y, z])
        for p0, p1 in zip(pts, pts[1:], strict=False):
            d = p1 - p0
            dd = float(d @ d)
            s = 0.0 if dd == 0 else min(1.0, max(0.0, float((c - p0) @ d) / dd))
            worst = min(worst, float(np.linalg.norm(p0 + s * d - c)) - r)
    return worst


def sphere(ax, x, y, z, r):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 13), np.linspace(0, np.pi, 7))
    ax.plot_wireframe(x + r * np.cos(u) * np.sin(v), y + r * np.sin(u) * np.sin(v),
                      z + r * np.cos(v), color=ex.ORANGE, lw=0.7)


def rrt_star():
    plans = {v: ex.call(A + "rrt_star_joint_plan", seed=2, variant=v, **RRT)
             for v in ("standard", "upstream")}
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    swept = {}
    for v, color in (("standard", ex.BLUE), ("upstream", ex.ORANGE)):
        qs, at = densify(plans[v]["path"])
        pts = [ex.call(A + "dh_fk", dh_params=PANDA, joint_angles=q)["joint_positions"] for q in qs]
        gap = [clearance(p) for p in pts]
        swept[v] = (qs, pts)
        ax.plot(at, gap, "-", color=color,
                label=f'variant="{v}": {len(plans[v]["path"])} waypoints, cost '
                      f'{plans[v]["cost"]:.2f} rad, min clearance {min(gap) * 100:.1f} cm')
        print(f"rrt_star {v}: waypoints={len(plans[v]['path'])} cost={plans[v]['cost']:.3f}"
              f" iterations={plans[v]['iterations']} min clearance={min(gap):.4f} m")
    ax.axhline(0.0, color=ex.RED, lw=1)
    ax.text(0.05, -0.004, "below 0: a link is inside a sphere", fontsize=7, color=ex.RED,
            va="top")
    ax.set_ylim(-0.06, 0.3)
    ax.set_xlabel("joint-space distance along the path [rad]")
    ax.set_ylabel("link-to-sphere clearance [m]")
    ax.set_title("rrt_star_joint_plan (seed=2): clearance of the links along the path")
    ax.legend(fontsize=7, frameon=True, loc="upper right")
    ex.savefig(fig, IMG / "rrt_star_clearance.png")

    qs, pts = swept["standard"]
    idx = ex.frame_indices(len(pts), 32)
    fig = plt.figure(figsize=(4.0, 3.8))
    ax = ax3d(fig, 111, lim=((-0.5, 0.6), (-0.5, 0.6), (0.0, 1.1)), elev=24, azim=-40)
    for s in SPHERES:
        sphere(ax, *s)
    arm3d(ax, pts[0], color=ex.GREEN, lw=2, alpha=0.45)
    arm3d(ax, pts[-1], color=ex.RED, lw=2, alpha=0.45)
    line = arm3d(ax, pts[0])
    trail, = ax.plot([], [], [], "-", color=ex.BLUE, lw=1)
    title = ax.set_title("")

    def update(i):
        k = idx[i]
        p = np.array(pts[k])
        line.set_data_3d(p[:, 0], p[:, 1], p[:, 2])
        tr = np.array([q[-1] for q in pts[:k + 1]])
        trail.set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])
        title.set_text(f"rrt_star_joint_plan: 7 joints, clearance {clearance(pts[k]) * 100:.0f} cm")

    ex.save_gif(fig, update, len(idx), IMG / "rrt_star_arm.gif", fps=10)


# --------------------------------------------------------------------------
# GaP graph: reach a point with the 2-link arm, trying the other elbow when
# the first goal pose collides
# --------------------------------------------------------------------------

G_LINKS = [1.0, 1.0]
G_START = [-2.5, 0.0]
G_TARGET = [1.0, 1.0]
G_OBST = SCENE_1["obstacles"]


def build_graph(out: Path) -> Path:
    """``ik_neg`` takes the ``theta2 <= 0`` solution and ``plan_neg`` plans to it.
    When the planner reports ``found: False`` (here: the goal pose touches an
    obstacle) the conditional edge routes to the ``theta2 >= 0`` branch. The
    winning joint path goes to a script node that calls ``planar_fk`` for
    every configuration and returns the arm poses and the tip trace."""
    arm = dict(link_lengths=G_LINKS)
    sg = Subgraph(name="reach_sg")

    def branch(tag, elbow):
        sg.add_node(f"ik_{tag}", type="tool", tool="arm-kinematics.two_link_ik",
                    inputs={"target": G_TARGET, "elbow": elbow, **arm})
        sg.add_node(f"plan_{tag}", type="tool", tool="arm-kinematics.joint_space_plan",
                    inputs={"start": G_START, "goal": Ref(f"ik_{tag}.joint_angles"),
                            "obstacles": G_OBST, **arm})
        sg.add_node(f"sweep_{tag}", type="script", script="scripts/sweep.py",
                    inputs={"path": Ref(f"plan_{tag}.path"), "target": G_TARGET, **arm})

    branch("neg", "negative")
    sg.add_exit("reached_neg")
    sg.add_exit("blocked")
    sg.add_exit("unreachable")
    branch("pos", "positive")
    sg.add_exit("reached_pos")
    sg.set_on_error("error")                       # a raise anywhere -> "error" exit
    sg.add_edge("START", "ik_neg")
    # The tools report failure as a field, not as an exception.
    sg.add_conditional_edges("ik_neg", {"True": "plan_neg", "False": "unreachable"},
                             router_field="reachable")
    sg.add_conditional_edges("plan_neg", {"True": "sweep_neg", "False": "ik_pos"},
                             router_field="found")
    sg.add_edge("ik_pos", "plan_pos")
    sg.add_conditional_edges("plan_pos", {"True": "sweep_pos", "False": "blocked"},
                             router_field="found")
    for src, dst in [("sweep_neg", "reached_neg"), ("sweep_pos", "reached_pos"),
                     ("reached_neg", "END"), ("reached_pos", "END"),
                     ("unreachable", "END"), ("blocked", "END")]:
        sg.add_edge(src, dst)

    wf = Workflow(name="reach_with_elbow_fallback",
                  description="2-link IK, joint-space plan to the solution, falling back to "
                              "the other elbow branch when the goal pose collides.")
    wf.add_subgraph(sg)
    wf.add_node("reach", type="subgraph", ref="reach_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "reach")
    wf.add_conditional_edges(
        "reach", {"reached_neg": "done", "reached_pos": "done", "unreachable": "abort",
                  "blocked": "abort", "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")                 # parses and validates
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "reach_with_elbow_fallback", wf_json)

    ik_neg = ex.node_output(trace, "reach_sg.ik_neg")
    plan_neg = ex.node_output(trace, "reach_sg.plan_neg")
    ik_pos = ex.node_output(trace, "reach_sg.ik_pos")
    plan_pos = ex.node_output(trace, "reach_sg.plan_pos")
    sweep = ex.node_output(trace, "reach_sg.sweep_pos")
    fig, ax = plt.subplots(figsize=(5.4, 4.9))
    draw_circles(ax, G_OBST)
    for k in ex.frame_indices(len(sweep["arm_points"]), 14):
        draw_arm(ax, sweep["arm_points"][k], ex.BLUE, lw=1.2, alpha=0.3)
    draw_arm(ax, fk(G_START, G_LINKS), ex.GREEN, lw=2.5, label="start pose")
    draw_arm(ax, fk(ik_neg["joint_angles"], G_LINKS), ex.ORANGE, lw=2.5,
             label=f"ik_neg pose: plan_neg found={plan_neg['found']}")
    draw_arm(ax, sweep["arm_points"][-1], ex.BLUE, lw=2.5,
             label=f"ik_pos pose: plan_pos found={plan_pos['found']}")
    ax.plot(*ex.xy(sweep["tip_path"]), "-", color=ex.PURPLE, lw=1.6, label="sweep_pos: tip path")
    ax.plot(*G_TARGET, "*", color=ex.RED, ms=13, zorder=5)
    ax.set_xlim(-2.3, 2.6)
    ax.set_ylim(-2.3, 2.3)
    ax.legend(loc="lower right", fontsize=7, frameon=True)
    ex.equal(ax, f"plan_neg: {plan_neg['reason']}\nplan_pos: {len(plan_pos['path'])} "
                 f"configurations, tip travels {sweep['tip_length']:.2f} m")
    ax.title.set_fontsize(8)
    ex.savefig(fig, IMG / "graph_result.png")
    print("nodes that ran:", ran)
    print("ik_neg", ik_neg, "| plan_neg", plan_neg["found"], plan_neg["reason"])
    print("ik_pos", ik_pos, "| plan_pos", plan_pos["found"], len(plan_pos["path"]),
          "| tip error", sweep["tip_error"])


if __name__ == "__main__":
    two_link()
    planar()
    dh()
    joint_space()
    rrt_star()
    graph_example()
