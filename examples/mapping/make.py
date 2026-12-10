"""Figures, animations and the GaP graph of the mapping examples.

    python examples/mapping/make.py

Every result is produced by calling the registered tools (``ex.call``) or by
running the graph with ``gap run``; nothing is drawn from made-up data. The
inputs (a simulated lidar scan of a small room, point sets) are generated
here with fixed seeds.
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
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Ellipse, Polygon  # noqa: E402

IMG = ex.out_dir(__file__)
B = "mapping."
OCC = ListedColormap(["white", "#BBBBBB", "black"])      # 0 free, 0.5 unknown, 1 occupied

# --------------------------------------------------------------------------
# The scene: a 6 m x 4 m room with a pillar and a crate, seen by a 2D lidar
# --------------------------------------------------------------------------

SENSOR = [-1.8, -0.8]
ROOM = (-3.0, -2.0, 3.0, 2.0)
CRATE = (1.2, -1.5, 2.0, -0.9)
PILLAR = (0.6, 0.5, 0.4)                                  # centre x, y, radius


def lidar_scan(origin=SENSOR, n=180):
    """Hit points of ``n`` beams (counter-clockwise from +x) in the room."""
    ox, oy = origin
    hits = []
    for k in range(n):
        a = 2.0 * math.pi * k / n
        c, s = math.cos(a), math.sin(a)
        best = math.inf
        for x0, y0, x1, y1 in (ROOM, CRATE):
            ts = ([(x0 - ox) / c, (x1 - ox) / c] if abs(c) > 1e-12 else []) \
                + ([(y0 - oy) / s, (y1 - oy) / s] if abs(s) > 1e-12 else [])
            for t in ts:
                px, py = ox + t * c, oy + t * s
                if t > 1e-9 and x0 - 1e-9 <= px <= x1 + 1e-9 and y0 - 1e-9 <= py <= y1 + 1e-9:
                    best = min(best, t)
        cx, cy, r = PILLAR
        dx, dy = ox - cx, oy - cy
        b = dx * c + dy * s
        q = b * b - (dx * dx + dy * dy - r * r)
        if q >= 0 and -b - math.sqrt(q) > 1e-9:
            best = min(best, -b - math.sqrt(q))
        hits.append([round(ox + best * c, 3), round(oy + best * s, 3)])
    return hits


SCAN = lidar_scan()


def show_grid(ax, out, cmap=OCC, **kw):
    """Draw a ``grid[ix][iy]`` result with metric axes."""
    grid = np.array(out["grid"], dtype=float).T           # [iy][ix] for imshow
    (ox, oy), r = out["origin"], out["resolution"]
    nx, ny = out["shape"]
    im = ax.imshow(grid, origin="lower", cmap=cmap, interpolation="nearest",
                   extent=[ox - r / 2, ox + (nx - 0.5) * r, oy - r / 2, oy + (ny - 0.5) * r],
                   **kw)
    ax.grid(False)
    ex.equal(ax)
    return im


def fig_grid_maps():
    """One scan, four occupancy grids."""
    common = dict(points=SCAN, resolution=0.1, extend_area=2.0)
    outs = [
        ("gaussian_grid_map (std = 0.3 m)",
         ex.call(B + "gaussian_grid_map", std=0.3, **common), "viridis", {}),
        ("ray_casting_grid_map (4 deg sectors)",
         ex.call(B + "ray_casting_grid_map", angle_resolution=math.radians(4.0),
                 sensor_origin=SENSOR, **common), OCC, dict(vmin=0, vmax=1)),
        ('lidar_to_grid_map, mode="bresenham"',
         ex.call(B + "lidar_to_grid_map", sensor_origin=SENSOR, **common), OCC,
         dict(vmin=0, vmax=1)),
        ('lidar_to_grid_map, mode="flood_fill"',
         ex.call(B + "lidar_to_grid_map", mode="flood_fill", sensor_origin=SENSOR, **common),
         OCC, dict(vmin=0, vmax=1)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True, sharey=True)
    for ax, (title, out, cmap, kw) in zip(axes.flat, outs, strict=True):
        im = show_grid(ax, out, cmap, **kw)
        ax.plot(*SENSOR, "^", color=ex.RED, ms=8, label="sensor")
        g = np.array(out["grid"])
        counts = "" if cmap == "viridis" else (
            f"\nfree {int((g == 0).sum())}, unknown {int((g == 0.5).sum())}, "
            f"occupied {int((g == 1).sum())} cells")
        ax.set_title(title + counts, fontsize=9)
        if cmap == "viridis":
            ax.plot(*ex.xy(SCAN), ".", color="white", ms=1.5, label="lidar hits")
            fig.colorbar(im, cax=ax.inset_axes([1.03, 0.1, 0.035, 0.8]), label="likelihood")
            ax.legend(loc="upper left", fontsize=7, frameon=True)
        print(title.replace("\n", " "), out["shape"], out["origin"], counts.strip())
    for ax in axes[0]:
        ax.set_xlabel("")
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    ex.savefig(fig, IMG / "grid_maps.png")
    return outs[2][1]


def anim_lidar():
    """The Bresenham map as the scan sweeps round: each frame is one call
    with the beams received so far."""
    full = ex.call(B + "lidar_to_grid_map", points=SCAN, resolution=0.1, sensor_origin=SENSOR,
                   extend_area=2.0)
    (ox, oy), r = full["origin"], full["resolution"]
    nx, ny = full["shape"]
    counts = list(range(6, len(SCAN) + 1, 6)) + [len(SCAN)] * 4
    fig, ax = plt.subplots(figsize=(5.4, 4.2))

    def update(i):
        n = counts[i]
        out = ex.call(B + "lidar_to_grid_map", points=SCAN[:n], resolution=0.1,
                      sensor_origin=SENSOR, extend_area=2.0)
        ax.clear()
        show_grid(ax, out, vmin=0, vmax=1)
        ax.plot([SENSOR[0], SCAN[n - 1][0]], [SENSOR[1], SCAN[n - 1][1]], "-", color=ex.RED, lw=1)
        ax.plot(*SENSOR, "^", color=ex.RED, ms=8)
        ax.set_xlim(ox - r / 2, ox + (nx - 0.5) * r)
        ax.set_ylim(oy - r / 2, oy + (ny - 0.5) * r)
        ax.set_facecolor("#BBBBBB")                 # outside the returned grid: unknown
        ax.set_title(f"lidar_to_grid_map: {n} of {len(SCAN)} beams", fontsize=9)

    ex.save_gif(fig, update, len(counts), IMG / "lidar_to_grid_map.gif", fps=8)


def fig_distance_map(lidar):
    """Clearance of the lidar map: threshold to obstacles, then distance_map."""
    occupied = [[1 if v == 1.0 else 0 for v in col] for col in lidar["grid"]]
    out = ex.call(B + "distance_map", grid=occupied, resolution=lidar["resolution"])
    edt, sdf = np.array(out["edt"]), np.array(out["sdf"])
    print(f"distance_map: edt max {edt.max():.2f} m, sdf min {sdf.min():.2f} m")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    fig.subplots_adjust(wspace=0.32)
    base = {k: lidar[k] for k in ("origin", "resolution", "shape")}
    show_grid(axes[0], {**base, "grid": occupied}, "Greys", vmin=0, vmax=1)
    axes[0].set_title("input: cells == 1.0 of the lidar map")
    im = show_grid(axes[1], {**base, "grid": out["edt"]}, "viridis")
    fig.colorbar(im, cax=axes[1].inset_axes([1.03, 0.05, 0.035, 0.9]), label="[m]")
    axes[1].set_title(f"edt: distance to the nearest obstacle\n(max {edt.max():.2f} m)")
    lim = float(np.abs(sdf).max())
    im = show_grid(axes[2], {**base, "grid": out["sdf"]}, "RdBu", vmin=-lim, vmax=lim)
    fig.colorbar(im, cax=axes[2].inset_axes([1.03, 0.05, 0.035, 0.9]), label="[m]")
    axes[2].set_title(f"sdf: negative inside obstacles\n(min {sdf.min():.2f} m)")
    for ax in axes[1:]:
        ax.set_ylabel("")
    ex.savefig(fig, IMG / "distance_map.png")


# --------------------------------------------------------------------------
# Objects in a scan: clusters, circles, rectangles
# --------------------------------------------------------------------------

def blobs():
    rng = np.random.default_rng(3)
    centres = [(0.0, 0.0), (6.0, 5.0), (0.5, 7.0), (7.0, -1.0)]
    return [[float(cx + rng.normal(0, 1.0)), float(cy + rng.normal(0, 1.0))]
            for cx, cy in centres for _ in range(25)]


def anim_kmeans():
    """k-means after 1, 2, ... rounds: the same seed with a growing max_iter."""
    points = blobs()
    colours = [ex.BLUE, ex.ORANGE, ex.GREEN, ex.PURPLE]
    runs = [ex.call(B + "kmeans_clustering", points=points, n_clusters=4, max_iter=k, seed=1,
                    cost_tolerance=0.01) for k in range(1, 9)]
    for k, out in enumerate(runs, 1):
        print(f"kmeans max_iter={k}: iterations={out['iterations']} cost={out['cost']:.1f} "
              f"converged={out['converged']}")
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    hold = 5

    def update(i):
        out = runs[min(i // hold, len(runs) - 1)]
        ax.clear()
        for c in range(4):
            mine = [p for p, lab in zip(points, out["labels"], strict=True) if lab == c]
            if mine:
                ax.plot(*ex.xy(mine), "o", color=colours[c], ms=4, alpha=0.8)
            ax.plot(*out["centers"][c], "X", color=colours[c], ms=13, mec="black")
        ex.equal(ax, f"kmeans_clustering: max_iter={min(i // hold, len(runs) - 1) + 1}, "
                     f"cost {out['cost']:.1f} m, converged={out['converged']}")
        ax.title.set_fontsize(8)

    ex.save_gif(fig, update, len(runs) * hold, IMG / "kmeans.gif", fps=8)


def fig_shapes():
    """circle_fitting on arcs and rectangle_fitting on two L-shapes."""
    rng = np.random.default_rng(5)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

    ax = axes[0]
    for (cx, cy, r), (a0, a1), colour in (((2.0, 1.0, 1.5), (200, 320), ex.BLUE),
                                          ((6.5, 2.0, 0.8), (150, 260), ex.ORANGE)):
        arc = [[cx + (r + rng.normal(0, 0.02)) * math.cos(math.radians(a)),
                cy + (r + rng.normal(0, 0.02)) * math.sin(math.radians(a))]
               for a in np.linspace(a0, a1, 25)]
        out = ex.call(B + "circle_fitting", points=arc)
        print(f"circle truth ({cx}, {cy}, r={r}): fitted {np.round(out['center'], 3)} "
              f"r={out['radius']:.3f} error={out['error']:.2e}")
        t = np.linspace(0, 2 * math.pi, 100)
        ax.plot(out["center"][0] + out["radius"] * np.cos(t),
                out["center"][1] + out["radius"] * np.sin(t), "-", color=colour, lw=1.5,
                label=f"fit: centre ({out['center'][0]:.2f}, {out['center'][1]:.2f}), "
                      f"r = {out['radius']:.2f} m")
        ax.plot(cx + r * np.cos(t), cy + r * np.sin(t), ":", color=ex.GREY, lw=1)
        ax.plot(*ex.xy(arc), ".", color="black", ms=5)
        ax.plot(*out["center"], "+", color=colour, ms=10)
    line = [[4.0 + 0.2 * k, -1.5] for k in range(8)]
    out = ex.call(B + "circle_fitting", points=line)
    ax.plot(*ex.xy(line), ".", color=ex.RED, ms=5)
    ax.text(4.7, -1.3, f"collinear: found={out['found']}", color=ex.RED, fontsize=7, ha="center")
    print("collinear:", out)
    ax.plot([], [], ":", color=ex.GREY, label="true circle")
    ax.legend(loc="upper left", fontsize=7, frameon=True)
    ax.set_ylim(-2.2, 5.2)
    ex.equal(ax, "circle_fitting: points on a visible arc")

    ax = axes[1]
    pts = []
    for cx, cy, yaw, length, width in ((10.0, 5.0, math.radians(30.0), 4.0, 2.0),
                                       (-8.0, 12.0, math.radians(-20.0), 3.0, 1.5)):
        c, s = math.cos(yaw), math.sin(yaw)
        local = [(-length / 2 + length * k / 12, -width / 2) for k in range(13)]
        local += [(-length / 2, -width / 2 + width * k / 6) for k in range(1, 7)]
        box = [(-length / 2, -width / 2), (length / 2, -width / 2), (length / 2, width / 2),
               (-length / 2, width / 2)]
        ax.add_patch(Polygon([(cx + c * x - s * y, cy + s * x + c * y) for x, y in box],
                             closed=True, fc="#E4E4E4", ec="none"))
        for lx, ly in local:
            lx, ly = lx + rng.normal(0, 0.03), ly + rng.normal(0, 0.03)
            pts.append([cx + c * lx - s * ly, cy + s * lx + c * ly])
    out = ex.call(B + "rectangle_fitting", points=pts)
    for rect, colour in zip(out["rectangles"], (ex.BLUE, ex.ORANGE), strict=False):
        ax.add_patch(Polygon(rect["corners"], closed=True, fc="none", ec=colour, lw=1.8))
        ax.plot(*ex.xy([pts[i] for i in rect["indices"]]), ".", color=colour, ms=5)
        print(f"rectangle: yaw={math.degrees(rect['yaw']):.1f} deg, {len(rect['indices'])} points")
    ax.plot(0, 0, "^", color=ex.RED, ms=8, label="sensor")
    ax.plot([], [], "-", color=ex.BLUE, label="fitted rectangle (per cluster)")
    ax.plot([], [], "s", color="#E4E4E4", ms=8, label="true footprint of the object")
    ax.legend(loc="upper right", fontsize=7, frameon=True)
    ax.set_ylim(-1.5, 14.5)
    ex.equal(ax, f"rectangle_fitting: {out['n_clusters']} clusters found")
    ex.savefig(fig, IMG / "shapes.png")


def fig_ndt():
    """The corridor of upstream's ndt_map.py demo as per-cell Gaussians."""
    rng = np.random.default_rng(2)
    pts = [[-20.0, float(y)] for y in range(-50, 50)]
    pts += [[20.0, float(y)] for y in range(-50, 0)]
    pts += [[float(x), 0.0] for x in range(20, 50)]
    pts += [[float(x), x / 2.0 + 10.0] for x in range(20, 50)]
    pts += [[20.0, float(y)] for y in range(20, 50)]
    pts = [[x + rng.uniform(0, 1), y + rng.uniform(0, 1)] for x, y in pts]
    out = ex.call(B + "ndt_map", points=pts, resolution=10.0)
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.plot(*ex.xy(pts), ".", color=ex.GREY, ms=2, label="points")
    r = out["resolution"]
    for cell in out["cells"]:
        cx, cy = cell["center"]
        ax.add_patch(plt.Rectangle((cx - r / 2, cy - r / 2), r, r, fc="none", ec="#CCCCCC",
                                   lw=0.6))
        w, v = np.linalg.eigh(np.array(cell["covariance"]))
        angle = math.degrees(math.atan2(v[1, 1], v[0, 1]))
        ax.add_patch(Ellipse(cell["mean"], 4 * math.sqrt(max(w[1], 0)),
                             4 * math.sqrt(max(w[0], 0)), angle=angle, fc=ex.BLUE, alpha=0.35,
                             ec=ex.BLUE))
        ax.plot(*cell["mean"], ".", color=ex.BLUE, ms=4)
    ax.plot([], [], "s", color=ex.BLUE, alpha=0.5, label="cell Gaussian (2 sigma)")
    ax.legend(loc="lower right", fontsize=7, frameon=True)
    ex.equal(ax, f"ndt_map: {len(out['cells'])} cells of {r:.0f} m hold >= 3 of "
                 f"{len(pts)} points")
    ax.title.set_fontsize(9)
    print(f"ndt_map: {len(out['cells'])} cells, shape {out['shape']}, origin {out['origin']}")
    ex.savefig(fig, IMG / "ndt_map.png")


# --------------------------------------------------------------------------
# Point clouds
# --------------------------------------------------------------------------

def fig_sampling():
    rng = np.random.default_rng(4)
    # Uneven density: a dense clump on a sparse background.
    cloud = np.vstack([rng.uniform(0, 10, (350, 2)), rng.normal([7.0, 7.0], 0.7, (450, 2))])
    cloud = cloud.tolist()
    cases = [("voxel", dict(voxel_size=1.0)), ("farthest", dict(n_points=60, seed=0)),
             ("poisson_disk", dict(n_points=60, min_distance=0.9, seed=0))]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    axes[0].plot(*ex.xy(cloud), ".", color=ex.GREY, ms=2)
    ex.equal(axes[0], f"input: {len(cloud)} points")
    for ax, (method, kw), colour in zip(axes[1:], cases, (ex.BLUE, ex.ORANGE, ex.GREEN),
                                        strict=True):
        out = ex.call(B + "point_cloud_sampling", points=cloud, method=method, **kw)
        ax.plot(*ex.xy(cloud), ".", color="#DDDDDD", ms=2)
        ax.plot(*ex.xy(out["points"]), "o", color=colour, ms=3.5)
        args = ", ".join(f"{k}={v}" for k, v in kw.items() if k != "seed")
        ex.equal(ax, f'"{method}" ({args})\n{len(out["points"])} points, '
                     f'complete={out["complete"]}')
        ax.title.set_fontsize(8)
        ax.set_ylabel("")
        print(f"sampling {method}: {len(out['points'])} points, indices={len(out['indices'])}, "
              f"complete={out['complete']}, reason={out['reason']!r}")
    ex.savefig(fig, IMG / "point_cloud_sampling.png")


def fig_normal():
    """RANSAC plane normal of a tilted table top with clutter above it."""
    rng = np.random.default_rng(6)
    true = np.array([0.0, math.sin(math.radians(25)), math.cos(math.radians(25))])
    u, v = np.array([1.0, 0.0, 0.0]), np.cross(true, [1.0, 0.0, 0.0])
    plane = [(a * u + b * v + rng.normal(0, 0.02) * true).tolist()
             for a, b in rng.uniform(-1, 1, (160, 2))]
    clutter = (rng.uniform(-0.25, 0.25, (24, 3)) + [0.3, 0.0, 0.45]).tolist()
    cloud = plane + clutter
    out = ex.call(B + "normal_vector_estimation", points=cloud, seed=0)
    none = ex.call(B + "normal_vector_estimation", points=rng.uniform(-1, 1, (120, 3)).tolist(),
                   seed=0)
    print("normal:", {k: v for k, v in out.items() if k != "normal"})
    n = np.array(out["normal"])
    n = n if n[2] > 0 else -n                       # the sign is arbitrary: point it up
    angle = math.degrees(math.acos(min(1.0, abs(float(n @ true)))))
    print(f"normal: {np.round(n, 3)} (truth {np.round(true, 3)}), angle error {angle:.2f} deg, "
          f"inlier_ratio={out['inlier_ratio']:.2f}, iterations={out['iterations']}")
    print(f"no plane: found={none['found']} inlier_ratio={none['inlier_ratio']:.2f} "
          f"reason={none['reason']!r}")
    fig = plt.figure(figsize=(5.6, 4.6))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*np.array(plane).T, s=4, color=ex.BLUE, label="table top (160 points)")
    ax.scatter(*np.array(clutter).T, s=4, color=ex.GREY, label="clutter (24 points)")
    c = np.array(out["center"])
    ax.quiver(*c, *n, length=0.9, color=ex.RED, lw=2.5)
    ax.plot([], [], "-", color=ex.RED, label="estimated normal at `center`")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-0.5, 0, 0.5, 1])
    ax.view_init(elev=14, azim=-18)
    ax.set_box_aspect((1, 1, 0.8))
    ax.legend(loc="upper left", fontsize=7)
    ax.set_title(f"normal_vector_estimation: inlier ratio {out['inlier_ratio']:.2f}, "
                 f"{angle:.1f} deg from the true normal", fontsize=9)
    ex.savefig(fig, IMG / "normal_vector.png")


# --------------------------------------------------------------------------
# Editing a grid map by hand
# --------------------------------------------------------------------------

def fig_grid_edit():
    """create -> set_polygon (outside, inside) -> set_points -> expand x2 -> query."""
    def edit(name, m, **kw):
        out = ex.call(B + name, grid=m["grid"], origin=m["origin"], resolution=m["resolution"],
                      **kw)
        print(f"{name}: changed {out['changed']} cells")
        return out

    m0 = ex.call(B + "grid_map_create", width=60, height=40, resolution=0.1, center=[0.0, 0.0])
    print("grid_map_create:", m0["shape"], m0["origin"])
    workspace = [[-2.6, -1.7], [2.6, -1.7], [2.6, 1.0], [1.0, 1.7], [-2.6, 1.7]]
    keep_out = [[-1.2, -0.6], [0.2, -0.9], [0.5, 0.1], [-0.3, 0.2], [-0.5, 0.8], [-1.4, 0.5]]
    m1 = edit("grid_map_set_polygon", m0, polygon=workspace, inside=False)
    m2 = edit("grid_map_set_polygon", m1, polygon=keep_out)
    posts = [[1.5, -0.8], [1.5, -0.2], [1.5, 0.4], [2.0, 1.0]]
    m3 = edit("grid_map_set_points", m2, points=posts)
    m4 = edit("grid_map_expand", edit("grid_map_expand", m3))
    route = [[-2.2 + 0.2 * k, -1.3 + 0.1 * k] for k in range(26)]
    q = ex.call(B + "grid_map_query", grid=m4["grid"], origin=m4["origin"],
                resolution=m4["resolution"], points=route)
    print("grid_map_query: occupied", sum(q["occupied"]), "of", len(route),
          "outside", q["inside"].count(False))

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.1), sharey=True)
    steps = [(m2, "create + set_polygon x2\n(outside the workspace, inside a zone)"),
             (m3, f"set_points: {len(posts)} posts"),
             (m4, "expand x2 (8-connected):\ntwo cells of inflation"),
             (m4, f"query: {sum(q['occupied'])} of {len(route)} waypoints occupied")]
    for ax, (m, title) in zip(axes, steps, strict=True):
        show_grid(ax, m, "Greys", vmin=0, vmax=1.6)
        ax.set_title(title, fontsize=8)
    axes[0].add_patch(Polygon(workspace, closed=True, fc="none", ec=ex.BLUE, lw=1.2))
    axes[0].add_patch(Polygon(keep_out, closed=True, fc="none", ec=ex.ORANGE, lw=1.2))
    axes[1].plot(*ex.xy(posts), "o", mfc="none", color=ex.RED, ms=8)
    free = [p for p, occ in zip(route, q["occupied"], strict=True) if not occ]
    hit = [p for p, occ in zip(route, q["occupied"], strict=True) if occ]
    axes[3].plot(*ex.xy(free), "o", color=ex.GREEN, ms=4, label="occupied: False")
    axes[3].plot(*ex.xy(hit), "x", color=ex.RED, ms=6, mew=1.6, label="occupied: True")
    axes[3].legend(loc="lower right", fontsize=7, frameon=True)
    for ax in axes[1:]:
        ax.set_ylabel("")
    ex.savefig(fig, IMG / "grid_map_edit.png")


# --------------------------------------------------------------------------
# GaP graph: lidar scan -> grid map -> inflate -> A* -> check the path on the map
# --------------------------------------------------------------------------

GOAL = [2.3, 1.4]                                   # behind the pillar: not seen by the scan


def build_graph(out: Path) -> Path:
    """All list-valued data (grid, obstacle points, path) stays in one subgraph.

    ``block_unknown`` + ``plan_known`` plan on what the scan has seen; when
    that reports ``found: False`` the conditional edge routes to
    ``block_hits`` + ``plan_any``, which only avoid the lidar hits, and
    ``verify`` then asks the map which waypoints lie on unseen cells."""
    grid = {"grid": Ref("scan.grid"), "origin": Ref("scan.origin"),
            "resolution": Ref("scan.resolution")}
    route = {"start": SENSOR, "goal": GOAL, "resolution": 0.1, "robot_radius": 0.1}
    sg = Subgraph(name="map_and_plan_sg")
    sg.add_node("scan", type="tool", tool=B + "lidar_to_grid_map",
                inputs={"points": SCAN, "resolution": 0.1, "mode": "flood_fill",
                        "sensor_origin": SENSOR, "extend_area": 2.0})
    # Script nodes that loop over mapping.grid_map_expand with ctx.tool.
    sg.add_node("block_unknown", type="script", script="scripts/inflate.py",
                inputs={**grid, "cells": 2, "occupied_value": 0.5})
    sg.add_node("plan_known", type="tool", tool="grid-planning.a_star",
                inputs={**route, "obstacles": Ref("block_unknown.points")})
    sg.add_node("block_hits", type="script", script="scripts/inflate.py",
                inputs={**grid, "cells": 2, "occupied_value": 1.0})
    sg.add_node("plan_any", type="tool", tool="grid-planning.a_star",
                inputs={**route, "obstacles": Ref("block_hits.points")})
    sg.add_node("verify", type="tool", tool=B + "grid_map_query",
                inputs={**grid, "points": Ref("plan_any.path"), "occupied_value": 0.5})
    sg.add_exit("planned")
    sg.add_exit("planned_through_unknown")
    sg.add_exit("no_route")
    sg.set_on_error("error")
    sg.add_edge("START", "scan")
    sg.add_edge("scan", "block_unknown")
    sg.add_edge("block_unknown", "plan_known")
    sg.add_conditional_edges("plan_known", {"True": "planned", "False": "block_hits"},
                             router_field="found")
    sg.add_edge("block_hits", "plan_any")
    sg.add_conditional_edges("plan_any", {"True": "verify", "False": "no_route"},
                             router_field="found")
    sg.add_edge("verify", "planned_through_unknown")
    for name in ("planned", "planned_through_unknown", "no_route"):
        sg.add_edge(name, "END")

    wf = Workflow(name="scan_to_path",
                  description="One lidar scan to an occupancy grid; plan with A* on the seen "
                              "free space, else through unseen cells and report them.")
    wf.add_subgraph(sg)
    wf.add_node("map_and_plan", type="subgraph", ref="map_and_plan_sg")
    wf.add_node("done", type="end", status="success")
    wf.add_node("abort", type="end", status="failure")
    wf.add_edge("START", "map_and_plan")
    wf.add_conditional_edges(
        "map_and_plan", {"planned": "done", "planned_through_unknown": "done",
                         "no_route": "abort", "error": "abort"}, router_field="exit")
    out.mkdir(parents=True, exist_ok=True)
    wf.save(out / "workflow.json")
    return out / "workflow.json"


def graph_example():
    wf_json = build_graph(HERE / "graph")
    trace = ex.run_graph(HERE / "graph")
    ran = ex.visited(trace)
    ex.draw_graph(wf_json, IMG / "graph.png", ran)
    ex.embed_mermaid(HERE / "README.md", "scan_to_path", wf_json)

    scan = ex.node_output(trace, "map_and_plan_sg.scan")
    known = ex.node_output(trace, "map_and_plan_sg.block_unknown")
    first = ex.node_output(trace, "map_and_plan_sg.plan_known")
    hits = ex.node_output(trace, "map_and_plan_sg.block_hits")
    plan = ex.node_output(trace, "map_and_plan_sg.plan_any")
    verify = ex.node_output(trace, "map_and_plan_sg.verify")
    unseen = sum(verify["occupied"])
    print("nodes that ran:", ran)
    print(f"block_unknown: grown={known['grown']} count={known['count']}; plan_known: "
          f"found={first['found']} reason={first['reason']!r}")
    print(f"block_hits: grown={hits['grown']} count={hits['count']}; plan_any: "
          f"found={plan['found']} length={plan['length']:.2f} m; verify: "
          f"{unseen} of {len(verify['occupied'])} waypoints not on free cells")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True)
    for ax, blocked, colour in ((axes[0], known, ex.PURPLE), (axes[1], hits, ex.ORANGE)):
        show_grid(ax, scan, vmin=0, vmax=1)
        ax.plot(*ex.xy(blocked["points"]), "s", color=colour, ms=2.6, alpha=0.45)
        ax.plot(*SENSOR, "^", color=ex.RED, ms=8)
        ax.plot(*GOAL, "*", color=ex.RED, ms=12)
    axes[0].set_title(f"block_unknown: {known['count']} cells blocked (value >= 0.5, +2 cells)\n"
                      f"plan_known: found={first['found']} ({first['reason']})", fontsize=8)
    axes[1].plot(*ex.xy(plan["path"]), "-", color=ex.BLUE, lw=1.5)
    ok = [p for p, occ in zip(plan["path"], verify["occupied"], strict=True) if not occ]
    bad = [p for p, occ in zip(plan["path"], verify["occupied"], strict=True) if occ]
    axes[1].plot(*ex.xy(ok), ".", color=ex.GREEN, ms=6, label="verify: waypoint on a free cell")
    axes[1].plot(*ex.xy(bad), "x", color=ex.RED, ms=5, mew=1.4,
                 label="verify: waypoint on an unseen cell")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=7, ncol=2)
    axes[1].set_title(f"block_hits: {hits['count']} cells blocked (value >= 1.0, +2 cells)\n"
                      f"plan_any: {plan['length']:.2f} m; verify: {unseen} of "
                      f"{len(plan['path'])} waypoints unseen", fontsize=8)
    axes[1].set_ylabel("")
    ex.savefig(fig, IMG / "graph_result.png")


if __name__ == "__main__":
    lidar = fig_grid_maps()
    anim_lidar()
    fig_distance_map(lidar)
    anim_kmeans()
    fig_shapes()
    fig_ndt()
    fig_sampling()
    fig_normal()
    fig_grid_edit()
    graph_example()
