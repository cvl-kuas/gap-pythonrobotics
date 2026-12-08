"""Iterative closest point scan matching ported from PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``SLAM/ICPMatching/icp_matching.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

The loop is upstream's: nearest-neighbour association, SVD motion estimate,
stop when the residual improves by less than ``eps``. Differences:

- Points are rows (``N×2`` / ``N×3``), not upstream's ``dim×N`` columns.
- Association uses a KD-tree instead of the dense ``N×M`` distance matrix.
- The residual is the sum of nearest-neighbour distances. Upstream sums the
  distances between points with the *same index*, which needs equally sized,
  identically ordered clouds; on such clouds both give the same transform.
- The SVD step rejects reflections (``det(R) = -1``), which upstream can
  return for planar or noisy 3D clouds.
- Per-iteration transforms are composed as ``H_step @ H`` (each step acts on
  the already-moved cloud). Upstream right-multiplies (``H @ H_step``), which
  returns a translation that does not align the clouds whenever more than
  one iteration rotates; its rotation is unaffected in 2D.
- A residual increase smaller than ``eps`` counts as converged (upstream
  reports "not converge" on float jitter around an exact fit).
- Rank-deficient clouds are reported as a clean failure instead of returning
  an arbitrary rotation.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def as_points(points, name: str) -> np.ndarray:
    """Read ``[[x, y(, z)], ...]`` as a finite ``N×2`` or ``N×3`` array."""
    try:
        pts = np.asarray(points, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a list of [x, y] or [x, y, z] points") from exc
    if pts.ndim != 2 or pts.shape[1] not in (2, 3) or len(pts) == 0:
        raise ValueError(f"{name} must be a non-empty N×2 or N×3 list of points, "
                         f"got shape {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{name} contains non-finite values")
    return pts


def svd_motion_estimation(previous: np.ndarray, current: np.ndarray):
    """Rigid ``R, t`` minimising ``sum |previous_i - (R current_i + t)|²``."""
    pm = previous.mean(axis=0)
    cm = current.mean(axis=0)
    w = (current - cm).T @ (previous - pm)
    u, _, vh = np.linalg.svd(w)
    rot = (u @ vh).T
    if np.linalg.det(rot) < 0:  # reflection: flip the weakest axis
        vh = vh.copy()
        vh[-1] *= -1.0
        rot = (u @ vh).T
    return rot, pm - rot @ cm


def _rank(points: np.ndarray) -> int:
    s = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    scale = max(float(np.abs(points).max()), 1.0)
    return int(np.sum(s > 1e-9 * scale))


def icp(previous_points, current_points, max_iter: int = 100, eps: float = 1e-4):
    """Align ``current_points`` onto ``previous_points``.

    Returns ``(H, error, iterations, converged, reason)`` where ``H`` is the
    homogeneous transform with ``previous ≈ R @ current + t``.
    """
    prev = as_points(previous_points, "previous_points")
    cur = as_points(current_points, "current_points")
    if prev.shape[1] != cur.shape[1]:
        raise ValueError("previous_points and current_points must have the same dimension")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if eps < 0:
        raise ValueError("eps must be >= 0")
    dim = prev.shape[1]
    tree = cKDTree(prev)
    h = np.eye(dim + 1)

    if min(_rank(prev), _rank(cur)) < dim - 1:
        what = "coincident" if dim == 2 else "collinear or coincident"
        error = float(tree.query(cur)[0].sum())
        return h, error, 0, False, f"degenerate input: points are {what}, rotation is undetermined"

    moved = cur
    pre_error = np.inf
    count = 0
    while True:
        count += 1
        dist, idx = tree.query(moved)
        error = float(dist.sum())
        d_error = pre_error - error
        if d_error < 0:  # got worse: keep the transform from before this step
            if -d_error <= eps:  # float jitter around an already converged fit
                converged, reason = True, "ok"
            else:
                converged, reason = False, ("residual increased; returning the last "
                                            "improving transform")
            break
        rot, trans = svd_motion_estimation(prev[idx], moved)
        moved = moved @ rot.T + trans
        step = np.eye(dim + 1)
        step[:dim, :dim] = rot
        step[:dim, dim] = trans
        # Each step acts on the already-moved cloud, so it composes on the left.
        h = step @ h
        pre_error = error
        if d_error <= eps:
            converged, reason = True, "ok"
            break
        if count >= max_iter:
            converged, reason = False, "max_iter reached before the residual change fell below eps"
            break

    final = cur @ h[:dim, :dim].T + h[:dim, dim]
    return h, float(tree.query(final)[0].sum()), count, converged, reason


def transform_points(points, rot=None, trans=None, transform=None) -> np.ndarray:
    """Apply ``R @ p + t`` (or a homogeneous ``transform``) to row points."""
    pts = as_points(points, "points")
    dim = pts.shape[1]
    if transform is not None:
        if rot is not None or trans is not None:
            raise ValueError("pass either transform or R/t, not both")
        h = np.asarray(transform, dtype=float)
        if h.shape != (dim + 1, dim + 1):
            raise ValueError(f"transform must be {dim + 1}×{dim + 1} for {dim}D points")
        rot, trans = h[:dim, :dim], h[:dim, dim]
    else:
        if rot is None and trans is None:
            raise ValueError("pass transform, or R and/or t")
        rot = np.eye(dim) if rot is None else np.asarray(rot, dtype=float)
        trans = np.zeros(dim) if trans is None else np.asarray(trans, dtype=float)
        if rot.shape != (dim, dim) or trans.shape != (dim,):
            raise ValueError(f"R must be {dim}×{dim} and t length {dim} for {dim}D points")
    return pts @ rot.T + trans
