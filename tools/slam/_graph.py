"""Graph-based SLAM (pose graph from shared landmark sightings) ported from
PythonRobotics.

Source (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``SLAM/GraphBasedSLAM/graph_based_slam.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Same maths as upstream's ``graph_based_slam``: every pair of time steps that
saw the same landmark contributes an edge whose error is the disagreement
between the two implied landmark positions, and Gauss-Newton iterates on the
stacked poses with the first pose softly anchored (identity added to its
block of ``H``), stopping when ``dx·dx < tolerance``. Differences:

- ``anchor="fixed"`` (not upstream) keeps the first pose exactly in place
  by leaving its block out of the solve. Upstream's soft anchor (the
  default, ``"soft"``) is a unit prior against thousands of edges of
  information ``1/σ²``; the edges do not change when the whole graph is
  moved or turned, so that gauge is hardly held and the graph can turn
  about the first pose by tens of degrees.
- Poses are rows ``[x, y, yaw]`` (upstream: a ``3×T`` array); observations
  are rows whose first two columns are range and bearing and whose *last*
  column is the landmark id, so both ``[range, bearing, id]`` and upstream's
  ``[range, bearing, phi, id]`` rows work.
- The edge list is built once and the per-iteration error, information
  matrices and Jacobians are evaluated for all edges at once.
- The linear system is solved rather than inverted. A graph in which some
  pose is not linked to the first pose through shared landmarks (upstream
  inverts a singular matrix there and diverges) and a singular system are
  clean failures.
- The cost at every linearisation point and at the result is returned.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ._ekf import wrap


def _rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    rot = np.zeros((len(angle), 3, 3))
    rot[:, 0, 0], rot[:, 0, 1] = c, -s
    rot[:, 1, 0], rot[:, 1, 1] = s, c
    rot[:, 2, 2] = 1.0
    return rot


def _build_edges(observations, n_steps):
    """All ``(t1, t2, d1, angle1, d2, angle2)`` with ``t1 < t2`` seeing one landmark."""
    by_landmark = defaultdict(list)
    for t, obs in enumerate(observations):
        if obs is None:
            continue
        z = np.asarray(obs, dtype=float)
        if z.size == 0:
            continue
        if z.ndim != 2 or z.shape[1] < 3 or not np.all(np.isfinite(z)):
            raise ValueError(f"observations[{t}] must be [[range, bearing, landmark_id], ...]")
        for row in z:
            by_landmark[float(row[-1])].append((t, row[0], row[1]))
    edges = []
    for sightings in by_landmark.values():
        for a, (t1, d1, a1) in enumerate(sightings):
            for t2, d2, a2 in sightings[a + 1:]:
                if t1 != t2:
                    edges.append((t1, t2, d1, a1, d2, a2))
    if not edges:
        return None
    e = np.array(edges)
    return e[:, 0].astype(int), e[:, 1].astype(int), e[:, 2], e[:, 3], e[:, 4], e[:, 5]


def _linearise(x, edges, sigma):
    t1, t2, d1, a1, d2, a2 = edges
    ang1 = wrap(x[t1, 2] + a1)
    ang2 = wrap(x[t2, 2] + a2)
    err = np.zeros((len(t1), 3))
    err[:, 0] = x[t2, 0] - x[t1, 0] - d1 * np.cos(ang1) + d2 * np.cos(ang2)
    err[:, 1] = x[t2, 1] - x[t1, 1] - d1 * np.sin(ang1) + d2 * np.sin(ang2)
    r1, r2 = _rot_z(ang1), _rot_z(ang2)
    omega = np.linalg.inv(r1 @ sigma @ r1.transpose(0, 2, 1) + r2 @ sigma @ r2.transpose(0, 2, 1))
    cost = float(np.einsum("ni,nij,nj->", err, omega, err))
    return err, omega, cost


ANCHORS = ("soft", "fixed")


def graph_slam(poses, observations, max_iter, sigma_x, sigma_y, sigma_yaw, tolerance,
               anchor="soft"):
    """Returns ``(poses T×3, iterations, cost_history, final_cost, n_edges, converged, reason)``."""
    if anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {ANCHORS}")
    x = np.array(poses, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) == 0 or not np.all(np.isfinite(x)):
        raise ValueError("poses must be a non-empty list of finite [x, y, yaw]")
    if not isinstance(observations, (list, tuple)) or len(observations) != len(x):
        raise ValueError("observations must hold one entry (a list of rows, [] or null) per pose")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if min(sigma_x, sigma_y, sigma_yaw) <= 0 or tolerance < 0:
        raise ValueError("sigma_x, sigma_y, sigma_yaw must be > 0 and tolerance >= 0")
    nt = len(x)
    edges = _build_edges(observations, nt)
    if edges is None:
        return x, 0, [], 0.0, 0, False, "no edges: no landmark is seen from two different poses"
    t1, t2, d1, a1, d2, a2 = edges
    n_parts, label = connected_components(
        coo_matrix((np.ones(len(t1)), (t1, t2)), shape=(nt, nt)), directed=False)
    if n_parts > 1:
        loose = int(np.flatnonzero(label != label[0])[0])
        return (x, 0, [], _linearise(x, edges, np.diag([sigma_x, sigma_y, sigma_yaw]) ** 2)[2],
                len(t1), False,
                f"disconnected graph: pose {loose} shares no landmark chain with the first "
                "(anchor) pose")
    sigma = np.diag([sigma_x ** 2, sigma_y ** 2, sigma_yaw ** 2])
    n_edges = len(t1)
    costs = []
    converged, reason = False, "max_iter reached before the update fell below tolerance"
    iterations = 0
    for _ in range(max_iter):
        err, omega, cost = _linearise(x, edges, sigma)
        costs.append(cost)
        s1, c1 = np.sin(x[t1, 2] + a1), np.cos(x[t1, 2] + a1)
        s2, c2 = np.sin(x[t2, 2] + a2), np.cos(x[t2, 2] + a2)
        ja = np.zeros((n_edges, 3, 3))
        ja[:, 0, 0] = ja[:, 1, 1] = -1.0
        ja[:, 0, 2], ja[:, 1, 2] = d1 * s1, -d1 * c1
        jb = np.zeros((n_edges, 3, 3))
        jb[:, 0, 0] = jb[:, 1, 1] = 1.0
        jb[:, 0, 2], jb[:, 1, 2] = -d2 * s2, d2 * c2
        ja_t, jb_t = ja.transpose(0, 2, 1), jb.transpose(0, 2, 1)
        h4 = np.zeros((nt, nt, 3, 3))
        np.add.at(h4, (t1, t1), ja_t @ omega @ ja)
        np.add.at(h4, (t1, t2), ja_t @ omega @ jb)
        np.add.at(h4, (t2, t1), jb_t @ omega @ ja)
        np.add.at(h4, (t2, t2), jb_t @ omega @ jb)
        b2 = np.zeros((nt, 3))
        np.add.at(b2, t1, np.einsum("nij,nj->ni", ja_t @ omega, err))
        np.add.at(b2, t2, np.einsum("nij,nj->ni", jb_t @ omega, err))
        h = h4.transpose(0, 2, 1, 3).reshape(3 * nt, 3 * nt)
        try:
            if anchor == "soft":
                h[0:3, 0:3] += np.eye(3)  # upstream's soft anchor on the first pose
                dx = -np.linalg.solve(h, b2.ravel())
            else:  # the first pose is held: solve for the others only
                dx = np.zeros(3 * nt)
                if nt > 1:
                    dx[3:] = -np.linalg.solve(h[3:, 3:], b2.ravel()[3:])
        except np.linalg.LinAlgError:
            dx = None
        if dx is None or not np.all(np.isfinite(dx)):
            reason = "singular system: the sightings do not constrain every pose"
            break
        x = x + dx.reshape(nt, 3)
        iterations += 1
        if float(dx @ dx) < tolerance:
            converged, reason = True, "ok"
            break
    final_cost = _linearise(x, edges, sigma)[2]
    return x, iterations, costs, final_cost, n_edges, converged, reason
