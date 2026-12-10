"""slam tool bundle — scan matching and landmark SLAM from PythonRobotics.

Thin typed ``@tool`` wrappers; the algorithms live in ``_icp.py``,
``_ekf.py``, ``_fastslam.py`` and ``_graph.py``. Every tool is stateless: the
map / belief goes in and comes back out. Pure numpy/scipy, CPU only.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from gap_core.tools import tool

from . import _ekf, _graph, _icp
from . import _fastslam as _fs

_TAGS = ("slam", "estimation", "cpu")

# Upstream noise defaults (standard deviations).
_DEG = float(np.pi / 180.0)
_EKF_MOTION_STD = [0.5, 0.5, 30.0 * _DEG]
_EKF_OBSERVATION_STD = [0.5, 0.5]
_FAST_MOTION_STD = [1.0, 20.0 * _DEG]
_FAST_OBSERVATION_STD = [3.0, 10.0 * _DEG]


class IcpResult(TypedDict):
    R: list[list[float]]  # rotation matrix (2×2 or 3×3): previous ≈ R @ current + t
    t: list[float]  # translation [m], length 2 or 3
    transform: list[list[float]]  # homogeneous (dim+1)×(dim+1) matrix [[R, t], [0, 1]]
    error: float  # sum of nearest-neighbour distances [m] after applying the transform
    iterations: int  # ICP iterations run
    converged: bool  # True iff the residual change fell below eps
    reason: str  # "ok", or why the match did not converge


class TransformedPoints(TypedDict):
    points: list[list[float]]  # [[x, y(, z)], ...] after R @ p + t


class EkfSlamState(TypedDict):
    x: list[float]  # state [x, y, yaw, lm1_x, lm1_y, ...] ([m], [rad]); feed back next step
    P: list[list[float]]  # state covariance, (3+2n)×(3+2n); feed back next step
    pose: list[float]  # robot [x, y, yaw], yaw in [-pi, pi)
    landmarks: list[list[float]]  # [[x, y], ...] landmark estimates [m], in state order
    n_landmarks: int  # number of landmarks in the state
    associations: list[int]  # landmark index each observation was matched to (or created as)


class Particle(TypedDict):
    w: float  # importance weight (normalised on output)
    x: float  # [m]
    y: float  # [m]
    yaw: float  # [rad], in [-pi, pi)
    landmarks: list[list[float] | None]  # per landmark id: [x, y] [m], or null if not seen yet
    landmark_covs: list[list[list[float]] | None]  # per landmark id: 2×2 covariance, or null
    pose_cov: list[list[float]]  # 3×3 pose proposal covariance (only used by fastslam2_step)


class ParticleSet(TypedDict):
    particles: list[Particle]  # N particles with uniform weights and no landmarks


class FastSlamState(TypedDict):
    particles: list[Particle]  # updated particle set; feed back next step
    pose: list[float]  # weighted-mean robot pose [x, y, yaw]
    landmarks: list[list[float] | None]  # weighted-mean [x, y] per landmark id, null if unseen
    n_eff: float  # effective particle count before resampling
    resampled: bool  # True iff low-variance resampling ran this step


class GraphSlamResult(TypedDict):
    poses: list[list[float]]  # optimised [[x, y, yaw], ...], one per input pose
    iterations: int  # Gauss-Newton updates applied
    cost_history: list[float]  # sum of eᵀΩe over edges at each linearisation point
    final_cost: float  # the same cost at the returned poses
    n_edges: int  # pose pairs × shared landmarks used as constraints
    converged: bool  # True iff the squared update norm fell below tolerance
    reason: str  # "ok", or why the optimisation stopped early


@tool(name="slam.icp_matching",
      summary="Rigid 2D/3D alignment of two point clouds with point-to-point ICP (SVD).",
      tags=_TAGS)
def icp_matching(
    previous_points: list[list[float]],
    current_points: list[list[float]],
    max_iter: int = 100,
    eps: float = 0.0001,
) -> IcpResult:
    """Iterative closest point scan matching.

    The returned transform maps the **current** frame onto the **previous**
    one: ``previous ≈ R @ current + t``. For two scans of a static scene
    that is the pose of the current sensor frame in the previous frame.

    Args:
        previous_points: ``[[x, y], ...]`` or ``[[x, y, z], ...]`` reference
            cloud [m].
        current_points: Cloud to align, same dimension [m]; the number of
            points may differ.
        max_iter: Maximum ICP iterations.
        eps: Stop when the summed nearest-neighbour distance [m] improves by
            no more than this between iterations.

    ``converged`` is False (with the best transform so far and a ``reason``)
    when ``max_iter`` is hit, the residual grows, or the clouds are
    degenerate (coincident, or collinear in 3D).
    """
    h, error, iterations, converged, reason = _icp.icp(
        previous_points, current_points, max_iter=max_iter, eps=eps)
    dim = h.shape[0] - 1
    return {"R": h[:dim, :dim].tolist(), "t": h[:dim, dim].tolist(), "transform": h.tolist(),
            "error": error, "iterations": iterations, "converged": converged, "reason": reason}


@tool(name="slam.transform_points",
      summary="Apply a rigid transform (R/t or homogeneous matrix) to 2D/3D points.",
      tags=_TAGS)
def transform_points(
    points: list[list[float]],
    R: list[list[float]] | None = None,  # noqa: N803 - matches the icp_matching output key
    t: list[float] | None = None,
    transform: list[list[float]] | None = None,
) -> TransformedPoints:
    """Compute ``R @ p + t`` for every point, e.g. to apply an ICP result.

    Args:
        points: ``[[x, y], ...]`` or ``[[x, y, z], ...]`` [m].
        R: Rotation matrix (2×2 or 3×3); identity when omitted.
        t: Translation [m]; zero when omitted.
        transform: Homogeneous (dim+1)×(dim+1) matrix, instead of ``R``/``t``.
    """
    return {"points": _icp.transform_points(points, R, t, transform).tolist()}


@tool(name="slam.ekf_slam_step",
      summary="One EKF-SLAM predict/update step with Mahalanobis landmark association.",
      tags=_TAGS)
def ekf_slam_step(
    x: list[float],
    P: list[list[float]],  # noqa: N803 - conventional name of the covariance
    u: list[float],
    observations: list[list[float]],
    dt: float = 0.1,
    motion_noise_std: list[float] = _EKF_MOTION_STD,
    observation_noise_std: list[float] = _EKF_OBSERVATION_STD,
    mahalanobis_gate: float = 2.0,
    new_landmark_variance: float = 1.0,
    covariance_prediction: str = "textbook",
) -> EkfSlamState:
    """EKF SLAM with unknown data association, one time step.

    Start with ``x=[x, y, yaw]`` and a 3×3 ``P``; feed the returned ``x`` and
    ``P`` into the next call. The state grows by two entries per landmark.

    Args:
        x: State ``[x, y, yaw, lm1_x, lm1_y, ...]`` ([m], [rad]).
        P: Covariance of ``x``, square, same size.
        u: Control ``[v, yaw_rate]`` ([m/s], [rad/s]) applied for ``dt``.
        observations: ``[[range, bearing], ...]`` ([m], [rad], bearing
            relative to the robot heading) taken *after* the motion; extra
            columns (e.g. a landmark id) are ignored. ``[]`` predicts only.
        dt: Time step [s].
        motion_noise_std: Process noise std ``[x, y, yaw]`` ([m], [m], [rad])
            added per step.
        observation_noise_std: Measurement noise std ``[range, bearing]``
            ([m], [rad]).
        mahalanobis_gate: Squared Mahalanobis distance below which an
            observation is matched to the nearest existing landmark;
            otherwise it starts a new landmark.
        new_landmark_variance: Initial variance [m²] of a new landmark.
        covariance_prediction: ``"textbook"`` (default) predicts the
            covariance as ``G P Gᵀ + Q``; ``"upstream"`` uses PythonRobotics'
            ``Gᵀ P G + Q`` and reproduces its numbers exactly.
    """
    xs, p, assoc = _ekf.ekf_slam_step(
        x, P, u, observations, dt, motion_noise_std, observation_noise_std,
        mahalanobis_gate, new_landmark_variance, covariance_prediction)
    landmarks = xs[3:].reshape(-1, 2)
    return {"x": xs.tolist(), "P": p.tolist(), "pose": xs[:3].tolist(),
            "landmarks": landmarks.tolist(), "n_landmarks": len(landmarks),
            "associations": [int(a) for a in assoc]}


@tool(name="slam.init_particles",
      summary="Create the initial FastSLAM particle set at a known start pose.",
      tags=_TAGS)
def init_particles(
    n_particles: int = 100,
    pose: list[float] = [0.0, 0.0, 0.0],  # noqa: B006 - read-only default
) -> ParticleSet:
    """Uniformly weighted particles with empty maps.

    Args:
        n_particles: Number of particles.
        pose: Start pose ``[x, y, yaw]`` ([m], [rad]) shared by all particles.
    """
    return {"particles": _fs.init_particles(n_particles, pose)}


def _fastslam_step(version, particles, u, observations, dt, motion_noise_std,
              observation_noise_std, resample_threshold, seed,
              proposal="upstream") -> FastSlamState:
    out, pose, landmarks, n_eff, resampled = _fs.fastslam_step(
        particles, u, observations, dt, motion_noise_std, observation_noise_std,
        resample_threshold, seed, version, proposal)
    return {"particles": out, "pose": pose, "landmarks": landmarks,
            "n_eff": float(n_eff), "resampled": resampled}



@tool(name="slam.fastslam1_step",
      summary="One FastSLAM 1.0 step: particle filter over poses, EKF per landmark, known ids.",
      tags=_TAGS)
def fastslam1_step(
    particles: list[Particle],
    u: list[float],
    observations: list[list[float]],
    dt: float = 0.1,
    motion_noise_std: list[float] = _FAST_MOTION_STD,
    observation_noise_std: list[float] = _FAST_OBSERVATION_STD,
    resample_threshold: float = 1.0 / 1.5,
    seed: int | None = None,
) -> FastSlamState:
    """FastSLAM 1.0 (Rao-Blackwellised particle filter), one time step.

    Args:
        particles: Particle set from ``slam.init_particles`` or the previous
            step's ``particles``.
        u: Control ``[v, yaw_rate]`` ([m/s], [rad/s]) applied for ``dt``.
        observations: ``[[range, bearing, landmark_id], ...]`` ([m], [rad]
            relative to the heading, integer id >= 0) taken after the motion.
            Ids index the ``landmarks`` lists. ``[]`` predicts only.
        dt: Time step [s].
        motion_noise_std: Std ``[v, yaw_rate]`` ([m/s], [rad/s]) of the noise
            each particle adds to ``u``.
        observation_noise_std: Measurement noise std ``[range, bearing]``
            ([m], [rad]).
        resample_threshold: Resample when the effective particle count drops
            below this fraction of the particle count.
        seed: Seed for the motion noise and resampling. Use a different seed
            every step (e.g. ``base_seed + k``); ``None`` is non-reproducible.
    """
    return _fastslam_step(1, particles, u, observations, dt, motion_noise_std,
                     observation_noise_std, resample_threshold, seed)


@tool(name="slam.fastslam2_step",
      summary="One FastSLAM 2.0 step: FastSLAM 1.0 plus an observation-aware pose proposal.",
      tags=_TAGS)
def fastslam2_step(
    particles: list[Particle],
    u: list[float],
    observations: list[list[float]],
    dt: float = 0.1,
    motion_noise_std: list[float] = _FAST_MOTION_STD,
    observation_noise_std: list[float] = _FAST_OBSERVATION_STD,
    resample_threshold: float = 1.0 / 1.5,
    seed: int | None = None,
    proposal_covariance: str = "upstream",
) -> FastSlamState:
    """FastSLAM 2.0, one time step; arguments as for ``slam.fastslam1_step``.

    After each landmark update the particle pose moves to the mean of the
    proposal that also accounts for the observation, and the particle's
    ``pose_cov`` shrinks accordingly.

    Args:
        proposal_covariance: ``"upstream"`` (PythonRobotics): ``pose_cov`` is
            carried from step to step and only ever shrinks, so after a few
            steps the proposal stops moving the poses and 2.0 behaves like
            1.0. ``"motion"``: textbook FastSLAM 2.0; the proposal restarts
            each step from the motion noise and the pose is drawn from it.
    """
    return _fastslam_step(2, particles, u, observations, dt, motion_noise_std,
                     observation_noise_std, resample_threshold, seed, proposal_covariance)


@tool(name="slam.graph_slam",
      summary="Batch pose-graph SLAM: refine dead-reckoning poses from shared landmark sightings.",
      tags=_TAGS)
def graph_slam(
    poses: list[list[float]],
    observations: list[list[list[float]] | None],
    max_iter: int = 20,
    sigma_x: float = 0.1,
    sigma_y: float = 0.1,
    sigma_yaw: float = _DEG,
    tolerance: float = 1.0e-5,
    anchor: str = "fixed",
) -> GraphSlamResult:
    """Graph-based SLAM by Gauss-Newton over the whole trajectory.

    Args:
        poses: Dead-reckoning trajectory ``[[x, y, yaw], ...]`` ([m], [rad]);
            the initial guess. The first pose is the anchor.
        observations: One entry per pose: ``[[range, bearing, landmark_id],
            ...]`` ([m], [rad] relative to the heading), or ``[]`` / null
            when nothing was seen. Only the first two and the last column are
            read, so upstream's ``[range, bearing, phi, id]`` rows also work.
        max_iter: Maximum Gauss-Newton iterations.
        sigma_x: Std [m] of a landmark sighting along the line of sight.
        sigma_y: Std [m] of a landmark sighting across the line of sight.
        sigma_yaw: Std [rad] of the third (unused) sighting component; only
            its relative size matters. Default 1 degree.
        tolerance: Stop when the squared norm of the update is below this.
        anchor: ``"fixed"`` (default): the first pose is held exactly.
            ``"soft"`` (upstream): a unit prior on the first pose, which
            barely holds the graph against its many edges, so the whole
            trajectory can turn about the first pose; use it only to
            reproduce upstream's numbers.
    """
    x, iterations, costs, final_cost, n_edges, converged, reason = _graph.graph_slam(
        poses, observations, max_iter, sigma_x, sigma_y, sigma_yaw, tolerance, anchor)
    return {"poses": x.tolist(), "iterations": iterations, "cost_history": costs,
            "final_cost": final_cost, "n_edges": n_edges, "converged": converged,
            "reason": reason}
