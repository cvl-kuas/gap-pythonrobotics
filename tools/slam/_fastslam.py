"""FastSLAM 1.0 / 2.0 steps ported from PythonRobotics.

Sources (https://github.com/AtsushiSakai/PythonRobotics, MIT):

- ``SLAM/FastSLAM1/fast_slam1.py``
- ``SLAM/FastSLAM2/fast_slam2.py``

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Same pipeline as upstream (noisy unicycle prediction per particle, per
landmark 2×2 EKF with known data association, importance weighting,
low-variance resampling when the effective particle count drops below
``N / 1.5``; FastSLAM 2.0 additionally shifts each particle's pose to the
mean of the observation-aware proposal). Differences:

- Stateless: the particle set is passed in and returned; the maths is
  vectorised over particles.
- Randomness comes from ``numpy.random.default_rng(seed)``.
- An unseen landmark is ``None`` (NaN internally). Upstream marks it with
  ``|x| <= 0.01``, which re-initialises any landmark whose estimate comes
  close to the y axis; the landmark arrays also grow on demand instead of
  being pre-sized.
- Resampling copies particles. Upstream copies through a shallow list and
  array views, so resampled particles overwrite each other and share
  landmark arrays; FastSLAM 2.0's pose covariance is copied too.
- The pose estimate uses a circular mean for yaw (upstream averages the raw
  angles), and zero total weight falls back to uniform weights.
- As upstream, FastSLAM 2.0 moves the pose to the proposal *mean* (it does
  not draw from the proposal) and never inflates the per-particle pose
  covariance during prediction, so that covariance only shrinks: after a
  few steps the proposal stops moving the poses and 2.0 behaves like 1.0.
  ``proposal="motion"`` (not upstream) is the textbook proposal (Montemerlo
  et al. 2003): it restarts each step from the noise-free prediction and the
  motion covariance, weights each sighting with the full predictive
  covariance ``Hv Σ Hvᵀ + Hf Pf Hfᵀ + Q``, moves the pose to the proposal
  mean before the landmark update, and finally samples the pose from the
  proposal.
"""

from __future__ import annotations

import math

import numpy as np

from ._ekf import wrap


def _std(value, size, name):
    std = np.asarray(value, dtype=float).ravel()
    if std.shape != (size,) or np.any(std < 0) or not np.all(np.isfinite(std)):
        raise ValueError(f"{name} must be {size} non-negative numbers")
    return std


def _unpack(particles, n_landmarks_min):
    """JSON particle list → arrays ``(w, pose N×3, lm N×L×2, lm_cov N×L×2×2, pose_cov)``."""
    if not isinstance(particles, (list, tuple)) or len(particles) == 0:
        raise ValueError("particles must be a non-empty list (see slam.init_particles)")
    n = len(particles)
    try:
        n_lm = max([n_landmarks_min] + [len(p.get("landmarks") or []) for p in particles])
        w = np.array([p["w"] for p in particles], dtype=float)
        pose = np.array([[p["x"], p["y"], p["yaw"]] for p in particles], dtype=float)
        lm = np.full((n, n_lm, 2), np.nan)
        lm_cov = np.full((n, n_lm, 2, 2), np.nan)
        pose_cov = np.tile(np.eye(3), (n, 1, 1))
        for i, p in enumerate(particles):
            lms = p.get("landmarks") or []
            covs = p.get("landmark_covs") or []
            if len(covs) != len(lms):
                raise ValueError("landmark_covs must have one entry per landmark")
            for j, (xy, cov) in enumerate(zip(lms, covs, strict=True)):
                if (xy is None) != (cov is None):
                    raise ValueError("a landmark and its covariance must both be set or both null")
                if xy is not None:
                    lm[i, j] = xy
                    lm_cov[i, j] = cov
            if p.get("pose_cov") is not None:
                pose_cov[i] = p["pose_cov"]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("each particle must be {w, x, y, yaw, landmarks, landmark_covs}: "
                         f"{exc!r}") from exc
    except ValueError as exc:
        raise ValueError(f"malformed particle: {exc}") from exc
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(pose)) and np.all(w >= 0)):
        raise ValueError("particle weights and poses must be finite, weights >= 0")
    return w, pose, lm, lm_cov, pose_cov


def _pack(w, pose, lm, lm_cov, pose_cov):
    out = []
    for i in range(len(w)):
        seen = ~np.isnan(lm[i, :, 0])
        out.append({
            "w": float(w[i]), "x": float(pose[i, 0]), "y": float(pose[i, 1]),
            "yaw": float(pose[i, 2]),
            "landmarks": [lm[i, j].tolist() if seen[j] else None for j in range(lm.shape[1])],
            "landmark_covs": [lm_cov[i, j].tolist() if seen[j] else None
                              for j in range(lm.shape[1])],
            "pose_cov": pose_cov[i].tolist(),
        })
    return out


def init_particles(n_particles, pose):
    pose = np.asarray(pose, dtype=float).ravel()
    if pose.shape != (3,) or not np.all(np.isfinite(pose)):
        raise ValueError("pose must be [x, y, yaw]")
    if n_particles < 1:
        raise ValueError("n_particles must be >= 1")
    n = int(n_particles)
    return _pack(np.full(n, 1.0 / n), np.tile(pose, (n, 1)), np.zeros((n, 0, 2)),
                 np.zeros((n, 0, 2, 2)), np.tile(np.eye(3), (n, 1, 1)))


def _normalise(w):
    total = w.sum()
    if not np.isfinite(total) or total <= 0.0:
        return np.full(len(w), 1.0 / len(w))
    return w / total


def _jacobians(pose, xf, pf, q_obs):
    """Predicted observation and Jacobians for every particle (upstream ``compute_jacobians``)."""
    dx = xf[:, 0] - pose[:, 0]
    dy = xf[:, 1] - pose[:, 1]
    d2 = np.maximum(dx ** 2 + dy ** 2, 1e-12)
    d = np.sqrt(d2)
    zp = np.column_stack([d, wrap(np.arctan2(dy, dx) - pose[:, 2])])
    zero = np.zeros_like(d)
    hv = np.stack([np.stack([-dx / d, -dy / d, zero], axis=1),
                   np.stack([dy / d2, -dx / d2, zero - 1.0], axis=1)], axis=1)
    hf = np.stack([np.stack([dx / d, dy / d], axis=1),
                   np.stack([-dy / d2, dx / d2], axis=1)], axis=1)
    sf = hf @ pf @ hf.transpose(0, 2, 1) + q_obs
    return zp, hv, hf, sf


def _inv(mats):
    try:
        return np.linalg.inv(mats)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(mats)


def _gauss(dz, s):
    det = np.linalg.det(s)
    out = np.ones(len(det))  # singular innovation: leave the weight alone
    ok = det > 0
    maha = np.einsum("ni,nij,nj->n", dz, _inv(s), dz)
    out[ok] = np.exp(-0.5 * maha[ok]) / (2.0 * math.pi * np.sqrt(det[ok]))
    return out


def _textbook_update(zi, old, pose, pose_cov, xf, pf, w, q_obs):
    """FastSLAM 2.0 sighting update (Montemerlo et al. 2003), in place."""
    zp, hv, _, sf = _jacobians(pose[old], xf, pf, q_obs)
    dz = _innovation(zi, zp)
    sig = pose_cov[old]
    hv_t = hv.transpose(0, 2, 1)
    s_tot = sf + hv @ sig @ hv_t
    w[old] *= _gauss(dz, s_tot)
    # proposal mean and covariance without inverting the (rank-2) motion covariance
    k_v = sig @ hv_t @ _inv(s_tot)
    pose[old] += np.einsum("nij,nj->ni", k_v, dz)
    pose[old, 2] = wrap(pose[old, 2])
    pose_cov[old] = sig - k_v @ hv @ sig
    # landmark EKF update at the moved pose
    zp, _, hf, sf = _jacobians(pose[old], xf, pf, q_obs)
    dz = _innovation(zi, zp)
    s = (sf + sf.transpose(0, 2, 1)) * 0.5
    gain = pf @ hf.transpose(0, 2, 1) @ _inv(s)
    xf += np.einsum("nij,nj->ni", gain, dz)
    pf -= gain @ s @ gain.transpose(0, 2, 1)


PROPOSALS = ("upstream", "motion")


def _motion_cov(pose, dt, r_std):
    """Per-particle 3×3 pose covariance of one motion step from the control noise."""
    n = len(pose)
    j = np.zeros((n, 3, 2))
    j[:, 0, 0] = dt * np.cos(pose[:, 2])
    j[:, 1, 0] = dt * np.sin(pose[:, 2])
    j[:, 2, 1] = dt
    return j @ np.diag(r_std ** 2) @ j.transpose(0, 2, 1)


def _innovation(z, zp):
    dz = z[None, 0:2] - zp
    dz[:, 1] = wrap(dz[:, 1])
    return dz


def fastslam_step(particles, u, observations, dt, motion_noise_std, observation_noise_std,
                  resample_threshold, seed, version, proposal="upstream"):
    """One FastSLAM step. Returns ``(particles, pose, landmarks, n_eff, resampled)``.

    ``proposal`` (FastSLAM 2.0 only): ``"upstream"`` or ``"motion"`` (the
    textbook proposal, see the module notes).
    """
    if proposal not in PROPOSALS:
        raise ValueError(f"proposal_covariance must be one of {PROPOSALS}")
    u = np.asarray(u, dtype=float).ravel()
    if u.shape != (2,) or not np.all(np.isfinite(u)):
        raise ValueError("u must be [v, yaw_rate]")
    if dt <= 0:
        raise ValueError("dt must be > 0")
    if not 0.0 <= resample_threshold <= 1.0:
        raise ValueError("resample_threshold is a fraction of the particle count, in [0, 1]")
    r_std = _std(motion_noise_std, 2, "motion_noise_std")
    q_obs = np.diag(_std(observation_noise_std, 2, "observation_noise_std") ** 2)
    z = np.asarray(observations, dtype=float)
    if z.size == 0:
        z = np.zeros((0, 3))
    if z.ndim != 2 or z.shape[1] != 3 or not np.all(np.isfinite(z)):
        raise ValueError("observations must be [[range, bearing, landmark_id], ...]")
    ids = z[:, 2]
    if np.any(ids < 0) or np.any(ids != np.round(ids)):
        raise ValueError("landmark ids must be non-negative integers")
    if np.any(z[:, 0] <= 0):
        raise ValueError("observation ranges must be > 0")
    n_lm_min = int(ids.max()) + 1 if len(ids) else 0
    w, pose, lm, lm_cov, pose_cov = _unpack(particles, n_lm_min)
    n = len(w)
    rng = np.random.default_rng(seed)

    # Predict: every particle integrates its own noisy copy of the input.
    pose_prev = pose.copy()
    ud = u[None, :] + rng.standard_normal((n, 2)) * r_std
    pose[:, 0] += dt * np.cos(pose[:, 2]) * ud[:, 0]
    pose[:, 1] += dt * np.sin(pose[:, 2]) * ud[:, 0]
    pose[:, 2] = wrap(pose[:, 2] + dt * ud[:, 1])
    textbook = version == 2 and proposal == "motion"
    if textbook:
        # the proposal starts from the noise-free prediction and its motion covariance;
        # the pose is sampled from the final proposal after all sightings
        pose = pose_prev
        pose[:, 0] += dt * np.cos(pose[:, 2]) * u[0]
        pose[:, 1] += dt * np.sin(pose[:, 2]) * u[0]
        pose[:, 2] = wrap(pose[:, 2] + dt * u[1])
        pose_cov = _motion_cov(pose, dt, r_std)
        rng_s = np.random.default_rng(None if seed is None else [int(seed), 1])

    # Update with each observation.
    for zi in z:
        j = int(zi[2])
        new = np.isnan(lm[:, j, 0])
        if np.any(new):  # initialise from this particle's pose
            ang = wrap(pose[new, 2] + zi[1])
            dx, dy = zi[0] * np.cos(ang), zi[0] * np.sin(ang)
            lm[new, j, 0] = pose[new, 0] + dx
            lm[new, j, 1] = pose[new, 1] + dy
            d2 = dx ** 2 + dy ** 2
            d = np.sqrt(d2)
            gz = np.stack([np.stack([dx / d, dy / d], axis=1),
                           np.stack([-dy / d2, dx / d2], axis=1)], axis=1)
            gz_inv = np.linalg.inv(gz)
            lm_cov[new, j] = gz_inv @ q_obs @ gz_inv.transpose(0, 2, 1)
        old = ~new
        if not np.any(old):
            continue
        xf, pf = lm[old, j], lm_cov[old, j]
        if textbook:
            _textbook_update(zi, old, pose, pose_cov, xf, pf, w, q_obs)
            lm[old, j], lm_cov[old, j] = xf, pf
            continue
        zp, _, hf, sf = _jacobians(pose[old], xf, pf, q_obs)
        dz = _innovation(zi, zp)
        sf_inv = _inv(sf)
        maha = np.einsum("ni,nij,nj->n", dz, sf_inv, dz)
        det = np.linalg.det(sf)
        ok = det > 0
        weight = np.ones(len(det))  # singular innovation: leave the weight alone
        weight[ok] = np.exp(-0.5 * maha[ok]) / (2.0 * math.pi * np.sqrt(det[ok]))
        w[old] *= weight
        # Landmark EKF update (upstream's Cholesky form, written as a gain).
        s = (sf + sf.transpose(0, 2, 1)) * 0.5
        gain = pf @ hf.transpose(0, 2, 1) @ _inv(s)
        xf = xf + np.einsum("nij,nj->ni", gain, dz)
        pf = pf - gain @ s @ gain.transpose(0, 2, 1)
        lm[old, j], lm_cov[old, j] = xf, pf
        if version == 2:  # pull the pose towards the observation-aware proposal mean
            zp, hv, _, sf = _jacobians(pose[old], xf, pf, q_obs)
            sf_inv = _inv(sf)
            dz = _innovation(zi, zp)
            hv_t = hv.transpose(0, 2, 1)
            cov = _inv(hv_t @ sf_inv @ hv + _inv(pose_cov[old]))
            pose_cov[old] = cov
            pose[old] += np.einsum("nij,nj->ni", cov @ hv_t @ sf_inv, dz)
            pose[old, 2] = wrap(pose[old, 2])

    if textbook:
        vals, vecs = np.linalg.eigh((pose_cov + pose_cov.transpose(0, 2, 1)) * 0.5)
        root = vecs * np.sqrt(np.clip(vals, 0.0, None))[:, None, :]
        pose += np.einsum("nij,nj->ni", root, rng_s.standard_normal((n, 3)))
        pose[:, 2] = wrap(pose[:, 2])

    # Low-variance resampling when the effective particle count is low.
    w = _normalise(w)
    n_eff = 1.0 / float(w @ w)
    resampled = bool(n_eff < resample_threshold * n)
    if resampled:
        w_cum = np.cumsum(w)
        targets = np.arange(n) / n + rng.random(n) / n
        idx = np.minimum(np.searchsorted(w_cum, targets, side="left"), n - 1)
        pose, lm, lm_cov, pose_cov = pose[idx], lm[idx], lm_cov[idx], pose_cov[idx]
        w = np.full(n, 1.0 / n)

    est = [float(w @ pose[:, 0]), float(w @ pose[:, 1]),
           float(math.atan2(w @ np.sin(pose[:, 2]), w @ np.cos(pose[:, 2])))]
    landmarks = []
    for j in range(lm.shape[1]):
        seen = ~np.isnan(lm[:, j, 0])
        if not np.any(seen) or w[seen].sum() <= 0:
            landmarks.append(None)
        else:
            landmarks.append((w[seen] @ lm[seen, j] / w[seen].sum()).tolist())
    return _pack(w, pose, lm, lm_cov, pose_cov), est, landmarks, n_eff, resampled
