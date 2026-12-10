"""Unit tests for the slam tool bundle (CPU-only)."""

import math

import numpy as np
import pytest

ALL_TOOLS = [
    "slam.icp_matching",
    "slam.transform_points",
    "slam.ekf_slam_step",
    "slam.init_particles",
    "slam.fastslam1_step",
    "slam.fastslam2_step",
    "slam.graph_slam",
]
FASTSLAM_TOOLS = ["slam.fastslam1_step", "slam.fastslam2_step"]

# --- Reference values measured by running PythonRobotics itself -------------
# (SLAM/ICPMatching/icp_matching.py, SLAM/EKFSLAM/ekf_slam.py and
# SLAM/GraphBasedSLAM/graph_based_slam.py, show_animation = False) on exactly
# the inputs the helpers below build.

#: icp_matching(_cloud_2d(), cloud moved by yaw 0.02, t (0.05, -0.03)) -> R, T; 3 iterations.
UPSTREAM_ICP_2D_SMALL_R = [[0.9998000066665771, -0.019998666693333084],
                           [0.019998666693333066, 0.999800006666577]]
UPSTREAM_ICP_2D_SMALL_T = [0.05000000000000092, -0.029999999999998455]
#: Same for _cloud_3d() moved by zyx (0.02, -0.01, 0.015), t (0.03, -0.02, 0.04); 3 iterations.
UPSTREAM_ICP_3D_SMALL_R = [
    [0.9997500170828254, -0.020146378763308943, -0.00969673994771563],
    [0.019997666768331132, 0.9996845316372459, -0.015196398554957458],
    [0.00999983333416667, 0.014998687540702315, 0.9998375081508719]]
UPSTREAM_ICP_3D_SMALL_T = [0.03000000000000017, -0.019999999999998238, 0.040000000000000445]
#: _cloud_2d() moved by yaw 0.2, t (0.5, -0.3): upstream needs 5 iterations and
#: returns the right rotation but a translation 0.036 m off the true (0.5, -0.3),
#: because it composes the per-iteration transforms in the wrong order.
UPSTREAM_ICP_2D_BIG_R = [[0.9800665778412407, -0.19866933079506113],
                         [0.19866933079506108, 0.9800665778412414]]
UPSTREAM_ICP_2D_BIG_T = [0.5359314714115612, -0.2860747670583536]
UPSTREAM_ICP_2D_BIG_ITERATIONS = 5

#: ekf_slam() state after step 1 and step 2 of _ekf_inputs() (DT = 0.1, x0 = 0, P0 = I).
UPSTREAM_EKF_X1 = [0.1000000000000001, -2.8967647212908396e-16, 0.010000000000000231,
                   8.827445076457513, 4.881772468829075, 10.65767973478354,
                   -10.655299086264117, -2.8765319646870653, 6.335633943276407]
UPSTREAM_EKF_P1_TRACE = 5.505010450324562
UPSTREAM_EKF_X2 = [0.16110757158284816, 0.06031598663655367, 0.009502628523968326,
                   8.84689167397037, 4.880509838997076, 10.647130757282222,
                   -10.645536664392408, -2.8803216062965995, 6.308223471974416,
                   -9.383938084350726, -7.212379760206127]
UPSTREAM_EKF_P2_DIAG = [0.44355627087671834, 0.4694450808289374, 0.07190241532654561,
                        0.531362025863493, 0.8271815673914792, 0.7269734202744115,
                        0.7141786085246478, 0.814834182626448, 0.5251743494760512,
                        0.6598756407110719, 0.7875044644790604]
UPSTREAM_EKF_P2_SUM = 10.77943351620631

#: graph_based_slam() on _graph_scenario(): 950 edges, converged in 4 iterations.
UPSTREAM_GRAPH_COSTS = [42611.37698826618, 710.0587516024616, 700.6088730028782,
                        700.6088610089078]
UPSTREAM_GRAPH_POSE_10 = [10.751579297524723, 13.060260115262459, 1.9820689465021495]
UPSTREAM_GRAPH_POSE_LAST = [-3.942893729581991, 18.59979948071697, 3.778514915091175]
UPSTREAM_GRAPH_SUM_ABS = 383.1944094274201

LANDMARKS = [[10.0, -2.0], [15.0, 10.0], [3.0, 15.0], [-5.0, 20.0], [-5.0, 5.0]]


def _rot2(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _rot3(yaw, pitch, roll):
    cz, sz, cy, sy = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    cx, sx = math.cos(roll), math.sin(roll)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return rz @ ry @ rx


def _cloud_2d():
    i = np.arange(30)
    return np.column_stack([5 * np.cos(0.4 * i) + 0.1 * i, 3 * np.sin(0.7 * i) + 0.005 * i * i])


def _cloud_3d():
    i = np.arange(40)
    return np.column_stack([4 * np.cos(0.5 * i), 3 * np.sin(0.3 * i) + 0.1 * i,
                            2 * np.cos(0.9 * i + 1.0)])


def _moved(prev, rot, trans):
    """The cloud ``cur`` with ``prev = rot @ cur + trans``."""
    return (prev - np.asarray(trans)) @ rot


def _icp(tool_registry, prev, cur, **kwargs):
    return tool_registry.invoke("slam.icp_matching", None, previous_points=prev.tolist(),
                                current_points=cur.tolist(), **kwargs)


def _ekf_inputs():
    u = [1.0, 0.1]
    z1 = [[10.0, 0.5], [15.0, -0.8], [7.0, 2.0]]
    z2 = [[9.95, 0.47], [6.9, 2.05], [12.0, -2.5]]
    return u, z1, z2


def _graph_scenario():
    """20 poses on an arc (DT = 2 s), biased odometry, perturbed sightings."""
    dt = 2.0
    xt, xd = np.zeros(3), np.zeros(3)
    truth, dead_reckoning, observations = [], [], []
    for k in range(20):
        if k:
            xt = xt + dt * np.array([math.cos(xt[2]), math.sin(xt[2]), 0.1])
            v, w = 1.0 + 0.1 * math.sin(1.3 * k), 0.1 + 0.02 * math.cos(0.7 * k)
            xd = xd + dt * np.array([math.cos(xd[2]) * v, math.sin(xd[2]) * v, w])
        zs = []
        for i, (lx, ly) in enumerate(LANDMARKS):
            d = math.hypot(lx - xt[0], ly - xt[1])
            if d <= 30.0:
                ang = math.atan2(ly - xt[1], lx - xt[0]) - xt[2]
                zs.append([d + 0.05 * math.sin(k + i), ang + 0.01 * math.cos(2 * k + i), float(i)])
        truth.append(xt.tolist())
        dead_reckoning.append(xd.tolist())
        observations.append(zs)
    return np.array(truth), dead_reckoning, observations


def _position_rmse(poses, truth):
    return float(np.sqrt(np.mean(np.sum((np.asarray(poses)[:, :2] - truth[:, :2]) ** 2, axis=1))))


def _fastslam_sim(n_steps, dt, seed):
    """Noisy odometry and landmark sightings along an arc: (truth, dead reckoning, u, z)."""
    rng = np.random.default_rng(seed)
    landmarks = LANDMARKS + [[15.0, 15.0], [10.0, 20.0], [-10.0, 15.0]]
    xt, xd = np.zeros(3), np.zeros(3)
    steps = []
    for _ in range(n_steps):
        xt = xt + dt * np.array([math.cos(xt[2]), math.sin(xt[2]), 0.1])
        z = []
        for i, (lx, ly) in enumerate(landmarks):
            d = math.hypot(lx - xt[0], ly - xt[1])
            if d <= 20.0:
                bearing = math.atan2(ly - xt[1], lx - xt[0]) - xt[2]
                z.append([d + rng.normal(0, 0.3), bearing + rng.normal(0, math.radians(2.0)), i])
        ud = [1.0 + rng.normal(0, 0.5), 0.1 + rng.normal(0, math.radians(10.0)) + 0.01]
        xd = xd + dt * np.array([math.cos(xd[2]) * ud[0], math.sin(xd[2]) * ud[0], ud[1]])
        steps.append((xt.copy(), xd.copy(), ud, z))
    return landmarks, steps


# --- registration ------------------------------------------------------------

@pytest.mark.parametrize("name", ALL_TOOLS)
def test_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert desc.schema.inputs and desc.schema.outputs
    assert {"slam", "estimation", "cpu"} <= set(desc.tags)


def test_schemas_expose_state_in_and_out(tool_registry):
    icp = tool_registry.get("slam.icp_matching").schema
    assert {"previous_points", "current_points", "max_iter", "eps"} <= set(icp.inputs)
    assert {"R", "t", "transform", "error", "iterations", "converged", "reason"} <= set(icp.outputs)
    ekf = tool_registry.get("slam.ekf_slam_step").schema
    assert {"x", "P", "u", "observations", "dt"} <= set(ekf.inputs)
    assert {"x", "P", "pose", "landmarks", "n_landmarks"} <= set(ekf.outputs)
    for name in FASTSLAM_TOOLS:
        schema = tool_registry.get(name).schema
        assert {"particles", "u", "observations", "dt", "seed"} <= set(schema.inputs)
        assert {"particles", "pose", "resampled"} <= set(schema.outputs)
    graph = tool_registry.get("slam.graph_slam").schema
    assert {"poses", "observations", "max_iter"} <= set(graph.inputs)
    assert {"poses", "iterations", "cost_history", "final_cost", "converged",
            "reason"} <= set(graph.outputs)


# --- ICP ---------------------------------------------------------------------

@pytest.mark.parametrize("cloud, rot, trans, ref_r, ref_t", [
    (_cloud_2d(), _rot2(0.02), [0.05, -0.03], UPSTREAM_ICP_2D_SMALL_R, UPSTREAM_ICP_2D_SMALL_T),
    (_cloud_3d(), _rot3(0.02, -0.01, 0.015), [0.03, -0.02, 0.04],
     UPSTREAM_ICP_3D_SMALL_R, UPSTREAM_ICP_3D_SMALL_T),
])
def test_icp_matches_upstream(tool_registry, cloud, rot, trans, ref_r, ref_t):
    out = _icp(tool_registry, cloud, _moved(cloud, rot, trans))
    assert out["converged"] and out["reason"] == "ok" and out["iterations"] == 3
    assert np.allclose(out["R"], ref_r, atol=1e-12)
    assert np.allclose(out["t"], ref_t, atol=1e-12)


def test_icp_rotation_matches_upstream_but_translation_is_composed_correctly(tool_registry):
    out = _icp(tool_registry, _cloud_2d(), _moved(_cloud_2d(), _rot2(0.2), [0.5, -0.3]))
    assert out["converged"] and out["iterations"] == UPSTREAM_ICP_2D_BIG_ITERATIONS
    assert np.allclose(out["R"], UPSTREAM_ICP_2D_BIG_R, atol=1e-12)
    # Documented deviation: upstream's T is 0.036 m off here, the port's is exact.
    assert np.abs(np.subtract(UPSTREAM_ICP_2D_BIG_T, [0.5, -0.3])).max() > 0.03
    assert np.allclose(out["t"], [0.5, -0.3], atol=1e-9)


@pytest.mark.parametrize("cloud, rot, trans", [
    (_cloud_2d(), _rot2(0.2), [0.5, -0.3]),
    (_cloud_3d(), _rot3(0.15, -0.1, 0.05), [0.3, -0.2, 0.4]),
])
def test_icp_recovers_known_rigid_transform(tool_registry, cloud, rot, trans):
    dim = cloud.shape[1]
    cur = _moved(cloud, rot, trans)[::-1]  # point order must not matter
    out = _icp(tool_registry, cloud, cur)
    assert out["converged"] and out["reason"] == "ok"
    r = np.array(out["R"])
    assert np.allclose(r, rot, atol=1e-9) and np.allclose(out["t"], trans, atol=1e-9)
    assert np.allclose(r @ r.T, np.eye(dim), atol=1e-12) and np.linalg.det(r) > 0
    h = np.array(out["transform"])
    assert h.shape == (dim + 1, dim + 1)
    assert np.allclose(h[:dim, :dim], r) and np.allclose(h[:dim, dim], out["t"])
    assert np.allclose(h[dim], [0.0] * dim + [1.0])
    assert out["error"] < 1e-9
    # The transform maps current onto previous, via either argument form.
    for kwargs in ({"transform": out["transform"]}, {"R": out["R"], "t": out["t"]}):
        moved = tool_registry.invoke("slam.transform_points", None, points=cur.tolist(), **kwargs)
        assert np.allclose(moved["points"], cloud[::-1], atol=1e-9)


def test_icp_handles_clouds_of_different_size(tool_registry):
    cloud = _cloud_2d()
    out = _icp(tool_registry, cloud, _moved(cloud, _rot2(0.05), [0.1, 0.05])[:20])
    assert out["converged"]
    assert np.allclose(out["R"], _rot2(0.05), atol=1e-9)
    assert np.allclose(out["t"], [0.1, 0.05], atol=1e-9)


def test_icp_iteration_limit_is_clean_exit(tool_registry):
    out = _icp(tool_registry, _cloud_2d(), _moved(_cloud_2d(), _rot2(0.2), [0.5, -0.3]),
               max_iter=2)
    assert out["converged"] is False and out["iterations"] == 2
    assert "max_iter" in out["reason"]
    r = np.array(out["R"])  # still a valid, partially aligned rigid transform
    assert np.allclose(r @ r.T, np.eye(2), atol=1e-12)
    assert 0.0 < out["error"]


@pytest.mark.parametrize("points", [
    [[1.0, 2.0]] * 5,  # coincident in 2D
    [[float(i), 2.0 * i, -1.0 * i] for i in range(6)],  # collinear in 3D
])
def test_icp_degenerate_input_is_clean_exit(tool_registry, points):
    dim = len(points[0])
    out = tool_registry.invoke("slam.icp_matching", None, previous_points=points,
                               current_points=points)
    assert out["converged"] is False and out["iterations"] == 0
    assert "degenerate" in out["reason"]
    assert np.allclose(out["transform"], np.eye(dim + 1))


def test_icp_and_transform_reject_malformed_input(tool_registry):
    pts = _cloud_2d().tolist()
    bad = [
        dict(previous_points=pts, current_points=_cloud_3d().tolist()),  # 2D vs 3D
        dict(previous_points=pts, current_points=[]),
        dict(previous_points=[1.0, 2.0, 3.0], current_points=pts),
        dict(previous_points=[[1.0, 2.0, 3.0, 4.0]], current_points=pts),
        dict(previous_points=pts, current_points=[[float("nan"), 0.0]]),
        dict(previous_points=pts, current_points=pts, max_iter=0),
    ]
    for kwargs in bad:
        with pytest.raises(ValueError):
            tool_registry.invoke("slam.icp_matching", None, **kwargs)
    for kwargs in (dict(), dict(R=np.eye(3).tolist()), dict(transform=np.eye(4).tolist()),
                   dict(transform=np.eye(3).tolist(), t=[0.0, 0.0])):
        with pytest.raises(ValueError):
            tool_registry.invoke("slam.transform_points", None, points=pts, **kwargs)


# --- EKF SLAM ----------------------------------------------------------------

def test_ekf_slam_two_steps_match_upstream(tool_registry):
    u, z1, z2 = _ekf_inputs()
    s1 = tool_registry.invoke("slam.ekf_slam_step", None, x=[0.0, 0.0, 0.0],
                              P=np.eye(3).tolist(), u=u, observations=z1, dt=0.1,
                              covariance_prediction="upstream")
    assert s1["n_landmarks"] == 3 and s1["associations"] == [0, 1, 2]
    assert s1["x"] == pytest.approx(UPSTREAM_EKF_X1, abs=1e-12)
    assert np.trace(s1["P"]) == pytest.approx(UPSTREAM_EKF_P1_TRACE, abs=1e-12)

    s2 = tool_registry.invoke("slam.ekf_slam_step", None, x=s1["x"], P=s1["P"], u=u,
                              observations=z2, dt=0.1, covariance_prediction="upstream")
    # Two re-observations are matched (to landmarks 0 and 2), the third starts landmark 3.
    assert s2["associations"] == [0, 2, 3] and s2["n_landmarks"] == 4
    assert s2["x"] == pytest.approx(UPSTREAM_EKF_X2, abs=1e-12)
    assert np.diag(s2["P"]) == pytest.approx(UPSTREAM_EKF_P2_DIAG, abs=1e-12)
    assert np.sum(s2["P"]) == pytest.approx(UPSTREAM_EKF_P2_SUM, abs=1e-10)
    assert s2["pose"] == s2["x"][:3]
    assert np.array(s2["landmarks"]).ravel().tolist() == s2["x"][3:]
    assert np.array(s2["P"]).shape == (11, 11)


def test_ekf_slam_default_is_textbook_and_differs_from_upstream(tool_registry):
    u, z1, _ = _ekf_inputs()
    kwargs = dict(x=[0.0, 0.0, 0.3], P=np.diag([0.1, 0.2, 0.3]).tolist(), u=u,
                  observations=z1, dt=0.1)
    default = tool_registry.invoke("slam.ekf_slam_step", None, **kwargs)
    textbook = tool_registry.invoke("slam.ekf_slam_step", None,
                                    covariance_prediction="textbook", **kwargs)
    upstream = tool_registry.invoke("slam.ekf_slam_step", None,
                                    covariance_prediction="upstream", **kwargs)
    assert default == textbook
    assert not np.allclose(textbook["P"], upstream["P"])
    with pytest.raises(ValueError, match="covariance_prediction"):
        tool_registry.invoke("slam.ekf_slam_step", None, covariance_prediction="joseph", **kwargs)


def _ekf_predict_case():
    x0 = np.array([1.0, 2.0, 0.7])
    a = np.array([[0.3, 0.05, 0.01], [0.05, 0.2, -0.02], [0.01, -0.02, 0.05]])
    return x0, a @ a.T, [10.0, 0.2], 1.0


def test_ekf_slam_textbook_prediction_is_g_p_gt_plus_q(tool_registry):
    x0, p0, u, dt = _ekf_predict_case()
    q_std = [0.1, 0.2, 0.05]
    g = np.eye(3)
    g[0, 2] = -dt * u[0] * math.sin(x0[2])
    g[1, 2] = dt * u[0] * math.cos(x0[2])
    kwargs = dict(x=x0.tolist(), P=p0.tolist(), u=u, observations=[], dt=dt,
                  motion_noise_std=q_std)
    textbook = tool_registry.invoke("slam.ekf_slam_step", None, **kwargs)
    upstream = tool_registry.invoke("slam.ekf_slam_step", None,
                                    covariance_prediction="upstream", **kwargs)
    q = np.diag(np.square(q_std))
    assert np.allclose(textbook["P"], g @ p0 @ g.T + q, atol=1e-12)
    assert np.allclose(upstream["P"], g.T @ p0 @ g + q, atol=1e-12)
    assert textbook["x"] == upstream["x"]  # the two forms only differ in P


def test_ekf_slam_textbook_prediction_matches_monte_carlo(tool_registry):
    """Push samples of N(x, P) through the motion model: their covariance is
    what the prediction must return. Only the textbook form does."""
    x0, p0, u, dt = _ekf_predict_case()
    samples = np.random.default_rng(0).multivariate_normal(x0, p0, 200_000)
    moved = np.column_stack([
        samples[:, 0] + dt * u[0] * np.cos(samples[:, 2]),
        samples[:, 1] + dt * u[0] * np.sin(samples[:, 2]),
        samples[:, 2] + dt * u[1],
    ])
    empirical = np.cov(moved.T)
    kwargs = dict(x=x0.tolist(), P=p0.tolist(), u=u, observations=[], dt=dt,
                  motion_noise_std=[0.0, 0.0, 0.0])
    textbook = tool_registry.invoke("slam.ekf_slam_step", None, **kwargs)
    upstream = tool_registry.invoke("slam.ekf_slam_step", None,
                                    covariance_prediction="upstream", **kwargs)
    assert np.abs(np.array(textbook["P"]) - empirical).max() < 0.01
    assert np.abs(np.array(upstream["P"]) - empirical).max() > 1.0


def _ekf_closed_loop(tool_registry, mode, seed, n_steps=300, dt=0.1):
    """Drive an arc past four landmarks with noisy odometry and sightings.

    Returns (pose RMSE, dead-reckoning RMSE, mean NEES of the pose, final state).
    """
    landmarks = np.array([[10.0, -2.0], [15.0, 10.0], [3.0, 15.0], [-5.0, 20.0]])
    rng = np.random.default_rng(seed)
    truth, dead = np.zeros(3), np.zeros(3)
    x, p = [0.0, 0.0, 0.0], (np.eye(3) * 1e-6).tolist()
    err, err_dead, nees = [], [], []
    out = None
    for _ in range(n_steps):
        truth = truth + dt * np.array([math.cos(truth[2]), math.sin(truth[2]), 0.1])
        u = np.array([1.0, 0.1]) + rng.normal(0.0, [0.3, math.radians(10.0)])
        dead = dead + dt * np.array([u[0] * math.cos(dead[2]), u[0] * math.sin(dead[2]), u[1]])
        z = [[math.hypot(lx - truth[0], ly - truth[1]) + rng.normal(0.0, 0.1),
              math.atan2(ly - truth[1], lx - truth[0]) - truth[2]
              + rng.normal(0.0, math.radians(1.0))] for lx, ly in landmarks]
        out = tool_registry.invoke(
            "slam.ekf_slam_step", None, x=x, P=p, u=u.tolist(), observations=z, dt=dt,
            motion_noise_std=[0.03, 0.03, math.radians(1.0)],
            observation_noise_std=[0.2, math.radians(2.0)], mahalanobis_gate=13.8,
            covariance_prediction=mode)
        x, p = out["x"], out["P"]
        e = np.array(x[:3]) - truth
        e[2] = (e[2] + math.pi) % (2.0 * math.pi) - math.pi
        err.append(math.hypot(e[0], e[1]))
        err_dead.append(math.hypot(dead[0] - truth[0], dead[1] - truth[1]))
        nees.append(float(e @ np.linalg.solve(np.array(p)[:3, :3], e)))
    rmse = float(np.sqrt(np.mean(np.square(err))))
    rmse_dead = float(np.sqrt(np.mean(np.square(err_dead))))
    return rmse, rmse_dead, float(np.mean(nees)), out, landmarks


def test_ekf_slam_textbook_closed_loop_tracks_and_maps(tool_registry):
    all_nees = []
    for seed in range(6):
        rmse, rmse_dead, nees, out, landmarks = _ekf_closed_loop(tool_registry, "textbook", seed)
        assert rmse < 0.6 and rmse < 0.5 * rmse_dead
        assert out["n_landmarks"] == 4  # every sighting re-associated, no duplicates
        assert np.linalg.norm(np.array(out["landmarks"]) - landmarks, axis=1).max() < 0.8
        p = np.array(out["P"])
        assert np.allclose(p, p.T, atol=1e-9)
        assert np.linalg.eigvalsh((p + p.T) / 2.0).min() > 0.0
        all_nees.append(nees)
    # Consistency: the pose error is the size P says it is. For a consistent
    # 3-DOF estimate the normalised estimation error squared averages 3.
    assert 0.5 < np.mean(all_nees) < 6.0


def test_ekf_slam_upstream_covariance_is_overconfident(tool_registry):
    textbook = [_ekf_closed_loop(tool_registry, "textbook", s)[2] for s in range(6)]
    upstream = [_ekf_closed_loop(tool_registry, "upstream", s)[2] for s in range(6)]
    assert np.mean(upstream) > 3.0 * np.mean(textbook)


def test_ekf_slam_observations_shrink_uncertainty(tool_registry):
    u, z1, _ = _ekf_inputs()
    kwargs = dict(x=[0.0, 0.0, 0.0], P=np.eye(3).tolist(), u=u, dt=0.1)
    predicted = tool_registry.invoke("slam.ekf_slam_step", None, observations=[], **kwargs)
    assert predicted["n_landmarks"] == 0 and predicted["landmarks"] == []
    assert predicted["pose"] == pytest.approx([0.1, 0.0, 0.01])
    assert np.trace(predicted["P"]) > 3.0  # prediction only adds noise
    # A new landmark carries no information about the pose; seeing it again does.
    s1 = tool_registry.invoke("slam.ekf_slam_step", None, observations=z1, **kwargs)
    s2 = tool_registry.invoke("slam.ekf_slam_step", None, x=s1["x"], P=s1["P"], u=[0.0, 0.0],
                              observations=z1, dt=0.1)
    s2_blind = tool_registry.invoke("slam.ekf_slam_step", None, x=s1["x"], P=s1["P"],
                                    u=[0.0, 0.0], observations=[], dt=0.1)
    assert s2["n_landmarks"] == 3  # all re-associated, nothing new
    assert np.trace(np.array(s2["P"])[:3, :3]) < np.trace(np.array(s2_blind["P"])[:3, :3])
    # Each landmark sits where the first sighting put it, to within the gate.
    for (r, b), lm in zip(z1, s2["landmarks"], strict=True):
        expected = [0.1 + r * math.cos(0.01 + b), r * math.sin(0.01 + b)]
        assert math.dist(lm, expected) < 0.5


def test_ekf_slam_gate_controls_association(tool_registry):
    u, z1, _ = _ekf_inputs()
    s1 = tool_registry.invoke("slam.ekf_slam_step", None, x=[0.0, 0.0, 0.0],
                              P=np.eye(3).tolist(), u=u, observations=z1, dt=0.1)
    shifted = [[r + 1.0, b] for r, b in z1]  # 1 m further away than the map says
    kwargs = dict(x=s1["x"], P=s1["P"], u=[0.0, 0.0], observations=shifted, dt=0.1)
    loose = tool_registry.invoke("slam.ekf_slam_step", None, mahalanobis_gate=50.0, **kwargs)
    tight = tool_registry.invoke("slam.ekf_slam_step", None, mahalanobis_gate=1e-6, **kwargs)
    assert loose["n_landmarks"] == 3
    assert tight["n_landmarks"] == 6 and tight["associations"] == [3, 4, 5]


def test_ekf_slam_rejects_malformed_input(tool_registry):
    good = dict(x=[0.0, 0.0, 0.0], P=np.eye(3).tolist(), u=[1.0, 0.1], observations=[[5.0, 0.1]])
    bad = [
        dict(x=[0.0, 0.0, 0.0, 1.0]),  # half a landmark
        dict(P=np.eye(4).tolist()),
        dict(u=[1.0]),
        dict(observations=[[5.0]]),
        dict(observations=[5.0, 0.1]),
        dict(dt=0.0),
        dict(motion_noise_std=[0.1, 0.1]),
    ]
    for override in bad:
        with pytest.raises(ValueError):
            tool_registry.invoke("slam.ekf_slam_step", None, **{**good, **override})


# --- FastSLAM ----------------------------------------------------------------

def test_init_particles(tool_registry):
    ps = tool_registry.invoke("slam.init_particles", None, n_particles=4,
                              pose=[1.0, 2.0, 0.5])["particles"]
    assert len(ps) == 4
    assert all(p["w"] == 0.25 and [p["x"], p["y"], p["yaw"]] == [1.0, 2.0, 0.5] for p in ps)
    assert all(p["landmarks"] == [] and p["landmark_covs"] == [] for p in ps)
    with pytest.raises(ValueError):
        tool_registry.invoke("slam.init_particles", None, n_particles=0)
    with pytest.raises(ValueError):
        tool_registry.invoke("slam.init_particles", None, pose=[0.0, 0.0])


@pytest.mark.parametrize("name", FASTSLAM_TOOLS)
def test_fastslam_tracks_better_than_dead_reckoning(tool_registry, name):
    dt = 0.2
    landmarks, steps = _fastslam_sim(n_steps=200, dt=dt, seed=1)
    ps = tool_registry.invoke("slam.init_particles", None, n_particles=30)["particles"]
    errors, dr_errors, n_resampled = [], [], 0
    for k, (truth, dead_reckoning, u, z) in enumerate(steps):
        out = tool_registry.invoke(name, None, particles=ps, u=u, observations=z, dt=dt,
                                   seed=100 + k)
        ps = out["particles"]
        n_resampled += out["resampled"]
        errors.append(math.dist(out["pose"][:2], truth[:2]))
        dr_errors.append(math.dist(dead_reckoning[:2], truth[:2]))
    assert len(ps) == 30 and sum(p["w"] for p in ps) == pytest.approx(1.0)
    assert 1.0 <= out["n_eff"] <= 30.0 and n_resampled > 0
    # Pose error stays bounded while dead reckoning drifts away.
    assert max(dr_errors) > 5.0
    assert max(errors) < 3.0
    assert np.mean(errors) < 0.5 * np.mean(dr_errors)
    assert errors[-1] < 0.5 * dr_errors[-1]
    # The map is in the right place too.
    assert len(out["landmarks"]) == len(landmarks)
    assert max(math.dist(a, b) for a, b in zip(out["landmarks"], landmarks, strict=True)) < 2.0


@pytest.mark.parametrize("name", FASTSLAM_TOOLS)
def test_fastslam_is_deterministic_and_stateless(tool_registry, name):
    ps = tool_registry.invoke("slam.init_particles", None, n_particles=10)["particles"]
    kwargs = dict(particles=ps, u=[1.0, 0.1], observations=[[5.0, 0.3, 2]], dt=0.1)
    a = tool_registry.invoke(name, None, seed=7, **kwargs)
    b = tool_registry.invoke(name, None, seed=7, **kwargs)
    c = tool_registry.invoke(name, None, seed=8, **kwargs)
    assert a == b and a["pose"] != c["pose"]
    assert all(p["landmarks"] == [] for p in ps)  # the input set is not modified
    # Landmark id 2 was seen, ids 0 and 1 are still unknown.
    for p in a["particles"]:
        assert p["landmarks"][:2] == [None, None] and p["landmark_covs"][:2] == [None, None]
        assert math.dist(p["landmarks"][2], [p["x"], p["y"]]) == pytest.approx(5.0)
        assert np.all(np.linalg.eigvalsh(p["landmark_covs"][2]) > 0)
    assert a["landmarks"][:2] == [None, None] and a["resampled"] is False


def test_fastslam2_pulls_particles_towards_the_observation(tool_registry):
    """One accurate re-sighting: the FastSLAM 2.0 proposal reduces the range residual."""
    ps = tool_registry.invoke("slam.init_particles", None, n_particles=20)["particles"]
    kwargs = dict(u=[0.0, 0.0], dt=0.1, motion_noise_std=[2.0, 0.2],
                  observation_noise_std=[0.1, 0.02], resample_threshold=0.0)
    first = tool_registry.invoke("slam.fastslam1_step", None, particles=ps, seed=1,
                                 observations=[[10.0, 0.0, 0]], **kwargs)["particles"]
    residual = {}
    for name in FASTSLAM_TOOLS:
        out = tool_registry.invoke(name, None, particles=first, seed=2,
                                   observations=[[10.0, 0.0, 0]], **kwargs)
        residual[name] = np.mean([abs(math.dist(p["landmarks"][0], [p["x"], p["y"]]) - 10.0)
                                  for p in out["particles"]])
    assert residual["slam.fastslam2_step"] < 0.5 * residual["slam.fastslam1_step"]


def test_fastslam2_textbook_proposal_beats_upstream(tool_registry):
    """Found in gap-mobile's 3D port: upstream's proposal covariance only shrinks
    (trace 0.58 -> 0.004 here), so the proposal stops moving the poses; the
    textbook proposal (proposal_covariance="motion") halves the error.

    One run is not enough to see it: the ratio of the two errors ranges from
    0.26 to 1.97 over these five runs, so the means are compared (measured:
    1.02 m upstream, 0.51 m motion)."""
    dt = 0.2
    rmse = {"upstream": [], "motion": []}
    for run in range(1, 6):
        _, steps = _fastslam_sim(n_steps=200, dt=dt, seed=run)
        for proposal in ("upstream", "motion"):
            ps = tool_registry.invoke("slam.init_particles", None, n_particles=30)["particles"]
            errors, n_eff = [], []
            for k, (truth, _, u, z) in enumerate(steps):
                out = tool_registry.invoke("slam.fastslam2_step", None, particles=ps, u=u,
                                           observations=z, dt=dt, seed=100 * run + k,
                                           proposal_covariance=proposal)
                ps = out["particles"]
                errors.append(math.dist(out["pose"][:2], truth[:2]))
                n_eff.append(out["n_eff"])
            rmse[proposal].append(math.sqrt(np.mean(np.square(errors))))
            if proposal == "upstream":
                assert np.trace(ps[0]["pose_cov"]) < 0.01  # the proposal has faded out
                upstream_n_eff = np.mean(n_eff)
            else:
                assert np.mean(n_eff) > upstream_n_eff
    assert rmse["upstream"][0] == pytest.approx(0.572, abs=0.01)
    assert rmse["motion"][0] == pytest.approx(0.352, abs=0.01)
    assert np.mean(rmse["motion"]) < 0.6 * np.mean(rmse["upstream"])
    with pytest.raises(ValueError):
        tool_registry.invoke("slam.fastslam2_step", None, particles=ps, u=[1.0, 0.1],
                             observations=[], proposal_covariance="prior")


@pytest.mark.parametrize("name", FASTSLAM_TOOLS)
def test_fastslam_rejects_malformed_input(tool_registry, name):
    ps = tool_registry.invoke("slam.init_particles", None, n_particles=3)["particles"]
    good = dict(particles=ps, u=[1.0, 0.1], observations=[[5.0, 0.1, 0]], seed=0)
    bad = [
        dict(particles=[]),
        dict(particles=[{"w": 1.0, "x": 0.0}]),  # missing keys
        dict(particles=[{**ps[0], "landmarks": [[1.0, 2.0]], "landmark_covs": []}]),
        dict(u=[1.0, 0.1, 0.0]),
        dict(observations=[[5.0, 0.1]]),  # no landmark id
        dict(observations=[[5.0, 0.1, -1]]),
        dict(observations=[[5.0, 0.1, 0.5]]),
        dict(dt=-0.1),
        dict(motion_noise_std=[1.0]),
    ]
    for override in bad:
        with pytest.raises(ValueError):
            tool_registry.invoke(name, None, **{**good, **override})


# --- graph SLAM --------------------------------------------------------------

def test_graph_slam_matches_upstream(tool_registry):
    truth, dead_reckoning, observations = _graph_scenario()
    out = tool_registry.invoke("slam.graph_slam", None, poses=dead_reckoning,
                               observations=observations, anchor="soft")
    assert out["converged"] and out["reason"] == "ok"
    assert out["iterations"] == len(UPSTREAM_GRAPH_COSTS) == 4 and out["n_edges"] == 950
    assert out["cost_history"] == pytest.approx(UPSTREAM_GRAPH_COSTS, rel=1e-8)
    assert out["poses"][10] == pytest.approx(UPSTREAM_GRAPH_POSE_10, abs=1e-7)
    assert out["poses"][-1] == pytest.approx(UPSTREAM_GRAPH_POSE_LAST, abs=1e-7)
    assert np.abs(out["poses"]).sum() == pytest.approx(UPSTREAM_GRAPH_SUM_ABS, abs=1e-6)
    # Physically: lower cost and closer to the truth than dead reckoning.
    assert out["final_cost"] <= out["cost_history"][-1] < 0.02 * out["cost_history"][0]
    assert _position_rmse(out["poses"], truth) < 0.7 * _position_rmse(dead_reckoning, truth)


def test_graph_slam_fixed_anchor_stops_gauge_drift(tool_registry):
    # Found in gap-mobile's 3D port: upstream's unit prior on the first pose
    # barely holds the graph against its edges, so the whole trajectory turns
    # about the first pose (here by 0.49 rad, 5.3 m mean error against 2.4 m of
    # dead reckoning).
    r = np.random.default_rng(0)
    lms = np.array([[10.0, -2.0], [15.0, 10.0], [3.0, 15.0], [-5.0, 20.0], [-8.0, 8.0],
                    [0.0, 5.0]])
    xt, xd = np.zeros(3), np.zeros(3)
    truth, poses, obs = [], [], []
    for _ in range(40):
        un = np.array([1.0, 0.1]) + r.normal(size=2) * [0.2, math.radians(5)]
        xt = xt + np.array([math.cos(xt[2]), math.sin(xt[2]), 0.1])
        xd = xd + np.array([un[0] * math.cos(xd[2]), un[0] * math.sin(xd[2]), un[1]])
        zs = []
        for i, lm in enumerate(lms):
            d = lm - xt[:2]
            zs.append([float(np.linalg.norm(d)) + 0.2 * r.normal(),
                       math.atan2(d[1], d[0]) - xt[2] + math.radians(1) * r.normal(), i])
        truth.append(xt.copy())
        poses.append(xd.tolist())
        obs.append(zs)
    poses[0] = truth[0].tolist()
    err = lambda o: np.linalg.norm(np.asarray(o["poses"])[:, :2] - np.asarray(truth)[:, :2],  # noqa: E731
                                   axis=1).mean()
    soft = tool_registry.invoke("slam.graph_slam", None, poses=poses, observations=obs,
                                anchor="soft")
    fixed = tool_registry.invoke("slam.graph_slam", None, poses=poses, observations=obs)
    assert fixed == tool_registry.invoke("slam.graph_slam", None, poses=poses,
                                         observations=obs, anchor="fixed")
    assert fixed["converged"] and fixed["poses"][0] == pytest.approx(poses[0])
    assert err(fixed) < 1.0
    assert abs(soft["poses"][0][2]) > 0.3 and err(soft) > 3 * err(fixed)
    with pytest.raises(ValueError):
        tool_registry.invoke("slam.graph_slam", None, poses=poses, observations=obs,
                             anchor="loose")


def test_graph_slam_accepts_upstream_four_column_rows(tool_registry):
    _, dead_reckoning, observations = _graph_scenario()
    four = [[[r, b, 0.0, i] for r, b, i in zs] for zs in observations]
    a = tool_registry.invoke("slam.graph_slam", None, poses=dead_reckoning, observations=four)
    b = tool_registry.invoke("slam.graph_slam", None, poses=dead_reckoning,
                             observations=observations)
    assert a == b


def test_graph_slam_clean_exits(tool_registry):
    _, dead_reckoning, observations = _graph_scenario()
    capped = tool_registry.invoke("slam.graph_slam", None, poses=dead_reckoning,
                                  observations=observations, max_iter=1)
    assert capped["converged"] is False and "max_iter" in capped["reason"]
    assert capped["iterations"] == 1 and capped["final_cost"] < capped["cost_history"][0]

    # A pose that saw nothing is not tied to the anchor: no optimisation, poses untouched.
    blind = [zs if k != 7 else None for k, zs in enumerate(observations)]
    out = tool_registry.invoke("slam.graph_slam", None, poses=dead_reckoning, observations=blind)
    assert out["converged"] is False and out["iterations"] == 0
    assert "pose 7" in out["reason"] and out["poses"] == dead_reckoning

    none = tool_registry.invoke("slam.graph_slam", None, poses=dead_reckoning,
                                observations=[[] for _ in dead_reckoning])
    assert none["converged"] is False and none["n_edges"] == 0
    assert "no edges" in none["reason"] and none["poses"] == dead_reckoning


def test_graph_slam_rejects_malformed_input(tool_registry):
    _, dead_reckoning, observations = _graph_scenario()
    bad = [
        dict(poses=[[0.0, 0.0]], observations=[[]]),
        dict(poses=dead_reckoning, observations=observations[:-1]),
        dict(poses=dead_reckoning, observations=[[[1.0, 0.1]]] * len(dead_reckoning)),
        dict(poses=dead_reckoning, observations=observations, max_iter=0),
        dict(poses=dead_reckoning, observations=observations, sigma_x=0.0),
        dict(poses=[], observations=[]),
    ]
    for kwargs in bad:
        with pytest.raises(ValueError):
            tool_registry.invoke("slam.graph_slam", None, **kwargs)
