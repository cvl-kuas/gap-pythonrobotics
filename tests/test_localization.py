"""Unit tests for the localization tool bundle (CPU-only)."""

import math

import numpy as np
import pytest

GAUSSIAN_TOOLS = ["localization.ekf_step", "localization.ukf_step", "localization.ckf_step"]
ALL_TOOLS = GAUSSIAN_TOOLS + [
    "localization.motion_model",
    "localization.enkf_step",
    "localization.particle_filter_step",
    "localization.histogram_filter_init",
    "localization.histogram_filter_step",
]

#: Landmarks of PythonRobotics' EnKF / particle / histogram filter demos.
LANDMARKS = [[10.0, 0.0], [10.0, 10.0], [0.0, 15.0], [-5.0, 20.0]]

# Fixed five-step scenario fed to both upstream and the port (default dt=0.1).
X0 = [0.5, -0.3, 0.4, 0.8]
P0 = [[1.0, 0.1, 0.0, 0.0], [0.1, 0.5, 0.0, 0.0], [0.0, 0.0, 0.2, 0.0], [0.0, 0.0, 0.0, 1.5]]
US = [[1.0, 0.1], [1.2, -0.3], [0.8, 0.5], [1.5, 0.2], [1.0, -0.1]]
ZS = [[0.7, -0.2], [0.75, -0.3], [0.9, -0.1], [1.1, 0.05], [1.15, 0.1]]

#: (x, P) measured by running PythonRobotics on the scenario above.
#: ekf/ukf: ``ekf_estimation`` / ``ukf_estimation`` for the five steps.
#: ckf: upstream's ``cubature_kalman_filter`` with its module-level model
#: (f, hx, q, r) swapped for the unicycle/GPS model and upstream's EKF Q, R.
#: *_pred: the prediction half of the first step only (``z=None``).
UPSTREAM = {
    "ekf": (
        [1.13247621486027, 0.0024402575318953693, 0.4504225175059825, 1.0597270401035601],
        [[0.2976271907950566, 0.052571164467244816, -0.023419015089614307, 0.6341638380797116],
         [0.052571164467244816, 0.20136746181717982, 0.05331513794683108, 0.3054292945210491],
         [-0.02341901508961431, 0.053315137946831084, 0.19134577420715237, -0.004493385912461378],
         [0.6341638380797117, 0.3054292945210491, -0.004493385912461381, 5.031931654052649]],
    ),
    "ukf": (
        [1.0837175219959134, -0.020945936768855655, 0.45089933468425053, 1.000000000043515],
        [[0.18412060244259468, -0.001965010593138734, -0.022556422731984486, -9.382381063110906e-13],
         [-0.001965010593139622, 0.17515892655066637, 0.05373043939283055, -4.698235384130757e-13],
         [-0.022556422731984153, 0.05373043939283044, 0.19133844364802316, 2.9685720621916335e-15],
         [-9.382381062978557e-13, -4.698235384097669e-13, 2.9685720613644506e-15, 0.9999999999999999]],
    ),
    "ckf": (
        [1.085436419761554, -0.020778902540260238, 0.4496097594424844, 1.0],
        [[0.18371497775841816, -0.0007384297697382355, -0.019931584204530554, 0.0],
         [-0.0007384297697382359, 0.17236297345411877, 0.047476268466753103, 0.0],
         [-0.019931584204530554, 0.047476268466753103, 0.1936704694939057, 0.0],
         [0.0, 0.0, 0.0, 1.0]],
    ),
    "ekf_pred": (
        [0.5921060994002885, -0.26105816576913493, 0.41000000000000003, 1.0],
        [[1.0230285936107566, 0.1046628145908469, -0.0077883668461730116, 0.13815914910043278],
         [0.1046628145908469, 0.5139714063892434, 0.018421219880057706, 0.05841275134629759],
         [-0.0077883668461730116, 0.018421219880057706, 0.20030461741978672, 0.0],
         [0.13815914910043278, 0.05841275134629759, 0.0, 2.5]],
    ),
    "ckf_pred": (
        [0.5834933875587649, -0.264699561930677, 0.41000000000000014, 1.0],
        [[1.010453102643158, 0.09954874647725974, -0.006790673418184432, 0.0],
         [0.09954874647725974, 0.5113296306629184, 0.016061453015853457, 0.0],
         [-0.006790673418184432, 0.016061453015853457, 0.2003046174197867, 0.0],
         [0.0, 0.0, 0.0, 1.0]],
    ),
}

#: Measured from upstream's ``histogram_filter_localization`` after the 40
#: steps of ``_histogram_scenario`` on its default 60x60 grid.
UPSTREAM_HISTOGRAM = {
    "argmax": [43, 19],
    "p_max": 0.031624499048705075,
    "p_35_12": 5.416391242217652e-06,
    "p_20_30": 1.0026996741997002e-34,
    "residual": [0.27689210446708024, 0.15742556898694104],
}


def _step(tool_registry, x, u, dt=0.1):
    return tool_registry.invoke("localization.motion_model", None, x=x, u=u, dt=dt)["x"]


def _simulate(steps, seed):
    """Upstream's demo: constant [1 m/s, 0.1 rad/s] command with noisy odometry.

    Returns (true states, noisy controls, dead-reckoning states, the rng).
    """
    input_std = (1.0, math.radians(30.0))
    rng = np.random.default_rng(seed)
    x_true, x_dr = np.zeros(4), np.zeros(4)
    truth, controls, dead = [], [], []
    for _ in range(steps):
        u = np.array([1.0, 0.1])
        ud = u + rng.standard_normal(2) * input_std
        x_true = _unicycle(x_true, u)
        x_dr = _unicycle(x_dr, ud)
        truth.append(x_true)
        controls.append(ud.tolist())
        dead.append(x_dr)
    return np.array(truth), controls, np.array(dead), rng


def _unicycle(x, u, dt=0.1):
    return np.array([x[0] + dt * math.cos(x[2]) * u[0], x[1] + dt * math.sin(x[2]) * u[0],
                     x[2] + dt * u[1], u[0]])


def _rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((np.asarray(a)[:, :2] - np.asarray(b)[:, :2]) ** 2, axis=1))))


@pytest.mark.parametrize("name", ALL_TOOLS)
def test_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert desc.schema.inputs and desc.schema.outputs


@pytest.mark.parametrize("name", GAUSSIAN_TOOLS)
def test_gaussian_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert {"x", "P", "u", "z", "dt", "Q", "R"} <= set(desc.schema.inputs)
    assert {"x", "P"} <= set(desc.schema.outputs)


def test_motion_model_drives_a_circle(tool_registry):
    # v = 1 m/s, yaw_rate = 0.1 rad/s: a circle of radius 10 m about (0, 10).
    x = [0.0, 0.0, 0.0, 0.0]
    dt = 0.01
    for _ in range(int(round(math.pi / 0.1 / dt))):  # half a turn
        x = _step(tool_registry, x, [1.0, 0.1], dt)
    assert x[0] == pytest.approx(0.0, abs=0.05)
    assert x[1] == pytest.approx(20.0, abs=0.05)
    assert x[2] == pytest.approx(math.pi, abs=1e-3)
    assert x[3] == 1.0


@pytest.mark.parametrize("name", ["ekf", "ukf", "ckf"])
def test_gaussian_filters_match_upstream(tool_registry, name):
    x, P = X0, P0
    for u, z in zip(US, ZS, strict=True):
        extra = {"jacobian": "upstream"} if name == "ekf" else {}
        out = tool_registry.invoke(f"localization.{name}_step", None, x=x, P=P, u=u, z=z,
                                   **extra)
        x, P = out["x"], out["P"]
    ref_x, ref_P = UPSTREAM[name]
    assert x == pytest.approx(ref_x, rel=1e-8, abs=1e-8)
    assert np.asarray(P) == pytest.approx(np.asarray(ref_P), rel=1e-8, abs=1e-8)


def test_ekf_exact_jacobian_prediction_matches_monte_carlo(tool_registry):
    """Samples of N(x, P) pushed through the motion model give the covariance
    the prediction must return. Only the default (exact) Jacobian does."""
    x0 = [1.0, 2.0, 0.7, 3.0]
    a = np.array([[0.3, 0.05, 0.01, 0.0], [0.05, 0.2, -0.02, 0.1],
                  [0.01, -0.02, 0.05, 0.0], [0.0, 0.1, 0.0, 0.8]])
    p0 = a @ a.T
    u, dt = [5.0, 0.2], 1.0
    samples = np.random.default_rng(0).multivariate_normal(x0, p0, 200_000)
    moved = np.column_stack([
        samples[:, 0] + dt * u[0] * np.cos(samples[:, 2]),
        samples[:, 1] + dt * u[0] * np.sin(samples[:, 2]),
        samples[:, 2] + dt * u[1],
        np.full(len(samples), u[0]),  # the velocity state is overwritten by the control
    ])
    empirical = np.cov(moved.T)
    kwargs = dict(x=x0, P=p0.tolist(), u=u, dt=dt, Q=np.zeros((4, 4)).tolist())
    exact = tool_registry.invoke("localization.ekf_step", None, **kwargs)
    upstream = tool_registry.invoke("localization.ekf_step", None, jacobian="upstream", **kwargs)
    assert exact == tool_registry.invoke("localization.ekf_step", None, jacobian="exact", **kwargs)
    assert exact["x"] == upstream["x"]  # the two only differ in P
    assert np.abs(np.asarray(exact["P"]) - empirical).max() < 0.02
    assert np.abs(np.asarray(upstream["P"]) - empirical).max() > 0.5
    with pytest.raises(ValueError, match="jacobian"):
        tool_registry.invoke("localization.ekf_step", None, jacobian="numeric", **kwargs)


@pytest.mark.parametrize("name", ["ekf", "ckf"])
def test_predict_only_matches_upstream(tool_registry, name):
    extra = {"jacobian": "upstream"} if name == "ekf" else {}
    out = tool_registry.invoke(f"localization.{name}_step", None, x=X0, P=P0, u=US[0], z=None,
                               **extra)
    ref_x, ref_P = UPSTREAM[f"{name}_pred"]
    assert out["x"] == pytest.approx(ref_x, rel=1e-10, abs=1e-12)
    assert np.asarray(out["P"]) == pytest.approx(np.asarray(ref_P), rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("name", GAUSSIAN_TOOLS)
def test_predict_grows_and_update_shrinks_uncertainty(tool_registry, name):
    pred = tool_registry.invoke(name, None, x=X0, P=P0, u=US[0])
    upd = tool_registry.invoke(name, None, x=X0, P=P0, u=US[0], z=ZS[0])
    assert pred["x"][:3] == pytest.approx(_step(tool_registry, X0, US[0])[:3], abs=0.02)
    assert np.trace(np.asarray(pred["P"])[:2, :2]) > P0[0][0] + P0[1][1]
    assert np.trace(np.asarray(upd["P"])[:2, :2]) < np.trace(np.asarray(pred["P"])[:2, :2])
    # The fix pulls the position estimate towards the observation.
    assert math.dist(upd["x"][:2], ZS[0]) < math.dist(pred["x"][:2], ZS[0])


@pytest.mark.parametrize("name", GAUSSIAN_TOOLS)
def test_gaussian_filters_beat_dead_reckoning(tool_registry, name):
    truth, controls, dead, rng = _simulate(300, seed=1)
    x, P = [0.0] * 4, np.eye(4).tolist()
    est = []
    for xt, ud in zip(truth, controls, strict=True):
        z = (xt[:2] + rng.standard_normal(2) * 0.5).tolist()
        out = tool_registry.invoke(name, None, x=x, P=P, u=ud, z=z)
        x, P = out["x"], out["P"]
        est.append(x)
    assert _rmse(est, truth) < 0.5
    assert _rmse(est, truth) < 0.25 * _rmse(dead, truth)
    assert np.allclose(P, np.asarray(P).T, atol=1e-6)


def test_noise_arguments_are_used(tool_registry):
    kw = dict(x=X0, P=P0, u=US[0], z=ZS[0])
    trusting = tool_registry.invoke("localization.ekf_step", None, R=[[1e-6, 0], [0, 1e-6]], **kw)
    doubting = tool_registry.invoke("localization.ekf_step", None, R=[[1e6, 0], [0, 1e6]], **kw)
    pred = tool_registry.invoke("localization.ekf_step", None, x=X0, P=P0, u=US[0])
    assert trusting["x"][:2] == pytest.approx(ZS[0], abs=1e-4)
    assert doubting["x"][:2] == pytest.approx(pred["x"][:2], abs=1e-4)
    wide = tool_registry.invoke("localization.ekf_step", None, x=X0, P=P0, u=US[0],
                                Q=(np.eye(4) * 4.0).tolist())
    assert wide["P"][0][0] > pred["P"][0][0] + 3.0


def _ranges(xt, rng, noise_std, max_range):
    rows = []
    for lx, ly in LANDMARKS:
        d = math.hypot(xt[0] - lx, xt[1] - ly)
        if d <= max_range:
            rows.append([d + rng.standard_normal() * noise_std, lx, ly])
    return rows


def test_particle_filter_beats_dead_reckoning(tool_registry):
    truth, controls, dead, rng = _simulate(300, seed=2)
    particles, weights = np.zeros((100, 4)).tolist(), None
    est, resamples = [], 0
    for k, (xt, ud) in enumerate(zip(truth, controls, strict=True)):
        out = tool_registry.invoke(
            "localization.particle_filter_step", None, particles=particles, weights=weights,
            u=ud, observations=_ranges(xt, rng, 0.2, 20.0), seed=k)
        particles, weights = out["particles"], out["weights"]
        resamples += out["resampled"]
        est.append(out["x"])
        assert sum(weights) == pytest.approx(1.0)
        assert 1.0 <= out["n_eff"] <= 100.0 + 1e-9
    assert resamples > 0
    assert _rmse(est, truth) < 0.5
    assert _rmse(est, truth) < 0.25 * _rmse(dead, truth)


def test_particle_filter_is_seeded_and_predict_only_keeps_weights(tool_registry):
    particles = np.random.default_rng(0).normal(size=(50, 4)).tolist()
    weights = np.linspace(1.0, 2.0, 50)
    weights = (weights / weights.sum()).tolist()
    kw = dict(particles=particles, weights=weights, u=[1.0, 0.1])
    a = tool_registry.invoke("localization.particle_filter_step", None, seed=7, **kw)
    b = tool_registry.invoke("localization.particle_filter_step", None, seed=7, **kw)
    c = tool_registry.invoke("localization.particle_filter_step", None, seed=8, **kw)
    assert a == b and a["particles"] != c["particles"]
    assert not a["resampled"] and a["weights"] == pytest.approx(weights)
    # Without input noise the prediction is exactly the motion model.
    d = tool_registry.invoke("localization.particle_filter_step", None, seed=7,
                             input_noise_std=[0.0, 0.0], **kw)
    assert d["particles"][3] == pytest.approx(_step(tool_registry, particles[3], [1.0, 0.1]))


def test_particle_filter_resampling_and_outlier(tool_registry):
    # Particles on a line; one range observation singles out those near x = 2.
    particles = [[float(i) * 0.1, 0.0, 0.0, 0.0] for i in range(50)]
    kw = dict(particles=particles, weights=None, u=[0.0, 0.0], input_noise_std=[0.0, 0.0], seed=0)
    out = tool_registry.invoke("localization.particle_filter_step", None,
                               observations=[[2.0, 0.0, 0.0]], range_noise_std=0.05, **kw)
    assert out["resampled"] and out["x"][0] == pytest.approx(2.0, abs=0.05)
    assert out["weights"] == pytest.approx([1.0 / 50] * 50)
    assert all(abs(p[0] - 2.0) < 0.3 for p in out["particles"])
    never = tool_registry.invoke("localization.particle_filter_step", None,
                                 observations=[[2.0, 0.0, 0.0]], range_noise_std=0.05,
                                 resample_threshold=0.0, **kw)
    assert not never["resampled"] and max(never["weights"]) > 0.1
    # A wildly inconsistent range must not produce NaN weights.
    far = tool_registry.invoke("localization.particle_filter_step", None,
                               observations=[[1e4, 0.0, 0.0]], range_noise_std=0.05, **kw)
    assert np.all(np.isfinite(far["weights"])) and sum(far["weights"]) == pytest.approx(1.0)
    assert np.all(np.isfinite(far["x"])) and np.all(np.isfinite(far["P"]))


def test_enkf_beats_dead_reckoning(tool_registry):
    truth, controls, dead, rng = _simulate(300, seed=3)
    ensemble = np.zeros((20, 4)).tolist()
    est = []
    for k, (xt, ud) in enumerate(zip(truth, controls, strict=True)):
        obs = []
        for lx, ly in LANDMARKS:
            d = math.hypot(lx - xt[0], ly - xt[1])
            bearing = math.atan2(ly - xt[1], lx - xt[0]) - xt[2]
            if d <= 20.0:
                obs.append([d + rng.standard_normal() * 0.2,
                            bearing + rng.standard_normal() * math.radians(1.0), lx, ly])
        out = tool_registry.invoke("localization.enkf_step", None, ensemble=ensemble, u=ud,
                                   observations=obs, seed=k)
        ensemble = out["ensemble"]
        est.append(out["x"])
        assert out["x"] == pytest.approx(np.mean(ensemble, axis=0).tolist())
    assert np.asarray(out["P"]).shape == (4, 4)
    assert _rmse(est, truth) < 0.5
    assert _rmse(est, truth) < 0.25 * _rmse(dead, truth)


def test_enkf_is_seeded_and_predict_only(tool_registry):
    ensemble = np.random.default_rng(0).normal(size=(10, 4)).tolist()
    kw = dict(ensemble=ensemble, u=[1.0, 0.1])
    a = tool_registry.invoke("localization.enkf_step", None, seed=5, **kw)
    b = tool_registry.invoke("localization.enkf_step", None, seed=5, **kw)
    c = tool_registry.invoke("localization.enkf_step", None, seed=6, **kw)
    assert a == b and a["ensemble"] != c["ensemble"]
    d = tool_registry.invoke("localization.enkf_step", None, seed=5, observations=[],
                             input_noise_std=[0.0, 0.0], **kw)
    for before, after in zip(ensemble, d["ensemble"], strict=True):
        assert after == pytest.approx(_step(tool_registry, before, [1.0, 0.1]))
    # An exact range/bearing observation contracts the ensemble around the truth.
    spread = np.random.default_rng(1).normal(scale=[2.0, 2.0, 0.05, 0.0], size=(40, 4))
    obs = [[math.hypot(lx, ly), math.atan2(ly, lx), lx, ly] for lx, ly in LANDMARKS]
    e = tool_registry.invoke("localization.enkf_step", None, ensemble=spread.tolist(),
                             u=[0.0, 0.0], observations=obs, input_noise_std=[0.0, 0.0], seed=0)
    assert np.trace(np.asarray(e["P"])[:2, :2]) < 0.1 * np.trace(np.cov(spread.T, bias=True)[:2, :2])
    assert math.hypot(*e["x"][:2]) < 0.5


def _histogram_scenario(tool_registry):
    """Deterministic 40-step run (also fed to upstream to measure the reference)."""
    grid = tool_registry.invoke("localization.histogram_filter_init", None)
    belief, residual, xt = grid["belief"], grid["residual"], [0.0] * 4
    for k in range(40):
        u, yaw = [2.0, 0.3], xt[2]
        xt = _step(tool_registry, xt, u)
        obs = [[math.hypot(xt[0] - lx, xt[1] - ly) + 0.3 * math.sin(k + i), lx, ly]
               for i, (lx, ly) in enumerate(LANDMARKS)]
        if k % 7 == 3:
            obs = []  # motion-only step
        out = tool_registry.invoke(
            "localization.histogram_filter_step", None, belief=belief, bounds=grid["bounds"],
            resolution=grid["resolution"], residual=residual, u=u, yaw=yaw, observations=obs)
        belief, residual = out["belief"], out["residual"]
    return grid, out, xt


def test_histogram_filter_init(tool_registry):
    grid = tool_registry.invoke("localization.histogram_filter_init", None)
    assert grid["shape"] == [60, 60] and grid["residual"] == [0.0, 0.0]
    assert np.asarray(grid["belief"]).shape == (60, 60)
    assert np.sum(grid["belief"]) == pytest.approx(1.0)
    small = tool_registry.invoke("localization.histogram_filter_init", None,
                                 bounds=[0.0, 0.0, 4.0, 2.0], resolution=1.0)
    assert small["shape"] == [4, 2] and small["belief"][0][0] == pytest.approx(1 / 8)


def test_histogram_filter_matches_upstream(tool_registry):
    grid, out, xt = _histogram_scenario(tool_registry)
    belief = np.asarray(out["belief"])
    ref = UPSTREAM_HISTOGRAM
    ix, iy = np.unravel_index(int(belief.argmax()), belief.shape)
    assert [int(ix), int(iy)] == ref["argmax"]
    assert out["p_max"] == pytest.approx(ref["p_max"], rel=1e-9)
    assert belief[35, 12] == pytest.approx(ref["p_35_12"], rel=1e-9)
    assert belief[20, 30] == pytest.approx(ref["p_20_30"], rel=1e-9)
    assert out["residual"] == pytest.approx(ref["residual"], abs=1e-12)
    # ... and it localises: no prior position, yet the peak is next to the truth.
    assert belief.sum() == pytest.approx(1.0) and not out["reset"]
    assert out["x_est"] == [grid["bounds"][0] + 43 * 0.5, grid["bounds"][1] + 19 * 0.5]
    assert math.dist(out["x_est"], xt[:2]) < 0.75
    assert math.dist(out["x_mean"], xt[:2]) < 0.75


def test_histogram_filter_localises_with_noisy_ranges(tool_registry):
    # Upstream's demo: unknown start, known heading, ranges with 2 m noise.
    rng = np.random.default_rng(4)
    grid = tool_registry.invoke("localization.histogram_filter_init", None)
    belief, residual, xt = grid["belief"], grid["residual"], [0.0] * 4
    first_error = math.dist([0.0, 10.0], [0.0, 0.0])  # uniform-prior mean vs the true start
    errors = []
    for _ in range(150):
        u, yaw = [1.0, 0.1], xt[2]
        xt = _step(tool_registry, xt, u)
        out = tool_registry.invoke(
            "localization.histogram_filter_step", None, belief=belief, bounds=grid["bounds"],
            residual=residual, u=u, yaw=yaw, observations=_ranges(xt, rng, 2.0, 10.0))
        belief, residual = out["belief"], out["residual"]
        errors.append(math.dist(out["x_mean"], xt[:2]))
    assert np.mean(errors[-50:]) < 1.5 < first_error


def test_histogram_filter_motion_only_and_reset(tool_registry):
    grid = tool_registry.invoke("localization.histogram_filter_init", None,
                                bounds=[0.0, 0.0, 10.0, 10.0], resolution=1.0)
    belief = np.zeros((10, 10))
    belief[2, 5] = 1.0
    kw = dict(bounds=grid["bounds"], resolution=1.0, motion_std=0.0)
    # 0.6 m per step along +x: no shift on the first step, one cell on the second.
    a = tool_registry.invoke("localization.histogram_filter_step", None, belief=belief.tolist(),
                             u=[6.0, 0.0], yaw=0.0, **kw)
    assert a["x_est"] == [2.0, 5.0] and a["residual"] == pytest.approx([0.6, 0.0])
    b = tool_registry.invoke("localization.histogram_filter_step", None, belief=a["belief"],
                             residual=a["residual"], u=[6.0, 0.0], yaw=0.0, **kw)
    assert b["x_est"] == [3.0, 5.0] and b["residual"] == pytest.approx([0.2, 0.0])
    assert b["p_max"] == pytest.approx(1.0) and not b["reset"]
    # Blur spreads the mass but keeps it normalised.
    c = tool_registry.invoke("localization.histogram_filter_step", None, belief=belief.tolist(),
                             bounds=grid["bounds"], resolution=1.0, u=[0.0, 0.0], yaw=0.0)
    assert c["p_max"] < 0.5 and np.sum(c["belief"]) == pytest.approx(1.0)
    # An impossible range wipes the belief: clean reset, not NaN.
    d = tool_registry.invoke("localization.histogram_filter_step", None, belief=belief.tolist(),
                             u=[0.0, 0.0], yaw=0.0, observations=[[1e6, 0.0, 0.0]],
                             range_std=0.1, **kw)
    assert d["reset"] and d["p_max"] == pytest.approx(0.01)


def test_invalid_arguments_raise(tool_registry):
    inv = tool_registry.invoke
    eye = np.eye(4).tolist()
    for name in GAUSSIAN_TOOLS:
        with pytest.raises(ValueError):
            inv(name, None, x=[0.0, 0.0, 0.0], P=eye, u=[1.0, 0.1])
        with pytest.raises(ValueError):
            inv(name, None, x=X0, P=np.eye(3).tolist(), u=[1.0, 0.1])
        with pytest.raises(ValueError):
            inv(name, None, x=X0, P=eye, u=[1.0, 0.1], z=[1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            inv(name, None, x=X0, P=eye, u=[1.0, 0.1], dt=0.0)
        with pytest.raises(ValueError):
            inv(name, None, x=X0, P=eye, u=[1.0, 0.1], R=[[1.0]])
    with pytest.raises(ValueError):
        inv("localization.ukf_step", None, x=X0, P=eye, u=[1.0, 0.1], alpha=0.0)
    with pytest.raises(ValueError):
        inv("localization.ckf_step", None, x=X0, P=(-np.eye(4)).tolist(), u=[1.0, 0.1])
    with pytest.raises(ValueError):
        inv("localization.motion_model", None, x=X0, u=[1.0])
    with pytest.raises(ValueError):
        inv("localization.enkf_step", None, ensemble=[[0.0, 0.0, 0.0]] * 5, u=[1.0, 0.1])
    with pytest.raises(ValueError):
        inv("localization.enkf_step", None, ensemble=[[0.0] * 4], u=[1.0, 0.1])
    with pytest.raises(ValueError):
        inv("localization.enkf_step", None, ensemble=[[0.0] * 4] * 5, u=[1.0, 0.1],
            observations=[[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError):
        inv("localization.particle_filter_step", None, particles=[[0.0] * 4] * 5,
            weights=[0.5, 0.5], u=[1.0, 0.1])
    with pytest.raises(ValueError):
        inv("localization.particle_filter_step", None, particles=[[0.0] * 4] * 2,
            weights=[0.0, 0.0], u=[1.0, 0.1])
    with pytest.raises(ValueError):
        inv("localization.particle_filter_step", None, particles=[[0.0] * 4] * 2,
            weights=None, u=[1.0, 0.1], observations=[[1.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        inv("localization.histogram_filter_init", None, resolution=0.0)
    with pytest.raises(ValueError):
        inv("localization.histogram_filter_init", None, bounds=[0.0, 0.0, -1.0, 1.0])
    with pytest.raises(ValueError):
        inv("localization.histogram_filter_step", None, belief=[[0.5, 0.5]],
            bounds=[0.0, 0.0, 10.0, 10.0], resolution=1.0, u=[1.0, 0.0], yaw=0.0)


# --------------------------------------------------------------------------
# EKF with a velocity scale factor, GPS/IMU fusion
# --------------------------------------------------------------------------

NEW_TOOLS = [
    "localization.ekf_velocity_correction_step",
    "localization.gps_imu_fusion_init",
    "localization.gps_imu_fusion_step",
]

# Scale-factor EKF: the five-step US/ZS scenario above from this belief.
SF_X0 = [0.5, -0.3, 0.4, 0.8, 1.1]
SF_P0 = [[1.0, 0.1, 0.0, 0.0, 0.0], [0.1, 0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.2, 0.0, 0.0],
         [0.0, 0.0, 0.0, 1.5, 0.05], [0.0, 0.0, 0.0, 0.05, 0.3]]
#: ekf_with_velocity_correction.py ``ekf_estimation`` after the five steps,
#: and ``motion_model`` / ``jacob_f`` (prediction half) of the first one.
UPSTREAM_SF = (
    [1.1603197657963267, 0.0904288299861137, 0.5587950730678147, 0.9586530048929731,
     1.123119444061055],
    [[0.007436634335646869, 0.0003731152568408001, -0.0036942794717544636,
      0.019397164277054773, 0.001936688178668503],
     [0.0003731152568407999, 0.006964279090321673, 0.007015975897273307, 0.01075281049549166,
      0.0008691315270531484],
     [-0.003694279471754468, 0.007015975897273303, 0.1094372167009009,
      -0.00036779717582609804, -0.000284907707613829],
     [0.019397164277054776, 0.010752810495491663, -0.00036779717582608004,
      0.7956366518389378, -0.24455545937416714],
     [0.0019366881786685042, 0.0008691315270531489, -0.0002849077076138239,
      -0.24455545937416712, 0.2859303456412266]],
)
UPSTREAM_SF_PRED = (
    [0.6013167093403173, -0.2571639823460484, 0.41000000000000003, 1.0, 1.1],
    [[1.0292428470231771, 0.10711258564126877, -0.008567203530790313, 0.1565803689804905,
      0.032697665287102426],
     [0.10711258564126877, 0.5154271529768228, 0.020263341868063476, 0.0662011181924706,
      0.013824351151957095],
     [-0.008567203530790313, 0.020263341868063476, 0.20030461741978672, 0.0, 0.0],
     [0.1565803689804905, 0.0662011181924706, 0.0, 1.6600000000000001, 0.05],
     [0.032697665287102426, 0.013824351151957095, 0.0, 0.05, 0.31]],
)

# GPS/IMU fusion: 25 IMU samples ``_imu_at(k)``, k = 1..25, with a fix
# ``_gps_at(k)`` at k = 10 and 20, from GI_X0 and gps_imu_fusion_init's
# default covariance. Measured with gps_imu_fusion.py ``predict`` /
# ``update_gps``: diag(P) and a few off-diagonal entries of the 8-state
# filter, the state of the 5-state one, and the first prediction.
GI_X0 = [0.2, -0.1, 1.0, 0.5, 0.3, 0.01, -0.02, 0.005]
UPSTREAM_GI_X = [1.7406506633119003, 0.9471817028121061, 1.1464237872069296,
                 0.6244449919525774, 0.5185281839882876, 0.008331722560016139,
                 -0.01986015245129111, 0.005002441115592474]
UPSTREAM_GI_P_DIAG = [0.2636329700562552, 0.2636291983812024, 0.054966720180872855,
                      0.05499699289864637, 0.008092134717775102, 0.009987071862732566,
                      0.009987073186224408, 0.0003047695925180754]
UPSTREAM_GI_P_ENTRIES = {(0, 2): 0.03355354157421117, (2, 5): -0.011452155580923381,
                         (3, 6): -0.011451895004845624, (4, 7): -0.00038085132477926173,
                         (1, 4): 0.0007046539069616592}
UPSTREAM_GI5_X = [1.7484071808030242, 0.9388938006450679, 1.165159885060382,
                  0.6056446443710467, 0.524814200378128]
UPSTREAM_GI5_P_DIAG = [0.26076202042520163, 0.2607817724262456, 0.039713827011788,
                       0.03981783155008312, 0.007616122393061343]
UPSTREAM_GI_PRED_X = [0.25009774991358913, -0.07468321306740676, 1.0039099965435656,
                      0.5126714773037296, 0.3027500000000001, 0.01, -0.02, 0.005]
UPSTREAM_GI_PRED_P_DIAG = [1.000100032014239, 1.0001000313227657, 0.04005122278258249,
                           0.04005011642533355, 0.007616265577136633, 0.010000200000000002,
                           0.010000200000000002, 0.0003046235121351043]
# gps_imu_fusion.py ``predict`` of [0, 0, 1, 0, 3.1, 0, 0, 0] with a 2 rad/s
# gyro sample: the yaw crosses pi and is wrapped.
UPSTREAM_GI_WRAPPED_YAW = -3.083185307179586
# gps_imu_fusion.py ``simulate()`` (seed 0, 50 s, GPS outage 20-30 s):
# position RMSE [m] and final states of the 8-state filter, the 5-state
# filter and IMU-only dead reckoning.
UPSTREAM_GI_SIM_RMSE = {"bias": 0.6605111988480411, "no_bias": 2.584506671700431,
                        "dead": 15.741665309538842}
UPSTREAM_GI_SIM_FINAL = [-19.099609018565143, -5.536162885007968, 0.5442455448467745,
                         -1.7418274203772441, -1.3207868820963191, 0.04304344673303568,
                         -0.02837448210414118, 0.007975692594759387]
UPSTREAM_GI_SIM_FINAL_NO_BIAS = [-19.420740584186408, -4.752502966146662, 0.3955018876461811,
                                 -1.7252013009338094, -1.1402062712663943]
UPSTREAM_GI_SIM_FINAL_DEAD = [-15.657391394441067, -28.52029511207076, 0.4586603484567721,
                              -1.653077017015881, -0.9062298073190469]
GI_TRUE_BIAS = [0.04, -0.03, math.radians(0.4)]


def _imu_at(k):
    return [0.3 * math.sin(0.2 * k) + 0.1, 0.2 * math.cos(0.1 * k), 0.05 + 0.01 * k]


def _gps_at(k):
    return [0.1 * k - 0.3, 0.02 * k + 0.4]


def _figure_eight(t):
    """``reference_motion`` of gps_imu_fusion.py: true state and ideal IMU sample."""
    pos = np.array([20.0 * np.sin(0.1 * t), 10.0 * np.sin(0.2 * t)])
    vel = np.array([2.0 * np.cos(0.1 * t), 2.0 * np.cos(0.2 * t)])
    acc = np.array([-0.2 * np.sin(0.1 * t), -0.4 * np.sin(0.2 * t)])
    yaw = np.arctan2(vel[1], vel[0])
    yaw_rate = (vel[0] * acc[1] - vel[1] * acc[0]) / (vel @ vel)
    c, s = np.cos(yaw), np.sin(yaw)
    body = np.array([[c, s], [-s, c]]) @ acc
    return np.concatenate((pos, vel, [yaw])), np.concatenate((body, [yaw_rate]))


@pytest.mark.parametrize("name", NEW_TOOLS)
def test_new_tools_registered_with_schema(tool_registry, name):
    desc = tool_registry.get(name)
    assert desc.summary
    assert desc.schema.inputs and {"x", "P"} <= set(desc.schema.outputs)
    if name.endswith("_step"):
        assert {"x", "P", "dt"} <= set(desc.schema.inputs)


def test_scale_factor_ekf_matches_upstream(tool_registry):
    name = "localization.ekf_velocity_correction_step"
    pred = tool_registry.invoke(name, None, x=SF_X0, P=SF_P0, u=US[0], jacobian="upstream")
    assert pred["x"] == pytest.approx(UPSTREAM_SF_PRED[0], rel=1e-12, abs=1e-12)
    assert np.asarray(pred["P"]) == pytest.approx(np.asarray(UPSTREAM_SF_PRED[1]), rel=1e-12,
                                                  abs=1e-12)
    x, P = SF_X0, SF_P0
    for u, z in zip(US, ZS, strict=True):
        out = tool_registry.invoke(name, None, x=x, P=P, u=u, z=z, jacobian="upstream")
        x, P = out["x"], out["P"]
    assert x == pytest.approx(UPSTREAM_SF[0], rel=1e-9, abs=1e-9)
    assert np.asarray(P) == pytest.approx(np.asarray(UPSTREAM_SF[1]), rel=1e-9, abs=1e-9)
    # The default Jacobian has the same mean prediction; the velocity variance
    # is Q[3][3] instead of accumulating.
    exact = tool_registry.invoke(name, None, x=SF_X0, P=SF_P0, u=US[0])
    assert exact["x"] == pred["x"]
    assert exact["P"][3][3] == pytest.approx(0.4 ** 2) and pred["P"][3][3] > 1.5
    assert exact["P"][3][0] == exact["P"][3][4] == 0.0
    assert exact["P"][4][4] == pytest.approx(pred["P"][4][4])


def _scale_factor_run(tool_registry, jacobian, seed):
    """Upstream's demo with realistic noise: the robot really moves at 0.9 v."""
    true_scale, dt = 0.9, 0.1
    rng = np.random.default_rng(seed)
    x_true, x_dr = np.zeros(3), np.zeros(3)
    x, P = [0.0, 0.0, 0.0, 0.0, 1.0], np.eye(5).tolist()
    truth, dead, est = [], [], []
    for _ in range(400):
        u = np.array([1.0, 0.1])
        ud = u + rng.standard_normal(2) * (0.1, math.radians(5.0))
        x_true = x_true + dt * np.array([true_scale * u[0] * math.cos(x_true[2]),
                                         true_scale * u[0] * math.sin(x_true[2]), u[1]])
        x_dr = x_dr + dt * np.array([ud[0] * math.cos(x_dr[2]), ud[0] * math.sin(x_dr[2]), ud[1]])
        z = (x_true[:2] + rng.standard_normal(2) * 0.1).tolist()  # matches the default R
        out = tool_registry.invoke("localization.ekf_velocity_correction_step", None, x=x, P=P,
                                   u=ud.tolist(), z=z, dt=dt, jacobian=jacobian)
        x, P = out["x"], out["P"]
        truth.append(x_true)
        dead.append(x_dr)
        est.append(x)
    return np.asarray(est), truth, dead, P


def test_scale_factor_ekf_finds_the_scale_and_beats_dead_reckoning(tool_registry):
    est, truth, dead, P = _scale_factor_run(tool_registry, "exact", seed=3)
    x = est[-1].tolist()
    assert est[100:, 4].mean() == pytest.approx(0.9, abs=0.02)
    assert P[4][4] < 0.2  # started at 1.0
    assert _rmse(est, truth) < 0.12
    assert _rmse(est, truth) < 0.1 * _rmse(dead, truth)
    # Upstream's Jacobian leaves the scale estimate biased with the same data.
    upstream = _scale_factor_run(tool_registry, "upstream", seed=3)[0]
    assert abs(upstream[100:, 4].mean() - 0.9) > 3 * abs(est[100:, 4].mean() - 0.9)
    # Without fixes the scale estimate is carried over and only its variance grows.
    coast = tool_registry.invoke("localization.ekf_velocity_correction_step", None, x=x, P=P,
                                 u=[1.0, 0.1])
    assert coast["x"][4] == x[4] and coast["P"][4][4] > P[4][4]
    assert math.dist(coast["x"][:2], x[:2]) == pytest.approx(0.1 * x[4], rel=1e-9)


def test_gps_imu_fusion_init(tool_registry):
    out = tool_registry.invoke("localization.gps_imu_fusion_init", None, position=[1.0, 2.0],
                               velocity=[0.5, -0.5], yaw=0.3)
    assert out["x"] == [1.0, 2.0, 0.5, -0.5, 0.3, 0.0, 0.0, 0.0]
    P = np.asarray(out["P"])
    assert P.shape == (8, 8) and np.count_nonzero(P - np.diag(np.diag(P))) == 0
    assert np.sqrt(np.diag(P)) == pytest.approx(
        [1.0, 1.0, 0.2, 0.2, math.radians(5.0), 0.1, 0.1, math.radians(1.0)])
    small = tool_registry.invoke("localization.gps_imu_fusion_init", None, yaw=4.0,
                                 estimate_bias=False, initial_std=[2.0] * 8)
    assert len(small["x"]) == 5 and np.asarray(small["P"]).shape == (5, 5)
    assert small["x"][4] == pytest.approx(4.0 - 2.0 * math.pi)  # wrapped to [-pi, pi)
    assert small["P"][2][2] == pytest.approx(4.0)


@pytest.mark.parametrize("n", [8, 5])
def test_gps_imu_fusion_matches_upstream(tool_registry, n):
    init = tool_registry.invoke("localization.gps_imu_fusion_init", None, position=GI_X0[:2],
                                velocity=GI_X0[2:4], yaw=GI_X0[4], estimate_bias=n == 8)
    x, P = GI_X0[:n], init["P"]
    assert init["x"][:5] == GI_X0[:5]
    for k in range(1, 26):
        out = tool_registry.invoke("localization.gps_imu_fusion_step", None, x=x, P=P,
                                   imu=_imu_at(k), gps=_gps_at(k) if k % 10 == 0 else None)
        x, P = out["x"], out["P"]
        if k == 1 and n == 8:
            assert x == pytest.approx(UPSTREAM_GI_PRED_X, rel=1e-12, abs=1e-12)
            assert np.diag(P) == pytest.approx(UPSTREAM_GI_PRED_P_DIAG, rel=1e-12)
    P = np.asarray(P)
    ref_x, ref_diag = (UPSTREAM_GI_X, UPSTREAM_GI_P_DIAG) if n == 8 else \
        (UPSTREAM_GI5_X, UPSTREAM_GI5_P_DIAG)
    assert x == pytest.approx(ref_x, rel=1e-9, abs=1e-12)
    assert np.diag(P) == pytest.approx(ref_diag, rel=1e-9)
    assert np.array_equal(P, P.T) and np.all(np.linalg.eigvalsh(P) > 0)
    if n == 8:
        for (i, j), value in UPSTREAM_GI_P_ENTRIES.items():
            assert P[i, j] == pytest.approx(value, rel=1e-8)


def test_gps_imu_fusion_wraps_yaw_and_integrates_acceleration(tool_registry):
    step = "localization.gps_imu_fusion_step"
    eye = (np.eye(8) * 0.1).tolist()
    out = tool_registry.invoke(step, None, x=[0.0, 0.0, 1.0, 0.0, 3.1, 0.0, 0.0, 0.0], P=eye,
                               imu=[0.0, 0.0, 2.0])
    assert out["x"][4] == pytest.approx(UPSTREAM_GI_WRAPPED_YAW, abs=1e-12)
    assert out["x"][:2] == pytest.approx([0.05, 0.0])
    # Heading +90 deg, 2 m/s^2 forward for 1 s from rest: 1 m along +y, 2 m/s.
    x, P = [0.0, 0.0, 0.0, 0.0, math.pi / 2, 0.0, 0.0, 0.0], eye
    for _ in range(100):
        out = tool_registry.invoke(step, None, x=x, P=P, imu=[2.0, 0.0, 0.0], dt=0.01)
        x, P = out["x"], out["P"]
    assert x[:4] == pytest.approx([0.0, 1.0, 0.0, 2.0], abs=1e-9)
    # A known accelerometer bias is subtracted before integrating.
    biased = tool_registry.invoke(step, None, x=[0.0] * 5 + [0.5, 0.0, 0.1], P=eye,
                                  imu=[0.5, 0.0, 0.1], dt=1.0)
    assert biased["x"][:5] == pytest.approx([0.0] * 5, abs=1e-12)
    # Dead reckoning only ever grows the position uncertainty; a fix shrinks it.
    assert P[0][0] > 0.1 and P[1][1] > 0.1
    fixed = tool_registry.invoke(step, None, x=x, P=P, imu=[0.0, 0.0, 0.0], gps=[0.3, 1.2],
                                 dt=0.01, gps_noise_std=0.01)
    assert fixed["x"][:2] == pytest.approx([0.3, 1.2], abs=5e-3)
    assert fixed["P"][0][0] < 2e-4


def test_gps_imu_fusion_reproduces_upstream_simulation(tool_registry):
    # simulate() of gps_imu_fusion.py: figure-eight truth, biased noisy IMU at
    # 20 Hz, GPS at 1 Hz with an outage from 20 s to 30 s, same draws (seed 0).
    step = "localization.gps_imu_fusion_step"
    dt, gps_std = 0.05, 0.8
    imu_std = np.array([0.1, 0.1, np.deg2rad(0.3)])
    rng = np.random.default_rng(0)
    times = np.arange(1001) * dt
    truth = np.array([_figure_eight(t)[0] for t in times])
    beliefs = {
        "bias": tool_registry.invoke("localization.gps_imu_fusion_init", None,
                                     position=truth[0, :2].tolist(),
                                     velocity=truth[0, 2:4].tolist(), yaw=float(truth[0, 4])),
        "no_bias": tool_registry.invoke("localization.gps_imu_fusion_init", None,
                                        position=truth[0, :2].tolist(),
                                        velocity=truth[0, 2:4].tolist(), yaw=float(truth[0, 4]),
                                        estimate_bias=False),
    }
    beliefs["dead"] = beliefs["no_bias"]
    square_error = {key: 0.0 for key in beliefs}
    for i in range(1, len(times)):
        imu = (_figure_eight(times[i - 1])[1] + GI_TRUE_BIAS + rng.normal(size=3) * imu_std)
        gps = None
        if i % 20 == 0:
            fix = truth[i, :2] + rng.normal(size=2) * gps_std
            if not 20.0 <= times[i] < 30.0:
                gps = fix.tolist()
        for key, belief in beliefs.items():
            beliefs[key] = tool_registry.invoke(step, None, x=belief["x"], P=belief["P"],
                                                imu=imu.tolist(),
                                                gps=None if key == "dead" else gps, dt=dt)
            square_error[key] += float(np.sum((np.asarray(beliefs[key]["x"][:2])
                                               - truth[i, :2]) ** 2))
    rmse = {key: math.sqrt(value / len(times)) for key, value in square_error.items()}
    assert rmse == pytest.approx(UPSTREAM_GI_SIM_RMSE, rel=1e-6)
    assert beliefs["bias"]["x"] == pytest.approx(UPSTREAM_GI_SIM_FINAL, rel=1e-6, abs=1e-8)
    assert beliefs["no_bias"]["x"] == pytest.approx(UPSTREAM_GI_SIM_FINAL_NO_BIAS, rel=1e-6)
    assert beliefs["dead"]["x"] == pytest.approx(UPSTREAM_GI_SIM_FINAL_DEAD, rel=1e-6)
    # Fusion beats IMU-only dead reckoning; estimating the biases beats assuming none.
    assert rmse["bias"] < 1.0 < 0.5 * rmse["no_bias"] < 0.1 * rmse["dead"]
    assert beliefs["bias"]["x"][5:] == pytest.approx(GI_TRUE_BIAS, abs=0.01)


def test_new_tools_invalid_arguments_raise(tool_registry):
    inv = tool_registry.invoke
    sf, gi = "localization.ekf_velocity_correction_step", "localization.gps_imu_fusion_step"
    eye5, eye8 = np.eye(5).tolist(), np.eye(8).tolist()
    with pytest.raises(ValueError):  # the plain 4-state belief is not accepted
        inv(sf, None, x=X0, P=P0, u=[1.0, 0.1])
    with pytest.raises(ValueError):
        inv(sf, None, x=SF_X0, P=eye5, u=[1.0])
    with pytest.raises(ValueError):
        inv(sf, None, x=SF_X0, P=eye5, u=[1.0, 0.1], dt=-0.1)
    with pytest.raises(ValueError):
        inv(sf, None, x=SF_X0, P=eye5, u=[1.0, 0.1], Q=np.eye(4).tolist())
    with pytest.raises(ValueError):
        inv(sf, None, x=SF_X0, P=eye5, u=[1.0, 0.1], z=[float("nan"), 0.0])
    with pytest.raises(ValueError):
        inv(sf, None, x=SF_X0, P=eye5, u=[1.0, 0.1], jacobian="numeric")
    with pytest.raises(ValueError):  # 5 or 8 states only
        inv(gi, None, x=[0.0] * 6, P=np.eye(6).tolist(), imu=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError):  # covariance must match the state
        inv(gi, None, x=[0.0] * 8, P=eye5, imu=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        inv(gi, None, x=[0.0] * 8, P=eye8, imu=[0.0, 0.0])
    with pytest.raises(ValueError):
        inv(gi, None, x=[0.0] * 8, P=eye8, imu=[0.0, 0.0, 0.0], gps=[1.0])
    with pytest.raises(ValueError):
        inv(gi, None, x=[0.0] * 8, P=eye8, imu=[0.0, 0.0, 0.0], dt=0.0)
    with pytest.raises(ValueError):
        inv(gi, None, x=[0.0] * 8, P=eye8, imu=[0.0, 0.0, 0.0], gps_noise_std=0.0)
    with pytest.raises(ValueError):
        inv(gi, None, x=[0.0] * 8, P=eye8, imu=[0.0, 0.0, 0.0], imu_noise_std=[0.1, -0.1, 0.1])
    with pytest.raises(ValueError):
        inv("localization.gps_imu_fusion_init", None, position=[0.0])
    with pytest.raises(ValueError):
        inv("localization.gps_imu_fusion_init", None, initial_std=[1.0] * 5)
