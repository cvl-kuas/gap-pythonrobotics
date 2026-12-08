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
        out = tool_registry.invoke(f"localization.{name}_step", None, x=x, P=P, u=u, z=z)
        x, P = out["x"], out["P"]
    ref_x, ref_P = UPSTREAM[name]
    assert x == pytest.approx(ref_x, rel=1e-8, abs=1e-8)
    assert np.asarray(P) == pytest.approx(np.asarray(ref_P), rel=1e-8, abs=1e-8)


@pytest.mark.parametrize("name", ["ekf", "ckf"])
def test_predict_only_matches_upstream(tool_registry, name):
    out = tool_registry.invoke(f"localization.{name}_step", None, x=X0, P=P0, u=US[0], z=None)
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
