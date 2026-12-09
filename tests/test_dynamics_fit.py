"""identification/dynamics_fit.py proven on synthetic data: a perturbed 'true' robot simulated by MuJoCo (independent of the
regressor) along the excitation trajectories, logged in fri_excite's CSV format with encoder and torque
noise, sensor offsets and output-side friction; identification recovers its base parameters, predicts a
held-out trajectory at the noise level, and the physically consistent fit is consistent and as good.

Needs mujoco and scipy (cvxpy optional, else the log-Cholesky fallback is what runs):
    pytest -q tests/test_dynamics_fit.py
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

mujoco = pytest.importorskip("mujoco")
from kuka_infra import paths  # noqa: E402
from kuka_infra.identification import dynamics_fit as di  # noqa: E402
from kuka_infra.identification import excitation as ex  # noqa: E402
from kuka_infra.model import dynamics as dyn  # noqa: E402
import mujoco_reference  # noqa: E402

NOISE_TAU = 0.15  # Nm, joint torque sensor
FC = np.array([0.4, 0.5, 0.3, 0.3, 0.15, 0.12, 0.1])  # output-side (sensor-visible) friction of the truth
FV = np.array([0.6, 0.6, 0.4, 0.4, 0.2, 0.15, 0.1])
OFFSETS = np.array([0.3, -1.5, 0.2, 0.8, -0.1, 0.05, 0.02])  # sensor offsets (cf. J2 +7 / J4 -4 Nm mismatch)
TOOL_TRUE = (1.13, np.array([-0.004, -0.002, 0.081]), np.array([[0.0030, 0.0002, 0.0001], [0.0002, 0.0041, 0.0],
                                                                  [0.0001, 0.0, 0.0016]]))


@pytest.fixture(scope="module")
def truth():
    links = mujoco_reference.perturbed_links(11)
    model = mujoco_reference.build_model(links=links, tool=TOOL_TRUE)
    data = mujoco.MjData(model)

    def torque(Q, Qd, Qdd):
        out = np.empty_like(Q)
        for k, (q, qd, qdd) in enumerate(zip(Q, Qd, Qdd)):
            data.qpos[:], data.qvel[:], data.qacc[:] = q, qd, qdd
            mujoco.mj_inverse(model, data)
            out[k] = data.qfrc_inverse
        return out + FC * np.tanh(Qd / dyn.FRICTION_V_SMOOTH) + FV * Qd

    pi = np.concatenate([dyn.link_params(*link) for link in links])
    pi[60:] += dyn.tool_params(*TOOL_TRUE)
    return torque, pi


@pytest.fixture(scope="module")
def logs(truth, tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    trajs = [ex.load(paths.data("dynamics", f"excite_t1_s{k}.json")) for k in (0, 1)]
    return [di.simulate_log(tr, d / f"syn_{k}.csv", truth[0], noise_tau=NOISE_TAU, offsets=OFFSETS, seed=k)
            for k, tr in enumerate(trajs)]


@pytest.fixture(scope="module")
def result(logs):
    return di.identify([logs[0]], [logs[1]], physical="auto", verbose=True)


def test_base_parameters_are_recovered(truth, result):
    true_b = di.base_parameters()["K"] @ truth[1]
    est, std = np.array(result["pi_base"]), np.array(result["pi_base_std"])
    z = (est - true_b) / std
    print("base parameter errors in std:", np.round(z, 1).tolist())
    # the WLS covariance assumes white residuals, but low-pass filtering correlates neighbouring rows, so the
    # reported std is optimistic by a factor ~1.5-2: most within 4 of them, none beyond 8
    assert np.mean(np.abs(z) < 4) > 0.8 and np.all(np.abs(z) < 8)
    big = np.abs(true_b) > 0.05  # well-excited, sizeable parameters: within 5 %
    assert np.all(np.abs(est - true_b)[big] < 0.05 * np.abs(true_b)[big] + 4 * std[big])


def test_friction_and_offsets_are_recovered(result):
    f = result["sensor_friction"]
    np.testing.assert_allclose(f["viscous"], FV, atol=0.1)
    np.testing.assert_allclose(f["coulomb"], FC, atol=0.1)
    np.testing.assert_allclose(f["offset"], OFFSETS, atol=0.1)


def test_held_out_trajectory_is_predicted_at_the_noise_level(result):
    for v in result["validation"]:
        rms = np.array(v["rms_base_nm"])
        print("validation rms [Nm]:", np.round(rms, 3).tolist())
        assert np.all(rms < 2.0 * NOISE_TAU + 0.05)
        assert np.all(np.array(v["rms_physical_nm"]) < 2.0 * NOISE_TAU + 0.1)


def test_physical_fit_is_consistent_and_close(result, truth):
    model = result["model"]
    ok, eig = model.physical()
    assert ok, eig
    assert np.all(np.array(result["rms_train_physical_nm"]) < 1.2 * np.array(result["rms_train_base_nm"]) + 0.03)
    # what the OSC needs from it: the mass matrix (depends on the base parameters only) close to the truth's
    rng = np.random.default_rng(0)
    true_model = dyn.RigidBodyModel(truth[1])
    rel = []
    for _ in range(50):
        q = np.radians([0, 35, 0, -80, 0, 50, 0]) + rng.normal(0, 0.4, 7)
        Mt = true_model.mass_matrix(q)
        rel.append(np.linalg.norm(model.mass_matrix(q) - Mt) / np.linalg.norm(Mt))
    print(f"mass matrix relative error: median {np.median(rel):.3f}, max {np.max(rel):.3f} ({result['physical_method']})")
    assert np.median(rel) < 0.05 and np.max(rel) < 0.12


def test_known_tool_mode_and_min_norm(logs, truth, tmp_path):
    res = di.identify([logs[0]], physical="none", tool_mode="known", verbose=False)
    base = di.base_parameters()
    # with the (slightly wrong) payload subtracted, link 7's base parameters absorb the difference: the torque
    # prediction stays as good
    assert max(res["rms_train_base_nm"]) < 2 * NOISE_TAU
    pi = di.min_norm_standard(np.array(res["pi_base"]), base, dyn.urdf_parameters())
    np.testing.assert_allclose(base["K"] @ pi, res["pi_base"], atol=1e-9)
    path = tmp_path / "model.json"
    res["model"].save(path)
    loaded = dyn.RigidBodyModel.load(path)
    assert loaded.meta["identification"]["tool_mode"] == "known" and loaded.meta["includes_tool"]
