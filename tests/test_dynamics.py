"""model/dynamics.py against MuJoCo (an independent implementation): regressor = mj_inverse, M = mj_fullM, the
fast RNEA = regressor, base parameters, physical consistency, model JSON.

Needs mujoco:  pytest -q tests/test_dynamics.py
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

mujoco = pytest.importorskip("mujoco")
from kuka_infra.model import dynamics as dyn  # noqa: E402
import mujoco_reference  # noqa: E402
from kuka_infra.fri import guard as wg  # noqa: E402

TOOL = (1.1195, np.array([-0.0057, -0.0013, 0.0849]), np.array([[0.0034, 0.0001, 0.0002], [0.0001, 0.0035, 0.0],
                                                              [0.0002, 0.0, 0.0014]]))


def mj(links=None, tool=TOOL):
    model = mujoco_reference.build_model(links=links, tool=tool)
    return model, mujoco.MjData(model)


def samples(n, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-wg.Q_LIMIT, wg.Q_LIMIT, (n, 7)), rng.normal(0, 2, (n, 7)), rng.normal(0, 5, (n, 7))


@pytest.mark.parametrize("perturbed", [None, 4])
def test_regressor_and_mass_matrix_match_mujoco(perturbed):
    links = mujoco_reference.perturbed_links(perturbed) if perturbed is not None else dyn.urdf_links()
    model, data = mj(links)
    pi = np.concatenate([dyn.link_params(*link) for link in links])
    pi[60:] += dyn.tool_params(*TOOL)
    rbm = dyn.RigidBodyModel(pi)
    Q, Qd, Qdd = samples(100, 1)
    Y = dyn.regressor(Q, Qd, Qdd)
    M_mj = np.zeros((7, 7))
    worst_tau = worst_M = worst_rnea = 0.0
    for q, qd, qdd, y in zip(Q, Qd, Qdd, Y):
        data.qpos[:], data.qvel[:], data.qacc[:] = q, qd, qdd
        mujoco.mj_inverse(model, data)
        worst_tau = max(worst_tau, np.abs(y @ pi - data.qfrc_inverse).max())
        mujoco_reference.full_mass(model, data, M_mj)
        worst_M = max(worst_M, np.abs(rbm.mass_matrix(q) - M_mj).max())
        worst_rnea = max(worst_rnea, np.abs(rbm.rnea(q, qd, qdd) - y @ pi).max())
    print(f"max |Y pi - mj_inverse| {worst_tau:.1e} Nm, |M - mj_fullM| {worst_M:.1e}, |rnea - Y pi| {worst_rnea:.1e}")
    assert worst_tau < 1e-10 and worst_M < 1e-12 and worst_rnea < 1e-10


def test_gravity_coriolis_and_inverse_dynamics_parts():
    model, data = mj()
    rbm = dyn.RigidBodyModel.from_urdf(tool=TOOL)
    Q, Qd, Qdd = samples(30, 2)
    for q, qd in zip(Q, Qd):
        data.qpos[:], data.qvel[:] = q, qd
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(rbm.gravity(q) + rbm.coriolis(q, qd), data.qfrc_bias, atol=1e-10)
    np.testing.assert_allclose(rbm.inverse_dynamics(Q, Qd, Qdd, friction=False),
                               dyn.regressor(Q, Qd, Qdd) @ rbm.pi, atol=1e-10)
    # the payload gravity convention: holding torque of the bare links
    from kuka_infra.model import payload

    bare = dyn.RigidBodyModel.from_urdf()
    for q in Q[:5]:
        np.testing.assert_allclose(bare.gravity(q), payload.gravity_torque(q, payload.load_links()), atol=1e-12)
        # tool weight: what payload.regressor gives, with the opposite (drive) sign
        tool_only = dyn.RigidBodyModel(np.r_[np.zeros(60), dyn.tool_params(*TOOL)])
        theta = TOOL[0] * np.r_[1.0, TOOL[1]]
        np.testing.assert_allclose(tool_only.gravity(q), -payload.regressor(q) @ theta, atol=1e-12)


def test_batch_frames_and_cross():
    Q = samples(20, 3)[0]
    rots, origins, axes = dyn.batch_frames(Q)
    for k, q in enumerate(Q):
        r, o, a = wg.link_frames(q)
        np.testing.assert_allclose(rots[k], np.array(r), atol=1e-14)
        np.testing.assert_allclose(origins[k], np.array(o), atol=1e-14)
        np.testing.assert_allclose(axes[k], np.array(a), atol=1e-14)
    a, b = np.random.default_rng(0).normal(size=(2, 5, 4, 3))
    np.testing.assert_allclose(dyn.cross(a, b), np.cross(a, b), atol=1e-15)


def test_base_parameters_reproduce_the_torques():
    from kuka_infra.identification import dynamics_fit as di

    base = di.base_parameters()
    assert base["rank"] == 43
    Q, Qd, Qdd = samples(200, 5)
    Y = dyn.regressor(Q, Qd, Qdd)
    for seed in range(3):
        pi = np.random.default_rng(seed).normal(size=70)  # any parameters, physical or not
        np.testing.assert_allclose(Y[:, :, base["index"]] @ (base["K"] @ pi), Y @ pi, atol=1e-9)
    # the dropped directions are invisible: K has full row rank, Y's null space is the rest
    assert np.linalg.matrix_rank(Y.reshape(-1, 70)) == 43


def test_physical_consistency_and_conversions():
    for m, c, Ic in dyn.urdf_links():
        pi = dyn.link_params(m, c, Ic)
        m2, c2, I2 = dyn.link_physical(pi)
        assert m2 == pytest.approx(m) and np.allclose(c2, c) and np.allclose(I2, Ic)
        assert np.linalg.eigvalsh(dyn.pseudo_inertia(pi))[0] > 0
    ok, _ = dyn.RigidBodyModel.placeholder().physical()
    assert ok
    bad = dyn.link_params(1.0, [0, 0, 0], np.diag([0.001, 0.001, 0.01]))  # violates the triangle inequality
    assert np.linalg.eigvalsh(dyn.pseudo_inertia(bad))[0] < 0


def test_model_json_round_trip(tmp_path):
    m = dyn.RigidBodyModel.placeholder()
    m.fc[:], m.fv[:], m.armature[:] = np.arange(7) * 0.1, 0.2, 0.05
    path = tmp_path / "model.json"
    m.save(path, identification={"note": "test"})
    m2 = dyn.RigidBodyModel.load(path)
    np.testing.assert_allclose(m2.pi, m.pi, atol=1e-12)
    np.testing.assert_allclose(m2.fc, m.fc)
    np.testing.assert_allclose(m2.armature, m.armature)
    assert m2.meta["identification"]["note"] == "test" and m2.meta["tool_in_link_7"]
    q = np.radians([0, 30, 0, -90, 0, 60, 0])
    np.testing.assert_allclose(m2.mass_matrix(q), m.mass_matrix(q), atol=1e-12)


def test_cycle_cost():
    import time

    m = dyn.RigidBodyModel.placeholder()
    q = np.radians([0, 30, 0, -90, 0, 60, 0])
    for name, f in (("mass_matrix", lambda: m.mass_matrix(q)), ("coriolis", lambda: m.coriolis(q, q))):
        f()
        t = time.perf_counter()
        for _ in range(300):
            f()
        cost = (time.perf_counter() - t) / 300
        print(f"{name}: {cost * 1e3:.3f} ms")
        assert cost < 3e-4
