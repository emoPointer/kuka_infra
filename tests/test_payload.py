"""The tool payload model (model/payload.py): regressor against the point Jacobian, URDF gravity against MuJoCo,
recovery of a synthetic tool from the suggested poses, and the poses' clearances.

Needs mujoco:  pytest -q tests/test_payload.py
"""

import pytest

mujoco = pytest.importorskip("mujoco")
import numpy as np

from kuka_infra.model import payload as pid  # noqa: E402
from kuka_infra.fri import guard as wg  # noqa: E402
from test_guard import _mujoco_model, random_q  # noqa: E402

TOOL = np.array([1.12, -0.012, -0.004, 0.085])  # m [kg], centre of mass [m] in the flange frame
# conservative axisymmetric envelope of coupling + 2F-85 (any opening) + D405 mount + D405 in the
# flange frame (z [mm], max radius [mm]), from the CAD assembly; coupling assumed flat on the flange
TOOL_ENVELOPE_MM = [(0, 38), (10, 67), (20, 70), (30, 89), (40, 108), (60, 108), (60, 95), (70, 88), (80, 71),
                    (90, 73), (100, 75), (110, 76), (120, 69), (130, 57), (160, 57), (160, 46), (170, 30), (207, 30)]


def tool_weight_torque(q, theta):
    """tau = J_c^T (m g) via the guard's point Jacobian at the centre of mass."""
    rots, origins, axes = wg.link_frames(q)
    com = origins[7] + rots[7] @ (theta[1:] / theta[0])
    return wg.point_jacobian(origins, axes, com, 7).T @ (theta[0] * pid.G)


def test_regressor_matches_point_jacobian():
    for q in random_q(np.random.default_rng(0), 20):
        np.testing.assert_allclose(pid.regressor(q) @ TOOL, tool_weight_torque(q, TOOL), atol=1e-12)


def test_gravity_torque_matches_mujoco(tmp_path):
    model = _mujoco_model(tmp_path)
    data = mujoco.MjData(model)
    links = pid.load_links()
    for q in random_q(np.random.default_rng(1), 20):
        data.qpos[:] = q
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(pid.gravity_torque(q, links), data.qfrc_bias, atol=1e-6)


def _synthetic(noise, offsets, seed=2):
    rng = np.random.default_rng(seed)
    Q = np.radians(pid.SUGGESTED_POSES)
    ext = np.array([tool_weight_torque(q, TOOL) for q in Q]) + offsets + rng.normal(0, noise, (len(Q), 7))
    return Q, ext, rng


def test_fit_external_recovers_the_tool():
    Q, ext, _ = _synthetic(0.05, 0.0)
    fit = pid.fit_external(Q, ext)
    assert abs(fit["mass_kg"] - TOOL[0]) < 0.01
    np.testing.assert_allclose(fit["com_m"], TOOL[1:] / TOOL[0], atol=0.003)
    offsets = np.array([0.1, -0.15, 0.05, 0.1, -0.05, 0.02, -0.03])
    Q, ext, _ = _synthetic(0.05, offsets)
    fit = pid.fit_external(Q, ext, offsets=True)
    assert abs(fit["mass_kg"] - TOOL[0]) < 3 * fit["mass_sigma_kg"] + 0.01
    np.testing.assert_allclose(fit["offsets_nm"], offsets, atol=0.1)


def test_fit_measured_recovers_scale_tool_and_offsets():
    links = pid.load_links()
    offsets = np.array([0.3, -0.5, 0.2, 0.4, -0.1, 0.05, -0.2])
    Q, ext, rng = _synthetic(0.0, 0.0)
    scale = 1.04
    tau = np.array([scale * (pid.gravity_torque(q, links) - e) for q, e in zip(Q, ext)])
    tau += offsets + rng.normal(0, 0.05, tau.shape)
    fit = pid.fit_measured(Q, tau, links)
    assert abs(fit["scale"] - scale) < 0.01
    assert abs(fit["mass_kg"] - TOOL[0]) < 0.05
    # the J2 offset trades off against the gravity scale over these poses: a diagnostic, not a calibration
    np.testing.assert_allclose(fit["offsets_nm"], offsets, atol=0.25)


def test_suggested_poses_are_safe_and_informative():
    ring = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    tool = np.array([[r * np.cos(a), r * np.sin(a), z] for z, r in TOOL_ENVELOPE_MM for a in ring]) / 1000
    guard = wg.WorkspaceGuard(tool=False)  # jogged, not guarded: flange in the box; the tool is checked below
    for pose in pid.SUGGESTED_POSES:
        q = np.radians(pose)
        assert np.all(np.abs(q) < wg.Q_LIMIT - np.radians(10)), pose
        assert guard.reset(q), pose  # flange in the x/y box, flange and links above the floor
        assert wg.WorkspaceGuard().update(q, np.zeros(7)).margins["tool floor"] > 0.09, pose
        p, R = wg.flange_pose(q)
        assert (p + tool @ R.T)[:, 2].min() > 0.09, pose
    for a, b in zip(pid.SUGGESTED_POSES, pid.SUGGESTED_POSES[1:]):
        assert np.count_nonzero(np.subtract(a, b)) <= 4  # few joints per jog step
    A = np.vstack([pid.regressor(q) for q in np.radians(pid.SUGGESTED_POSES)])
    sigma = np.sqrt(np.diag(np.linalg.inv(A.T @ A))) * 0.15  # 0.15 Nm torque noise
    assert sigma[0] < 0.01 and np.all(sigma[1:] / TOOL[0] < 0.008)  # 10 g, 8 mm
