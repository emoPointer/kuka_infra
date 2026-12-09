"""The workspace guard (fri/guard.py): kinematics against the URDF, check points against the collision meshes, guard
logic, and closed-loop MuJoCo runs that emulate DrakeFRITorqueDriver (needs mujoco and trimesh: the dev extra).

    pytest -q tests/test_guard.py
"""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from kuka_infra.fri import guard as wg
from kuka_infra.model.payload import URDF

mujoco = pytest.importorskip("mujoco")
trimesh = pytest.importorskip("trimesh")

from mujoco_reference import full_mass  # noqa: E402
LINKS = [f"iiwa_link_{k}" for k in range(1, 8)] + ["iiwa_link_flange"]
STIFFNESS = np.array([1000, 1000, 1000, 500, 500, 500, 500.0])  # DrakeFRITorqueDriver joint impedance
DOWN = np.radians([0, 50, 0, -90, 0, 40, 0])
# straight far edge, one floor for everything and the y box, as before 2026-10-29: the box-logic tests
BOX = dict(x=(0.433, 0.680), y=(-0.340, 0.340), r_max=None, finger_floor=None)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def _axis_angle(a, t):
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def urdf_frames(q):
    """Generic FK straight from the URDF joint elements: {link name: 4x4 pose}."""
    joints = {j.find("child").get("link"): j for j in ET.parse(URDF).getroot().iter("joint")}
    poses = {"iiwa_link_0": np.eye(4)}

    def pose(link):
        if link not in poses:
            j = joints[link]
            o = j.find("origin")
            A = np.eye(4)
            A[:3, :3] = _rpy(*[float(v) for v in (o.get("rpy") or "0 0 0").split()])
            A[:3, 3] = [float(v) for v in o.get("xyz").split()]
            T = pose(j.find("parent").get("link")) @ A
            if j.get("type") == "revolute":
                R = np.eye(4)
                R[:3, :3] = _axis_angle(np.array([float(v) for v in j.find("axis").get("xyz").split()]),
                                        q[int(j.get("name")[-1]) - 1])
                T = T @ R
            poses[link] = T
        return poses[link]

    return {link: pose(link) for link in LINKS}


def random_q(rng, n):
    return rng.uniform(-wg.Q_LIMIT, wg.Q_LIMIT, size=(n, 7))


def test_link_frames_match_urdf():
    for q in random_q(np.random.default_rng(0), 200):
        rots, origins, _ = wg.link_frames(q)
        ref = urdf_frames(q)
        for i, link in enumerate(LINKS):
            np.testing.assert_allclose(origins[i], ref[link][:3, 3], atol=1e-12)
            np.testing.assert_allclose(rots[i], ref[link][:3, :3], atol=1e-12)


def test_point_jacobian_matches_finite_difference():
    rng = np.random.default_rng(1)
    for q in random_q(rng, 20):
        local = rng.normal(size=3) * 0.05
        for frame in range(8):
            rots, origins, axes = wg.link_frames(q)
            J = wg.point_jacobian(origins, axes, origins[frame] + rots[frame] @ local, frame)
            for j in range(7):
                dq = np.zeros(7)
                dq[j] = 1e-6
                r1, o1, _ = wg.link_frames(q + dq)
                r0, o0, _ = wg.link_frames(q - dq)
                fd = ((o1[frame] + r1[frame] @ local) - (o0[frame] + r0[frame] @ local)) / 2e-6
                np.testing.assert_allclose(J[:, j], fd, atol=1e-7)


def test_lowest_check_point_is_lowest_mesh_point():
    guard = wg.WorkspaceGuard(tool=False, **BOX)
    meshes = {}
    for link in ET.parse(URDF).getroot().iter("link"):
        if link.get("name") in [f"iiwa_link_{k}" for k in range(2, 8)]:
            c = link.find("collision")
            meshes[link.get("name").replace("iiwa_", "")] = (
                trimesh.load(URDF.parent / c.find("geometry/mesh").get("filename")).vertices
                + np.array(c.find("origin").get("xyz").split(), dtype=float))
    for q in random_q(np.random.default_rng(2), 200):
        margins = guard.update(q, np.zeros(7)).margins
        ref = urdf_frames(q)
        for name, verts in meshes.items():
            T = ref["iiwa_" + name]
            assert margins[f"{name} floor"] == pytest.approx((verts @ T[:3, :3].T + T[:3, 3])[:, 2].min(), abs=1e-12)


def test_tool_points_cover_the_tool_at_any_rotation():
    """Pointing down, the lowest tool point is the full tool length below the flange, for every J7."""
    points = np.load(wg.POINTS_FILE)
    tool = np.r_[points["tool"], points["fingers"]]
    length = tool[:, 2].max()
    assert points["fingers"][:, 2].max() == length > points["tool"][:, 2].max() + 0.05  # the tips are the fingers
    assert length == pytest.approx(0.1595 + 0.014, abs=0.001)  # measured open tips + CAD closing travel
    guard = wg.WorkspaceGuard(**BOX)
    for q7 in np.radians(np.arange(-170, 171, 17)):
        q = DOWN.copy()
        q[6] = q7
        p, _ = wg.flange_pose(q)
        margins = guard.update(q, np.zeros(7)).margins
        assert min(margins["tool floor"], margins["fingers floor"]) == pytest.approx(p[2] - length, abs=1e-6)
    # tilted: the revolved hull reaches lower than the flange-axis tip, and the same for every J7
    q = DOWN.copy()
    q[5] -= np.radians(40)
    lows = []
    for q7 in np.radians([0, 45, 90, 135]):
        q[6] = q7
        p, R = wg.flange_pose(q)
        margins = guard.update(q, np.zeros(7)).margins
        lows.append(min(margins["tool floor"], margins["fingers floor"]))
        assert lows[-1] < p[2] - length * abs(R[2, 2]) - 0.01  # fingertip radius, not just the axis tip
    assert np.ptp(lows) < 0.002


def test_tool_guard_boxes_the_gripper_tcp():
    """x/y limits apply to the fingertip TCP, not the flange: tilting the tool forward moves it out."""
    tcp = np.array(wg.TOOL_TCP)
    q = ik_down(np.array([0.50, 0.0, 0.40]), tcp=tcp)
    with_tool, bare = wg.WorkspaceGuard(**BOX), wg.WorkspaceGuard(tool=False, **BOX)
    assert with_tool.reset(q) and bare.reset(q)
    rots, origins, _ = wg.link_frames(q)
    np.testing.assert_allclose(origins[7] + rots[7] @ tcp, [0.50, 0.0, 0.40], atol=1e-9)
    tilted = q.copy()
    tilted[5] -= np.radians(45)  # flange swings forward about 0.11 m, the TCP about 0.24 m
    rots, origins, _ = wg.link_frames(tilted)
    flange, tip = origins[7], origins[7] + rots[7] @ tcp
    assert flange[0] < BOX["x"][1] < tip[0] - wg.BAND_XY
    assert not bare.update(tilted, np.zeros(7)).frozen
    status = with_tool.update(tilted, np.zeros(7))
    assert status.frozen and status.reason.startswith("TCP x_max")


def ik_down(target, q0=DOWN, tcp=np.zeros(3)):
    """Flange-down IK by damped least squares (test helper)."""
    q = q0.copy()
    for _ in range(300):
        rots, origins, axes = wg.link_frames(q)
        p = origins[7] + rots[7] @ tcp
        e = np.r_[target - p, np.cross(rots[7][:, 2], [0, 0, -1.0])]
        J = np.vstack([wg.point_jacobian(origins, axes, p, 7), np.array(axes).T])
        q = q + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
    assert np.linalg.norm(e) < 1e-9
    return q


def test_freeze_reset_clamp():
    guard = wg.WorkspaceGuard(tool=False, **BOX)
    inside = ik_down(np.array([0.55, 0.0, 0.20]))
    status = guard.update(inside, np.zeros(7))
    assert not status.frozen and not status.tau_wall.any()
    assert status.margins["TCP x_max"] == pytest.approx(0.13) and status.margins["TCP floor"] == pytest.approx(0.20)
    # fast enough toward x_max to pass the hard limit (boundary + band) before stopping -> freeze, latched
    rots, origins, axes = wg.link_frames(inside)
    J = wg.point_jacobian(origins, axes, origins[7], 7)
    qd = np.linalg.pinv(J) @ np.array([0.6, 0, 0])
    assert guard.update(inside, qd).frozen and "would stop" in guard.reason
    assert guard.update(inside, np.zeros(7)).frozen
    assert guard.reset(inside) and not guard.update(inside, np.zeros(7)).frozen
    # in the wall band: no freeze; beyond the hard limit: frozen, reset refused
    assert not guard.update(ik_down(np.array([0.70, 0.0, 0.20])), np.zeros(7)).frozen
    outside = ik_down(np.array([0.72, 0.0, 0.20]))
    assert guard.update(outside, np.zeros(7)).frozen and guard.reason == "TCP x_max: 40 mm outside"
    assert not guard.reset(outside)
    np.testing.assert_allclose(guard.clamp_target([0.9, -0.5, -0.1]), [0.68, -0.34, 0.0])


def test_reset_answers_inside_even_if_never_frozen():
    guard = wg.WorkspaceGuard(tool=False, **BOX)
    assert not guard.reset(ik_down(np.array([0.72, 0.0, 0.20])))  # outside x_max, never frozen
    assert not guard.frozen and guard.reset(ik_down(np.array([0.55, 0.0, 0.20])))


def test_wall_only_outside_the_boundary():
    guard = wg.WorkspaceGuard(tool=False, **BOX)
    for target in ([0.665, 0, 0.2], [0.55, 0.33, 0.2], [0.55, 0, 0.015], [0.44, -0.335, 0.005]):
        status = guard.update(ik_down(np.array(target)), np.zeros(7))
        assert not status.frozen and not status.tau_wall.any(), target
    for target, face, direction in [([0.695, 0, 0.2], "TCP x_max", [-1, 0, 0]), ([0.55, 0.355, 0.2], "TCP y_max", [0, -1, 0]),
                                    ([0.415, -0.2, 0.1], "TCP x_min", [1, 0, 0])]:
        q = ik_down(np.array(target))
        status = guard.update(q, np.zeros(7))
        assert not status.frozen and -guard.band_xy < status.margins[face] < 0
        rots, origins, axes = wg.link_frames(q)
        J = wg.point_jacobian(origins, axes, origins[7], 7)
        force = np.linalg.pinv(J.T) @ status.tau_wall  # the wall torque as a TCP force points back in
        assert force @ np.array(direction) > 0.99 * np.linalg.norm(force)
        assert np.linalg.norm(force) == pytest.approx(guard.k_wall * -status.margins[face], rel=1e-6)
    # no wall band below the floor: below z_min is already the hard limit
    assert guard.update(ik_down(np.array([0.55, 0, -0.005])), np.zeros(7)).frozen and "floor" in guard.reason


def test_retreat_step_moves_back_inside():
    guard = wg.WorkspaceGuard(tool=False, **BOX)
    q = ik_down(np.array([0.70, 0.1, 0.20]))
    assert not guard.retreat_step(ik_down(np.array([0.60, 0.1, 0.20])), 0.005).any()
    rots, origins, axes = wg.link_frames(q)
    v = wg.point_jacobian(origins, axes, origins[7], 7) @ guard.retreat_step(q, 0.005) / 0.005
    np.testing.assert_allclose(v, [-0.01, 0, 0], atol=2e-4)


def test_retreat_lifts_a_low_tool_straight_up_without_tilting():
    """On the real robot (2026-10-29) a low tool used to be lifted with the TCP pinned, i.e. by tilting,
    which only drops the other side of the revolved tool hull: the command dithered and the retreat
    aborted. Now the flange moves straight up with its orientation held, and the lowest point rises."""
    guard = wg.WorkspaceGuard(**BOX)
    q = ik_down(np.array([0.55, 0.25, 0.1736 - 0.002]))  # tool hull 2 mm below z = 0
    assert guard.update(q, np.zeros(7)).margins["fingers floor"] < 0
    R0 = wg.flange_pose(q)[1]
    rots, origins, axes = wg.link_frames(q)
    dq = guard.retreat_step(q, 0.005)
    v = wg.point_jacobian(origins, axes, origins[7] + rots[7] @ guard.tcp, 7) @ dq / 0.005
    w = np.array(axes).T @ dq / 0.005
    np.testing.assert_allclose(v, [0, 0, 0.01], atol=2e-4)
    np.testing.assert_allclose(w, 0, atol=1e-4)
    lows = []
    for _ in range(4000):
        dq = guard.retreat_step(q, 0.005)
        if not dq.any():
            break
        q = q + dq
        lows.append(guard.update(q, np.zeros(7)).margins["fingers floor"])
    assert not dq.any() and lows[-1] >= 0.005 - 1e-4 and np.all(np.diff(lows) > -1e-6)
    assert np.abs(wg.flange_pose(q)[1] - R0).max() < 1e-3


def ik_axis(target, axis, q0=DOWN, tcp=np.zeros(3)):
    """IK for a flange position with the flange z axis along `axis` (test helper)."""
    q = q0.copy()
    for _ in range(400):
        rots, origins, axes = wg.link_frames(q)
        p = origins[7] + rots[7] @ tcp
        e = np.r_[target - p, np.cross(rots[7][:, 2], axis)]
        J = np.vstack([wg.point_jacobian(origins, axes, p, 7), np.array(axes).T])
        q = q + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
    assert np.linalg.norm(e) < 1e-9
    return q


def test_fingers_may_touch_the_table_but_not_the_body():
    """2026-10-29: the fingertips (and TCP) have the floor 10 mm under z = 0 (under the table, 4-8 mm
    under z = 0) plus a 15 mm wall band; the tool body, camera, flange and links keep z >= 0, no band."""
    guard = wg.WorkspaceGuard()
    tip = np.load(wg.POINTS_FILE)["fingers"][:, 2].max()
    zero = np.zeros(7)
    # closed tips on the table (z = -8 mm): free, no wall, and lowering at 0.1 m/s there does not freeze
    q = ik_down(np.array([0.55, 0.0, tip - 0.008]))
    status = guard.update(q, zero)
    assert not status.frozen and not status.tau_wall.any()
    assert status.margins["fingers floor"] == pytest.approx(0.002, abs=1e-6) and status.margins["tool floor"] > 0.05
    rots, origins, axes = wg.link_frames(q)
    down = np.linalg.pinv(wg.point_jacobian(origins, axes, origins[7], 7)) @ np.array([0, 0, -0.1])
    assert not guard.update(q, down).frozen
    # open tips on the table: the closed-finger points 14 mm lower, 10 mm into the band -> wall pushes up
    q = ik_down(np.array([0.55, 0.0, tip - 0.020]))
    status = guard.update(q, zero)
    assert not status.frozen and status.margins["fingers floor"] == pytest.approx(-0.010, abs=1e-6)
    rots, origins, axes = wg.link_frames(q)
    local = np.load(wg.POINTS_FILE)["fingers"]
    low = local[np.argmin(local @ rots[7][2])] @ rots[7].T + origins[7]
    J_low = wg.point_jacobian(origins, axes, low, 7)
    np.testing.assert_allclose(status.tau_wall, J_low.T @ [0, 0, guard.k_wall * 0.010], atol=1e-9)  # 15 N up
    # beyond the band (25 mm under z = 0): frozen
    assert wg.WorkspaceGuard().update(ik_down(np.array([0.55, 0.0, tip - 0.026])), zero).frozen
    # the body may not go under z = 0: tool horizontal, its lowest point (camera side) 2 mm under -> frozen
    body_r = np.hypot(*np.load(wg.POINTS_FILE)["tool"][:, :2].T).max()
    q = ik_axis(np.array([0.55, 0.0, body_r - 0.002]), np.array([1.0, 0, 0]))
    status = wg.WorkspaceGuard().update(q, zero)
    assert status.frozen and status.reason.startswith("tool floor") and status.margins["fingers floor"] > 0


def test_far_arc_replaces_the_straight_edge():
    guard = wg.WorkspaceGuard(tool=False)
    assert "TCP x_max" not in guard.update(ik_down(np.array([0.55, 0, 0.2])), np.zeros(7)).margins
    for x, y in [(0.75, 0.0), (0.675, 0.34), (0.70, 0.30)]:
        margin = guard.update(ik_down(np.array([x, y, 0.2])), np.zeros(7)).margins["TCP reach"]
        assert margin == pytest.approx(0.76 - np.hypot(x, y), abs=1e-9)
    # in the band the wall pushes the TCP radially back in, k x depth
    q = ik_down(np.array([0.70, 0.32, 0.20]))  # r = 0.7697: 9.7 mm outside
    status = guard.update(q, np.zeros(7))
    assert not status.frozen and status.margins["TCP reach"] == pytest.approx(0.76 - np.hypot(0.70, 0.32))
    rots, origins, axes = wg.link_frames(q)
    force = np.linalg.pinv(wg.point_jacobian(origins, axes, origins[7], 7).T) @ status.tau_wall
    assert force @ (-np.array([0.70, 0.32, 0]) / np.hypot(0.70, 0.32)) > 0.99 * np.linalg.norm(force)
    assert np.linalg.norm(force) == pytest.approx(guard.k_wall * -status.margins["TCP reach"], rel=1e-6)
    # beyond the band: frozen
    small = wg.WorkspaceGuard(tool=False, r_max=0.70)
    assert small.update(ik_down(np.array([0.70, 0.30, 0.20])), np.zeros(7)).frozen and small.reason.startswith("TCP reach")


def test_retreat_from_outside_the_arc_moves_radially_in():
    guard = wg.WorkspaceGuard(tool=False)
    q = ik_down(np.array([0.70, 0.32, 0.20]))
    for _ in range(4000):
        dq = guard.retreat_step(q, 0.005)
        if not dq.any():
            break
        q = q + dq
    p = wg.flange_pose(q)[0]
    assert not dq.any() and np.hypot(p[0], p[1]) == pytest.approx(0.755, abs=2e-4)
    assert np.arctan2(p[1], p[0]) == pytest.approx(np.arctan2(0.32, 0.70), abs=1e-3) and p[2] == pytest.approx(0.20, abs=1e-3)


def test_clamp_target_onto_the_arc():
    guard = wg.WorkspaceGuard(tool=False, x=(0.433, np.inf), y=(-0.34, 0.34), r_max=0.76)
    np.testing.assert_allclose(guard.clamp_target([0.80, 0.0, 0.1]), [0.76, 0, 0.1])
    c = guard.clamp_target([0.75, 0.40, -0.05])  # y clipped to 0.34, then pulled in along the radius
    assert np.hypot(c[0], c[1]) == pytest.approx(0.76) and np.arctan2(c[1], c[0]) == pytest.approx(np.arctan2(0.34, 0.75))
    assert c[1] < 0.34 and c[2] == 0
    np.testing.assert_allclose(guard.clamp_target([0.30, 0.0, 0.1]), [0.433, 0, 0.1])


def test_check_path():
    guard = wg.WorkspaceGuard(tool=False, **BOX)
    a, b = ik_down(np.array([0.50, -0.2, 0.15])), ik_down(np.array([0.62, 0.2, 0.10]))
    path = a + np.linspace(0, 1, 400)[:, None] * (b - a)
    ok, index, reason, worst = guard.check_path(path, 0.01)
    assert ok, reason
    ok, index, reason, _ = guard.check_path(np.r_[path, [ik_down(np.array([0.69, 0.2, 0.10]))]], 0.01)
    assert not ok and "x_max" in reason


def _mujoco_model(tmp_path):
    root = ET.parse(URDF).getroot()
    for link in root.iter("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    mj = ET.SubElement(root, "mujoco")
    ET.SubElement(mj, "compiler", meshdir=str(URDF.parent / "meshes/collision"), strippath="true",
                  discardvisual="true", fusestatic="false", balanceinertia="true")
    path = tmp_path / "iiwa.urdf"
    ET.ElementTree(root).write(path)
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = 0.001
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    assert [model.joint(i).name for i in range(model.njnt)] == [f"iiwa_A{k}" for k in range(1, 8)]
    return model


def run_closed_loop(model, q0, push, seconds, guard, retreat=False):
    """200 Hz client + 1 kHz plant emulating DrakeFRITorqueDriver: gravity compensated, joint spring
    K (q_cmd - q) and damping D (qd_cmd - qd) with D = 2 sqrt(K M_ii), plus the commanded torque.
    The client floats every joint (q_cmd = measured q) and commands J^T push(v) + the wall torque;
    a freeze holds the measured position with zero torque and, with `retreat`, moves the holding
    position back inside until the guard resets. Returns the per-tick margins and frozen flag."""
    data = mujoco.MjData(model)
    data.qpos[:] = q0
    mujoco.mj_forward(model, data)
    q_prev, qd_filt, q_cmd_prev, anchor, log = None, np.zeros(7), q0.copy(), None, []
    probe = wg.WorkspaceGuard(tool=False, **BOX)
    M = np.zeros((7, 7))
    for _ in range(int(seconds / 0.005)):
        q = data.qpos.copy()
        if q_prev is not None:
            qd_filt += 0.2 * ((q - q_prev) / 0.005 - qd_filt)
        q_prev = q
        status = guard.update(q, qd_filt)
        rots, origins, axes = wg.link_frames(q)
        J = wg.point_jacobian(origins, axes, origins[7], 7)
        if status.frozen:
            anchor = q.copy() if anchor is None else anchor
            if retreat:
                dq = guard.retreat_step(q, 0.005)
                if dq.any():
                    anchor = anchor + dq
                else:
                    guard.reset(q)
            q_cmd, tau_cmd = anchor, np.zeros(7)
        else:
            anchor = None
            q_cmd, tau_cmd = q, J.T @ push(J @ data.qvel) + status.tau_wall
        qd_cmd = (q_cmd - q_cmd_prev) / 0.005
        q_cmd_prev = q_cmd
        full_mass(model, data, M)
        damping = 2 * np.sqrt(STIFFNESS * np.diag(M))
        for _ in range(5):
            data.qfrc_applied[:] = (data.qfrc_bias + STIFFNESS * (q_cmd - data.qpos)
                                    + damping * (qd_cmd - data.qvel) + tau_cmd)
            mujoco.mj_step(model, data)
        log.append((probe.update(data.qpos, np.zeros(7)).margins, status.frozen))
    return log


def _min_margin(log, key):
    return min(m[key] for m, _ in log)


def test_closed_loop_slow_push_held_in_band(tmp_path):
    model = _mujoco_model(tmp_path)
    guard = wg.WorkspaceGuard(tool=False, **BOX)
    log = run_closed_loop(model, ik_down(np.array([0.60, 0.0, 0.20])),
                          lambda v: np.array([15.0, 0, 0]) - 150 * v, 3.0, guard)
    assert not any(frozen for _, frozen in log), guard.reason
    assert _min_margin(log, "TCP x_max") > -guard.band_xy
    assert log[-1][0]["TCP x_max"] == pytest.approx(-15 / guard.k_wall, abs=0.004)


def test_closed_loop_fast_push_freezes_before_hard_limit(tmp_path):
    model = _mujoco_model(tmp_path)
    guard = wg.WorkspaceGuard(tool=False, **BOX)
    log = run_closed_loop(model, ik_down(np.array([0.55, 0.0, 0.20])), lambda v: np.array([40.0, 0, 0]), 2.0, guard)
    assert guard.frozen and "would stop" in guard.reason
    assert _min_margin(log, "TCP x_max") > -guard.band_xy


def test_closed_loop_push_down_freezes_above_floor(tmp_path):
    model = _mujoco_model(tmp_path)
    guard = wg.WorkspaceGuard(tool=False, **BOX)
    log = run_closed_loop(model, ik_down(np.array([0.55, 0.0, 0.10])),
                          lambda v: np.array([0, 0, -15.0]) - 150 * v, 3.0, guard)
    assert guard.frozen and "floor" in guard.reason
    assert min(_min_margin(log, "TCP floor"), _min_margin(log, "flange floor")) >= 0


@pytest.mark.parametrize("start", [[0.72, 0.1, 0.20], [0.55, -0.38, 0.15], [0.55, 0.0, -0.01]])
def test_closed_loop_retreat_returns_inside(tmp_path, start):
    model = _mujoco_model(tmp_path)
    guard = wg.WorkspaceGuard(tool=False, **BOX)
    q0 = ik_down(np.array(start))
    log = run_closed_loop(model, q0, lambda v: np.zeros(3), 6.0, guard, retreat=True)
    assert log[0][1] and not guard.frozen
    assert min(log[-1][0].values()) >= 0
    # it moved back along the violated boundary's normal: the other TCP margins barely changed
    violated = [k for k, m in log[0][0].items() if m < 0]
    for key in ("TCP x_max", "TCP y_min", "TCP floor"):
        if key not in violated:
            assert log[-1][0][key] == pytest.approx(log[0][0][key], abs=0.005), key
