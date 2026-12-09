"""Pose math and the rate-limited setpoint (fri/setpoint.py), the tool-weight feedforward, configuration validation
(fri/config.py) and the UDP target transport (fri/targets.py). No hardware, no network beyond localhost.

    pytest -q tests/test_setpoint.py
"""
import time
from pathlib import Path

import numpy as np
import pytest

from kuka_infra.testing import mock_robot  # noqa: F401  (installs the fake pyfri if pyfri is missing)
from kuka_infra.fri import config, setpoint
from kuka_infra.fri import guard as wg
from kuka_infra.fri import targets as target_protocol
from kuka_infra.fri.impedance_core import tool_weight
from kuka_infra.model.payload import regressor
from test_excite import THETA

HOME = np.radians([0, 30, 0, -90, 0, 60, 0])
NO_MODEL = str(Path(__file__).resolve().parent / "no_such_model.json")  # -> placeholder model


def rand_rot(rng):
    return setpoint.rotation(rng.normal(size=3))


def test_rotvec_round_trip_and_near_pi():
    rng = np.random.default_rng(0)
    for _ in range(200):
        v = rng.normal(size=3)
        v *= rng.uniform(0, np.pi - 1e-3) / np.linalg.norm(v)
        np.testing.assert_allclose(setpoint.rotvec(setpoint.rotation(v)), v, atol=1e-9)
    for angle in (np.pi - 1e-5, np.pi - 1e-8, np.pi):
        v = angle * np.array([0.6, -0.48, 0.64])
        R = setpoint.rotation(v)
        np.testing.assert_allclose(setpoint.rotation(setpoint.rotvec(R)), R, atol=1e-6)
    R = rand_rot(rng)
    np.testing.assert_allclose(setpoint.quat_to_rot(setpoint.rot_to_quat(R)), R, atol=1e-12)


def test_pose_error_signs_and_saturation():
    R = rand_rot(np.random.default_rng(1))
    e_p, e_o = setpoint.pose_error(np.zeros(3), R, np.array([0.01, 0, 0]), setpoint.rotation([0, 0, 0.1]) @ R)
    np.testing.assert_allclose(e_p, [0.01, 0, 0])
    np.testing.assert_allclose(e_o, [0, 0, 0.1], atol=1e-12)  # rotate further about base z
    e_p, e_o = setpoint.pose_error(np.zeros(3), R, np.array([1.0, 0, 0]), setpoint.rotation([0, 0, 1.0]) @ R, 0.03, 0.25)
    assert np.linalg.norm(e_p) == pytest.approx(0.03) and np.linalg.norm(e_o) == pytest.approx(0.25)


def test_tool_weight_is_the_payload_regressor():
    rng = np.random.default_rng(3)
    for _ in range(20):
        q = HOME + rng.uniform(-0.5, 0.5, 7)
        np.testing.assert_allclose(tool_weight(wg.link_frames(q), THETA), regressor(q) @ THETA, atol=1e-12)
    assert not tool_weight(wg.link_frames(HOME), None).any()


def test_setpoint_rate_limit_clamp_and_stale():
    cfg = config.load(model=NO_MODEL)
    guard = wg.WorkspaceGuard(**config.guard_kwargs(cfg))
    sp = setpoint.Setpoint(cfg, guard)
    sp.reset([0.55, 0.0, 0.2], np.eye(3))
    P = [sp.p.copy()]
    for _ in range(400):
        P.append(sp.update(np.array([0.65, 0.0, 0.2]), np.eye(3), 0.0, 0.005)[0].copy())
    P = np.array(P)
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) / 0.005
    acc = np.abs(np.diff(v)) / 0.005
    # acceleration within 15 %: the last step snaps onto the goal with whatever distance is left
    assert v.max() <= cfg["setpoint_speed"] + 1e-9 and acc.max() <= cfg["setpoint_accel"] * 1.15
    assert np.allclose(P[-1], [0.65, 0, 0.2]) and P[:, 0].max() <= 0.65 + 1e-12  # arrives, never passes
    for _ in range(600):
        p, R = sp.update(np.array([0.30, 0.0, 0.2]), setpoint.rotation([0, 0, 1.0]), 0.01, 0.005)
    assert p[0] == pytest.approx(cfg["workspace"]["x"][0])  # clamped into the box
    assert np.linalg.norm(setpoint.rotvec(R)) == pytest.approx(1.0, abs=1e-9)
    p_hold = p.copy()
    p, _ = sp.update(np.array([0.70, 0.2, 0.3]), np.eye(3), cfg["target_timeout_s"] + 0.01, 0.005)
    assert sp.stale and np.allclose(p, p_hold) and not sp.velocity.any()


def test_config_floor_cannot_be_disabled_and_keys_are_checked():
    with pytest.raises(ValueError):
        config.load(floor={"z_min": -np.inf})
    with pytest.raises(KeyError):
        config.load(kp_pos=[1, 2, 3])
    with pytest.raises(KeyError):
        config.load(workspace={"z": [0, 1]})
    with pytest.raises(ValueError):
        config.load(tcp_speed_freeze=0.3)
    cfg = config.load(workspace={"x": [0.3, 0.9], "r_max": None})
    g = wg.WorkspaceGuard(**config.guard_kwargs(cfg))
    assert g.x == (0.3, 0.9) and g.r_max is None and g.z_min == wg.FLOOR_Z and g.finger_floor == wg.FINGER_FLOOR


def test_udp_latest_wins_without_blocking():
    rx = target_protocol.TargetReceiver("127.0.0.1", 0)
    port = rx.sock.getsockname()[1]
    tx = target_protocol.TargetSender("127.0.0.1", port)
    t0 = time.perf_counter()
    assert not rx.poll() and rx.latest is None  # nothing there: returns at once
    assert time.perf_counter() - t0 < 0.005
    for k in range(20):
        tx.send([0.5 + 0.001 * k, 0, 0.2], [1, 0, 0, 0], gripper=(k, 128, 64))
    tx.sock.sendto(target_protocol.pack(5, [9, 9, 9]), ("127.0.0.1", port))  # late, out of order
    tx.sock.sendto(b"junk", ("127.0.0.1", port))
    time.sleep(0.01)
    t0 = time.perf_counter()
    assert rx.poll()
    assert time.perf_counter() - t0 < 0.002
    assert rx.latest.seq == 20 and rx.latest.position[0] == pytest.approx(0.519)
    assert rx.latest.flags & target_protocol.POSE and rx.latest.flags & target_protocol.GRIPPER
    assert rx.rejected == 1 and rx.received == 21
    assert 0 <= rx.age() < 0.1
    tx.send([0.6, 0, 0.2], reset=True)
    time.sleep(0.005)
    rx.poll()
    assert rx.latest.flags & target_protocol.RESET
    tx.close()
    rx.close()
