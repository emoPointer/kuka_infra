"""Offline tests of the deployment client: state packets (fri/state.py), fri_imp's state publishing, deploy/robot.py
Kuka / Gripper against local UDP sockets, cameras/stream.py Rectifier against CLab's, deploy_policy's conversions,
the placement view.

No robot, cameras or network (localhost UDP only); the comparisons with CLab run only where clab is importable
or CLAB_ROOT is set:
    pytest -q tests/test_robot_client.py
"""
import json
import os
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from kuka_infra import paths
from kuka_infra.testing import mock_robot as mock  # install fake pyfri before the client imports
from kuka_infra.deploy import session as deploy_pi05
from kuka_infra.fri import impedance
from kuka_infra.fri import config
from kuka_infra.fri import state as state_protocol
from kuka_infra.fri import targets as target_protocol
from kuka_infra.deploy.robot import (HOME_DEG, Kuka, RobotUnavailable, closure, quat_to_rot, rot_to_quat, rotation_angle,
                         tcp_pose)
from kuka_infra.fri.setpoint import rotation
from kuka_infra.gripper.robotiq_2f import COUNT_CLOSED, COUNT_OPEN, Status
from kuka_infra.fri.guard import TOOL_TCP, link_frames

HOME = np.radians(HOME_DEG)
GRIPPER = (0.01, 1.0, 0.0, 1, 1, 3, 3, 0, 0, 255, 227, 0)  # age ok errors act gto sta obj flt kflt request pos current


def random_rotations(n, seed=0):
    rng = np.random.default_rng(seed)
    out = [rotation(v) for v in rng.normal(size=(n, 3))]
    out += [rotation(np.pi * a / np.linalg.norm(a)) for a in rng.normal(size=(8, 3))]  # exactly pi
    out += [np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]), np.diag([-1.0, -1.0, 1.0]), np.eye(3)]
    return out


def publish(publisher, q=HOME, phase="run", gripper=GRIPPER, t_send=None, reason=""):
    publisher.publish(session=4, phase=phase, target_seq=3, freezes=0, fri_time=12.5, q=list(q), qd=[0.0] * 7,
                      q_cmd=list(q), tau_ext=[0.5] * 7, setpoint_p=[0.5, 0.0, 0.3], setpoint_R=np.eye(3).ravel(),
                      gripper=gripper, target_age=0.01, margin=0.2, reason=reason, t_send=t_send)


@pytest.fixture
def link():
    """A Kuka on free local ports, a publisher of its states and a receiver of its targets."""
    targets = target_protocol.TargetReceiver("127.0.0.1", 0)
    robot = Kuka(target_port=targets.sock.getsockname()[1], state_port=0, keepalive_s=0.3)
    publisher = state_protocol.StatePublisher("127.0.0.1", robot._receiver.sock.getsockname()[1])
    yield types.SimpleNamespace(robot=robot, publisher=publisher, targets=targets)
    robot.close()
    publisher.close()
    targets.close()


def drain(targets, wait=0.05):
    time.sleep(wait)
    got = []
    while True:
        try:
            got.append(target_protocol.unpack(targets.sock.recv(512), 0.0))
        except BlockingIOError:
            return got


def test_state_packet_roundtrip():
    data = state_protocol.pack(7, 4, "freeze", 9, 2, 3.25, range(7), [0.1] * 7, [0.2] * 7, [0.3] * 7, (1, 2, 3),
                          np.arange(9.0), GRIPPER, 0.04, 0.12, "guard: " + "x" * 80)
    assert len(data) == state_protocol.PACKET.size == 536
    s = state_protocol.unpack(data, 5.0)
    assert (s.seq, s.session, s.phase, s.target_seq, s.freezes, s.fri_time) == (7, 4, "freeze", 9, 2, 3.25)
    assert s.q == tuple(range(7)) and s.setpoint_R == tuple(range(9)) and s.gripper == GRIPPER
    assert s.reason == ("guard: " + "x" * 80)[:64] and s.target_age == 0.04 and s.t_arrival == 5.0
    empty = state_protocol.unpack(state_protocol.pack(1, 0, "wait", 0, 0, 0.0, [0] * 7, [0] * 7, [0] * 7, [0] * 7), 0.0)
    assert empty.gripper is None and np.isnan(empty.setpoint_p).all() and np.isnan(empty.target_age)
    assert state_protocol.unpack(b"OSC1" + data[4:], 0.0) is None


def test_quaternions():
    for R in random_rotations(200):
        q = rot_to_quat(R)
        assert q[0] >= 0 and np.isclose(np.linalg.norm(q), 1.0)
        assert np.allclose(quat_to_rot(q), R, atol=1e-12)
        assert rotation_angle(R, quat_to_rot(q)) < 1e-6


def test_closure_matches_the_sim_range():
    assert closure(COUNT_OPEN) == 0.0 and closure(COUNT_CLOSED) == 1.0
    assert closure(0) == 0.0 and closure(255) == 1.0 and 0.4 < closure(120) < 0.6


def test_state_targets_keepalive_reset_and_gripper(link):
    publish(link.publisher)
    s = link.robot.state()
    p, R = tcp_pose(HOME)
    rots, origins, _ = link_frames(HOME)
    assert np.allclose(s.tcp_p, origins[7] + rots[7] @ TOOL_TCP) and np.allclose(s.tcp_p, p)
    assert s.running and s.gripper.activated and s.gripper.closure == 1.0 and not s.gripper.moving
    assert np.allclose(s.setpoint_R, np.eye(3)) and s.tau_ext[0] == 0.5

    link.robot.move(p + [0.0, 0.0, 0.05], R)
    first = drain(link.targets, 0.01)
    assert len(first) == 1 and first[0].flags == target_protocol.POSE | target_protocol.POSTURE
    assert np.allclose(first[0].position, p + [0.0, 0.0, 0.05]) and np.allclose(quat_to_rot(first[0].quat), R)
    assert np.allclose(first[0].posture, HOME)
    repeats = drain(link.targets, 0.2)  # keepalive every 50 ms
    assert 2 <= len(repeats) <= 5 and all(t.position == first[0].position for t in repeats)
    drain(link.targets, 0.25)
    assert drain(link.targets, 0.2) == []  # keepalive_s 0.3 after the last move: silent

    link.robot.gripper.close()
    g = drain(link.targets, 0.01)
    assert len(g) == 1 and g[0].flags & target_protocol.GRIPPER and g[0].gripper == (255.0, 128.0, 64.0)
    assert g[0].position == first[0].position  # the pose rides along
    link.robot.gripper.command(1.0)
    assert drain(link.targets)[-1].gripper == (0.0, 128.0, 64.0)

    link.robot.reset()
    r = drain(link.targets, 0.2)
    assert len(r) == 1 and r[0].flags & target_protocol.RESET and not r[0].flags & target_protocol.POSE  # once, pose dropped


def test_stale_state_and_move_and_wait(link):
    with pytest.raises(RobotUnavailable):
        link.robot.state()
    publish(link.publisher, t_send=time.time() - 0.5)
    with pytest.raises(RobotUnavailable):
        link.robot.state()
    publish(link.publisher)
    p, R = tcp_pose(HOME)
    assert link.robot.move_and_wait(p, R, timeout=0.5).running  # already there
    publish(link.publisher)
    with pytest.raises(TimeoutError):
        link.robot.move_and_wait(p + [0.1, 0.0, 0.0], R, timeout=0.05)


def publishing_fri_imp(monkeypatch, receiver, publisher, gripper=None, on_cycle=lambda: None):
    """fri_imp's client on the fake FRI, publishing to `publisher`; the receiver is polled every cycle, as a reader
    keeping up: a full socket buffer drops the NEW datagrams."""
    clock = mock.Clock()
    mock.patch_time(clock, impedance)
    patched = impedance.time
    impedance.time = time
    monkeypatch.setattr(impedance, "time", patched)
    cfg = config.load()
    model, _ = impedance.load_model(cfg)
    payload = json.loads(Path(cfg["payload"]).read_text())
    theta = payload["mass_kg"] * np.r_[1.0, payload["com_flange_m"]]
    targets = mock.ScriptedTargets(clock)
    c = impedance.ImpClient(cfg, model, theta, targets, types.SimpleNamespace(hold_seconds=0.1, hands_off_nm=1.5),
                            gripper, None, publisher)
    state = mock.FakeState(HOME, mode=mock.fri.EClientCommandMode.TORQUE,
                           control=mock.fri.EControlMode.JOINT_IMP_CONTROL_MODE)

    def extra(h):
        receiver.poll()
        on_cycle()

    return c, state, mock.Harness(c, state, mock.PositionPlant(theta=theta, lag=0.005), clock, extra=extra)


def test_fri_imp_publishes_its_state(monkeypatch):
    receiver = state_protocol.StateReceiver("127.0.0.1", 0)
    publisher = state_protocol.StatePublisher("127.0.0.1", receiver.sock.getsockname()[1])
    try:
        c, state, h = publishing_fri_imp(monkeypatch, receiver, publisher)
        h.monitor(0.02)
        receiver.poll()
        assert receiver.latest.phase == "wait" and np.isnan(receiver.latest.setpoint_p).all()
        h.activate()
        h.run(2.0)
        assert c.phase == "run"
        receiver.poll()
        s = receiver.latest
        assert s.phase == "run" and s.session == int(mock.fri.ESessionState.COMMANDING_ACTIVE)
        assert np.allclose(s.q, state.q, atol=1e-6) and s.gripper is None and publisher.dropped == 0
        assert np.allclose(np.reshape(s.setpoint_R, (3, 3)), c.setpoint.R) and np.allclose(s.setpoint_p, c.setpoint.p)
    finally:
        receiver.close()
        publisher.close()


def test_a_missed_gripper_read_is_not_a_missing_gripper(monkeypatch):
    """GripperProcess.status() gives None when its read meets the writer. Published as is, every state for the next
    50 ms says "no gripper": deploy_policy died on one of them on the real robot, in its third episode."""

    class MissingReads:
        polls = 0

        def status(self):
            self.polls += 1
            if self.polls == 1 or self.polls % 5 == 0:  # the first: before the first poll, None is the truth
                return None
            return 0.01, True, 0, Status(1, 1, 3, 3, 0, 0, 0, 13, 0)

    receiver = state_protocol.StateReceiver("127.0.0.1", 0)
    publisher = state_protocol.StatePublisher("127.0.0.1", receiver.sock.getsockname()[1])
    gripper, seen = MissingReads(), []
    try:
        c, _, h = publishing_fri_imp(monkeypatch, receiver, publisher, gripper,
                                     lambda: seen.append(receiver.latest.gripper if receiver.latest else "none yet"))
        h.monitor(0.02)
        h.activate()
        h.run(2.0)
        assert c.phase == "run" and gripper.polls > 20
        published = [g for g in seen if g != "none yet"]
        first = next(i for i, g in enumerate(published) if g is not None)
        assert first > 0, "before the first poll nothing is known"
        assert all(g is not None for g in published[first:]), "a missed read reached the client"
        assert c.gripper_pos == 13  # the CSV keeps the position too
    finally:
        receiver.close()
        publisher.close()


def test_rectifier_matches_clab():
    clab = pytest.importorskip("clab.robots.kuka.calibration")
    from kuka_infra.cameras import stream as rs_cameras

    for name, (_, file) in rs_cameras.CAMERAS.items():
        assert (clab.CALIBRATION / file).read_text() == (rs_cameras.CALIBRATION / file).read_text(), \
            "calibration/%s is stale: copy it from CLab" % file
        record = rs_cameras.load_calibration(name)
        stream = dict(record["intrinsics"], fx=record["intrinsics"]["fx"] * 1.001, ppx=record["intrinsics"]["ppx"] + 1)
        ours, theirs = rs_cameras.Rectifier(record["intrinsics"], stream, 320, 180), clab.Rectifier(name, stream, 320, 180)
        assert np.array_equal(ours.map_x, theirs.map_x) and np.array_equal(ours.map_y, theirs.map_y)
        assert np.allclose(ours.intrinsic, theirs.intrinsic)
        image = np.random.default_rng(1).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
        assert np.array_equal(ours(image), theirs(image))


def test_policy_conversions():
    R = rotation([0.3, -2.0, 1.0])
    chunk = np.zeros((3, 10), np.float32)
    chunk[:, :3] = [0.5, 0.1, 0.2]
    chunk[:, 3:6], chunk[:, 6:9] = R[:, 0], 1.7 * R[:, 1] + 0.2 * R[:, 0]  # unnormalised, not orthogonal
    chunk[:, 9] = [-0.3, 0.0, 0.8]
    p, Rs, g = deploy_pi05.chunk_targets(chunk)
    assert np.allclose(p, [0.5, 0.1, 0.2]) and np.allclose(Rs, R, atol=1e-6) and list(g) == [-1.0, 1.0, 1.0]
    tcp_p, tcp_R = tcp_pose(HOME)
    s = types.SimpleNamespace(q=HOME, tcp_p=tcp_p, tcp_R=tcp_R, gripper=types.SimpleNamespace(closure=0.25))
    state = deploy_pi05.policy_state(s)
    assert state.shape == (17,) and state.dtype == np.float32
    assert np.allclose(state[7:10], tcp_p) and np.allclose(state[10:13], tcp_R[:, 0]) and state[16] == 0.25
    assert np.allclose(deploy_pi05.chunk_targets(np.r_[state[7:16], -1.0][None])[1][0], tcp_R, atol=1e-6)


def test_state_after_a_pause_is_the_fresh_one(link):
    for _ in range(2000):  # 10 s at 200 Hz: fills the socket buffer, which then drops the newer ones
        publish(link.publisher, t_send=time.time() - 1.0)
    stop = time.monotonic() + 0.05

    def fresh():
        while time.monotonic() < stop + 0.1:
            publish(link.publisher, q=HOME + 0.01)
            time.sleep(0.005)
    thread = threading.Thread(target=fresh)
    thread.start()
    s = link.robot.state()
    age = time.time() - s.t_send
    thread.join()
    assert np.allclose(s.q, HOME + 0.01) and age < 0.1


class FakeCams:
    """Cameras' interface for the placement view: a fixed 1280x720 RGB D455 frame and fixed policy frames."""

    def __init__(self):
        from kuka_infra.cameras import stream as rs_cameras

        rng = np.random.default_rng(3)
        env = types.SimpleNamespace(stream=rs_cameras.load_calibration("env")["intrinsics"], keep_raw=False)
        self.raw_frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
        env.raw = lambda max_age=0.2: (self.raw_frame, time.monotonic())
        self.cameras = {"env": env}
        self.policy = {n: rng.integers(0, 255, (180, 320, 3), dtype=np.uint8) for n in ("env", "wrist")}

    def read(self, max_age=0.2):
        return self.policy, {n: time.monotonic() for n in self.policy}


def text_free(x):
    """A layout without its legend texts (the deployed copy may carry them in another language)."""
    if isinstance(x, dict):
        return {k: text_free(v) for k, v in x.items() if not isinstance(v, str)}
    if isinstance(x, list):
        return [text_free(v) for v in x if not isinstance(v, str)]
    return x


@pytest.mark.skipif("CLAB_ROOT" not in os.environ, reason="set CLAB_ROOT to a CLab checkout to compare")
def test_placement_layouts_match_clab():
    """The task regions are CLab's (tools/real/task_regions.py -> docs/images/kuka_task_regions/layouts.json)."""
    clab = Path(os.environ["CLAB_ROOT"]) / "docs/images/kuka_task_regions/layouts.json"
    ours = paths.data("deploy", "placement_layouts.json")
    assert text_free(json.loads(ours.read_text())) == text_free(json.loads(clab.read_text())), \
        "copy layouts.json from CLab to " + str(ours)


def test_placement_view_draws_on_its_own_frame_only():
    from kuka_infra.deploy import placement_overlay as placement_overlay
    from kuka_infra.deploy import placement_view as placement_view

    cams = FakeCams()
    before = {n: v.copy() for n, v in cams.policy.items()}
    view = placement_view.PlacementView(cams, "square")
    assert cams.cameras["env"].keep_raw
    plain = view.rectify(cams.raw_frame)[:, :, ::-1]
    assert np.array_equal(view.frame(regions=False, insets=False), plain)
    spec = view.layout["tasks"]["square"][0]
    exact = placement_overlay.render(np.ascontiguousarray(plain), view.layout, spec, view.projector)
    blended = view.frame(insets=False)
    error = np.abs(blended.astype(int) - exact)  # one blend vs drawing on the frame: uint8 rounding of stacked layers
    assert error.max() <= 8 and (error > 2).mean() < 1e-4
    assert (np.abs(blended.astype(int) - plain).max(-1) > 20).mean() > 0.05  # the regions are there
    view.status = "测试"
    with_insets = view.frame()
    import cv2

    wrist = cv2.resize(cams.policy["wrist"], (240, 135), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    assert np.array_equal(with_insets[80:80 + 135, 1280 - 8 - 240:1280 - 8], wrist)
    assert all(np.array_equal(before[n], cams.policy[n]) for n in before)  # the policy frames stay clean
    with pytest.raises(ValueError):
        placement_view.PlacementView(cams, "no_such_task")
    assert placement_view.PlacementView(cams, "banana").cases == 1  # no mirrored layouts since 2026-11-03


def test_placement_web_view():
    import urllib.request

    import cv2
    from kuka_infra.deploy import placement_view as placement_view

    runner = placement_view.WebView(placement_view.PlacementView(FakeCams(), "box_in_bin"), port=0)
    runner.start()
    try:
        port = runner.server.server_address[1]
        data = urllib.request.urlopen("http://127.0.0.1:%d/snapshot.jpg?legend=0" % port, timeout=10).read()
        assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape == (720, 1280, 3)
        assert b"box_in_bin" in urllib.request.urlopen("http://127.0.0.1:%d/" % port, timeout=10).read()
    finally:
        runner.close()
