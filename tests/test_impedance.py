"""The impedance controller (fri/impedance.py, impedance_core.py) on the mock plant: trajectory and safety contracts,
Python 3.8 grammar and callback timing. testing.mock_robot supplies sessions, measurements, packets and timing; no
real pyfri or network.

    pytest -q tests/test_impedance.py
"""
import ast
import json
import types
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from kuka_infra.testing import mock_robot as mock  # install fake pyfri before the real client import
from kuka_infra.fri import impedance as fri_imp  # noqa: I001 (after the mock)
from kuka_infra.fri import config
from kuka_infra.fri import steps as fri_steps
from kuka_infra.fri import targets as target_protocol
from kuka_infra.fri import impedance_core
from kuka_infra.fri.impedance_core import ImpCore
from kuka_infra.fri.setpoint import rot_to_quat, rotation, rotvec
from kuka_infra.fri.guard import Q_LIMIT, link_frames

HOME = np.radians(fri_steps.HOME_DEG)
DT = 0.005


@pytest.fixture(scope="session", autouse=True)
def mujoco_warning_output():
    """All selected suites share a session: avoid default cwd MUJOCO_LOG.TXT."""
    try:
        import mujoco
    except ImportError:
        yield
        return
    import warnings
    previous = mujoco.get_mju_user_warning()
    mujoco.set_mju_user_warning(lambda s: warnings.warn(s, RuntimeWarning))
    try:
        yield
    finally:
        mujoco.set_mju_user_warning(previous)


@pytest.fixture
def make(monkeypatch):
    def build(q0=HOME, gripper=None, **over):
        clock = mock.Clock()
        previous = fri_imp.time
        mock.patch_time(clock, fri_imp)
        patched = fri_imp.time
        fri_imp.time = previous
        monkeypatch.setattr(fri_imp, "time", patched)
        cfg = config.load(**over)
        model, _ = fri_imp.load_model(cfg)
        payload = json.loads(Path(cfg["payload"]).read_text())
        theta = payload["mass_kg"] * np.r_[1.0, payload["com_flange_m"]]
        targets = mock.ScriptedTargets(clock)
        c = fri_imp.ImpClient(cfg, model, theta, targets,
                              types.SimpleNamespace(hold_seconds=0.1, hands_off_nm=1.5), gripper)
        state = mock.FakeState(q0, mode=mock.fri.EClientCommandMode.TORQUE,
                               control=mock.fri.EControlMode.JOINT_IMP_CONTROL_MODE)
        state.fri_time = 0.0
        h = mock.Harness(c, state, mock.PositionPlant(theta=theta, lag=DT), clock)
        h.targets = targets
        return h
    return build


def start(h):
    h.monitor(0.02)
    h.activate()
    h.run(2.0)
    assert h.client.phase == "run", h.client.status()
    return h.client.core.tcp_pose(link_frames(h.client.core.q_des))


def column(c, name, end=None):
    a, i = c.log.array(), c.log.index
    return a[:, i[name]] if end is None else a[:, i[name]:i[end] + 1]


def assert_smooth(c):
    active = column(c, "session") == int(mock.fri.ESessionState.COMMANDING_ACTIVE)
    cmd = column(c, "qcmd1", "qcmd7")[active]
    velocity = np.diff(cmd, axis=0) / DT
    accel = np.diff(velocity, axis=0) / DT
    # The governor bounds the final command even with trajectory lead enabled.
    assert np.all(np.abs(velocity) <= c.core.vmax + 1e-9)
    assert np.all(np.abs(accel) <= c.core.amax + 1e-7)


def replay_file(directory, q0, rows):
    path = Path(directory) / "replay_actions.csv"
    np.savetxt(path, rows, delimiter=",", header="t,x,y,z,rx,ry,rz,grip", comments="")
    path.with_name("replay_meta.json").write_text(json.dumps({"q0_deg": np.degrees(q0).tolist(),
                                                               "policy_dt": 0.05, "host_dt": DT}))
    return path


def test_replay_follows_rows_on_the_cabinet_clock(make):
    h = make()
    p0, R0 = h.client.core.tcp_pose(link_frames(HOME))
    n = 40
    rows = np.zeros((n, 8))
    rows[:, 0] = np.arange(n) * 0.05
    rows[:, 1:4] = p0 + np.outer(np.linspace(0.0, 1.0, n), [0.02, 0.0, 0.0])
    rows[:, 4:7] = rotvec(R0)
    with TemporaryDirectory() as directory:
        h.client.steps = fri_imp.ReplaySchedule(replay_file(directory, HOME, rows))
    h.monitor(0.02)
    h.activate()
    h.run(2.0, until=lambda c: c.phase == "run")
    h.run(4.0)
    c = h.client
    assert c.phase == "run" and c.steps_done and c.freezes == 0, c.status()
    # the cycle that switches handover -> run has no replay target yet; row 0 starts on the next one (t_run0)
    run = (column(c, "phase") == fri_imp.PHASES.index("run")) & (column(c, "step") >= 0)
    k = np.arange(run.sum())
    np.testing.assert_array_equal(column(c, "step")[run][:n * 10], k[:n * 10] // 10)
    np.testing.assert_allclose(c.setpoint.p, rows[-1, 1:4], atol=1e-6)
    np.testing.assert_allclose(c.q_posture, c.q_run0)


def test_replay_freezes_away_from_q0(make):
    h = make()
    p0, R0 = h.client.core.tcp_pose(link_frames(HOME))
    rows = np.r_[0.0, p0, rotvec(R0), 0.0][None]
    q0 = HOME.copy()
    q0[3] += np.radians(1.0)
    with TemporaryDirectory() as directory:
        h.client.steps = fri_imp.ReplaySchedule(replay_file(directory, q0, rows))
    h.monitor(0.02)
    h.activate()
    h.run(3.0)
    assert h.client.phase == "freeze" and "fri_move" in h.client.reason, h.client.status()


def test_stale_control_mode_while_waiting_is_accepted(make):
    """The real cabinet reports CART_IMP in COMMANDING_WAIT and JOINT_IMP only once active."""
    h = make()
    h.monitor(0.02)
    h.client.onStateChange(mock.fri.ESessionState.MONITORING_READY, mock.fri.ESessionState.COMMANDING_WAIT)
    h.state.session = mock.fri.ESessionState.COMMANDING_WAIT
    h.state.control = mock.fri.EControlMode.CART_IMP_CONTROL_MODE
    for _ in range(2):
        h._cycle("waitForCommand")
    assert h.client.refused is None and h.client.phase == "hold"
    h.state.control = mock.fri.EControlMode.JOINT_IMP_CONTROL_MODE
    h.client.onStateChange(mock.fri.ESessionState.COMMANDING_WAIT, mock.fri.ESessionState.COMMANDING_ACTIVE)
    h.state.session = mock.fri.ESessionState.COMMANDING_ACTIVE
    h.run(2.0)
    assert h.client.phase == "run", h.client.status()


def test_handover_preserves_loaded_hold_anchor(make):
    h = make()
    h.activate()
    anchor = h.client.anchor.copy()
    # Static compliance under a small load: measured joints differ from the
    # spring anchor. Handover must not replace it with this measured position.
    h.state.q += 0.001
    h.state.ext = h.client._tool_weight(h.state.q)
    h.plant.step = lambda state, cmd, dt: setattr(state, "fri_time", state.fri_time + dt)
    h.run(2.0)
    assert h.client.phase == "run"
    np.testing.assert_allclose(column(h.client, "qcmd1", "qcmd7"), np.tile(anchor, (len(h.client.log), 1)), atol=1e-12)
    np.testing.assert_allclose(h.client.core.q_des, anchor, atol=1e-12)
    assert_smooth(h.client)


def test_full_schedule_steps_and_ik_accuracy(make):
    h = make()
    h.client.steps = fri_steps.Schedule()
    start(h)
    h.run(h.client.steps.duration + 1, until=lambda c: c.steps_done or c.phase == "freeze")
    c = h.client
    assert c.steps_done and c.phase == "run", c.status()
    assert c.contact_events == 0
    assert_smooth(c)
    qcmd = column(c, "qcmd1", "qcmd7")
    assert np.all(np.abs(qcmd) <= c.core.soft + 1e-9)
    detail = c.details.array()
    for i, seg in enumerate(c.steps.segments):
        if seg.name == "circle":
            continue
        mask = column(c, "step") == i
        tail = np.flatnonzero(mask)[-100:]
        assert len(tail)
        assert detail[tail, c.details.index["ik_pos_m"]].max() < 0.0001, seg.name
        assert np.degrees(detail[tail, c.details.index["ik_rot_rad"]]).max() < 0.05, seg.name
    timing = h.timing()["command"]
    print("full schedule command (calls, median ms, p99.9 ms, max ms):", timing)
    assert timing[1] < 1.0  # OS scheduling outliers are reported, not a hard real-time guarantee


def test_measurement_noise_does_not_enter_normal_qcmd(make):
    h = make()
    p, R = start(h)
    h.targets.set(p + [0.05, 0.02, 0.0], rot_to_quat(rotation([0, 0.1, 0]) @ R))
    c = h.client
    # Clone the autonomous trajectory and use the exact same setpoint stream.
    other = ImpCore(c.core.model, c.cfg)
    other.reset(c.core.q_des)
    other.qdot_des = c.core.qdot_des.copy()
    rng = np.random.default_rng(92)
    for _ in range(400):
        measured = h.state.q.copy()
        p_start, R_start = c.setpoint.p.copy(), c.setpoint.R.copy()
        h.run(DT)
        expected = other.step(measured + rng.normal(0, 0.0002, 7), p_start, R_start,
                              c.setpoint.velocity, c.q_posture, DT)
        np.testing.assert_array_equal(expected, c.last_command)
        assert not other.contact.any() and not c.core.contact.any()


def test_stale_target_holds_and_brakes_smoothly(make):
    h = make()
    p, R = start(h)
    h.targets.set(p + [0.1, 0, 0], rot_to_quat(R))
    h.run(0.15)
    h.targets.stream = False
    h.run(0.3)
    held = h.client.setpoint.p.copy()
    h.run(2)
    np.testing.assert_array_equal(held, h.client.setpoint.p)
    assert h.client.setpoint.stale and held[0] < p[0] + 0.08
    end, _ = h.client.core.tcp_pose(link_frames(h.client.core.q_des))
    assert np.linalg.norm(end - held) < 0.0001
    assert_smooth(h.client)


@pytest.mark.parametrize("lead", [0, 0.0045])
def test_held_joint_contact_caps_spring_and_times_out(make, lead):
    h = make(impedance={"lead_s": lead, "spring_torque_limit": [4] * 7})
    p, R = start(h)
    # Hold every physical joint fixed; no simulated contact sensor is needed.
    h.plant.step = lambda state, cmd, dt: setattr(state, "fri_time", state.fri_time + dt)
    h.targets.set(p + [0.05, 0, 0], rot_to_quat(R))
    h.run(2, until=lambda c: c.phase == "freeze")
    c = h.client
    assert c.phase == "freeze" and "contact limit for" in c.reason, c.status()
    spring = c.core.K * (column(c, "qcmd1", "qcmd7") - column(c, "q1", "q7"))
    assert np.all(np.abs(spring) <= c.core.cap + 1e-5)
    assert c.contact_events >= 1
    assert c.details.array()[:, c.details.index["contact_s"]].max() >= c.cfg["impedance"]["contact_timeout_s"]
    assert_smooth(c)


def test_freeze_ramps_from_last_command_then_reset(make):
    h = make(ext_freeze_nm=5)
    p, R = start(h)
    h.targets.set(p + [0.05, 0, 0], rot_to_quat(R))
    h.run(0.2)
    c = h.client
    before = c.last_command.copy()
    # Measured angle changes without setting a new anchor; bounded recovery.
    h.state.q[1] -= 0.02
    c._freeze(h.state.q, "test freeze")
    np.testing.assert_array_equal(c.freeze_q, before)
    frozen_goal = c.freeze_goal.copy()
    h.run(1.5)
    assert c.phase == "freeze"
    np.testing.assert_array_equal(c.freeze_goal, frozen_goal)
    assert_smooth(c)
    h.targets.set(flags=target_protocol.RESET)
    h.run(3)
    assert c.phase == "run", c.status()
    assert c.freezes == 1
    assert_smooth(c)
    h.release()
    h.activate()
    assert c.phase == "hold" and c.t_run0 is None


@pytest.mark.parametrize("failure", ["guard", "joint_speed", "tcp_speed", "joint_limit", "external", "q_nan", "target_nan", "tau_nan"])
def test_freeze_reasons(make, failure):
    h = make(ext_freeze_nm=5)
    p, R = start(h)
    c = h.client
    if failure == "guard":
        c.guard.x = (p[0] + 0.1, np.inf)
    elif failure == "joint_speed":
        h.state.q[0] += 0.02
    elif failure == "tcp_speed":
        c.cfg["tcp_speed_freeze"] = 0.001
        h.state.q[0] += 0.0005
    elif failure == "joint_limit":
        c.cfg["limit_freeze_deg"] = 35
    elif failure == "external":
        h.state.ext[0] += 100
    elif failure == "q_nan":
        h.state.getMeasuredJointPosition = lambda: np.full(7, np.nan)
    elif failure == "target_nan":
        h.targets.set([np.nan, 0, 0], rot_to_quat(R))
    elif failure == "tau_nan":
        h.state.ext[0] = np.nan
    h.run(DT)
    assert c.phase == "freeze", (failure, c.status())
    assert c.reason
    assert np.isfinite(h.command.q).all() and np.isfinite(h.command.tau).all()
    h.run(DT)
    assert c.phase == "freeze" and c.freezes == 1
    assert_smooth(c)


def test_singular_and_near_limit_unreachable_targets(make):
    h = make()
    c = h.client.core
    for q0 in (np.zeros(7), np.minimum(HOME, c.soft) * 0 + c.soft - 0.01):
        c.reset(q0)
        p, R = c.tcp_pose(link_frames(q0))
        commands = [q0.copy()]
        for _ in range(1000):
            # Mock ideal tracking keeps this a joint-limit/singularity test.
            commands.append(c.step(commands[-1], p + [0.2, 0.1, 0.1], rotation([0.2, 0, 0]) @ R,
                                   np.zeros(6), q0, DT))
            assert np.all(np.abs(c.qdot_des) <= c.vmax + 1e-10)
            assert np.all(np.abs(c.qddot_des) <= c.amax + 1e-8)
        commands = np.array(commands)
        assert np.isfinite(commands).all()
        assert np.all(np.abs(commands) <= c.soft + 1e-9)
        assert np.all(np.abs(np.diff(commands, axis=0)) <= DT * c.vmax + 1e-10)


def test_ik_does_not_double_count_setpoint_displacement(make):
    h = make()
    p, R = start(h)
    goal = p + [0, 0.05, 0]
    h.targets.set(goal, rot_to_quat(R))
    positions = []
    for _ in range(400):
        h.run(DT)
        positions.append(h.client.core.tcp_pose(link_frames(h.client.core.q_des))[0])
    positions = np.array(positions)
    assert positions[:, 1].max() - goal[1] < 0.0001
    assert np.linalg.norm(positions[-1] - goal) < 0.0001


def test_lead_cannot_bypass_acceleration_limits_on_reversals(make):
    c = make(impedance={"lead_s": 0.0045}).client.core
    c.reset(HOME)
    p, R = c.tcp_pose(link_frames(HOME))
    commands = [HOME.copy()]
    for i in range(300):
        goal = p + [0.15 * (-1 if i % 40 < 20 else 1), 0, 0]
        commands.append(c.step(commands[-1], goal, R, np.zeros(6), HOME, DT))
        np.testing.assert_allclose(c.q_cmd, c.q_des + c.lead * c.qdot_des, atol=1e-14)
    velocity = np.diff(commands, axis=0) / DT
    assert np.all(np.abs(velocity) <= c.vmax + 1e-10)
    assert np.all(np.abs(np.diff(velocity, axis=0) / DT) <= c.amax + 1e-8)


def test_abrupt_contact_bound_violation_freezes_without_clipping_jump(make):
    h = make(qd_freeze_deg=[1000] * 7, tcp_speed_freeze=0.24)
    p, R = start(h)
    h.targets.set(p + [0.03, 0, 0], rot_to_quat(R))
    h.run(0.1)
    c = h.client
    # Suppress only the derivative estimate to isolate the contact predicate;
    # position jumps by more than the allowable spring deflection.
    h.state.q[6] += 0.03
    c.q_prev = h.state.q.copy()
    c.qd[:] = 0
    h.run(DT)
    assert c.phase == "freeze" and "braking distance" in c.reason, c.status()
    assert_smooth(c)


def test_invalid_wait_measurement_is_not_sent(make):
    h = make()
    h.state.getMeasuredJointPosition = lambda: np.full(7, np.nan)
    with pytest.raises(RuntimeError, match="COMMANDING_WAIT"):
        h.activate()
    assert h.command.q is None


def test_retreat_and_near_limit_activation_are_smooth(make):
    p, _ = fri_steps.home_pose()
    h = make(workspace={"x": [p[0] + 0.006, np.inf]})
    h.monitor(0.02)
    h.activate()
    h.run(6)
    c = h.client
    assert c.phase == "run", c.status()
    assert fri_imp.PHASES.index("retreat") in column(c, "phase")
    assert c.core.tcp_pose(link_frames(c.core.q_des))[0][0] > p[0] + 0.010
    assert_smooth(c)
    q = HOME.copy()
    q[6] = Q_LIMIT[6] - np.radians(4)
    h = make(q0=q)
    h.activate()
    h.run(1)
    assert h.client.phase == "freeze" and "joint-limit margin" in h.client.reason
    assert_smooth(h.client)


def test_gripper_refusal_and_log_contract(make):
    class Gripper:
        def __init__(self):
            self.moves = []
        def move(self, *args):
            self.moves.append(args)
        def status(self):
            return None
    g = Gripper()
    h = make(gripper=g)
    start(h)
    h.targets.set(flags=target_protocol.GRIPPER, gripper=(42, 100, 50))
    h.run(0.1)
    assert g.moves == [(42, 100, 50)]
    assert h.client.log.columns == fri_imp.COLUMNS
    with TemporaryDirectory() as directory:
        path = Path(directory) / "log.csv"
        h.client.save(path)
        assert path.read_text().splitlines()[0] == ",".join(fri_imp.COLUMNS)
        assert path.with_name("log_imp.csv").exists()
        assert json.loads(path.with_name("log_config.json").read_text())["client"] == "imp"
    h.state.control = mock.fri.EControlMode.POSITION_CONTROL_MODE
    h.run(DT)
    assert h.client.phase == "refused"


@pytest.mark.parametrize("over", [
    {"lead_s": 0.0046}, {"lead_s": np.nan}, {"joint_speed_deg": [0] * 7},
    {"joint_accel_deg": [1] * 6}, {"dls_min": -1}, {"dls_max": 0.00001},
    {"spring_torque_limit": [100] * 7}, {"contact_timeout_s": 0},
    {"limit_margin_deg": 120}, {"dynamics_ff": 1}, {"k_null": np.inf},
])
def test_bad_impedance_configuration_is_rejected(over):
    with pytest.raises(ValueError):
        config.load(impedance=over)


def test_python38_syntax_and_custom_tcp(make):
    for module in (impedance_core, fri_imp):
        ast.parse(Path(module.__file__).read_text(), feature_version=(3, 8))
    h = make(tcp=[0.01, 0.02, 0.17])
    p, R = start(h)
    h.targets.set(p + [0.02, 0, 0], rot_to_quat(R))
    h.run(2)
    p_end, _ = h.client.core.tcp_pose(link_frames(h.client.core.q_des))
    assert np.linalg.norm(p_end - (p + [0.02, 0, 0])) < 1e-4
