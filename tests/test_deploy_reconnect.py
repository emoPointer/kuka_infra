"""deploy_policy --reconnect and --gentle-home without the robot.

    pytest -q -s tests/test_deploy_reconnect.py

  - S-curves (deploy/robot.py GentleMove, gentle_home_moves): limits, smoothness, end poses;
  - session.home_move picks go_home unless --gentle-home;
  - session.wait_for_session on stubs: stale state, fri_imp writing its logs, ended (restart), crashed (Enter / q),
    --no-services;
  - Kuka.go_home_gentle against fri_imp's own ImpClient on the mock plant (fake_kuka in a subprocess on free UDP
    ports, never fri_imp's ports), from joints far from home: fri_imp's setpoint per cycle stays smooth;
  - deploy_policy on fake_kuka + fake_policy_server in a pseudo-terminal (tests/deploy_harness.py; fri_imp's UDP ports:
    skipped next to a real fri_imp or deploy client): an FRI session lost in an episode (fake_kuka stopped, then
    ended), the run waits, fake_kuka is started again, the next episode runs, counters and summary go on; without the
    flags the plain session.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent

from kuka_infra.deploy import session  # noqa: E402
from kuka_infra.deploy import robot as robot_client  # noqa: E402
from kuka_infra.fri import state as state_protocol  # noqa: E402
from kuka_infra.deploy.robot import (GENTLE, GENTLE_LIFT, HOME_DEG, GentleMove, Kuka, RobotUnavailable, gentle_home_moves,  # noqa: E402
                         gentle_pose, rotation_angle, rotation_of, tcp_pose)
from kuka_infra.deploy.services import find_process  # noqa: E402

INCIDENT_Q = [-0.420778, 1.234107, 0.046749, -0.692004, -0.046129, 1.211817, -0.762665]  # far from home, rad


# ---------------------------------------------------------------- S-curves
def sampled(move, dt=0.001):
    t = np.arange(0.0, move.duration + 2 * dt, dt)
    poses = [move.pose(x) for x in t]
    p = np.array([q[0] for q in poses])
    angle = np.array([rotation_angle(move.R0, q[1]) for q in poses])
    return t, p, angle


@pytest.mark.parametrize("dp, turn, limits", [
    ([0, 0, 0.05], [0, 0, 0], GENTLE_LIFT),            # a clearance lift
    ([-0.27, 0.30, 0.0], [0.1, -0.3, 0.2], GENTLE),    # the line to home: position binds
    ([0.001, 0, 0], [0, 0, 0], GENTLE),                # too short to cruise
    ([0, 0, 0], [0.0, 0.0, 1.0], GENTLE),              # rotation only
    ([0.02, 0, 0], [0.0, 0.8, 0.0], GENTLE),           # rotation binds
])
def test_scurve_keeps_its_limits_and_starts_and_ends_at_rest(dp, turn, limits):
    p0, R0 = np.array([0.6, -0.2, 0.05]), rotation_of([3.0, 0.2, 0.1])
    p1, R1 = p0 + dp, R0 @ rotation_of(turn)
    move = GentleMove(p0, R0, p1, R1, limits)
    dt = 0.001
    t, p, angle = sampled(move, dt)
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt
    w = np.diff(angle) / dt
    a = np.diff(v) / dt
    alpha = np.diff(w) / dt
    assert np.allclose(p[0], p0) and np.allclose(p[-1], p1, atol=1e-12)
    assert rotation_angle(move.pose(move.duration)[1], R1) < 1e-6 and rotation_angle(move.pose(0.0)[1], R0) < 1e-6
    assert v.max() <= limits["speed"] * 1.001 and w.max() <= limits["ang_speed"] * 1.001
    assert np.abs(a).max() <= limits["accel"] * 1.01 and np.abs(alpha).max() <= limits["ang_accel"] * 1.01
    assert v[0] < 1e-6 and v[-2] < 1e-3 and np.abs(a[:3]).max() < 0.01 * limits["accel"]  # at rest, no jump
    fractions = [move.fraction(x) for x in t]
    assert np.all(np.diff(fractions) >= -1e-15) and fractions[-1] == 1.0
    # position and rotation in step: the same fraction of each
    if np.linalg.norm(dp) > 0 and np.linalg.norm(turn) > 0:
        mid = move.pose(move.duration / 3)
        u = np.linalg.norm(mid[0] - p0) / np.linalg.norm(dp)
        assert abs(rotation_angle(R0, mid[1]) / np.linalg.norm(turn) - u) < 1e-6


def test_a_move_to_where_it_is_takes_no_time():
    move = GentleMove([0.5, 0, 0.2], np.eye(3), [0.5, 0, 0.2], np.eye(3), GENTLE)
    assert move.duration == 0.0 and np.allclose(move.pose(1.0)[0], [0.5, 0, 0.2])


def test_home_moves_from_the_incident_pose():
    p0, R0 = tcp_pose(np.array(INCIDENT_Q))
    p_home, R_home = tcp_pose(np.radians(HOME_DEG))
    moves = gentle_home_moves(p0, R0, p_home, R_home)
    assert len(moves) == 3
    clear, top = moves[0].pose(moves[0].duration), moves[1].pose(moves[1].duration)
    assert np.allclose(clear[0], p0 + [0, 0, robot_client.GENTLE_CLEAR_M]) and np.allclose(top[0][:2], p0[:2])
    assert abs(top[0][2] - p_home[2]) < 1e-12 and rotation_angle(clear[1], R0) < 1e-6 and rotation_angle(top[1], R0) < 1e-6
    end = gentle_pose(moves, 1e9)
    assert np.allclose(end[0], p_home) and rotation_angle(end[1], R_home) < 1e-6
    # from above the home height: one straight line
    assert len(gentle_home_moves(p_home + [0.05, 0.1, 0.05], R0, p_home, R_home)) == 1


# ---------------------------------------------------------------- session.home_move
class HomeStub:
    def __init__(self):
        self.calls = []

    def go_home(self, joint_tol_deg):  # exactly the call session made before
        self.calls.append(("go_home", joint_tol_deg))
        return 0.5

    def go_home_gentle(self, joint_tol_deg):
        self.calls.append(("go_home_gentle", joint_tol_deg))
        return 0.5


@pytest.mark.parametrize("args, call", [
    (types.SimpleNamespace(home_tol_deg=2.0), "go_home"),  # session's own args: no such flag
    (types.SimpleNamespace(home_tol_deg=3.0, gentle_home=False), "go_home"),
    (types.SimpleNamespace(home_tol_deg=3.0, gentle_home=True), "go_home_gentle"),
])
def test_home_move_is_go_home_unless_gentle(args, call):
    robot = HomeStub()
    assert session.home_move(robot, args) == 0.5
    assert robot.calls == [(call, args.home_tol_deg)]


# ---------------------------------------------------------------- session.wait_for_session
class SessionRobot:
    """state(): the next of `script` (None: stale), the last one repeats."""

    def __init__(self, *script):
        self.script = list(script)

    def state(self, max_age=0.1):
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if item is None:
            raise RobotUnavailable("fri_imp state is 2.03 s old (fri_imp stopped?)")
        return types.SimpleNamespace(phase=item, running=item == "run", frozen=item == "freeze")


class Proc:
    def __init__(self, code=None):
        self.returncode = code


class Fri:
    def __init__(self, code=None):
        self.process, self.log_path = Proc(code), "fri_imp_test.log"

    def alive(self):
        return self.process.returncode is None

    def tail(self):
        return "Traceback ... (test)\n"


class SessionServices:
    def __init__(self, fri, robot=None, after_start=()):
        self.fri, self.server, self.robot, self.after_start = fri, None, robot, list(after_start)
        self.started = 0

    def start_fri(self):
        self.started += 1
        self.fri = Fri()
        if self.robot is not None:
            self.robot.script = list(self.after_start)


class SessionKeys:
    def __init__(self, polled=(), answer=""):
        self.polled, self.answer, self.asked = list(polled), answer, []

    def flush(self):
        pass

    def poll(self):
        return self.polled.pop(0) if self.polled else None

    def ask(self, prompt, answers="\nq"):
        self.asked.append(prompt)
        return self.answer


def test_running_fri_imp_needs_no_wait(capsys):
    assert session.wait_for_session(SessionRobot("run"), None, SessionKeys())
    assert capsys.readouterr().out == ""


def test_stale_state_while_fri_imp_writes_its_logs_then_a_new_one(capsys):
    """The incident: state stale, fri_imp still there (writing its CSV), then gone: started again, the operator
    restarts DrakeFRITorqueDriver, hold, handover, RUN."""
    robot = SessionRobot(*([None] * 15))
    fri = Fri()
    services = SessionServices(fri, robot, after_start=[None] * 8 + ["wait"] * 8 + ["hold"] * 7 + ["handover"] * 7 + ["run"])
    keys = SessionKeys()
    original = SessionRobot.state

    def state(self, max_age=0.1):
        if len(self.script) == 3 and services.started == 0:
            fri.process.returncode = 0  # fri_imp ended after writing its logs
        return original(self, max_age)
    SessionRobot.state = state
    try:
        assert session.wait_for_session(robot, services, keys)
    finally:
        SessionRobot.state = original
    out = capsys.readouterr().out
    assert services.started == 1 and keys.asked == []
    order = ["FRI SESSION LOST", "fri_imp publishes no state", "starting it again", "on the smartPAD (re)start "
             "DrakeFRITorqueDriver", "fri_imp holding", "fri_imp handing over", "fri_imp in phase run: going on"]
    positions = [out.find(text) for text in order]
    assert -1 not in positions and positions == sorted(positions), out


def test_crashed_fri_imp_is_started_again_only_on_enter(capsys):
    robot = SessionRobot(None)
    services = SessionServices(Fri(code=1), robot, after_start=["run"])
    keys = SessionKeys(answer="")
    assert session.wait_for_session(robot, services, keys)
    assert services.started == 1 and keys.asked == ["Enter: start fri_imp again, q: quit"]
    assert "fri_imp exited with code 1" in capsys.readouterr().out
    services = SessionServices(Fri(code=1), robot)
    robot.script = [None]
    assert not session.wait_for_session(robot, services, SessionKeys(answer="q")) and services.started == 0


def test_without_services_the_operator_restarts_fri_imp_or_quits(capsys, monkeypatch):
    monkeypatch.setattr(session, "find_process", lambda script: None)
    assert not session.wait_for_session(SessionRobot(None), None, SessionKeys(polled=[None] * 10 + ["q"]))
    assert "start it again in its terminal" in capsys.readouterr().out


def test_frozen_goes_to_prepare_and_the_policy_server_is_checked():
    assert session.wait_for_session(SessionRobot("freeze"), None, SessionKeys())
    services = SessionServices(Fri())
    services.server = Fri(code=1)

    def check():
        raise SystemExit("policy_server exited")
    services.check = check
    with pytest.raises(SystemExit):
        session.wait_for_session(SessionRobot("run"), services, SessionKeys())


def test_prepare_reconnect_starts_the_checks_again_after_a_loss(monkeypatch, capsys):
    calls = []

    def prepare(robot, args, keys):
        calls.append("prepare")
        if calls.count("prepare") == 1:
            raise RobotUnavailable("fri_imp state is 1.20 s old (fri_imp stopped?)")
        return "state"
    monkeypatch.setattr(session, "prepare", prepare)
    monkeypatch.setattr(session, "wait_for_session", lambda *a, **k: calls.append("wait") or True)
    assert session.prepare_reconnect(None, types.SimpleNamespace(dry_run=False), None, None) == "state"
    assert calls == ["wait", "prepare", "wait", "prepare"] and "lost during the checks" in capsys.readouterr().out
    monkeypatch.setattr(session, "wait_for_session", lambda *a, **k: False)
    assert session.prepare_reconnect(None, types.SimpleNamespace(dry_run=False), None, None) is None


# ---------------------------------------------------------------- go_home_gentle on fri_imp's ImpClient
def free_udp_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_fake_fri(target_port, state_port, q0, seconds):
    """fake_kuka's loop on other ports and start joints (subprocess entry)."""
    from kuka_infra.testing import fake_kuka as fake_kuka
    from kuka_infra.fri import config
    load = config.load
    config.load = lambda *a, **k: dict(load(*a, **k), target_port=target_port, state_port=state_port)
    fake_kuka.HOME_DEG = tuple(np.degrees(q0))
    sys.argv = ["fake_kuka", "--seconds", str(seconds)]
    fake_kuka.main()


@pytest.fixture
def fake_fri():
    procs = []

    def start(q0, seconds=90.0):
        target_port, state_port = free_udp_port(), free_udp_port()
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        procs.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                       "fake-fri", str(target_port), str(state_port), json.dumps(list(q0)), str(seconds)],
                                      cwd=str(HERE), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT))
        return target_port, state_port
    yield start
    for proc in procs:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def setpoint_profile(states):
    """Per fri_imp cycle (consecutive seq): setpoint speed [m/s] and acceleration [m/s^2]."""
    states = sorted({s.seq: s for s in states}.values(), key=lambda s: s.seq)
    acc, speed, prev = [], [], None
    for a, b in zip(states, states[1:]):
        if b.seq != a.seq + 1:
            prev = None
            continue
        v = (np.asarray(b.setpoint_p) - np.asarray(a.setpoint_p)) / (b.fri_time - a.fri_time)
        speed.append(np.linalg.norm(v))
        if prev is not None:
            acc.append(np.linalg.norm(v - prev) / (b.fri_time - a.fri_time))
        prev = v
    return np.array(speed), np.array(acc), len(states)


@pytest.mark.parametrize("gentle", [True, False])
def test_go_home_on_fri_imps_controller(fake_fri, gentle, monkeypatch):
    target_port, state_port = fake_fri(INCIDENT_Q)
    robot = Kuka(target_port=target_port, state_port=state_port)
    seen, recording = [], [False]
    unpack = state_protocol.unpack

    def recording_unpack(data, t_arrival):  # every state packet the client reads, not only the newest
        s = unpack(data, t_arrival)
        if recording[0] and s is not None:
            seen.append(s)
        return s
    monkeypatch.setattr(state_protocol, "unpack", recording_unpack)
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                s = robot.wait_for_run(timeout=20, verbose=False)
                break
            except RobotUnavailable:
                assert time.monotonic() < deadline
                time.sleep(0.2)
        robot.hold()
        time.sleep(0.5)
        recording[0] = True
        t0 = time.monotonic()
        off = robot.go_home_gentle() if gentle else robot.go_home()
        seconds = time.monotonic() - t0
        recording[0] = False
        s = robot.state()
        p_home, R_home = robot.home_pose()
    finally:
        robot.close()
    speed, acc, cycles = setpoint_profile(seen)
    print("\n%s: %.1f s, %d cycles seen, setpoint peak %.3f m/s, peak acceleration %.3f m/s^2, cycles above 0.25 m/s^2: "
          "%d, joints %.1f deg from home" % ("go_home_gentle" if gentle else "go_home (old)", seconds, cycles,
                                             speed.max(), acc.max(), (acc > 0.25).sum(), off))
    assert np.linalg.norm(s.tcp_p - p_home) < 0.006 and rotation_angle(s.tcp_R, R_home) < 0.035
    if gentle:
        assert speed.max() <= GENTLE["speed"] * 1.1
        assert (acc > 0.25).sum() <= 0.01 * len(acc), "setpoint acceleration %s" % np.sort(acc)[-10:]


# ---------------------------------------------------------------- deploy_policy in a terminal, fakes
@pytest.fixture
def policy_terminal(tmp_path, monkeypatch):
    for script in ("fri_imp", "deploy_policy", "fake_kuka", "fake_policy_server"):
        if find_process(script) is not None:
            pytest.skip("%s runs here: fake_kuka would take fri_imp's UDP ports" % script)
    import test_deploy_session
    opened = []

    def start(*extra):
        args = [sys.executable, str(HERE / "deploy_harness.py"), str(tmp_path / "policy.port"), "--policy", "pi05",
                "--task", "tee_place", "--no-cameras", "--view", "none",
                "--out", str(tmp_path / "out"), "--max-seconds", "60"] + list(extra)
        monkeypatch.setattr(test_deploy_session, "deploy_args", lambda tmp, *e: args)
        opened.append(test_deploy_session.Terminal(tmp_path))
        return opened[-1]
    yield start
    for term in opened:
        if term.code is None:
            os.kill(term.pid, signal.SIGKILL)
            os.waitpid(term.pid, 0)
        os.close(term.fd)
    for script in ("fake_kuka", "fake_policy_server"):  # only ours can run: checked above
        found = find_process(script)
        if found is not None:
            os.kill(found[0], signal.SIGKILL)


def policy_summary(tmp_path):
    runs = sorted((tmp_path / "out").glob("pi05_tee_place_*"))
    return json.loads((runs[-1] / "summary.json").read_text())


def test_without_the_flags_the_session_is_as_before(tmp_path, policy_terminal):
    term = policy_terminal()
    term.start_episode(1)
    term.pause(1.0)
    term.send("s")
    term.expect(r"success\. So far: 1 success, 0 failure \(100%\), 0 discarded")
    term.expect("opening the gripper, then going home")
    term.expect("home: joints within")
    term.quit_at_prompt()
    assert "SESSION LOST" not in term.text
    assert [e["outcome"] for e in policy_summary(tmp_path)["episodes"]] == ["success"]


def test_a_lost_session_waits_restarts_fri_imp_and_goes_on(tmp_path, policy_terminal):
    term = policy_terminal("--reconnect", "--gentle-home")
    term.start_episode(1)
    term.pause(1.0)
    term.send("s")
    term.expect(r"success\. So far: 1 success, 0 failure \(100%\), 0 discarded")
    term.expect("home: joints within")
    term.start_episode(2)
    term.pause(6.0)  # > 1000 states of this fake_kuka: a restarted one's low sequence numbers count as new
    pid = find_process("fake_kuka")[0]
    os.kill(pid, signal.SIGSTOP)  # the FRI session is lost: fri_imp alive, no state
    term.expect(r"episode 2 ended: FRI session lost \(fri_imp state is")
    term.expect("s success, f failure, q discard, h home")
    term.send("q")
    term.expect(r"discarded\. So far: 1 success, 0 failure \(100%\), 1 discarded")
    term.expect("FRI SESSION LOST")
    term.expect("fri_imp publishes no state")
    os.kill(pid, signal.SIGINT)  # ... and it ends, as fri_imp at IDLE (exit code 0)
    os.kill(pid, signal.SIGCONT)
    term.expect("starting it again", timeout=60)
    term.expect("fri_imp in phase run: going on", timeout=60)
    assert find_process("fake_kuka")[0] != pid
    term.start_episode(3)
    term.pause(1.0)
    term.send("f")
    term.expect(r"failure\. So far: 1 success, 1 failure \(50%\), 1 discarded")
    term.expect("home: joints within")
    term.quit_at_prompt()
    episodes = policy_summary(tmp_path)["episodes"]
    assert [e["outcome"] for e in episodes] == ["success", "discarded", "failure"]
    assert episodes[1]["end_reason"].startswith("FRI session lost") and [e["episode"] for e in episodes] == [0, 1, 2]
    assert "success 1/2 judged episodes" in term.text
    print("\n" + term.text.replace("\r", ""))  # the operator's view, with -s


if __name__ == "__main__":
    if sys.argv[1] == "fake-fri":
        run_fake_fri(int(sys.argv[2]), int(sys.argv[3]), np.array(json.loads(sys.argv[4])), float(sys.argv[5]))
