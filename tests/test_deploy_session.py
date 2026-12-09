"""deploy_policy as one terminal (keys, services, Ctrl+C, the experiment videos) on fake_kuka + fake_policy_server
(tests/deploy_harness.py), and the session pieces (deploy/session.py, recorder.py, services.py) on stubs.

    pytest -q tests/test_deploy_session.py

Touches no robot, gripper or camera, but fake_kuka binds fri_imp's UDP ports: skipped next to a real fri_imp.
"""
import io
import json
import os
import pty
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import termios
import threading
import time
import types
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent

from kuka_infra.deploy import session  # noqa: E402
from kuka_infra.deploy import services as kuka_services  # noqa: E402
from kuka_infra.deploy.run import PolicyClient  # noqa: E402
from kuka_infra.deploy.session import INSTRUCTIONS, Keys, reset_arm  # noqa: E402
from kuka_infra.deploy.recorder import EpisodeVideo, open_record_dir  # noqa: E402
from kuka_infra.deploy.services import Service, Services, find_process, same_policy  # noqa: E402

FAKES = ("fake_kuka", "fake_policy_server")
NAME = re.compile(r"^tee_place_\d{8}_\d{6}\.mp4$")
VERDICT = "s success, f failure, q discard, h home$"
STOP_FRI = "Enter: stop fri_imp; k: keep it"


@pytest.fixture(autouse=True)
def no_real_robot_and_no_leftovers():
    if find_process("fri_imp") is not None or find_process(kuka_services.SERVER_SCRIPT) is not None:
        pytest.skip("fri_imp or the policy server runs here")
    if shutil.which("ffmpeg") is None:
        pytest.skip("no ffmpeg")
    yield
    for script in FAKES:
        found = find_process(script)
        if found is not None:
            os.kill(found[0], signal.SIGKILL)


def deploy_args(tmp_path, *extra):
    record = tmp_path / "record"
    record.mkdir(exist_ok=True)
    return [sys.executable, str(HERE / "deploy_harness.py"), str(tmp_path / "policy.port"), "--policy", "pi05",
            "--task", "tee_place", "--no-cameras", "--view", "none", "--record", "--record-dir", str(record),
            "--out", str(tmp_path / "out")] + list(extra)


class Terminal:
    """deploy_policy on a pseudo-terminal, as the operator has it: cbreak mode, ^C from the terminal to its foreground
    group. The child's output is only drained in these methods, so waits go through pause()."""

    def __init__(self, tmp_path, *extra):
        args = deploy_args(tmp_path, *extra)
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.execve(args[0], args, dict(os.environ, PYTHONUNBUFFERED="1"))
        self.text, self.seen, self.code = "", 0, None

    def _read(self, timeout):
        if select.select([self.fd], [], [], timeout)[0]:
            try:
                self.text += os.read(self.fd, 65536).decode(errors="replace")
            except OSError:  # EIO: the child is gone
                time.sleep(0.05)

    def send(self, keys):
        os.write(self.fd, keys.encode())

    def pause(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._read(0.05)

    def expect(self, pattern, timeout=60):
        """Waits for the pattern after the last match."""
        deadline = time.monotonic() + timeout
        regex = re.compile(pattern, re.M)
        while True:
            match = regex.search(self.text.replace("\r", ""), self.seen)
            if match is not None:
                self.seen = match.end()
                return match
            assert time.monotonic() < deadline, "no %r in:\n%s" % (pattern, self.text[-3000:])
            self._read(0.1)

    def quiet(self, pattern, seconds=1.2):
        """Nothing like the pattern shows up, after the last match, for these seconds."""
        self.pause(seconds)
        assert re.search(pattern, self.text.replace("\r", "")[self.seen:], re.M) is None, self.text[-3000:]

    def wait(self, timeout=60):
        deadline = time.monotonic() + timeout
        while self.code is None:
            self._read(0.05)
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self.code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
            assert time.monotonic() < deadline, "still running:\n%s" % self.text[-3000:]
        self._read(0.05)
        return self.code

    def start_episode(self, number=1):
        self.expect("episode %d: set the scene" % number)
        self.send("\n")
        self.expect("running:")
        self.expect("step ")

    def quit_at_prompt(self, keep="\n"):
        """q at "Enter starts", then the answer to the fri_imp question."""
        self.expect("Enter starts")
        self.send("q")
        self.expect(STOP_FRI)
        self.send(keep)
        assert self.wait() == 0, self.text[-3000:]


@pytest.fixture
def terminal():
    opened = []

    def start(*args):
        opened.append(Terminal(*args))
        return opened[-1]

    yield start
    for term in opened:
        if term.code is None:
            os.kill(term.pid, signal.SIGKILL)
            os.waitpid(term.pid, 0)
        os.close(term.fd)


def probe(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=codec_name,width,height,nb_frames,r_frame_rate", "-of", "json", str(path)])
    return json.loads(out.decode())["streams"][0]


def summary_of(tmp_path, task="tee_place"):
    runs = sorted(p for p in (tmp_path / "out").iterdir() if p.name.startswith("pi05_%s_" % task))
    return runs[-1], json.loads((runs[-1] / "summary.json").read_text())


def test_keys_end_each_episode_and_enter_starts_the_next(tmp_path, terminal):
    term = terminal(tmp_path, "--max-seconds", "60")
    term.start_episode(1)
    assert not termios.tcgetattr(term.fd)[3] & (termios.ECHO | termios.ICANON)  # single keys, not echoed
    term.pause(1.5)
    term.send("s")
    term.expect(r"success\. So far: 1 success, 0 failure \(100%\), 0 discarded")
    term.expect("opening the gripper, then going home")
    term.expect("home: joints within")
    term.expect("episode 2: set the scene")
    term.quiet("running:")  # the next one waits for Enter
    term.send("\n")
    term.expect("running:")
    term.expect("step ")
    term.send("F")  # caps lock counts
    term.expect(r"failure\. So far: 1 success, 1 failure \(50%\), 0 discarded")
    term.expect("home: joints within")
    term.start_episode(3)
    term.send("q")
    term.expect(r"discarded\. So far: 1 success, 1 failure \(50%\), 1 discarded")
    term.expect("home: joints within")
    term.quit_at_prompt()
    assert termios.tcgetattr(term.fd)[3] & termios.ECHO and termios.tcgetattr(term.fd)[3] & termios.ICANON

    task = tmp_path / "record" / "pi05" / "tee_place"
    wins, fails = list((task / "success").iterdir()), list((task / "failure").iterdir())
    assert len(wins) == 1 and len(fails) == 1 and NAME.match(wins[0].name) and NAME.match(fails[0].name)
    assert [p.name for p in task.iterdir() if p.is_file()] == []  # q left nothing beside the folders
    stream = probe(wins[0])
    assert stream["codec_name"] == "h264" and (stream["width"], stream["height"]) == (640, 180)
    assert int(stream["nb_frames"]) >= 25  # the 1.5 s pause at 20 fps, and more
    run, summary = summary_of(tmp_path)
    episodes = summary["episodes"]
    assert [e["outcome"] for e in episodes] == ["success", "failure", "discarded"]
    assert [e["success"] for e in episodes] == [True, False, None]
    assert episodes[0]["video"] == str(wins[0]) and episodes[1]["video"] == str(fails[0]) and "video" not in episodes[2]
    assert sorted(p.name for p in run.glob("ep*.npz")) == ["ep000.npz", "ep001.npz"]  # no log of the discarded one
    assert find_process("fake_kuka") is None and find_process("fake_policy_server") is not None


def test_stray_keys_answer_nothing(tmp_path, terminal):
    term = terminal(tmp_path, "--max-seconds", "60")
    term.expect("episode 1: set the scene")
    term.send("sfkx")  # at the Enter question
    term.quiet("running:")
    term.send("\n")
    term.expect("running:")
    term.expect("step ")
    term.send("x\n\x1b[F\x1bOS\x1bOQ\x1b[1;2F")  # other keys, Enter, End, F4, F2, Shift+End: not verdicts
    term.quiet("So far")
    term.send("s\n")  # the Enter behind the verdict is too early for the next episode
    term.expect("success. So far")
    term.expect("episode 2: set the scene")
    term.quiet("running:", 1.5)
    term.quit_at_prompt()


def test_ctrl_c_holds_then_takes_one_key(tmp_path, terminal):
    term = terminal(tmp_path, "--max-seconds", "60")
    term.start_episode()
    term.pause(1.5)
    term.send("\x03")
    term.expect(r"operator stop \(Ctrl\+C\) after")
    term.expect(VERDICT)
    assert all(find_process(script) is not None for script in FAKES), "services must survive the operator's Ctrl+C"
    term.send("y\n")  # the old answers do nothing
    term.quiet("So far")
    term.send("s")
    term.expect("success. So far")
    term.expect("home: joints within")
    term.quit_at_prompt()
    videos = list((tmp_path / "record" / "pi05" / "tee_place" / "success").iterdir())
    assert len(videos) == 1 and int(probe(videos[0])["nb_frames"]) >= 20  # ffmpeg survived and finished the file


def test_time_limit_takes_one_key(tmp_path, terminal):
    term = terminal(tmp_path, "--max-seconds", "1")
    term.start_episode()
    term.expect("max steps after")
    term.expect(VERDICT)
    term.send("f")
    term.expect("failure. So far")
    term.quit_at_prompt()
    assert len(list((tmp_path / "record" / "pi05" / "tee_place" / "failure").iterdir())) == 1


def test_ctrl_c_at_the_verdict_leaves_the_video_unjudged(tmp_path, terminal):
    term = terminal(tmp_path, "--max-seconds", "1")
    term.start_episode()
    term.expect(VERDICT)
    term.send("\x03")
    term.expect(r"stopped \(Ctrl\+C\)")
    term.expect(STOP_FRI)
    term.send("\n")
    assert term.wait() == 0, term.text[-3000:]
    task = tmp_path / "record" / "pi05" / "tee_place"
    assert [p.name.endswith("_unjudged.mp4") for p in task.iterdir() if p.is_file()] == [True]
    assert list((task / "success").iterdir()) == [] and list((task / "failure").iterdir()) == []


def test_episodes_counts_verdicts_not_discards(tmp_path, terminal):
    term = terminal(tmp_path, "--max-seconds", "60", "--episodes", "2")
    term.start_episode(1)
    term.send("q")
    term.start_episode(2)
    term.send("s")
    term.start_episode(3)
    term.send("f")
    term.expect("home: joints within")  # the last episode goes home too
    term.expect(STOP_FRI)
    term.send("\n")
    assert term.wait() == 0, term.text[-3000:]
    assert "episode 4" not in term.text
    assert [e["outcome"] for e in summary_of(tmp_path)[1]["episodes"]] == ["discarded", "success", "failure"]


def test_dry_run_never_moves_and_stays_out_of_the_record(tmp_path, terminal):
    term = terminal(tmp_path, "--max-seconds", "60", "--dry-run")
    term.start_episode()
    term.send("s")
    term.expect("success. So far")
    term.start_episode(2)
    term.send("q")
    term.quit_at_prompt()
    assert "going home" not in term.text and "move home" not in term.text
    assert not (tmp_path / "record" / "pi05" / "tee_place").exists()
    run = [p for p in (tmp_path / "out").iterdir() if p.name.endswith("_dry")][0]
    assert len([p.name for p in run.iterdir() if NAME.match(p.name)]) == 1  # s kept it, q did not
    assert [p.name for p in run.iterdir() if p.name.startswith(".recording")] == []


def test_server_stays_up_and_serves_each_clients_task(tmp_path, terminal):
    term = terminal(tmp_path, "--max-seconds", "60", "--episodes", "1")
    term.start_episode()
    term.send("s")
    term.expect(STOP_FRI)
    term.send("q")  # no answer here
    term.quiet("kept|stopping")
    term.send("k")
    term.expect("kept fri_imp")
    assert term.wait() == 0, term.text[-3000:]
    kept = {script: find_process(script)[0] for script in FAKES}

    term = terminal(tmp_path, "--max-seconds", "60", "--episodes", "1", "--task", "color_sort")
    term.expect("policy server already runs")
    term.expect("already runs")
    term.start_episode()
    term.send("f")
    assert term.wait() == 0, term.text[-3000:]  # no question at the end: its fri_imp was not started here
    assert STOP_FRI not in term.text
    assert {script: find_process(script)[0] for script in FAKES} == kept
    assert len(list((tmp_path / "record" / "pi05" / "color_sort" / "failure").iterdir())) == 1
    logs = list((tmp_path / "out" / "services").glob("policy_server_*.log"))
    assert len(logs) == 1
    served = [line for line in logs[0].read_text().splitlines() if line.startswith("task: ")]
    assert served == ["task: %s" % INSTRUCTIONS[task] for task in ("tee_place", "color_sort")]  # and nothing else

    services = [sys.executable, "-m", "kuka_infra.deploy.services"]
    subprocess.check_call(services + ["stop-fri"], stdout=subprocess.DEVNULL)
    assert find_process("fake_kuka") is None and find_process("fake_policy_server") is not None
    subprocess.check_call(services + ["stop"], stdout=subprocess.DEVNULL)
    assert all(find_process(script) is None for script in FAKES)


def test_without_a_terminal_no_episode_starts(tmp_path):
    done = subprocess.run(deploy_args(tmp_path), input="\n", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True, timeout=120, env=dict(os.environ, PYTHONUNBUFFERED="1"))
    assert done.returncode == 0 and "not a terminal" in done.stdout and "running:" not in done.stdout


def test_missing_record_dir_stops_before_anything_starts(tmp_path):
    args = deploy_args(tmp_path)
    args[args.index("--record-dir") + 1] = str(tmp_path / "not_mounted" / "record")
    done = subprocess.run(args, input="", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                          timeout=30)
    assert done.returncode != 0 and "does not exist" in done.stdout
    assert all(find_process(script) is None for script in FAKES)
    assert not (tmp_path / "not_mounted").exists()


def test_policies_refuse_a_task_they_never_saw():
    done = subprocess.run([sys.executable, "-m", "kuka_infra.deploy.run", "--policy", "pi05", "--task", "box_in_bin"],
                          input="", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                          timeout=30)
    assert done.returncode != 0 and "box_in_bin" in done.stdout


def test_serve_checks_the_policy_files_first():
    done = subprocess.run([sys.executable, "-m", "kuka_infra.deploy.services", "serve", "--ckpt", "no_such_file*"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=30)
    assert done.returncode != 0 and "0 files" in done.stdout and find_process(kuka_services.SERVER_SCRIPT) is None


@pytest.fixture
def typed():
    """Keys on a pseudo-terminal, and the function that types into it."""
    master, slave = pty.openpty()
    keys = Keys(slave)
    keys.start()
    yield keys, lambda text: os.write(master, text.encode())
    keys.close()
    os.close(master)
    os.close(slave)


def next_key(keys):
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        key = keys.poll()
        if key is not None:
            return key
        time.sleep(0.01)


def test_keys_are_single_lower_case_and_enter_is_newline(typed):
    keys, type_ = typed
    type_("S")
    assert next_key(keys) == "s"
    type_("\r")
    assert next_key(keys) == "\n"
    type_("sf")  # both, in order, though the terminal hands them over together
    assert next_key(keys) == "s" and next_key(keys) == "f"
    assert keys.poll() is None


@pytest.mark.parametrize("sequence", ["\x1b", "\x1b[A", "\x1b[F", "\x1bOF", "\x1bOS", "\x1bOQ", "\x1b[1;2F", "\x1bs",
                                      "\x1b[F\x1b[F"])
def test_function_keys_are_no_verdicts(typed, sequence):
    keys, type_ = typed
    type_(sequence)
    assert next_key(keys) is None


def test_flush_drops_what_came_before_a_question(typed):
    keys, type_ = typed
    type_("s")
    keys.push("f")
    time.sleep(0.05)
    keys.flush()
    assert next_key(keys) is None


def test_a_question_takes_only_its_answers(typed):
    keys, type_ = typed

    def later():
        time.sleep(0.2)
        type_("k")  # not an answer to Enter/q
        time.sleep(0.2)
        type_("\n")

    thread = threading.Thread(target=later)
    thread.start()
    assert keys.ask("Enter or q") == ""
    thread.join()
    threading.Timer(0.2, lambda: type_("\n")).start()
    threading.Timer(0.4, lambda: type_("k")).start()
    assert keys.ask("only k", "k") == "k"


def test_window_keys_answer_questions_too(typed):
    keys, _ = typed
    threading.Timer(0.2, lambda: keys.push("q")).start()
    assert keys.ask("Enter or q") == "q"


def test_close_restores_the_terminal():
    master, slave = pty.openpty()
    before = termios.tcgetattr(slave)
    keys = Keys(slave)
    keys.start()
    assert termios.tcgetattr(slave) != before
    keys.close()
    assert termios.tcgetattr(slave) == before
    os.close(master)
    os.close(slave)


def test_no_terminal_means_no_answers():
    read, write = os.pipe()
    keys = Keys(read)
    keys.start()
    assert keys.poll() is None and keys.wait("sfq", "verdict") is None and keys.ask("Enter or q") == "q"
    os.close(read)
    os.close(write)


class StubRobot:
    """robot_client.Kuka and its gripper: records the order of the calls."""

    def __init__(self, phase="run", fail=None, fail_at="home"):
        self.phase, self.fail, self.fail_at, self.calls = phase, fail, fail_at, []
        self.gripper = types.SimpleNamespace(open=lambda: self._call("open"), wait=lambda: self._call("wait"))

    def _call(self, name):
        self.calls.append(name)
        if self.fail is not None and name == self.fail_at:
            raise self.fail

    def state(self):
        return types.SimpleNamespace(running=self.phase == "run", phase=self.phase)

    def hold(self):
        self.calls.append("hold")

    def go_home(self, joint_tol_deg):
        self._call("home")
        return 0.5


RESET_ARGS = types.SimpleNamespace(dry_run=False, home_tol_deg=2.0)


def test_reset_opens_the_gripper_before_going_home():
    robot = StubRobot()
    reset_arm(robot, RESET_ARGS)
    assert robot.calls == ["hold", "open", "wait", "home"]


def test_reset_of_a_dry_run_moves_nothing():
    robot = StubRobot()
    reset_arm(robot, types.SimpleNamespace(dry_run=True, home_tol_deg=2.0))
    assert robot.calls == []


def test_reset_leaves_a_frozen_arm_to_the_next_episodes_checks():
    robot = StubRobot(phase="freeze")
    reset_arm(robot, RESET_ARGS)
    assert robot.calls == []


@pytest.mark.parametrize("fail, fail_at, calls", [
    (TimeoutError("gripper"), "wait", ["hold", "open", "wait"]),  # never home with the fingers still on the object
    (session.RobotFrozen("contact"), "home", ["hold", "open", "wait", "home"]),
    (TimeoutError("slow"), "home", ["hold", "open", "wait", "home"]),
    (RuntimeError("no gripper status"), "wait", ["hold", "open", "wait"]),
    (KeyboardInterrupt(), "home", ["hold", "open", "wait", "home", "hold"]),  # Ctrl+C: stays where it is
])
def test_a_failed_reset_stops_there_and_the_session_goes_on(fail, fail_at, calls):
    robot = StubRobot(fail=fail, fail_at=fail_at)
    reset_arm(robot, RESET_ARGS)
    assert robot.calls == calls


def test_a_cut_off_request_does_not_answer_the_next(tmp_path):
    port = tmp_path / "p.port"
    server = Service("policy_server", [sys.executable, "-m", "kuka_infra.testing.fake_policy_server", "--port-file", port],
                     tmp_path, cwd=tmp_path)
    image = np.zeros((1, 2, 2, 3), np.uint8)

    def state(value):
        return np.full((1, 17), value, np.float32)

    def interrupt(*_):
        raise KeyboardInterrupt

    try:
        policy = PolicyClient(port, "clab-kuka", wait_s=30)
        previous = signal.signal(signal.SIGALRM, interrupt)
        signal.setitimer(signal.ITIMER_REAL, 0.03)  # inside the fake's 0.1 s inference
        with pytest.raises(KeyboardInterrupt):
            policy(image, image, state(1.0), "task")
        signal.signal(signal.SIGALRM, previous)
        for value in (2.0, 3.0):  # the fake's actions repeat the state of the request they answer
            assert policy(image, image, state(value), "task")[0][0, 0] == value
        policy.close()
    finally:
        server.stop()


SERVER_STUBS = """
import runpy, sys, time
from unittest import mock
import numpy as np
script, ckpt, config, port = sys.argv[1:5]
def no_grad(infer):
    def slow(env, wrist, state, task):
        time.sleep(0.5)
        return np.zeros((1, 50, 10), np.float32)
    return slow
torch = mock.MagicMock()
torch.no_grad.return_value = no_grad
for name in ("mmengine", "safetensors", "safetensors.torch", "fluxvla", "fluxvla.engines"):
    sys.modules[name] = mock.MagicMock()
sys.modules["torch"] = torch
sys.argv = [script, "--persist", "--ckpt", ckpt, "--config", config, "--port-file", port]
runpy.run_path(script, run_name="__main__")
"""


def test_the_real_server_outlives_any_client(tmp_path):
    """kuka_policy_server.py's connection loop; only the model is a stub."""
    script = kuka_services.FLUXVLA / "scripts" / kuka_services.SERVER_SCRIPT
    if not script.exists():
        pytest.skip("no FluxVLA here")
    (tmp_path / "dataset_statistics.json").write_text(json.dumps({"private": {"action": {"min": [0.0], "max": [1.0]}}}))
    (tmp_path / "work" / "checkpoints").mkdir(parents=True)
    os.rename(str(tmp_path / "dataset_statistics.json"), str(tmp_path / "work" / "dataset_statistics.json"))
    port_file = tmp_path / "p.port"
    server = Service("real_server", [sys.executable, "-c", SERVER_STUBS, script,
                                     tmp_path / "work" / "checkpoints" / "x.safetensors", "config.py", port_file],
                     tmp_path, cwd=tmp_path)
    try:
        deadline = time.monotonic() + 30
        while not port_file.exists():
            assert server.alive() and time.monotonic() < deadline, server.tail()
            time.sleep(0.1)
        address = ("127.0.0.1", int(port_file.read_text()))
        key = b"clab-kuka"
        buf = io.BytesIO()
        image = np.zeros((1, 2, 2, 3), np.uint8)
        np.savez(buf, env=image, wrist=image, state=np.zeros((1, 17), np.float32), task=np.array("task"))
        request = buf.getvalue()

        socket.create_connection(address).close()  # gone before the handshake
        with pytest.raises(Exception):
            Client(address, authkey=b"wrong")
        partly = Client(address, authkey=key)  # gone in the middle of a request
        os.write(partly.fileno(), struct.pack("!i", len(request)) + request[:100])
        partly.close()
        late = Client(address, authkey=key)  # gone during the inference, with a reset: the reply cannot be sent
        late.send_bytes(request)
        reset = socket.socket(fileno=os.dup(late.fileno()))
        reset.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        reset.close()
        late.close()
        time.sleep(0.8)
        assert server.alive(), server.tail()
        good = Client(address, authkey=key)
        good.send_bytes(request)
        assert good.poll(5), server.tail()
        assert "actions" in np.load(io.BytesIO(good.recv_bytes())).files
        good.close()
        assert server.alive(), server.tail()
    finally:
        server.stop()


def colour_frames(height=90, width=160):
    env = np.zeros((height, width, 3), np.uint8)
    env[..., 0] = 220
    wrist = np.zeros((height, width, 3), np.uint8)
    wrist[..., 2] = 220
    return {"env": env, "wrist": wrist}


def test_video_is_env_left_wrist_right_at_real_time_speed(tmp_path):
    import cv2

    folder = open_record_dir(tmp_path, "tee_place")

    def read():  # a camera at half the video's rate: frames repeat, the video keeps its clock
        time.sleep(0.1)
        return colour_frames()

    video = EpisodeVideo(read, folder, "tee_place", fps=20)
    video.start()
    time.sleep(1.5)
    path = video.file("success")
    assert path.parent == folder / "success" and NAME.match(path.name)
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, bgr = capture.read()
    capture.release()
    assert ok and bgr.shape == (90, 320, 3)
    left, right = bgr[:, :150].mean((0, 1)), bgr[:, 170:].mean((0, 1))  # BGR
    assert left[2] > 150 and left[0] < 60, left  # env red on the left
    assert right[0] > 150 and right[2] < 60, right  # wrist blue on the right
    assert abs(count - 30) <= 4, count


def test_camera_hiccup_repeats_the_last_frame(tmp_path):
    calls = {"n": 0}

    def read():
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            raise RuntimeError("no frame")
        return colour_frames()

    video = EpisodeVideo(read, open_record_dir(tmp_path, "tee_place"), "tee_place", fps=20)
    video.start()
    time.sleep(0.6)
    path = video.file("failure")
    assert path is not None and video.error == "no frame" and int(probe(path)["nb_frames"]) >= 8


def test_a_dead_encoder_never_reaches_the_episode(tmp_path):
    folder = open_record_dir(tmp_path, "tee_place")
    video = EpisodeVideo(colour_frames, folder / "gone" / "deeper", "tee_place", fps=20)  # ffmpeg cannot write there
    video.start()
    time.sleep(1.0)
    assert video.finish() is False
    assert video.file("success") is None


def test_video_discard_leaves_nothing(tmp_path):
    folder = open_record_dir(tmp_path, "tee_place")
    video = EpisodeVideo(colour_frames, folder, "tee_place", fps=20)
    video.start()
    time.sleep(0.5)
    assert video.temp.exists()
    video.discard()
    assert [p.name for p in folder.iterdir() if p.is_file()] == []
    assert list((folder / "success").iterdir()) == [] and list((folder / "failure").iterdir()) == []


def test_same_policy():
    argv = ["python", "scripts/kuka_policy_server.py", "--ckpt", "work/a.safetensors", "--port-file", "/tmp/p.port"]
    assert same_policy(argv, "/fx", "/fx/work/a.safetensors", "/tmp/p.port")
    assert not same_policy(argv, "/fx", "/fx/work/b.safetensors", "/tmp/p.port")
    assert not same_policy(argv, "/fx", "/fx/work/a.safetensors", "/tmp/q.port")
    assert not same_policy(argv[:2], "/fx", "/fx/work/a.safetensors", "/tmp/p.port")


def test_find_process_ignores_a_command_that_only_mentions_the_script():
    process = subprocess.Popen(["sh", "-c", "sleep 5 # fri_imp"])
    try:
        time.sleep(0.2)
        assert find_process("fri_imp") is None
    finally:
        process.kill()
        process.wait()


def test_dead_service_is_reported_with_its_log(tmp_path):
    services = Services(tmp_path, tmp_path / "p.port", fake=True)
    services.fri = Service("fri_imp", [sys.executable, "-c", "print('could not open UDP port'); raise SystemExit(3)"],
                           tmp_path)
    services.fri.process.wait(10)
    with pytest.raises(SystemExit) as exc:
        services.check()
    assert "code 3" in str(exc.value) and "could not open UDP port" in str(exc.value)
    with pytest.raises(SystemExit):
        services.wait_policy(timeout=1.0)


class StubGripper:
    """robotiq_2f.Robotiq2F: records every call; close() is THE FINGERS, never to be called here."""
    activated = False
    log = []

    def __init__(self):
        self.port = types.SimpleNamespace(close=lambda: self.log.append("port closed"))

    def status(self):
        return types.SimpleNamespace(activated=self.activated, describe=lambda: "stub")

    def activate(self):
        self.log.append("activate")
        return self.status()

    def close(self, **kw):
        self.log.append("FINGERS CLOSED")


def test_only_fri_imp_is_stopped_at_the_end(tmp_path):
    services = Services(tmp_path, tmp_path / "p.port", fake=True)
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    services.fri = Service("fri_imp", sleeper, tmp_path)
    services.server = Service("policy_server", sleeper, tmp_path)
    questions = []
    try:
        services.close(lambda prompt, answers: questions.append(answers) or "")
        assert questions == ["\nk"] and not services.fri.alive() and services.server.alive()
    finally:
        services.fri.process.kill()
        services.server.process.kill()


def test_kept_fri_imp_stays(tmp_path):
    services = Services(tmp_path, tmp_path / "p.port", fake=True)
    services.fri = Service("fri_imp", [sys.executable, "-c", "import time; time.sleep(60)"], tmp_path)
    try:
        services.close(lambda prompt, answers: "k")
        assert services.fri.alive()
    finally:
        services.fri.process.kill()


class FakeWindow:
    """cv2's HighGUI for WindowView.run: waitKey plays the keys, then ends the loop."""
    WINDOW_AUTOSIZE = 1
    error = Exception

    def __init__(self, keys):
        self.keys, self.runner = list(keys), None

    def waitKey(self, _):
        if not self.keys:
            self.runner.quit.set()
            return 0xFF
        return self.keys.pop(0)

    def namedWindow(self, *_):
        pass

    def imshow(self, *_):
        pass

    def destroyAllWindows(self):
        pass


def run_window(monkeypatch, keys, on_key):
    from kuka_infra.deploy import placement_view as placement_view

    monkeypatch.setenv("DISPLAY", ":test")
    window = FakeWindow(keys)
    monkeypatch.setattr(placement_view, "cv2", window)
    view = types.SimpleNamespace(frame=lambda: None, keys=[])
    view.key = view.keys.append
    runner = placement_view.WindowView(view)
    runner.on_key = on_key
    window.runner = runner
    runner.run()
    return runner, view


def test_window_hands_deploy_its_keys_and_keeps_its_own(monkeypatch):
    got = []
    keys = [ord(c) for c in "sfqk"] + [13, 10, ord("o"), 0xFF]
    runner, view = run_window(monkeypatch, keys, got.append)
    assert got == ["s", "f", "q", "k", "\n", "\n"] and view.keys == [ord("o")]


def test_window_alone_closes_on_q(monkeypatch):
    runner, view = run_window(monkeypatch, [ord("s"), ord("q"), ord("o")], None)
    assert runner.quit.is_set() and view.keys == [ord("s")]  # q ended the loop before o


@pytest.mark.parametrize("activated, answer, result, calls", [
    (True, "", True, ["port closed"]),
    (False, "", True, ["activate", "port closed"]),
    (False, "q", False, ["port closed"]),
])
def test_gripper_activation(tmp_path, monkeypatch, activated, answer, result, calls):
    StubGripper.activated, StubGripper.log = activated, []
    monkeypatch.setattr("kuka_infra.gripper.robotiq_2f.Robotiq2F", StubGripper)
    assert Services(tmp_path, tmp_path / "p.port").activate_gripper(lambda prompt: answer) is result
    assert StubGripper.log == calls


def test_affinity_leaves_the_fri_core(tmp_path):
    from kuka_infra.fri.rt import CLIENT_CPU

    code = ("import os; from kuka_infra.deploy import services; services.stay_off_fri_core(); "
            "print(sorted(os.sched_getaffinity(0)))")
    cpus = json.loads(subprocess.check_output([sys.executable, "-c", code]).decode())
    assert CLIENT_CPU not in cpus or len(os.sched_getaffinity(0)) <= 2
