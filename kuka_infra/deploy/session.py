"""The episode machinery of a real-robot policy run, used by deploy_policy (run.py) (system python3: numpy, stdlib).

  Keys                 single key presses (no Enter) from the terminal and the placement window
  policy_state         RobotState -> the training state (17): joints, TCP xyz, rot6d (columns 0, 1 of R), closure
  chunk_targets        (T, 10) actions -> TCP positions, rotations (Gram-Schmidt of the rot6d), gripper -1 / +1
  black_cameras        black frames instead of the cameras (tests against fake_kuka)
  wait_for_state       fri_imp's first state, once the smartPAD program runs
  prepare              before an episode: fri_imp in RUN (RESET on a freeze if the operator agrees), joints at
                       home, gripper activated and open
  reset_arm            after a verdict: the gripper opens, the arm goes home (home_move: go_home or go_home_gentle)
  wait_for_session / prepare_reconnect   --reconnect: a lost FRI session ends the episode, not the run
  save_episode         ep<k>.npz (every step and every policy input, lossless) and ep<k>.mp4 (lossy review)

The action and state layouts are those of the training data and the simulator evaluation (CLab clab.eval.policy).
"""
import atexit
import json
import os
import re
import select
import sys
import termios
import time
import tty
from collections import deque

import numpy as np

from kuka_infra.deploy.robot import HOME_DEG, RobotFrozen, RobotUnavailable
from kuka_infra.deploy.services import find_process

INSTRUCTIONS = {  # exactly the training tasks.jsonl strings (CLab scripts/eval_kuka_policy.py)
    "square": "Put the green square nut onto the red peg",
    "mug_hang": "Hang the red mug on the wooden mug tree",
    "color_sort": "Put each cube into the tray of its color",
    "cup_stack": "Nest the red cup in the green cup, then the brown cup in the red cup",
    "tee_place": "Put the red T block into the T outline",
}
POLICY_DT = 0.05  # CLab control.POLICY_DT
CHUNK = 50
RUN_WAIT_S = 600.0  # for the operator: smartPAD program, Start, handover
OUTCOMES = {"s": "success", "f": "failure", "q": "discarded"}  # the keys that end an episode
ESCAPE = re.compile(rb"\x1b(\[[0-9;]*.?|O.?|.)?", re.S)  # arrows, End (ESC [ F), F4 (ESC O S): their letters are no verdict


class Keys:
    """Single key presses, no Enter, from the terminal and the placement window, whichever has the focus. Cbreak mode:
    Ctrl+C still raises KeyboardInterrupt. What was typed before a question is dropped: a stray key cannot answer it."""

    def __init__(self, fd=None):
        self.fd = sys.stdin.fileno() if fd is None else fd
        self.tty = os.isatty(self.fd)
        self.saved = None
        self.pending = deque()  # the window's thread adds to it too

    def start(self):
        if self.tty:
            self.saved = termios.tcgetattr(self.fd)
            atexit.register(self.close)  # whatever ends the program, the shell gets its terminal back
            tty.setcbreak(self.fd)

    def close(self):
        if self.saved is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
            self.saved = None

    def push(self, key):
        self.pending.append(key)

    def flush(self):
        self.pending.clear()
        if self.tty:
            termios.tcflush(self.fd, termios.TCIFLUSH)

    def poll(self):
        """The next key, lower case ("\\n": Enter), or None; never blocks."""
        if self.tty and select.select([self.fd], [], [], 0)[0]:
            typed = ESCAPE.sub(b"", os.read(self.fd, 64))
            self.pending.extend(typed.decode(errors="ignore").lower().replace("\r", "\n"))
        return self.pending.popleft() if self.pending else None

    def wait(self, answers, prompt):
        """Blocks for one of the keys in `answers`; None without a terminal (nobody can answer)."""
        self.flush()
        print(prompt, flush=True)
        if not self.tty:
            return None
        while True:
            key = self.poll()
            if key is not None and key in answers:
                return key
            time.sleep(0.02)

    def ask(self, prompt, answers="\nq"):
        """A question: "" for Enter, else the key; "q" without a terminal."""
        answer = self.wait(answers, prompt)
        return "q" if answer is None else answer.strip()


def policy_state(s):
    """RobotState -> the training state (17): joints, TCP xyz, rot6d (columns 0 and 1 of R), gripper closure."""
    return np.concatenate([s.q, s.tcp_p, s.tcp_R[:, 0], s.tcp_R[:, 1], [s.gripper.closure]]).astype(np.float32)


def chunk_targets(chunk):
    """(T, 10) actions -> TCP positions (T, 3), rotations (T, 3, 3) by Gram-Schmidt of the rot6d columns, gripper
    commands (T,) -1 close / +1 open (as eval_kuka_policy.env_actions)."""
    first = chunk[:, 3:6] / np.linalg.norm(chunk[:, 3:6], axis=-1, keepdims=True)
    second = chunk[:, 6:9] - (first * chunk[:, 6:9]).sum(-1, keepdims=True) * first
    second /= np.linalg.norm(second, axis=-1, keepdims=True)
    return (chunk[:, :3].astype(float), np.stack((first, second, np.cross(first, second)), -1).astype(float),
            np.where(chunk[:, 9] < 0, -1.0, 1.0))


def black_cameras(size=(320, 180)):
    """--no-cameras: black frames (control-path tests against fake_kuka only)."""
    class Black:
        def read(self, max_age=0.2):
            image = np.zeros((size[1], size[0], 3), np.uint8)
            t = time.monotonic()
            return {"env": image, "wrist": image}, {"env": t, "wrist": t}

        def read_raw(self, max_age=0.2):
            return self.read(max_age)[0]

        def close(self):
            pass
    return Black()


def wait_for_state(robot, services):
    """fri_imp's first state, once the smartPAD program runs; it publishes nothing before."""
    announced = False
    while True:
        try:
            return robot.state(max_age=1.0)
        except RobotUnavailable:
            if not announced:
                print("waiting for fri_imp: start DrakeFRITorqueDriver on the smartPAD", flush=True)
                announced = True
            if services is not None:
                services.check()


def home_move(robot, args):
    """Kuka.go_home, or Kuka.go_home_gentle with deploy_policy --gentle-home."""
    if getattr(args, "gentle_home", False):
        return robot.go_home_gentle(joint_tol_deg=args.home_tol_deg)
    return robot.go_home(joint_tol_deg=args.home_tol_deg)


def reset_arm(robot, args):
    """After an episode's verdict: the gripper opens, then the arm goes home, with no question. An arm that cannot (frozen,
    Start released) stays where it is and prepare() takes it from there before the next episode."""
    if args.dry_run:
        return
    try:
        s = robot.state()
        if not s.running:
            print("fri_imp in phase %s: the gripper and the arm stay, the next episode's checks follow" % s.phase,
                  flush=True)
            return
        robot.hold()
        print("opening the gripper, then going home", flush=True)
        robot.gripper.open()
        robot.gripper.wait()
        off = home_move(robot, args)
        print("home: joints within %.1f deg" % off, flush=True)
    except (RuntimeError, TimeoutError) as exc:  # RobotFrozen, RobotUnavailable, no gripper status
        print("going home stopped: %s" % exc, flush=True)
    except KeyboardInterrupt:
        print("going home stopped (Ctrl+C)", flush=True)
        try:
            robot.hold()
        except RuntimeError:
            pass


def prepare(robot, args, keys):
    """fri_imp in RUN (RESET on a freeze if the operator agrees), joints at home, gripper open; returns the state.
    --dry-run only checks and warns."""
    if args.dry_run:
        s = robot.state()
        off = float(np.degrees(np.abs(s.q - np.radians(HOME_DEG))).max())
        print("dry run: fri_imp phase %s, joints %.1f deg from home, gripper closure %.2f"
              % (s.phase, off, robot.gripper.status().closure))
        return s
    try:
        robot.wait_for_run(timeout=RUN_WAIT_S)
    except RobotFrozen as exc:
        print("fri_imp is frozen: %s" % exc)
        if keys.ask("Enter: send RESET (fri_imp hands over once the arm is still and hands are off), q: quit") == "q":
            return None
        robot.reset()
        time.sleep(0.2)
        robot.wait_for_run(timeout=RUN_WAIT_S)
    s = robot.state()
    off = float(np.degrees(np.abs(s.q - np.radians(HOME_DEG))).max())
    if off > args.home_tol_deg:
        print("joints %.1f deg from home %s" % (off, list(HOME_DEG)))
        if keys.ask("Enter: move home (TCP up to the home height, then straight; clear the path), q: quit") == "q":
            return None
        off = home_move(robot, args)
        if off > args.home_tol_deg:
            print("still %.1f deg from home: run fri_move clab_home (stop fri_imp first)" % off)
            return None
    status = robot.gripper.status()
    if not status.activated:
        print("gripper not activated: stop fri_imp, robotiq_2f activate, restart")
        return None
    robot.hold()
    robot.gripper.open()
    robot.gripper.wait()
    return robot.state()


SESSION_LOST = ("FRI SESSION LOST: the arm is not under fri_imp's control. The run goes on: counters, logs and videos are "
                "kept. On the smartPAD acknowledge any safety message; restart DrakeFRITorqueDriver only when this "
                "terminal asks for it. q quits")
SESSION_NOTES = {
    "wait": "fri_imp ready, waiting for the FRI session: on the smartPAD (re)start DrakeFRITorqueDriver and hold / "
            "press Start (q quits)",
    "hold": "fri_imp holding: hands off the arm (q quits)",
    "retreat": "fri_imp retreating into the workspace (q quits)",
    "handover": "fri_imp handing over (q quits)",
}


def fri_alive(services):
    """Is a fri_imp (or fake_kuka) process there? The one started by `services` if any, else any of this user's."""
    if services is not None and services.fri is not None:
        return services.fri.alive()
    return find_process("fri_imp") is not None or find_process("fake_kuka") is not None


def wait_for_session(robot, services, keys, need_run=True):
    """deploy_policy --reconnect: until fri_imp publishes fresh state in RUN (or frozen: prepare() asks
    for RESET; with need_run False any phase); False if the operator pressed q. fri_imp ends itself when the cabinet
    ends the FRI session (IDLE), after writing its CSV logs; once that process has gone, `services` starts a new one
    (as at the start of the run; after a non-zero exit code only on Enter). Without services (--no-services) the
    operator restarts fri_imp in its own terminal. fri_imp's own hold / handover then takes over, as at any start."""
    keys.flush()
    lost = restarted = False
    shown = pending = None
    t_pending = 0.0
    while True:
        try:
            s = robot.state(max_age=0.2)
        except RobotUnavailable:
            s = None
        if s is not None and (s.running or s.frozen or not need_run):
            if services is not None and services.server is not None and not services.server.alive():
                services.check()  # the policy server died: SystemExit with its log
            if lost or shown is not None:
                print("fri_imp in phase %s: going on" % s.phase, flush=True)
            return True
        if s is None and not lost:
            print(SESSION_LOST, flush=True)
            lost = True
        if s is not None:
            note = SESSION_NOTES.get(s.phase, "fri_imp phase %s (q quits)" % s.phase)
        elif fri_alive(services) and restarted:  # a new fri_imp publishes from the session's first packet on
            note = SESSION_NOTES["wait"]
        elif fri_alive(services):
            note = ("fri_imp publishes no state: after a lost session it ends by itself once its CSV logs are written "
                    "(~1 min per hour run); waiting. If this lasts, check the smartPAD and the KONI cable (q quits)")
        elif services is not None:
            fri = services.fri
            if fri is not None and fri.process.returncode not in (0, None):
                print("fri_imp exited with code %s, log %s:\n%s" % (fri.process.returncode, fri.log_path, fri.tail()),
                      flush=True)
                if keys.ask("Enter: start fri_imp again, q: quit") == "q":
                    return False
            else:
                print("fri_imp has ended (it ends with the cabinet's FRI session): starting it again", flush=True)
            services.fri = None
            services.start_fri()
            restarted = True
            time.sleep(1.0)
            continue
        else:
            note = ("fri_imp is not running (--no-services): start it again in its terminal "
                    "(fri_imp --gripper), then restart "
                    "DrakeFRITorqueDriver and hold / press Start (q quits)")
        now = time.monotonic()
        if note != pending:  # a note shows once it held 0.5 s: no flash of fri_imp's last "wait" before it ends
            pending, t_pending = note, now
        if note != shown and now - t_pending >= 0.5:
            print(note, flush=True)
            shown = note
        if keys.poll() == "q":
            return False
        time.sleep(0.1)


def prepare_reconnect(robot, args, keys, services):
    """deploy_policy --reconnect: prepare(), but a lost FRI session (no fresh state from fri_imp, or fri_imp not in
    RUN) waits for a new one (wait_for_session) and starts the checks again instead of ending the run."""
    while True:
        if not wait_for_session(robot, services, keys, need_run=not args.dry_run):
            return None
        try:
            return prepare(robot, args, keys)
        except RobotUnavailable as exc:
            print("fri_imp lost during the checks: %s" % exc, flush=True)


def save_episode(out, index, log, record):
    arrays = {}
    for key, values in log.items():
        if key == "video":  # 3.5 MB/s raw: the MP4 below only
            continue
        if key == "phase":
            arrays[key] = np.array(values)
        elif values:
            arrays[key] = np.stack([np.asarray(v) for v in values])
    np.savez(str(out / ("ep%03d.npz" % index)), record=np.array(json.dumps(record)), **arrays)
    if log["video"]:
        import cv2

        frames = log["video"]
        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(out / ("ep%03d.mp4" % index)), cv2.VideoWriter_fourcc(*"mp4v"),
                                 1.0 / (POLICY_DT * record["video_every"]), (w, h))
        for frame in frames:
            writer.write(frame[..., ::-1].copy())
        writer.release()
