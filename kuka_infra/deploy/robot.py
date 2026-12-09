"""The KUKA iiwa7 cell from any Python process on the robot PC: the arm through fri_imp (cabinet joint impedance)
and the Robotiq 2F-85 gripper, numpy and the standard library only (Python 3.8, numpy >= 1.17: the system
python3 beside pyrealsense2 and OpenCV, or fri_venv).

    from kuka_infra.deploy.robot import Kuka
    with Kuka() as robot:                        # fri_imp --gripper runs (needs RUN to move)
        robot.wait_for_run()
        s = robot.state()                        # joints, TCP pose (FK of the measured joints), gripper, phase
        robot.move(s.tcp_p + [0, 0, 0.05], s.tcp_R)   # absolute TCP target; returns at once
        robot.move_and_wait(s.tcp_p, s.tcp_R)         # ... or once the TCP is there
        robot.gripper.close(); robot.gripper.wait()   # 2F-85 counts: 0 open .. 255 closed
        robot.gripper.closure()                       # 0 open .. 1 closed, the sim's gripper state

Targets are TCP poses in iiwa_link_0 (TCP = fri.guard.TOOL_TCP, the closed fingertip pad centre, equal to
CLab description.TCP_IN_FLANGE). fri_imp moves its setpoint to the newest target at 0.10 m/s and 0.5 rad/s,
clamped into the workspace, and holds once the target is older than target_timeout_s (0.25 s). A background
thread repeats the current command every `period` for at most `keepalive_s` after the caller last set one: a
pause such as a policy inference does not stop the arm, a hung caller does (keepalive_s + 0.25 s later).
Every packet carries the pose, the gripper command and the null-space posture (default: the sim's home joints).
RESET (leave a freeze) goes out once, never repeated, and drops the pose target: after the handover the arm
holds until the next move.

State comes from fri_imp's state datagrams (fri/state.py, 200 Hz); state() raises RobotUnavailable when the newest
one is older than max_age (fri_imp not running or not publishing).
"""
import math
import sys
import threading
import time
from collections import namedtuple

import numpy as np

from kuka_infra.fri import state as state_protocol
from kuka_infra.fri.targets import TargetSender
from kuka_infra.gripper.robotiq_2f import COUNT_CLOSED, COUNT_OPEN, opening_mm
from kuka_infra.fri.guard import TOOL_TCP, link_frames

HOME_DEG = (0.0, 12.69, 0.0, -109.87, 0.0, 57.45, 0.0)  # CLab description.HOME_POSE_DEG: the sim's reset joints
GRIPPER_OPEN, GRIPPER_CLOSED = 0, 255  # 2F-85 position requests
# go_home_gentle (deploy_policy --gentle-home): peak speed / acceleration of its S-curves [m/s, rad/s, m/s^2,
# rad/s^2]; fri_imp's setpoint limits are 0.10 m/s, 0.5 rad/s, 0.5 m/s^2, 2.5 rad/s^2 (fri/config.py)
GENTLE = {"speed": 0.05, "ang_speed": 0.25, "accel": 0.10, "ang_accel": 0.5}
GENTLE_LIFT = {"speed": 0.02, "ang_speed": 0.1, "accel": 0.05, "ang_accel": 0.25}  # the first GENTLE_CLEAR_M of a lift
GENTLE_CLEAR_M = 0.05
GENTLE_CYCLE_S = 0.005  # fri_imp's cycle (FRI 5 ms): go_home_gentle sends each target for the next one


class RobotUnavailable(RuntimeError):
    """No fresh state from fri_imp."""


class RobotFrozen(RuntimeError):
    """fri_imp froze (latched); Kuka.reset() asks it to leave the freeze."""


def quat_to_rot(q):
    """Rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_to_quat(R):
    """Unit quaternion (w, x, y, z) with w >= 0 of a rotation matrix (Shepperd: stable at any angle)."""
    R = np.asarray(R, dtype=float)
    trace = np.trace(R)
    q = np.empty(4)
    if trace > 0:
        s = 2.0 * np.sqrt(1.0 + trace)
        q[:] = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def rotation_angle(R_a, R_b):
    """Angle [rad] of the rotation between two rotation matrices."""
    return float(np.arccos(np.clip((np.trace(np.asarray(R_a).T @ R_b) - 1.0) / 2.0, -1.0, 1.0)))


def rotvec_of(R):
    """Rotation vector [rad] of a rotation matrix (angles up to pi)."""
    R = np.asarray(R, dtype=float)
    angle = rotation_angle(np.eye(3), R)
    if angle < 1e-9:
        return np.zeros(3)
    if angle > np.pi - 1e-6:  # (R + I) / 2 = k k^T: the axis from its largest column
        B = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(B)))
        return angle * B[:, i] / np.linalg.norm(B[:, i])
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return angle * w / (2.0 * np.sin(angle))


def rotation_of(v):
    """Rotation matrix of a rotation vector (Rodrigues)."""
    v = np.asarray(v, dtype=float)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class GentleMove:
    """A straight TCP segment (p0, R0) -> (p1, R1), position and orientation in step, along an S-curve: the speed
    rises over `ramp` s as a quintic smoothstep (acceleration and jerk start and end at zero), cruises, falls the
    same way. Peak speeds and accelerations are those of `limits` (GENTLE keys), whichever of position and
    rotation binds; pose(t) for t in [0, duration]."""

    def __init__(self, p0, R0, p1, R1, limits):
        self.p0, self.R0 = np.asarray(p0, dtype=float), np.asarray(R0, dtype=float)
        self.dp, self.turn = np.asarray(p1, dtype=float) - self.p0, rotvec_of(self.R0.T @ np.asarray(R1, dtype=float))
        d, angle = float(np.linalg.norm(self.dp)), float(np.linalg.norm(self.turn))
        # in path fraction u (0..1) per second
        bounds = [(d, limits["speed"], limits["accel"]), (angle, limits["ang_speed"], limits["ang_accel"])]
        speed = min([v / x for x, v, _ in bounds if x > 1e-9] + [np.inf])
        accel = min([a / x for x, _, a in bounds if x > 1e-9] + [np.inf])
        if not np.isfinite(speed):  # already there
            self.cruise, self.ramp, self.duration = 0.0, 0.0, 0.0
            return
        if 1.875 * speed * speed / accel > 1.0:  # too short to reach the speed: two ramps meet in the middle
            speed = math.sqrt(accel / 1.875)
        self.cruise, self.ramp = speed, 1.875 * speed / accel  # smoothstep speed: peak acceleration 1.875 v / ramp
        self.duration = 2.0 * self.ramp + (1.0 - speed * self.ramp) / speed

    def fraction(self, t):
        """Path fraction 0..1 at t [s]."""
        if t >= self.duration:
            return 1.0
        if t <= 0.0:
            return 0.0

        def rise(tau):  # integral of the smoothstep 10 t^3 - 15 t^4 + 6 t^5
            return tau ** 4 * (2.5 - 3.0 * tau + tau * tau)
        v, r = self.cruise, self.ramp
        if t < r:
            return v * r * rise(t / r)
        if t > self.duration - r:
            return 1.0 - v * r * rise((self.duration - t) / r)
        return 0.5 * v * r + v * (t - r)

    def pose(self, t):
        u = self.fraction(t)
        return self.p0 + u * self.dp, self.R0 @ rotation_of(u * self.turn)


def gentle_home_moves(p0, R0, p_home, R_home):
    """go_home's path as GentleMoves from (p0, R0): a TCP below the home height first rises straight up, the first
    GENTLE_CLEAR_M at GENTLE_LIFT (low, often stretched, near the floor or reach guard), the rest at GENTLE,
    orientation kept; then a straight line to the home pose at GENTLE."""
    p, R = np.asarray(p0, dtype=float), np.asarray(R0, dtype=float)
    moves = []
    if p[2] < p_home[2] - 0.01:
        clear = np.array([p[0], p[1], min(p[2] + GENTLE_CLEAR_M, p_home[2])])
        moves.append(GentleMove(p, R, clear, R, GENTLE_LIFT))
        top = np.array([p[0], p[1], p_home[2]])
        if top[2] - clear[2] > 1e-3:
            moves.append(GentleMove(clear, R, top, R, GENTLE))
        p = top
    moves.append(GentleMove(p, R, p_home, R_home, GENTLE))
    return moves


def gentle_pose(moves, t):
    """Pose at t [s] along GentleMoves run one after the other."""
    for move in moves:
        if t < move.duration:
            return move.pose(t)
        t -= move.duration
    return moves[-1].pose(moves[-1].duration)


def closure(pos):
    """Gripper state as the sim reports it: 0 open .. 1 closed (fingers touching), linear in the position count
    between the calibrated ends (robotiq_2f.COUNT_OPEN / COUNT_CLOSED; the sim: driver angle / 0.8 rad)."""
    return float(min(1.0, max(0.0, (pos - COUNT_OPEN) / (COUNT_CLOSED - COUNT_OPEN))))


class GripperStatus(namedtuple("GripperStatus", state_protocol.GRIPPER_FIELDS)):
    """robotiq_2f.Status as fri_imp last polled it, with the poll's age [s], ok and error count."""

    @property
    def activated(self):
        return self.act == 1 and self.sta == 3

    @property
    def moving(self):
        return self.gto == 1 and self.obj == 0

    @property
    def object_detected(self):
        return self.obj in (1, 2)

    @property
    def closure(self):
        return closure(self.pos)

    @property
    def opening_mm(self):
        return opening_mm(self.pos)


class RobotState(namedtuple("RobotState", "phase session q qd q_cmd tau_ext tcp_p tcp_R setpoint_p setpoint_R "
                                          "gripper target_age target_seq margin freezes reason fri_time t_send seq")):
    """One fri_imp cycle. q, qd, q_cmd [rad, rad/s], tau_ext [Nm] (7); tcp_p [m], tcp_R from the measured joints;
    setpoint_p / setpoint_R: where fri_imp's setpoint is (NaN before its first handover); gripper: GripperStatus
    or None; target_age [s] of the newest target fri_imp holds (NaN: none); margin: smallest guard margin [m];
    reason: the last freeze reason (current only while phase == "freeze")."""

    @property
    def running(self):
        return self.phase == "run"

    @property
    def frozen(self):
        return self.phase == "freeze"

    @property
    def tcp_quat(self):
        return rot_to_quat(self.tcp_R)


def tcp_pose(q, tcp=TOOL_TCP):
    """TCP position [m] and rotation in iiwa_link_0 of joints q [rad] (fri_imp's kinematics)."""
    rots, origins, _ = link_frames(q)
    return origins[7] + rots[7] @ np.asarray(tcp, dtype=float), rots[7]


class Gripper:
    """The 2F-85 through fri_imp (its GripperProcess): commands ride in the arm's target packets."""

    def __init__(self, robot, speed=128, force=64):
        self.robot, self.speed, self.force = robot, speed, force
        self.requested = None

    def move(self, pos, speed=None, force=None):
        """Position request 0 (open) .. 255 (closed); returns at once (fri_imp forwards changes only)."""
        values = [int(round(v)) for v in (pos, self.speed if speed is None else speed,
                                          self.force if force is None else force)]
        if not all(0 <= v <= 255 for v in values):
            raise ValueError("gripper position, speed and force must be in 0..255, got %s" % values)
        self.requested = values[0]
        self.robot._command(grip=tuple(values))

    def open(self, speed=None, force=None):
        self.move(GRIPPER_OPEN, speed, force)

    def close(self, speed=None, force=None):
        self.move(GRIPPER_CLOSED, speed, force)

    def command(self, value):
        """The policy's binary command: < 0 close, else open (as the sim's action)."""
        self.close() if value < 0 else self.open()

    def status(self, max_age=0.5):
        """Newest GripperStatus; RuntimeError if fri_imp runs without --gripper or the polls fail."""
        status = self.robot.state().gripper
        if status is None:
            raise RuntimeError("no gripper status: start fri_imp with --gripper")
        if status.age > max_age or not status.ok:
            raise RuntimeError("gripper status %.2f s old, ok %d, %d errors" % (status.age, status.ok, status.errors))
        return status

    def closure(self):
        return self.status().closure

    def wait(self, timeout=3.0):
        """Until the gripper took the last request and stopped (at it or on an object); returns its status."""
        deadline = time.monotonic() + timeout
        while True:
            status = self.status()
            if status.pos_request == self.requested and not status.moving and status.gto == 1:
                return status
            if time.monotonic() > deadline:
                raise TimeoutError("gripper did not reach %s in %.1f s: pos %d, request %d, obj %d, fault %d"
                                   % (self.requested, timeout, status.pos, status.pos_request, status.obj, status.flt))
            self.robot._touch()
            time.sleep(0.02)


class Kuka:
    """Arm + gripper client of fri_imp on this PC (see the module docstring). Use as a context manager, or
    call close(): the keepalive thread stops and the arm holds 0.25 s later."""

    def __init__(self, host="127.0.0.1", target_port=30210, state_port=30211, tcp=TOOL_TCP, posture_deg=HOME_DEG,
                 period=0.05, keepalive_s=1.0, gripper_speed=128, gripper_force=64):
        self.tcp = np.asarray(tcp, dtype=float)
        self.period, self.keepalive_s = period, keepalive_s
        self.posture = None if posture_deg is None else np.radians(posture_deg)
        self._sender = TargetSender(host, target_port)
        self._receiver = state_protocol.StateReceiver(host, state_port)
        self._lock, self._state_lock = threading.Lock(), threading.Lock()
        self._pose = self._grip = None  # (position, quat) and (pos, speed, force) of the current command
        self._t_set = -np.inf
        self.gripper = Gripper(self, gripper_speed, gripper_force)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._keepalive, name="kuka-keepalive", daemon=True)
        self._thread.start()

    # ---- commands
    def _send(self, reset=False):  # with self._lock held
        p, quat = self._pose if self._pose is not None else (None, None)
        self._sender.send(p, quat, self._grip, reset, None if self.posture is None else tuple(self.posture))

    def _command(self, pose=False, grip=None, reset=False):
        with self._lock:
            if pose is not False:
                self._pose = pose
            if grip is not None:
                self._grip = grip
            self._t_set = time.monotonic()
            self._send(reset)

    def _touch(self):
        """Keep the current command alive (a caller that is busy waiting, not hung)."""
        self._t_set = time.monotonic()

    def _keepalive(self):
        while not self._stop.wait(self.period):
            with self._lock:
                if self._pose is not None and time.monotonic() - self._t_set < self.keepalive_s:
                    self._send()

    def move(self, position, rotation=None, quat=None):
        """Absolute TCP target (returns at once): position [m] and orientation as a 3x3 rotation matrix or a
        (w, x, y, z) quaternion; neither keeps the current target's orientation (else the measured one)."""
        position = np.asarray(position, dtype=float)
        if rotation is not None:
            quat = rot_to_quat(rotation)
        elif quat is None:
            quat = self._pose[1] if self._pose is not None else self.state().tcp_quat
        quat = np.asarray(quat, dtype=float)
        if position.shape != (3,) or quat.shape != (4,) or not (np.isfinite(position).all() and np.isfinite(quat).all()):
            raise ValueError("move needs a finite position (3) and rotation")
        self._command(pose=(tuple(position), tuple(quat / np.linalg.norm(quat))))

    def move_and_wait(self, position, rotation=None, quat=None, pos_tol=0.002, rot_tol=0.0175,
                      timeout=None):
        """move(), then wait until the measured TCP is within pos_tol [m] and rot_tol [rad] of the target.
        Default timeout: the distance at the setpoint speeds (0.10 m/s, 0.5 rad/s) + 5 s. A target outside
        the workspace is clamped by fri_imp and never reached: TimeoutError. RobotFrozen on a freeze."""
        self.move(position, rotation, quat)
        target_p, target_R = np.asarray(self._pose[0]), quat_to_rot(self._pose[1])
        s = self.state()
        if timeout is None:
            timeout = 5.0 + max(np.linalg.norm(target_p - s.tcp_p) / 0.10, rotation_angle(s.tcp_R, target_R) / 0.5)
        deadline = time.monotonic() + timeout
        while True:
            s = self.state()
            if s.frozen:
                raise RobotFrozen(s.reason)
            dp, dr = np.linalg.norm(target_p - s.tcp_p), rotation_angle(s.tcp_R, target_R)
            if dp <= pos_tol and dr <= rot_tol:
                return s
            if time.monotonic() > deadline:
                raise TimeoutError("TCP %.1f mm / %.2f deg from the target after %.1f s (phase %s)"
                                   % (dp * 1000, np.degrees(dr), timeout, s.phase))
            self._touch()
            time.sleep(0.01)

    def hold(self):
        """Stop where the setpoint is (or the measured TCP before any handover)."""
        s = self.state()
        if np.isfinite(s.setpoint_p).all() and np.isfinite(s.setpoint_R).all():
            self.move(s.setpoint_p, s.setpoint_R)
        else:
            self.move(s.tcp_p, s.tcp_R)

    def reset(self):
        """Ask fri_imp to leave a freeze (once): it holds, then hands over when the arm is still and hands are
        off; the pose target is dropped, so call move() / hold() after wait_for_run()."""
        with self._lock:
            self._pose = None
            self._send(reset=True)

    def set_posture(self, posture_deg):
        """Null-space reference [deg] sent with every packet (None: stop sending, fri_imp keeps the last)."""
        self.posture = None if posture_deg is None else np.radians(posture_deg)
        with self._lock:
            self._send()

    def home_pose(self):
        """TCP position and rotation at HOME_DEG (the sim's reset pose)."""
        return tcp_pose(np.radians(HOME_DEG), self.tcp)

    def go_home(self, joint_tol_deg=2.0, settle_s=8.0):
        """TCP straight up to the home height (if below it), then in a straight line to the home pose, at the
        setpoint speeds (clear the way first); then wait up to settle_s for the null-space posture to bring the
        joints within joint_tol_deg of HOME_DEG. Returns the largest joint deviation [deg]."""
        p_home, R_home = self.home_pose()
        s = self.state()
        if s.tcp_p[2] < p_home[2] - 0.01:
            self.move_and_wait([s.tcp_p[0], s.tcp_p[1], p_home[2]], s.tcp_R, pos_tol=0.005, rot_tol=0.035)
        # 5 mm / 2 deg: the impedance loop can rest a few mm off (2.7 mm measured at rest); joint_tol_deg checks below
        self.move_and_wait(p_home, R_home, pos_tol=0.005, rot_tol=0.035)
        deadline = time.monotonic() + settle_s
        while True:
            off = float(np.degrees(np.abs(np.asarray(self.state().q) - np.radians(HOME_DEG))).max())
            if off <= joint_tol_deg or time.monotonic() > deadline:
                return off
            self._touch()
            time.sleep(0.05)

    def go_home_gentle(self, joint_tol_deg=2.0, settle_s=8.0):
        """go_home's path, gently (deploy_policy --gentle-home): from fri_imp's setpoint (not the measured TCP, so the first
        target continues the setpoint where it is), as gentle_home_moves' S-curves at about half the setpoint speeds
        and a fifth of its accelerations (a lift from below the home height starts slower still); then go_home's
        final wait and settle. One target per fri_imp cycle, sent on each of its state packets for the next cycle
        on the cabinet clock: fri_imp's setpoint stops at each target it has, so targets that arrive off its cycle
        (some cycles none, some two) would make it brake and catch up every few cycles at its full 0.5 m/s^2. RobotFrozen on a freeze, RobotUnavailable if fri_imp leaves RUN or stops publishing.
        Returns the largest joint deviation [deg]."""
        p_home, R_home = self.home_pose()
        s = self.state()
        if np.isfinite(s.setpoint_p).all() and np.isfinite(s.setpoint_R).all():
            p0, R0 = s.setpoint_p, s.setpoint_R
        else:
            p0, R0 = s.tcp_p, s.tcp_R
        moves = gentle_home_moves(p0, R0, p_home, R_home)
        fri_time0, seq = s.fri_time, s.seq
        switch = sys.getswitchinterval()
        sys.setswitchinterval(0.0005)  # another busy thread (cameras, view) holds the GIL up to 5 ms otherwise
        try:
            self._stream_gentle(moves, fri_time0, seq)
        finally:
            sys.setswitchinterval(switch)
        self.move_and_wait(p_home, R_home, pos_tol=0.005, rot_tol=0.035)
        deadline = time.monotonic() + settle_s
        while True:
            off = float(np.degrees(np.abs(np.asarray(self.state().q) - np.radians(HOME_DEG))).max())
            if off <= joint_tol_deg or time.monotonic() > deadline:
                return off
            self._touch()
            time.sleep(0.05)

    def _stream_gentle(self, moves, fri_time0, seq):
        """go_home_gentle's targets: on each fri_imp state packet the pose for its next cycle."""
        total = sum(move.duration for move in moves)
        while True:
            deadline = time.monotonic() + 0.1
            while True:  # the next state packet: fri_imp has just finished a cycle
                with self._state_lock:
                    self._receiver.poll()
                    latest = self._receiver.latest
                if latest.seq != seq or time.monotonic() > deadline:
                    break
                time.sleep(0.0002)
            s = self.state()
            seq = s.seq
            if s.frozen:
                raise RobotFrozen(s.reason)
            if not s.running:
                raise RobotUnavailable("fri_imp left RUN (phase %s) while going home" % s.phase)
            t = s.fri_time - fri_time0 + GENTLE_CYCLE_S
            self.move(*gentle_pose(moves, t))
            if t >= total:
                return

    # ---- state
    def state(self, max_age=0.1):
        """Newest RobotState; waits up to max_age [s] for one younger than max_age (sender clock: same PC), else
        RobotUnavailable. (After a pause the socket buffer holds old states and dropped the new ones: they are
        drained and the next fresh one, 5 ms away, is waited for.)"""
        deadline = time.monotonic() + max_age
        with self._state_lock:
            while True:
                self._receiver.poll()
                s = self._receiver.latest
                if (s is not None and time.time() - s.t_send <= max_age) or time.monotonic() > deadline:
                    break
                time.sleep(0.001)
        if s is None:
            raise RobotUnavailable("no state from fri_imp on UDP %d (start fri_imp --gripper)" %
                                   self._receiver.sock.getsockname()[1])
        age = time.time() - s.t_send
        if age > max_age:
            raise RobotUnavailable("fri_imp state is %.2f s old (fri_imp stopped?)" % age)
        q = np.array(s.q)
        tcp_p, tcp_R = tcp_pose(q, self.tcp)
        return RobotState(phase=s.phase, session=s.session, q=q, qd=np.array(s.qd), q_cmd=np.array(s.q_cmd),
                          tau_ext=np.array(s.tau_ext), tcp_p=tcp_p, tcp_R=tcp_R, setpoint_p=np.array(s.setpoint_p),
                          setpoint_R=np.array(s.setpoint_R).reshape(3, 3),
                          gripper=None if s.gripper is None else GripperStatus(
                              s.gripper[0], *(int(v) for v in s.gripper[1:])),
                          target_age=s.target_age, target_seq=s.target_seq, margin=s.margin, freezes=s.freezes,
                          reason=s.reason, fri_time=s.fri_time, t_send=s.t_send, seq=s.seq)

    def wait_for_run(self, timeout=60.0, verbose=True):
        """Until fri_imp is in RUN (after its hold and handover); RobotFrozen if it is frozen."""
        deadline, last = time.monotonic() + timeout, None
        while True:
            s = self.state(max_age=1.0)
            if s.running:
                return s
            if s.frozen:
                raise RobotFrozen(s.reason)
            if verbose and s.phase != last:
                print({"wait": "fri_imp waiting: start DrakeFRITorqueDriver and hold Start",
                       "hold": "fri_imp holding: hands off the arm",
                       "retreat": "fri_imp retreating into the workspace",
                       "handover": "fri_imp handing over"}.get(s.phase, "fri_imp phase " + s.phase), flush=True)
                last = s.phase
            if time.monotonic() > deadline:
                raise TimeoutError("fri_imp not in RUN after %.0f s (phase %s)" % (timeout, s.phase))
            time.sleep(0.05)

    def close(self):
        self._stop.set()
        self._thread.join(1.0)
        self._sender.close()
        self._receiver.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
