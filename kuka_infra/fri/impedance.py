"""The cell's controller: TCP targets through the cabinet's joint impedance, one FRI client at 200 Hz (NumPy, pyfri,
Python 3.8). Command `fri_imp`.

Cabinet side: DrakeFRITorqueDriver (java/), a PositionHold in JointImpedanceControlMode, K = 1000, 1000, 1000, 500, 500,
500, 500 Nm/rad, damping ratio 1, gravity compensation of the bare links, FRI joint TORQUE overlay, 5 ms. This client
sends the commanded joint position q_cmd (the spring's set point) and an overlay torque that carries the tool's weight.
Run on the robot PC (it moves the arm once the app is COMMANDING_ACTIVE)::

    fri_imp --gripper                 # targets from a policy client (deploy/robot.py Kuka) over UDP
    fri_imp --steps                   # the scripted sim-vs-real schedule (steps.py)
    fri_imp --replay X_actions.csv    # a sim episode's 20 Hz absolute targets (CLab tools/real/imp_replay.py);
                                      # move to its q0 first (fri_move)

--config JSON overrides config.DEFAULT (gains, limits, workspace, ports). --gripper owns a robotiq_2f.GripperProcess;
gripper commands come with the targets. Targets arrive on UDP target_port (targets.py, latest wins); every cycle the
state goes out on UDP state_port (state.py), also while monitoring. --log defaults to $KUKA_OUT/imp/fri_imp_TIME.csv;
beside it *_imp.csv (contact / IK trajectory diagnostics) and *_config.json (resolved configuration, final freeze
reason). The logs are written when the client stops.

Phases inside COMMANDING_ACTIVE (every activation starts at hold):
  hold      the spring holds the activation pose (tool weight fed forward) for --hold-seconds and until
            |external torque - tool| stays below --hands-off-nm for 0.5 s with the arm still; outside a workspace
            boundary (or within 5 mm of one):
  retreat   the spring's anchor moves every guard point back inside at bounded speed
  handover  over start_ramp_s (minimum jerk) the setpoint's clock ramps up from the TCP pose of the anchor
  run       ImpCore integrates an IK trajectory q_des towards the setpoint, which follows the latest target at
            setpoint_speed / setpoint_ang_speed, clamped into the workspace; a target older than target_timeout_s
            stops the setpoint (hold where it is). The workspace guard runs every cycle (wall torques in its bands).
            q_des never uses measured joints; the measured q bounds only the spring torque (contact limit)
  freeze    latched: guard freeze, a joint faster than qd_freeze_deg, the TCP faster than tcp_speed_freeze, a joint
            closer than limit_freeze_deg to its limit, |ext - tool| above ext_freeze_nm (if set), contact limited for
            contact_timeout_s, an infeasible stop, a non-finite value. The LAST SENT q_cmd ramps (bounded speed and
            acceleration, braking first if faster) to the measured q at the trigger: freeze, never snap. A target with
            the RESET flag waits for that ramp and a quiet arm, then holds and starts a new handover
Release Start: the cabinet holds; pressing it again starts at hold (the cabinet first drives back to the app's start
pose, unguarded). Contact bounds are spring-only, not a limit on the cabinet damper or the total joint torque.
"""
import argparse
import json
import os
import signal
import time
from pathlib import Path

# Before numpy loads: OpenBLAS worker threads wake up for the larger matrix products and stall a 5 ms FRI cycle by up
# to ~40 ms; single-threaded those products take < 0.1 ms.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pyfri as fri  # noqa: E402

from kuka_infra import paths  # noqa: E402
from kuka_infra.fri import config  # noqa: E402
from kuka_infra.fri.guard import Q_LIMIT, GuardStatus, link_frames  # noqa: E402
from kuka_infra.fri.guard_fast import FastWorkspaceGuard  # noqa: E402
from kuka_infra.fri.impedance_core import ImpCore, joint_ramp, tool_weight  # noqa: E402
from kuka_infra.fri.log import CycleLog, joint_cols, session_names  # noqa: E402
from kuka_infra.fri.move import min_jerk  # noqa: E402
from kuka_infra.fri.rt import CLIENT_CPU, warm_core  # noqa: E402
from kuka_infra.fri.setpoint import Setpoint, quat_to_rot, rotation, rotvec  # noqa: E402
from kuka_infra.fri.state import PHASES, StatePublisher  # noqa: E402
from kuka_infra.fri.targets import GRIPPER, POSE, POSTURE, RESET, TargetReceiver  # noqa: E402
from kuka_infra.model.dynamics import RigidBodyModel  # noqa: E402

COLUMNS = (["t", "fri_time", "session", "phase", "gain", "target_age", "target_seq", "stale", "step"]
           + ["sp_x", "sp_y", "sp_z", "sp_rx", "sp_ry", "sp_rz", "tcp_x", "tcp_y", "tcp_z"]
           + ["e_x", "e_y", "e_z", "e_rx", "e_ry", "e_rz", "lambda_cond", "guard_margin", "gripper_pos"]
           + joint_cols("q", "qd", "qcmd", "taucmd", "tau", "ext"))
DETAIL_COLUMNS = (["t", "fri_time", "phase", "contact_s", "infeasible", "ik_pos_m", "ik_rot_rad"]
                  + joint_cols("qdes", "vdes", "ades", "spring", "contact"))
# ik_* is the IK's beginning-of-interval error, already computed by ImpCore;
# qdes/vdes/ades are its resulting end-of-interval state. Repeating FK solely
# for diagnostics in the real-time callback costs ~0.1 ms with a warm SMT peer.
QD_FILTER = 0.5  # per-cycle IIR weight of the joint velocity estimate (1: raw differences)
# per-cycle low-pass weight (~25 ms) of |external torque - tool| for ext_freeze_nm: a stick-slip reaction (+-11 Nm,
# sign flipping every 5-10 ms) must not freeze, a push must
HANDS_ALPHA = 0.2
REPLAY_START_TOL_DEG = 0.5  # --replay freezes at RUN if the joints are further than this from the sim's q0


def load_model(cfg):
    """The identified model JSON if present, else the URDF + tool payload placeholder; (model, description)."""
    path = Path(cfg["model"])
    if path.exists():
        return RigidBodyModel.load(path), "model %s (%s)" % (path, RigidBodyModel.load(path).meta.get("source", "?"))
    return RigidBodyModel.placeholder(cfg["payload"]), "PLACEHOLDER model: URDF + %s (no %s)" % (cfg["payload"], path)


class ReplaySchedule:
    """--replay: absolute TCP targets exported by CLab tools/real/imp_replay.py (t,x,y,z,rx,ry,rz,... one row per
    policy step; X_actions.csv reads X_meta.json beside it). Cycle n since the first RUN cycle, on the cabinet clock, uses row
    n // (policy_dt / host_dt), as the sim replay does; the last row holds once the rows run out."""

    def __init__(self, path):
        path = Path(path)
        with open(str(path)) as f:
            header = f.readline().strip().split(",")
        if header[:7] != ["t", "x", "y", "z", "rx", "ry", "rz"]:
            raise ValueError("replay CSV needs columns t,x,y,z,rx,ry,rz first, got " + str(header))
        rows = np.loadtxt(str(path), delimiter=",", skiprows=1, ndmin=2)
        meta = json.loads(path.with_name(path.stem.replace("actions", "meta") + ".json").read_text())
        self.policy_dt, self.host_dt = float(meta["policy_dt"]), float(meta["host_dt"])
        self.per_row = int(round(self.policy_dt / self.host_dt))
        if (not np.isfinite(rows).all() or abs(self.per_row * self.host_dt - self.policy_dt) > 1e-9
                or not np.allclose(rows[:, 0], np.arange(len(rows)) * self.policy_dt, atol=1e-6)):
            raise ValueError("replay rows must be finite and spaced by policy_dt, a multiple of host_dt")
        self.q0 = np.radians(np.asarray(meta["q0_deg"], dtype=float))
        self.p = rows[:, 1:4]
        self.R = [rotation(v) for v in rows[:, 4:7]]
        self.duration = len(rows) * self.policy_dt

    def target(self, t):
        """Position, rotation and row index at t [s] since the first RUN cycle, and whether the rows ran out."""
        i = min(int(round(t / self.host_dt)) // self.per_row, len(self.p) - 1)
        return self.p[i], self.R[i], i, t >= self.duration


class ImpClient(fri.LBRClient):
    def __init__(self, cfg, model, theta, targets, args, gripper=None, steps=None, states=None):
        """cfg: config.load(); model: dynamics.RigidBodyModel; theta: tool payload [m, m c] in the flange frame;
        targets: targets.TargetReceiver; args: hold_seconds, hands_off_nm; gripper: robotiq_2f.GripperProcess;
        steps: steps.Schedule or ReplaySchedule (no UDP targets); states: state.StatePublisher."""
        config.validate(cfg)
        if not cfg["cabinet_link_gravity"]:
            raise ValueError("fri_imp requires DrakeFRITorqueDriver's bare-link gravity compensation")
        if theta is not None and (np.shape(theta) != (4,) or not np.isfinite(theta).all()):
            raise ValueError("tool payload must contain four finite mass/first-moment values")
        for key in ("start_ramp_s", "target_timeout_s", "setpoint_speed", "setpoint_accel",
                    "setpoint_ang_speed", "setpoint_ang_accel"):
            if not np.isfinite(cfg[key]) or cfg[key] <= 0:
                raise ValueError("fri_imp requires finite positive " + key)
        super().__init__()
        self.cfg, self.args, self.theta = cfg, args, theta
        self.steps = steps
        self.core = ImpCore(model, cfg)
        self.guard = FastWorkspaceGuard(**config.guard_kwargs(cfg))  # WorkspaceGuard, vectorised
        self.setpoint = Setpoint(cfg, self.guard)
        self.targets, self.gripper, self.states = targets, gripper, states
        self.phase, self.refused, self.reason = "wait", None, ""
        self.qd_freeze = np.radians(cfg["qd_freeze_deg"])
        self.posture = None if cfg["posture_deg"] is None else np.radians(cfg["posture_deg"])
        self.gripper_sent = self.gripper_pos = self.gripper_status = None
        self.margin = np.nan  # smallest guard margin [m]
        self.reset_seq = 0
        self.freezes = 0
        self._new_activation()
        self.log = CycleLog(COLUMNS, labels={"session": session_names(), "phase": PHASES})
        self.details = CycleLog(DETAIL_COLUMNS, labels={"phase": PHASES})

    def _new_activation(self):
        self.anchor = self.freeze_q = self.q_prev = self.t_active = self.t_quiet = None
        self.qd = np.zeros(7)
        self.hands_filt = None
        self.s, self.t_ramp, self.q_posture = 0.0, 0.0, None
        self.info = None
        self.last_command = None
        self.freeze_goal = None
        self.command_velocity = np.zeros(7)
        self.reset_pending = False
        self.last_tool = np.zeros(7)
        self.contact_events = 0
        self.was_contact = False
        self.t_run0, self.q_run0, self.step_i, self.steps_done = None, None, -1, False
        self.core.q_des = self.core.q_cmd = None
        self.core.contact[:] = False
        self.core.contact_s = 0.0
        self.setpoint.p = self.setpoint.R = None

    def onStateChange(self, old_state, new_state):
        print("session %s -> %s" % (old_state.name, new_state.name), flush=True)
        if new_state == fri.ESessionState.COMMANDING_WAIT:
            self._new_activation()
            if self.phase != "refused":
                self.phase = "hold"
        elif old_state == fri.ESessionState.COMMANDING_ACTIVE and self.phase != "refused":
            self.phase = "wait"

    def _accepted(self, state):
        if not (state.getOverlayType() == fri.EOverlayType.JOINT
                and state.getClientCommandMode() == fri.EClientCommandMode.TORQUE):
            if self.refused is None:
                self.refused = "overlay=%s command_mode=%s" % (state.getOverlayType().name,
                                                               state.getClientCommandMode().name)
                print("REFUSED: %s (needs DrakeFRITorqueDriver)" % self.refused, flush=True)
            self.phase = "refused"
            self.robotCommand().setJointPosition(np.asarray(state.getIpoJointPosition(), dtype=np.float32))
            if state.getClientCommandMode() == fri.EClientCommandMode.TORQUE:
                self.robotCommand().setTorque(np.zeros(7, dtype=np.float32))
            elif state.getClientCommandMode() == fri.EClientCommandMode.WRENCH:
                self.robotCommand().setWrench(np.zeros(6, dtype=np.float32))
            return False
        # Before COMMANDING_ACTIVE the cabinet still reports a stale mode (CART_IMP in
        # every earlier log), switching to JOINT_IMP once the PositionHold motion starts.
        if (state.getSessionState() != fri.ESessionState.COMMANDING_ACTIVE
                or state.getControlMode() == fri.EControlMode.JOINT_IMP_CONTROL_MODE):
            return True
        self.refused = "requires JOINT_IMP_CONTROL_MODE, got " + state.getControlMode().name
        self.phase = "refused"
        self.robotCommand().setJointPosition(np.asarray(state.getIpoJointPosition(), dtype=np.float32))
        self.robotCommand().setTorque(np.zeros(7, dtype=np.float32))
        return False

    def _send(self, q_cmd, tau):
        if not np.isfinite(q_cmd).all() or not np.isfinite(tau).all():
            raise ValueError("refusing non-finite FRI command")
        if self.last_command is not None:
            self.command_velocity = (q_cmd - self.last_command) / self.robotState().getSampleTime()
        self.last_command = q_cmd.copy()
        self.robotCommand().setJointPosition(q_cmd.astype(np.float32))
        self.robotCommand().setTorque(tau.astype(np.float32))

    def waitForCommand(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        if not np.isfinite(q).all():
            raise RuntimeError("non-finite FRI position in COMMANDING_WAIT; no new hold anchor")
        tau = np.zeros(7)
        if self._accepted(state):
            if self.anchor is None:
                self.anchor = q.copy()
            tau = -self._tool_weight(q)
            self._send(self.anchor, tau)
        self._record(state, q, self.anchor if self.anchor is not None else q, tau, None)

    def _poll_targets(self, now):
        """Latest target pose (or None, None), its age, and gripper / reset / posture side effects."""
        self.targets.poll()
        t = self.targets.latest
        if t is None:
            return None, None, None
        if t.flags & GRIPPER and self.gripper is not None and t.gripper != self.gripper_sent:
            self.gripper.move(*(int(round(v)) for v in t.gripper))  # shared memory write, no I/O here
            self.gripper_sent = t.gripper
        if t.flags & POSTURE:
            self.q_posture = np.clip(np.asarray(t.posture, dtype=float), -self.core.soft, self.core.soft)
        if t.flags & RESET and t.seq > self.reset_seq:
            self.reset_seq = t.seq
            if self.phase == "freeze":
                # Do not stop a moving freeze ramp or re-anchor to the measured position in one cycle: the freeze
                # phase ends once its ramp has arrived and the arm is quiet (command()).
                self.t_quiet = None
                self.anchor = self.freeze_q
                self.reset_pending = True
                print("RESET requested: hold, then handover once hands off and inside", flush=True)
        if not t.flags & POSE:
            return None, None, self.targets.age(now)
        return np.asarray(t.position, dtype=float), quat_to_rot(t.quat), self.targets.age(now)

    def _scripted(self, state, q):
        """--steps: the schedule's target on the cabinet clock since the first RUN cycle, always fresh, and its
        null-space posture (from the joints at that cycle to steps.HOME_DEG). --replay: the sim's rows on the cabinet
        clock, posture fixed at the first RUN joints (the sim keeps it at its reset joints); freezes at once if those
        joints are not the sim's q0."""
        t = state.getTimestampSec() + 1e-9 * state.getTimestampNanoSec()
        if isinstance(self.steps, ReplaySchedule):
            if self.t_run0 is None:
                self.t_run0, self.q_run0, self.q_posture = t, q.copy(), q.copy()
                off = float(np.degrees(np.abs(q - self.steps.q0)).max())
                print("REPLAY: %d rows, %.2f s; start joints %.3f deg from the sim's q0" %
                      (len(self.steps.p), self.steps.duration, off), flush=True)
                if off > REPLAY_START_TOL_DEG:
                    self._freeze(q, "replay start %.2f deg from the sim's q0: move there with fri_move first" % off)
            p, R, self.step_i, done = self.steps.target(t - self.t_run0)
            if done and not self.steps_done:
                self.steps_done = True
                print("REPLAY DONE: holding the last target; stop the app", flush=True)
            return p, R, 0.0
        if self.t_run0 is None:
            self.t_run0, self.q_run0 = t, q.copy()
        p, R, i, done = self.steps.target(t - self.t_run0)
        self.q_posture = np.clip(self.steps.posture(t - self.t_run0, self.q_run0), -self.core.soft, self.core.soft)
        if i != self.step_i:
            self.step_i = i
            print("STEP %s (t %.1f s)" % (self.steps.names[i], t - self.t_run0), flush=True)
        if done and not self.steps_done:
            self.steps_done = True
            print("STEPS DONE: holding at home; stop the app", flush=True)
        return p, R, 0.0

    def _freeze(self, q, reason):
        if self.phase == "freeze":
            return
        # q is NOT a new command: the last sent position and velocity ramp towards it.
        self.freeze_goal = q.copy()
        self.phase, self.reason, self.s = "freeze", reason, 0.0
        self.freeze_q = (self.last_command if self.last_command is not None else q).copy()
        self.freezes += 1
        print("FREEZE #%d: %s" % (self.freezes, reason), flush=True)
        self.reset_pending = False

    def _freeze_reason(self, q, status, hands):
        if status.frozen:
            return "guard: %s" % status.reason
        fast = np.abs(self.qd) / self.qd_freeze
        if fast.max() > 1.0:
            return "J%d at %.0f deg/s" % (fast.argmax() + 1, np.degrees(self.qd[fast.argmax()]))
        v = np.linalg.norm(self.info.xdot[:3])
        if v > self.cfg["tcp_speed_freeze"]:
            return "TCP at %.2f m/s" % v
        near = np.degrees(Q_LIMIT - np.abs(q))
        if near.min() < self.cfg["limit_freeze_deg"]:
            return "J%d %.1f deg from its limit" % (near.argmin() + 1, near.min())
        if self.cfg["ext_freeze_nm"] is not None and np.abs(hands).max() > self.cfg["ext_freeze_nm"]:
            return "external torque %.1f Nm (low-passed)" % np.abs(hands).max()
        return None

    def _tool_weight(self, q, frames=None):
        """Torque the tool's weight applies (fed forward, and taken off the external torque)."""
        if not self.cfg["tool_gravity"] or self.theta is None:
            return np.zeros(7)
        return tool_weight(frames or link_frames(q), self.theta)

    def _ramp(self, goal, dt, speed=None):
        vmax = self.core.vmax if speed is None else np.full(7, speed)
        return joint_ramp(self.last_command, self.command_velocity, goal, dt, vmax, self.core.amax)[0]

    def _hold_or_retreat(self, q, hands, now, dt):
        """Spring phases before the handover; returns the q_cmd to send."""
        quiet = np.abs(hands).max() < self.args.hands_off_nm and np.degrees(np.abs(self.qd)).max() < 2.0
        self.t_quiet = (self.t_quiet if self.t_quiet is not None else now) if quiet else None
        ready = (self.t_quiet is not None and now - self.t_quiet >= 0.5
                 and now - self.t_active >= self.args.hold_seconds)
        if self.phase == "retreat":
            dq = self.guard.retreat_step(q, dt)
            if not quiet:
                self.phase, self.anchor = "hold", self.last_command.copy()
                print("RETREAT paused: hands on or moving", flush=True)
            elif not dq.any() and self.guard.reset(q):
                self.phase, self.t_quiet = "hold", None
                self.anchor = self.last_command.copy()
                print("RETREAT done: inside", flush=True)
            else:
                self.anchor = self.anchor + dq
        elif ready and np.max(np.abs(self.command_velocity)) < 1e-9:
            if self.guard.reset(q) and not self.guard.retreat_step(q, dt).any():
                if np.any(np.abs(self.last_command) > self.core.soft):
                    self._freeze(q, "hold anchor inside impedance joint-limit margin")
                    return self.last_command.copy()
                # Preserve the spring's anchor, even if q differs under load.
                self.anchor = self.last_command.copy()
                self.core.reset(self.anchor)
                self.setpoint.reset(*self.core.tcp_pose(link_frames(self.anchor)))
                self.phase, self.t_ramp = "handover", 0.0
                if self.q_posture is None:
                    self.q_posture = self.anchor.copy() if self.posture is None else self.posture.copy()
                print("HANDOVER: cabinet spring holds; ramp TCP trajectory", flush=True)
            else:
                self.phase = "retreat"
                print("RETREAT: outside or within 5 mm of a boundary", flush=True)
        return self._ramp(self.anchor, dt)

    def command(self):
        state = self.robotState()
        q = np.asarray(state.getMeasuredJointPosition(), dtype=float)
        reported_q = q.copy()
        if not self._accepted(state):
            return self._record(state, q, q, np.zeros(7), None)
        now, dt = time.monotonic(), state.getSampleTime()
        if not np.isfinite(dt) or dt <= 0:
            raise RuntimeError("FRI sample time must be finite and positive")
        valid_q = q.shape == (7,) and np.isfinite(q).all()
        if not valid_q:
            if self.q_prev is None and self.last_command is None:
                raise RuntimeError("non-finite first FRI position; no known finite hold anchor")
            q = (self.q_prev if self.q_prev is not None else self.last_command).copy()
            self._freeze(q, "non-finite measured position")
        if self.q_prev is not None and valid_q:
            self.qd += QD_FILTER * ((q - self.q_prev) / dt - self.qd)
        self.q_prev = q.copy()
        if self.anchor is None:
            self.anchor = q.copy()
        if self.last_command is None:
            self.last_command = self.anchor.copy()
        if self.t_active is None:
            self.t_active = now
        frames = link_frames(q)
        tool_w = self._tool_weight(q, frames)
        if not np.isfinite(tool_w).all():
            self._freeze(q, "non-finite tool weight")
            tool_w = self.last_tool.copy()
        self.last_tool = tool_w.copy()
        hands = np.asarray(state.getExternalTorque(), dtype=float) - tool_w
        if not np.isfinite(hands).all() or not np.isfinite(state.getMeasuredTorque()).all():
            self._freeze(q, "non-finite torque measurement")
            hands = np.full(7, np.inf)
        else:
            self.hands_filt = hands.copy() if self.hands_filt is None else self.hands_filt + HANDS_ALPHA * (
                hands - self.hands_filt)
        target_p, target_R, age = self._poll_targets(now)
        if self.steps is not None and self.phase == "run":
            target_p, target_R, age = self._scripted(state, self.core.q_des)
        if ((target_p is not None and (not np.isfinite(target_p).all() or not np.isfinite(target_R).all()))
                or (self.q_posture is not None and not np.isfinite(self.q_posture).all())):
            self._freeze(q, "non-finite target")
        tau = -tool_w
        if self.phase in ("hold", "retreat"):
            q_cmd = self._hold_or_retreat(q, hands, now, dt)
            p_hold, R_hold = ((self.setpoint.p, self.setpoint.R) if self.setpoint.p is not None
                              else self.core.tcp_pose(frames))
            self.info = self.core.measured_info(q, self.qd, p_hold, R_hold, frames)
            reason = self._freeze_reason(q, GuardStatus(False, "", np.zeros(7), {}), self.hands_filt)
            if np.any(self.core.K * np.abs(q_cmd - q) > self.core.cap):
                reason = "hold/retreat spring torque limit"
            if reason:
                self._freeze(q, reason)
        elif self.phase in ("handover", "run"):
            status = self.guard.update(q, self.qd)
            self.margin = min(status.margins.values())
            if self.phase == "handover":
                self.t_ramp += dt
                self.s = float(min_jerk(self.t_ramp / self.cfg["start_ramp_s"]))
                if self.s >= 1.0:
                    self.phase = "run"
                    print("RUN", flush=True)
            else:
                self.s = 1.0
            # Scale Setpoint's clock, not a measured joint offset. q_des and
            # setpoint start at the same pose, with zero trajectory velocity.
            p_start, R_start = self.setpoint.p.copy(), self.setpoint.R.copy()
            p_d, R_d = self.setpoint.update(target_p, target_R, age, dt * self.s)
            self.info = self.core.measured_info(q, self.qd, p_d, R_d, frames)
            reason = self._freeze_reason(q, status, self.hands_filt)
            if reason is None:
                try:
                    # Explicit Euler: error at the START of the interval,
                    # velocity over this interval. Using the updated pose in
                    # both terms would count this cycle's displacement twice
                    # and produce an approximately one-cycle trajectory lead.
                    q_cmd = self.core.step(q, p_start, R_start, self.s * self.setpoint.velocity, self.q_posture, dt)
                    tau = tau + self.core.trajectory_feedforward() + self.s * status.tau_wall
                except (ValueError, np.linalg.LinAlgError) as exc:
                    reason = "IK/trajectory failure: " + str(exc)
                if reason is None:
                    contact = self.core.contact.any()
                    if contact and not self.was_contact:
                        self.contact_events += 1
                        print("CONTACT LIMIT: joints " + str((np.flatnonzero(self.core.contact) + 1).tolist()), flush=True)
                    self.was_contact = contact
                    if self.core.infeasible:
                        reason = "spring/joint stopping bound moved inside braking distance"
                    elif self.core.contact_s >= self.cfg["impedance"]["contact_timeout_s"]:
                        reason = "contact limit for %.3f s" % self.core.contact_s
                    elif not np.isfinite(q_cmd).all() or not np.isfinite(tau).all():
                        reason = "non-finite command"
            if reason:
                self._freeze(q, reason)
                self.guard.frozen = False  # this client latches its own freeze; the guard re-checks each cycle
        if self.phase == "freeze":
            q_cmd = self._ramp(self.freeze_goal, dt, np.radians(self.cfg["impedance"]["freeze_speed_deg"]))
            self.freeze_q = q_cmd.copy()
            tau = -tool_w
            if (self.reset_pending and valid_q and np.max(np.abs(self.command_velocity)) < 1e-3
                    and np.all(np.abs(q_cmd - self.freeze_goal) <= self.core.amax * dt * dt / 8 + 1e-6)
                    and np.max(np.abs(hands)) < self.args.hands_off_nm
                    and np.max(np.abs(self.qd)) < np.radians(2)):
                self.phase, self.anchor, self.t_quiet = "hold", q_cmd.copy(), None
                self.q_posture = None
                self.t_run0, self.q_run0, self.step_i, self.steps_done = None, None, -1, False
                self.reset_pending = False
        # No PC-side measured-velocity damping: only cap the overlay; the cabinet's damping stays inside the cabinet.
        tau = np.clip(tau, -np.asarray(self.cfg["tau_cap"]), self.cfg["tau_cap"])
        self._send(q_cmd, tau)
        self._record(state, reported_q, q_cmd, tau, age)

    def monitor(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        self.targets.poll()  # keep the socket drained; the age tells the operator whether targets come
        if len(self.log) % 40 == 0:  # 5 Hz is enough for the status line
            self.margin = min(self.guard.update(q, np.zeros(7)).margins.values())
            self.guard.frozen = False
        self._record(state, q, q, np.zeros(7), self.targets.age())

    def _record(self, state, q, q_cmd, tau, age):
        if not np.isfinite(q).all():
            self.info = None  # do not present the last finite pose as a current measurement
        elif self.setpoint.p is not None and (self.phase not in ("handover", "run") or self.info is None):
            self.info = self.core.measured_info(q, self.qd, self.setpoint.p, self.setpoint.R)
        sp_p = self.setpoint.p if self.setpoint.p is not None else np.full(3, np.nan)
        sp_r = rotvec(self.setpoint.R) if self.setpoint.R is not None else np.full(3, np.nan)
        info = self.info
        latest = self.targets.latest
        if self.gripper is not None and len(self.log) % 10 == 0:
            # None also when the read meets the gripper process's write: not "no gripper", the last one still holds
            st = self.gripper_status = self.gripper.status() or self.gripper_status
            self.gripper_pos = st[3].pos if st else None
        self.log.add(np.concatenate([
            [time.monotonic(), state.getTimestampSec() + 1e-9 * state.getTimestampNanoSec(),
             int(state.getSessionState()), PHASES.index(self.phase), self.s, np.nan if age is None else age,
             latest.seq if latest else -1, float(self.setpoint.stale), self.step_i], sp_p, sp_r,
            info.p if info else np.full(3, np.nan), info.e if info else np.full(6, np.nan),
            [info.lambda_cond if info else np.nan, self.margin, np.nan if self.gripper_pos is None else self.gripper_pos],
            q, self.qd, q_cmd, tau, state.getMeasuredTorque(), state.getExternalTorque()]))
        if self.states is not None:
            st = self.gripper_status
            self.states.publish(
                session=int(state.getSessionState()), phase=self.phase, target_seq=latest.seq if latest else 0,
                freezes=self.freezes, fri_time=state.getTimestampSec() + 1e-9 * state.getTimestampNanoSec(),
                q=np.asarray(q, dtype=float).tolist(), qd=self.qd.tolist(), q_cmd=np.asarray(q_cmd, dtype=float).tolist(),
                tau_ext=np.asarray(state.getExternalTorque(), dtype=float).tolist(), setpoint_p=sp_p.tolist(),
                setpoint_R=None if self.setpoint.R is None else self.setpoint.R.ravel().tolist(),
                gripper=None if st is None else [st[0], float(st[1]), st[2]] + list(st[3]), target_age=age,
                margin=float(self.margin), reason=self.reason)
        core = self.core
        if core.q_des is None or self.setpoint.p is None:
            pos_error = rot_error = np.nan
            qdes = np.full(7, np.nan)
        else:
            pos_error, rot_error = np.linalg.norm(core.ik_error[:3]), np.linalg.norm(core.ik_error[3:])
            qdes = core.q_des
        self.details.add(np.concatenate([
            [time.monotonic(), state.getTimestampSec() + 1e-9 * state.getTimestampNanoSec(),
             PHASES.index(self.phase), core.contact_s, float(core.infeasible), pos_error, rot_error],
            qdes, core.qdot_des, core.qddot_des, core.K * (q_cmd - q), core.contact.astype(float)]))

    def status(self):
        age = self.targets.age()
        text = "phase=%-8s gain=%.2f target " % (self.phase, self.s) + (
            "none" if age is None else "%.0f ms old" % (age * 1000))
        if self.info is not None:
            text += " |e| %.1f mm %.1f deg" % (np.linalg.norm(self.info.e[:3]) * 1000,
                                               np.degrees(np.linalg.norm(self.info.e[3:])))
        if self.phase == "freeze":
            text += " FROZEN: %s" % self.reason
        if self.core.contact.any():
            text += " CONTACT %.3fs" % self.core.contact_s
        return text

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        count = self.log.save_csv(path)
        self.details.save_csv(path.with_name(path.stem + "_imp.csv"))
        record = {"client": "imp", "resolved_config": self.cfg, "phase": self.phase,
                  "freeze_reason": self.reason, "freezes": self.freezes, "contact_events": self.contact_events}
        path.with_name(path.stem + "_config.json").write_text(json.dumps(record, indent=2) + "\n")
        return count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="JSON overrides of config.DEFAULT")
    ap.add_argument("--port", type=int, default=30200)
    ap.add_argument("--hold-seconds", type=float, default=1.0)
    ap.add_argument("--hands-off-nm", type=float, default=1.5)
    ap.add_argument("--gripper", action="store_true", help="own a robotiq_2f GripperProcess")
    ap.add_argument("--steps", action="store_true", help="targets from steps.Schedule (sim-vs-real test)")
    ap.add_argument("--replay", type=Path, help="X_actions.csv from CLab tools/real/imp_replay.py (meta beside it)")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--cpu", type=int, default=CLIENT_CPU)
    ap.add_argument("--log", type=Path, default=paths.out_dir("imp") / ("fri_imp_" + time.strftime("%Y%m%d_%H%M%S") + ".csv"))
    args = ap.parse_args()
    cfg = config.load(args.config, **({"gripper": True} if args.gripper else {}))
    if args.config:
        for key in ("model", "payload"):
            if not Path(cfg[key]).is_absolute():
                cfg[key] = str(args.config.resolve().parent / cfg[key])
    steps = None
    if args.steps and args.replay:
        raise SystemExit("--steps and --replay exclude each other")
    if args.replay:
        steps = ReplaySchedule(args.replay)
        print("REPLAY: %s, %.2f s after RUN; start at q0 %s deg" %
              (args.replay, steps.duration, np.round(np.degrees(steps.q0), 2).tolist()), flush=True)
    elif args.steps:
        from kuka_infra.fri.steps import Schedule
        steps = Schedule()
        print("STEPS: %d segments, %.2f s after RUN" % (len(steps.segments), steps.duration), flush=True)
    if cfg["impedance"]["dynamics_ff"] and not Path(cfg["model"]).is_file():
        raise FileNotFoundError("dynamics_ff requires the configured model file: " + cfg["model"])
    model, about = load_model(cfg)
    payload = json.loads(Path(cfg["payload"]).read_text())
    theta = payload["mass_kg"] * np.r_[1.0, payload["com_flange_m"]]
    print(about, flush=True)
    print("impedance: " + str(cfg["impedance"]), flush=True)
    print("workspace: %s; floor: %s" % (cfg["workspace"], cfg["floor"]), flush=True)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    targets = TargetReceiver(cfg["target_host"], cfg["target_port"])
    states = StatePublisher(cfg["state_host"], cfg["state_port"])
    gripper, app, client = None, None, None
    try:
        if cfg["gripper"]:
            from kuka_infra.gripper.robotiq_2f import GripperProcess
            gripper = GripperProcess(cfg["gripper_port"]).start()
        client = ImpClient(cfg, model, theta, targets, args, gripper, steps, states)
        if args.cpu >= 0:
            print(warm_core(args.cpu, args.timeout + 600), flush=True)
        app = fri.ClientApplication(client)
        if not app.connect(args.port, None):
            raise SystemExit("could not open UDP port %d" % args.port)
        print("Targets UDP %s:%d, state to %s:%d; start DrakeFRITorqueDriver, hold Start" %
              (cfg["target_host"], cfg["target_port"], cfg["state_host"], cfg["state_port"]), flush=True)
        first = last_print = None
        while app.step():
            now = time.monotonic()
            first, last_print = first or now, last_print or now
            state = client.robotState()
            if client.refused:
                print("REFUSED: " + client.refused, flush=True)
                break
            if now - last_print >= 0.5:
                print(state.getSessionState().name + " " + client.status(), flush=True)
                last_print = now
            if state.getSessionState() == fri.ESessionState.IDLE or now - first > args.timeout:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if app is not None:
            app.disconnect()
        targets.close()
        states.close()
        if gripper is not None:
            gripper.stop()
        if client is not None and len(client.log):
            print("log: %s (%d rows)" % (args.log, client.save(args.log)), flush=True)


if __name__ == "__main__":
    main()
