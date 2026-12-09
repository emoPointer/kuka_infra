#!/usr/bin/env python3
"""Torque-mode friction experiment on DrakeFRITorqueDriver: one joint at a time (--joint, or several in one
session with --joints), log every cycle.

Why torque mode: most of the friction is on the motor side of the gears, invisible to the joint torque
sensors (J7 2026-10-28: breakaway at 1.29 Nm commanded while the sensor saw ~0.24 Nm), so the friction an
OSC must overcome is only seen in the torque commanded to the joint. The other joints stay on the spring at
the activation pose, and every joint gets -Y(q) theta for the tool. Two ways to drive the tested joint:
  --drive spring (default) the cabinet's spring K (q_cmd - q) moves it: q_cmd runs along the reference, no
          PC torque on it, the friction is the spring torque (logged as spring_nm). The cabinet's own joint
          impedance is stable on every joint; the joint lags the reference by friction / K (2 Nm: 0.11 deg on
          J1-J3, 0.23 deg on J4-J7). The set-point lag (K x lag x qd) reads as viscous friction.
  --drive pc  q_cmd follows the measured position (the spring cancelled, --spring-lead-ms extrapolates it,
          as fri_teach) and a PC PID on the reference drives the joint. Its kd is sized on the link
          inertia; J2 (kd ~220 Nm s/rad) ran a 42 Hz limit cycle on the real arm, saturated at +-20 Nm, J1
          a milder one (2026-11-01, dyn_id_1101/friction.csv): at that frequency the joint's inertia is
          far below the link's (< ~0.4 kg m^2 on J2), so only J7's gains (10-30) are known to work.

Before anything moves (while monitoring, once the arm has been still 0.3 s): the sweep range of --joint,
up to --range-deg each way from where it stands, clipped where the joint comes within --limit-margin-deg
of its limit or the lowest floor check point (tool, fingers, flange, links 2-7; fri/guard.py geometry)
gets closer than --clearance to z = 0; at least --min-span-deg in total, else REFUSED. Loop gains from the
model's inertia at that pose (model.dynamics placeholder model, raised to INERTIA_MIN for the rotor).
The first J7 run (2026-10-30: 4 Hz on the 0.05 placeholder, 0.7 x breakaway feedforward) froze at 15 deg/s
in its first sweep; the mock calibrated to that log reproduces it and completes with the defaults now
(J7 inertia 0.19, 3 Hz, no feedforward, VEL_ALPHA 0.5: slips 6-9 deg/s, also with 2 extra cycles of delay).

Inside COMMANDING_ACTIVE (every activation starts at hold; a stage interrupted by a release is redone):
  hold    the spring holds; once READY, --hold-seconds passed and |external torque - tool| stayed below
          --hands-off-nm for 0.5 s, the stages start
  ramp    (both directions, unless --no-breakaway) the joint torque rises at --ramp-rate until the joint
          moves: the breakaway torque; then the spring takes the joint for --settle s.
          spring: --relax s held, then q_cmd moves away at ramp-rate / K; the breakaway is the largest spring
          torque before the joint has moved SPRING_MOVED_DEG (or 1 deg/s).
          pc: --relax s with the spring released and no PC torque first (releasing the spring can set the
          joint creeping: J7 slid 0.2 deg at -0.03 Nm right after the + ramp, which read as a -0.15 Nm
          breakaway), then the PC torque ramps until the joint moves 0.2 deg or 1 deg/s. This is how the OSC
          drives the joints (q_cmd = q, torque overlay), and it breaks loose much later than the spring:
          J7 1.5-2.3 Nm (10-30), J1/J2 0.7-2.4 Nm (11-01), and the OSC left J6 standing at 1.1 Nm, while the
          spring ramps break loose at about the sliding friction or below (J6 0.26 Nm at the same pose, J3
          0.12 Nm after standing 55 s).
          bias: the pc ramp on top of a --bias-nm spring push the same way (q_cmd = q + lead qd + bias / K,
          eased in over BIAS_EASE_S): does a small spring error alone let the PC torque through?
          --drive all runs pc, spring and bias pairs one after the other; --ramps N with --relax a,b,..
          repeats them after different standing times; --no-sweep skips the sweeps (and with them the PC
          velocity loop that rings at 42 Hz on J1/J2)
  sweep   for each speed in --speeds-deg: --cycles back-and-forth cycles over the range, trapezoidal
          reference (--accel-deg); --settle s on the spring after each speed. spring: q_cmd = reference.
          pc: torque = PID on the reference + a feedforward of --ff-scale x the breakaway torque in the
          direction of motion (default none). Below a few deg/s the joint sticks and slips (J7: 1.5-2.3 Nm
          to break loose after standing, 0.42 Nm sliding); with the PC loop the slip speed is about
          (breakaway - sliding friction) / kd, on the spring the slip is (breakaway - sliding) x 2 / K
  freeze  every joint on the spring, latched until Start is released (AUT: the app paused): tested joint faster
          than --max-vel-deg, a held joint more than --held-deg off its anchor, the tested joint more than
          2 deg outside its range, |external torque - tool| above --stop-nm on a held joint, the floor guard
          (stopping distance included), the spring torque on the tested joint above 1.25 x --tau-max, or the
          PC torque saturated at --tau-max for 2 s. The tested joint's q_cmd goes to where it stood at the
          freeze at RETURN_SPEED_DEG (a jump of the set-point kicks the joint)
  return  (--joints, after each joint's sweeps) the spring brings the joint back to where its range was
          planned, at RETURN_SPEED_DEG: every joint's range was planned at the same pose while monitoring
  done    all stages finished; the spring holds
identification/dynamics_fit.py friction fits the logs (Coulomb, viscous, position-dependent residual, breakaway).

Run (FRI environment; arm first moved to the test pose, e.g. fri_move down):
  fri_friction --joint 7
  fri_friction --joints 1,2,3,4,5,6,7
The held-joint torque check runs on a ~25 ms low-pass (as fri_delay): a slip's inertial reaction on a
coupled joint (J1 <-> J3: +-11 Nm, sign flipping every 5-10 ms) is not a push.
"""
import argparse
import json
import os
import signal
import time
from pathlib import Path

# Before numpy loads: OpenBLAS worker threads (one per CPU) wake up for the larger matrix products
# and stall a 5 ms FRI cycle by up to ~40 ms; single-threaded those products take < 0.1 ms.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pyfri as fri  # noqa: E402

from kuka_infra import paths  # noqa: E402
from kuka_infra.fri.log import session_names  # noqa: E402
from kuka_infra.fri.log import CycleLog, joint_cols  # noqa: E402
from kuka_infra.fri.move import BUDGET_S, floor_guard, floor_margin  # noqa: E402
from kuka_infra.model.dynamics import RigidBodyModel  # noqa: E402
from kuka_infra.model.payload import regressor  # noqa: E402
from kuka_infra.fri.rt import CLIENT_CPU, warm_core  # noqa: E402
from kuka_infra.fri.guard import Q_LIMIT  # noqa: E402

TAU_CAP = 0.25 * np.array([176, 176, 110, 110, 110, 40, 40.0])  # as fri_teach
K_SPRING = np.array([1000, 1000, 1000, 500, 500, 500, 500.0])  # DrakeFRITorqueDriver joint impedance [Nm/rad]
# default --spring-lead-ms: q_cmd = q + lead x qd cancels part of the spring's set-point lag (4.5-7.7 ms
# measured per joint); never all of it, a lead above the lag is negative damping
SPRING_LEAD_S = 0.003
SPRING_MOVED_DEG = 0.05  # spring breakaway: moved this far = broke loose (creeping at the ramp: +0.9 Nm on J2)
SPRING_STOP = 1.25  # freeze above this x --tau-max of spring torque on the tested joint
# Lower bound of the inertia the loop sees per joint [kg m^2] (rotor inertia through the gear is not in the
# URDF). J7 measured: 0.19 from the slips of the first J7 run (friction_j7.csv 2026-10-30, least squares
# I qdd + Fc sign(qd) + Fv qd + c = command + spring; its placeholder 0.05 was 4x low, so the loop ran at half
# its bandwidth). J1-J6 are still PLACEHOLDERS: fit each joint's first log the same way and enter it here.
INERTIA_MIN = np.array([0.5, 0.5, 0.2, 0.2, 0.08, 0.08, 0.19])
TAU_MAX = np.array([20, 20, 12, 12, 6, 4, 4.0])  # PC torque limit of the tested joint [Nm] (default)
RAMP_RATE = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5])  # breakaway ramp [Nm/s] (default)
# velocity estimate: first-order filter of the finite difference, this weight per cycle. The encoders are
# quiet (J7 at rest: 0.0015 deg/s rms unfiltered), so 0.5 (~5 ms lag) instead of 0.2 (~20 ms): the phase lag
# in the velocity loop is what limits kd, and kd is what stops a slip.
VEL_ALPHA = 0.5
HANDS_ALPHA = 0.2  # low-pass weight per cycle of |external torque - tool| for the held-joint check
RETURN_SPEED_DEG = 4.0
# q_cmd of the tested joint blends from what was last sent to the measured one over this time when a stage
# starts: a set-point jump in one cycle kicks the joint through the cabinet's damping (fri_delay: 0.13 deg
# -> 10 Nm). For the same reason the held joints keep the activation anchor for the whole session.
RELEASE_S = 0.05
PHASES = ["wait", "hold", "run", "settle", "freeze", "done", "refused"]
STAGES = ["none", "ramp", "sweep", "return"]
DRIVES = ["pc", "spring", "bias"]
# --drive bias: the spring's push eases in over this long (a set-point step kicks the joint through the
# cabinet's damping: D x step / 5 ms, 2.4 Nm on J1 for 0.1 Nm of spring)
BIAS_EASE_S = 0.5
COLUMNS = (["t", "fri_time", "session", "phase", "stage", "stage_index", "joint"] + joint_cols("q", "qcmd", "qd")
           + ["q_ref", "v_ref", "cruise_t", "tau_loop", "tau_ff", "breakaway", "spring_lead", "drive", "spring_nm"]
           + joint_cols("taucmd", "tau", "ext"))


def sweep_range(guard, q, j, half, step, clearance, limit_margin):
    """Generator returning (lo, hi) for joint j around q: up to `half` [rad] each way in `step`s while the
    joint stays limit_margin inside its limit and the lowest floor point stays `clearance` above z = 0."""
    ends = []
    for side in (1.0, -1.0):
        end = q[j]
        for k in range(1, int(round(half / step)) + 1):
            qt = q.copy()
            qt[j] = q[j] + side * k * step
            if abs(qt[j]) > Q_LIMIT[j] - limit_margin or floor_margin(guard, qt)[1] < clearance:
                break
            end = qt[j]
            yield
        ends.append(end)
    return ends[1], ends[0]


def loop_gains(model, q, j, bandwidth_hz, damping=2.0):
    """PID gains (kp [Nm/rad], kd [Nm s/rad], ki [Nm/(rad s)]) for joint j from its inertia at q."""
    m = max(model.mass_matrix(q)[j, j], INERTIA_MIN[j])
    w = 2 * np.pi * bandwidth_hz
    return m * w ** 2, 2 * damping * m * w, m * w ** 3 / 4, m


class FrictionClient(fri.LBRClient):
    def __init__(self, args, theta, model):
        super().__init__()
        self.args, self.theta, self.model = args, theta, model
        self.joints = [j - 1 for j in (getattr(args, "joints", None) or [args.joint])]
        self.guard = floor_guard()
        drive = getattr(args, "drive", "pc")
        self.stages = []  # (joint index, kind, value)
        self.relax_at, self.drive_at = {}, {}  # stage index of a ramp -> its relax time [s], its drive
        relax = np.atleast_1d(np.asarray(args.relax, dtype=float))
        for j in self.joints:
            for i in range(0 if args.no_breakaway else getattr(args, "ramps", 1)):
                for ramp_drive in (DRIVES if drive == "all" else [drive]):
                    for sign in (1.0, -1.0):
                        self.relax_at[len(self.stages)] = relax[i % len(relax)]
                        self.drive_at[len(self.stages)] = ramp_drive
                        self.stages.append((j, "ramp", sign))
            if not getattr(args, "no_sweep", False):
                self.stages += [(j, "sweep", np.radians(v)) for v in args.speeds_deg]
            if len(self.joints) > 1:
                self.stages.append((j, "return", 0.0))
        self.stage_i = 0
        self.breakaway = {}  # (joint index, sign) -> torque
        self.planner = self.plan_q = self.ready = self.refusal = None
        self.q_last, self.t_moved = None, 0.0
        self.phase, self.refused, self.kind_now = "wait", None, "none"
        self.anchor = self.freeze_q = self.sent = None
        self.settle_j = None
        self.q_prev, self.qd_filt, self.q_now, self.hands_filt = None, np.zeros(7), None, None
        self.t_active = self.t_quiet = None
        self._reset_stage()
        self.max_vel = np.radians(args.max_vel_deg if args.max_vel_deg else min(20.0, 1.5 * max(args.speeds_deg) + 3.0))
        self.drive_now = "pc" if drive == "pc" else "spring"  # this stage's drive (sweeps of --drive all: spring)
        self.drive_nm = 0.0  # torque on the tested joint this cycle (spring or PC), for the status line
        self.log = CycleLog(COLUMNS, labels={"session": session_names(), "phase": PHASES, "stage": STAGES,
                                             "drive": DRIVES})

    @property
    def j(self):
        """Index of the joint the current (or last) stage tests."""
        return self.stages[min(self.stage_i, len(self.stages) - 1)][0]

    # ---- planning while monitoring (as fri_move.MoveClient)
    def _plan(self, q):
        """{joint index: sweep range and loop gains}, every joint planned at q."""
        a, plans = self.args, {}
        for j in self.joints:
            lo, hi = yield from sweep_range(self.guard, q, j, np.radians(a.range_deg), np.radians(1.0), a.clearance,
                                            np.radians(a.limit_margin_deg))
            if hi - lo < np.radians(a.min_span_deg):
                raise ValueError(f"J{j + 1} can only sweep {np.degrees(hi - lo):.1f} deg here "
                                 f"(floor clearance or joint limit); move the arm first")
            kp, kd, ki, m = loop_gains(self.model, q, j, a.bandwidth_hz, a.damping)
            plans[j] = {"lo": lo, "hi": hi, "kp": kp, "kd": kd, "ki": ki, "inertia": m, "q0": q[j]}
        return plans

    def status(self):
        if self.ready is not None:
            ranges = ", ".join(f"J{j + 1} {np.degrees(r['lo']):.1f}..{np.degrees(r['hi']):.1f}"
                               for j, r in self.ready.items())
            return f"READY: {ranges} deg, stage {self.stage_i + 1}/{len(self.stages)} next; hold Start"
        if self.refusal:
            return f"REFUSED: {self.refusal}"
        return "planning" if self.planner is not None else "waiting for the arm to stand still"

    def monitor(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        now = time.monotonic()
        if self.q_last is None or np.abs(q - self.q_last).max() > np.radians(0.01):
            self.t_moved = now
        self.q_last = q
        if self.plan_q is not None and np.abs(q - self.plan_q).max() > np.radians(0.2):
            self.planner = self.plan_q = self.ready = self.refusal = None
        if self.plan_q is None and now - self.t_moved > 0.3:
            self.planner, self.plan_q = self._plan(q), q.copy()
        if self.planner is not None:
            t_end = time.perf_counter() + BUDGET_S
            try:
                while time.perf_counter() < t_end:
                    next(self.planner)
            except StopIteration as stop:
                self.planner, self.ready = None, stop.value
                print(self.status(), flush=True)
            except ValueError as exc:
                self.planner, self.refusal = None, str(exc)
                print(self.status(), flush=True)
        self._record(state, q, q, np.zeros(7), 0)

    # ---- commanding
    def onStateChange(self, old_state, new_state):
        print(f"session {old_state.name} -> {new_state.name}", flush=True)
        if new_state == fri.ESessionState.COMMANDING_WAIT:
            self.anchor = self.freeze_q = self.q_prev = self.t_active = self.t_quiet = self.sent = None
            self.qd_filt, self.hands_filt = np.zeros(7), None
            if self.phase not in ("done", "refused"):
                self.phase = "hold"
            self._reset_stage()

    def _reset_stage(self):
        self.t_stage, self.q_start, self.t_run, self.release_from = 0.0, None, 0.0, None
        self.q_ref = self.v_ref = self.integ = self.peak = 0.0
        self.legs, self.target, self.cruise_t, self.saturated_t = 0, None, 0.0, 0.0

    def _tool(self, q):
        return np.zeros(7) if self.theta is None else regressor(q) @ self.theta

    def _accepted(self, state):
        if (state.getOverlayType() == fri.EOverlayType.JOINT
                and state.getClientCommandMode() == fri.EClientCommandMode.TORQUE):
            return True
        if self.refused is None:
            self.refused = f"overlay={state.getOverlayType().name} command_mode={state.getClientCommandMode().name}"
            print(f"REFUSED: {self.refused} (needs DrakeFRITorqueDriver)", flush=True)
        self.phase = "refused"
        self.robotCommand().setJointPosition(np.asarray(state.getIpoJointPosition(), dtype=np.float32))
        if state.getClientCommandMode() == fri.EClientCommandMode.TORQUE:
            self.robotCommand().setTorque(np.zeros(7, dtype=np.float32))
        elif state.getClientCommandMode() == fri.EClientCommandMode.WRENCH:
            self.robotCommand().setWrench(np.zeros(6, dtype=np.float32))
        return False

    def _send(self, q_cmd, tau):
        tau = np.clip(tau, -TAU_CAP, TAU_CAP)
        self.robotCommand().setJointPosition(q_cmd.astype(np.float32))
        self.robotCommand().setTorque(tau.astype(np.float32))
        return tau

    def _record(self, state, q, q_cmd, tau, breakaway, tau_loop=0.0, tau_ff=0.0):
        self.q_now = q  # for the status line (q_last is only updated while monitoring)
        kind = self.kind_now  # the stage this cycle ran, also on the cycle it ended
        self.kind_now = "none"
        self.log.add(np.concatenate([
            [time.monotonic(), state.getTimestampSec() + 1e-9 * state.getTimestampNanoSec(),
             int(state.getSessionState()), PHASES.index(self.phase), STAGES.index(kind), self.stage_i,
             self.j + 1], q, q_cmd, self.qd_filt,
            [self.q_ref, self.v_ref, self.cruise_t, tau_loop, tau_ff, breakaway, self.args.spring_lead_ms * 1e-3,
             DRIVES.index(self.drive_now), K_SPRING[self.j] * (q_cmd[self.j] - q[self.j])],
            tau, state.getMeasuredTorque(), state.getExternalTorque()]))

    def waitForCommand(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        if not self._accepted(state):
            return self._record(state, q, q, np.zeros(7), 0)
        if self.anchor is None:
            self.anchor = q.copy()
        tau = self._send(self.anchor, -self._tool(q))
        self.sent = self.anchor.copy()
        self._record(state, q, self.anchor, tau, 0)

    def _freeze(self, q, reason):
        # every set-point stays what was sent; the tested joint's moves to where it stands (freeze_goal)
        self.phase, self.freeze_goal = "freeze", q[self.j]
        self.freeze_q = q.copy() if self.sent is None else self.sent.copy()
        print(f"FREEZE: {reason}; spring holds every joint. Release Start / pause the app, then Ctrl+C to save "
              f"the log (the stage is redone on the next activation).",
              flush=True)

    def _next_stage(self, q):
        self.phase, self.settle_q, self.t_settle, self.settle_j = "settle", q.copy(), 0.0, self.j

    def _freeze_reason(self, q, hands, tau_pc, spring_nm, dt):
        j, a = self.j, self.args
        if abs(self.qd_filt[j]) > self.max_vel:
            return f"J{j + 1} at {np.degrees(self.qd_filt[j]):.1f} deg/s"
        if abs(spring_nm) > SPRING_STOP * self.tau_max:
            return f"J{j + 1} spring torque {spring_nm:+.1f} Nm (stuck or blocked?)"
        held = np.ones(7, dtype=bool)
        held[j] = False
        drift = np.degrees(np.abs(q - self.anchor))[held]
        if drift.max() > a.held_deg:
            return f"held joint J{np.flatnonzero(held)[drift.argmax()] + 1} moved {drift.max():.2f} deg"
        r = self.ready[j]
        if q[j] < r["lo"] - np.radians(2) or q[j] > r["hi"] + np.radians(2):
            return f"J{j + 1} outside its sweep range at {np.degrees(q[j]):.1f} deg"
        if np.abs(hands[held]).max() > a.stop_nm:
            return f"external torque {np.abs(hands[held]).max():.1f} Nm on a held joint (low-passed)"
        status = self.guard.update(q, self.qd_filt)
        if status.frozen:
            self.guard.frozen = False  # the guard latches; this client latches its own freeze
            return f"floor guard: {status.reason}"
        self.saturated_t = self.saturated_t + dt if abs(tau_pc) >= self.tau_max - 1e-9 else 0.0
        if self.saturated_t > 2.0:
            return f"J{j + 1} torque saturated at {self.tau_max:.1f} Nm for 2 s"
        return None

    def _ramp(self, q, sign, dt):
        """Breakaway ramp after --relax s without PC torque: returns (torque, breakaway marker)."""
        j, relax = self.j, self.relax_at[self.stage_i]
        self.t_stage += dt
        if self.q_start is None or self.t_stage <= relax:
            self.q_start = q[j]  # what the spring's release sets moving is not breakaway
            return 0.0, 0
        tau = sign * min(self.args.ramp_rate[j] * (self.t_stage - relax), self.tau_max)
        moved = abs(q[j] - self.q_start) > np.radians(0.2) or abs(self.qd_filt[j]) > np.radians(1.0)
        if moved or abs(tau) >= self.tau_max:
            self.breakaway[(j, sign)] = tau if moved else np.nan
            print(f"BREAKAWAY J{j + 1} {'+' if sign > 0 else '-'}: "
                  + (f"{tau:+.2f} Nm" if moved else f"none up to {tau:+.1f} Nm"), flush=True)
            self._next_stage(q)
            return tau, (int(sign) if moved else 0)
        return tau, 0

    def _spring_ramp(self, q, sign, dt):
        """Breakaway ramp on the spring after --relax s held where the spring holds the joint: returns (q_cmd of
        the tested joint, breakaway marker)."""
        j, k, relax = self.j, K_SPRING[self.j], self.relax_at[self.stage_i]
        self.t_stage += dt
        if self.q_start is None or self.t_stage <= relax:
            self.q_start = q[j]
            return self.release_from, 0
        q_cmd = self.release_from + sign * self.args.ramp_rate[j] * (self.t_stage - relax) / k
        self.peak = max(self.peak, sign * k * (q_cmd - q[j]))  # spring torque in the pushing direction
        moved = abs(q[j] - self.q_start) > np.radians(SPRING_MOVED_DEG) or abs(self.qd_filt[j]) > np.radians(1.0)
        if moved or self.peak >= self.tau_max:
            self.breakaway[(j, sign)] = sign * self.peak if moved else np.nan
            print(f"BREAKAWAY J{j + 1} {'+' if sign > 0 else '-'}: "
                  + (f"{sign * self.peak:+.2f} Nm" if moved else f"none up to {sign * self.peak:+.1f} Nm"), flush=True)
            self._next_stage(q)
            return q_cmd, (int(sign) if moved else 0)
        return q_cmd, 0

    def _reference(self, start, v, dt):
        """Advance the trapezoidal reference (q_ref, v_ref) over the range, from `start` on the first call."""
        j, a = self.j, self.args
        r = self.ready[j]
        if self.target is None:  # first leg towards the farther end
            self.q_ref, self.v_ref, self.integ = start, 0.0, 0.0
            self.target = r["hi"] if r["hi"] - start >= start - r["lo"] else r["lo"]
        acc = np.radians(a.accel_deg)
        dist = self.target - self.q_ref
        v_allow = min(v, np.sqrt(2 * acc * abs(dist)))
        v_goal = np.sign(dist) * v_allow
        self.v_ref += np.clip(v_goal - self.v_ref, -acc * dt, acc * dt)
        self.q_ref += self.v_ref * dt
        if abs(self.target - self.q_ref) < 1e-5 and abs(self.v_ref) < acc * dt * 1.01:
            self.q_ref, self.v_ref = self.target, 0.0
            self.legs += 1
            self.target = r["lo"] if self.target == r["hi"] else r["hi"]
        self.cruise_t = self.cruise_t + dt if abs(abs(self.v_ref) - v) < 1e-9 else 0.0

    def _spring_sweep(self, q, v, dt):
        """The spring drives the joint along the reference: returns q_cmd of the tested joint."""
        self._reference(self.release_from, v, dt)
        q_cmd = self.q_ref  # this cycle's reference, before the stage may end
        if self.legs >= 2 * self.args.cycles:
            self._next_stage(q)
        return q_cmd

    def _sweep(self, q, v, dt):
        """PC velocity loop along the trapezoidal reference: returns (loop torque, feedforward)."""
        j, a = self.j, self.args
        r = self.ready[j]
        self._reference(q[j], v, dt)
        e, ed = self.q_ref - q[j], self.v_ref - self.qd_filt[j]
        self.integ = np.clip(self.integ + e * dt, -self.tau_max / r["ki"], self.tau_max / r["ki"])
        tau_loop = r["kp"] * e + r["kd"] * ed + r["ki"] * self.integ
        side = 1.0 if self.v_ref > 0 else -1.0
        b = self.breakaway.get((j, side), np.nan)
        tau_ff = a.ff_scale * (b if np.isfinite(b) else 0.0) * min(1.0, abs(self.v_ref) / max(v, 1e-9))
        if self.legs >= 2 * a.cycles:
            self._next_stage(q)
        return tau_loop, tau_ff

    def _return(self, q, dt):
        """q_cmd of the tested joint: from where the stage started back to where its range was planned, at
        RETURN_SPEED_DEG on the spring (no PC torque), then 0.5 s more and the stage ends."""
        j = self.j
        if self.q_start is None:
            self.q_start = self.release_from  # what the spring held it at
        self.t_stage += dt
        goal, travel = self.ready[j]["q0"], np.radians(RETURN_SPEED_DEG) * self.t_stage
        if travel >= abs(goal - self.q_start):
            if travel >= abs(goal - self.q_start) + np.radians(RETURN_SPEED_DEG) * 0.5:
                self._next_stage(q)
            return goal
        return self.q_start + np.sign(goal - self.q_start) * travel

    def command(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        if not self._accepted(state):
            return self._record(state, q, q, np.zeros(7), 0)
        now, dt = time.monotonic(), state.getSampleTime()
        if self.q_prev is not None:
            self.qd_filt += VEL_ALPHA * ((q - self.q_prev) / dt - self.qd_filt)
        self.q_prev = q
        tool = self._tool(q)
        hands = np.array(state.getExternalTorque(), dtype=float) - tool
        self.hands_filt = hands.copy() if self.hands_filt is None else self.hands_filt + HANDS_ALPHA * (
            hands - self.hands_filt)
        if self.anchor is None:
            self.anchor = q.copy()
        if self.t_active is None:
            self.t_active = now
        self.tau_max = min(self.args.tau_max[self.j], TAU_CAP[self.j])
        j = self.j
        q_cmd, tau_pc, tau_loop, tau_ff, marker = self.anchor.copy(), 0.0, 0.0, 0.0, 0
        if self.phase == "hold":
            quiet = np.abs(hands).max() < self.args.hands_off_nm
            self.t_quiet = (self.t_quiet or now) if quiet else None
            fresh = self.ready is not None and np.abs(q - self.plan_q).max() < np.radians(0.5)
            if (fresh and self.t_quiet is not None and now - self.t_quiet >= 0.5
                    and now - self.t_active >= self.args.hold_seconds):
                if self.stage_i >= len(self.stages):
                    self.phase = "done"
                else:
                    self.phase = "run"
                    self._reset_stage()
                    print(f"STAGE {self.stage_i + 1}/{len(self.stages)}: {self._stage_text()}", flush=True)
        if self.phase == "run":
            _, kind, value = self.stages[self.stage_i]
            self.kind_now = kind
            self.drive_now = self.drive_at.get(self.stage_i, "pc" if self.args.drive == "pc" else "spring")
            self.t_run += dt
            if self.release_from is None:
                self.release_from = q[j] if self.sent is None else self.sent[j]
            follow = q[j] + self.args.spring_lead_ms * 1e-3 * self.qd_filt[j]
            q_cmd[j] = self.release_from + min(self.t_run / RELEASE_S, 1.0) * (follow - self.release_from)
            if kind == "return":
                q_cmd[j] = self._return(q, dt)
            elif self.drive_now == "spring" and kind == "ramp":
                q_cmd[j], marker = self._spring_ramp(q, value, dt)
            elif self.drive_now == "spring":
                q_cmd[j] = self._spring_sweep(q, value, dt)
            elif kind == "ramp":
                tau_loop, marker = self._ramp(q, value, dt)
                if self.drive_now == "bias":  # plus a small constant spring push the same way, eased in
                    ramp_t = self.t_stage - self.relax_at[self.stage_i]
                    q_cmd[j] += value * self.args.bias_nm / K_SPRING[j] * np.clip(ramp_t / BIAS_EASE_S, 0.0, 1.0)
            else:
                tau_loop, tau_ff = self._sweep(q, value, dt)
            if self.phase == "settle":  # the stage ended this cycle: the spring keeps this cycle's command
                self.settle_q[j] = q_cmd[j]
            tau_pc = float(np.clip(tau_loop + tau_ff, -self.tau_max, self.tau_max))
            reason = self._freeze_reason(q, self.hands_filt, tau_pc, K_SPRING[j] * (q_cmd[j] - q[j]), dt)
            if reason:
                self._freeze(q, reason)
                tau_pc = 0.0
            elif self.phase == "settle":  # the stage just ended: no PC torque from now on
                self.stage_i += 1
                tau_pc = 0.0
        if self.phase == "settle":
            q_cmd[self.settle_j] = self.settle_q[self.settle_j]
            self.t_settle += dt
            if self.t_settle >= self.args.settle:
                self.anchor[self.settle_j] = self.settle_q[self.settle_j]  # held from now on where it settled
                if self.stage_i >= len(self.stages):
                    self.phase = "done"
                    print("DONE: all stages finished; release Start", flush=True)
                else:
                    self.phase = "run"
                    self._reset_stage()
                    print(f"STAGE {self.stage_i + 1}/{len(self.stages)}: {self._stage_text()}", flush=True)
        if self.phase == "freeze":
            if self.freeze_q is None:
                self.freeze_q, self.freeze_goal = q.copy(), q[j]
            step = np.radians(RETURN_SPEED_DEG) * dt
            self.freeze_q[j] += np.clip(self.freeze_goal - self.freeze_q[j], -step, step)
            q_cmd = self.freeze_q.copy()
        elif self.phase == "done":
            q_cmd = self.anchor.copy()
        tau = -tool
        tau[j] += tau_pc
        self.drive_nm = K_SPRING[j] * (q_cmd[j] - q[j]) + tau_pc
        tau = self._send(q_cmd, tau)
        self.sent = q_cmd.copy()
        self._record(state, q, q_cmd, tau, marker, tau_loop, tau_ff)

    def _stage_text(self):
        j, kind, value = self.stages[self.stage_i]
        if kind == "ramp":
            return f"J{j + 1} breakaway {'+' if value > 0 else '-'}"
        return f"J{j + 1} sweep {np.degrees(value):g} deg/s" if kind == "sweep" else f"J{j + 1} return"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--joint", type=int, choices=range(1, 8))
    which.add_argument("--joints", type=lambda s: [int(v) for v in s.split(",")],
                       help="comma-separated joints tested one after the other in one session, e.g. 1,2,3,4,5,6")
    ap.add_argument("--port", type=int, default=30200)
    ap.add_argument("--speeds-deg", type=lambda s: [float(v) for v in s.split(",")], default=[0.5, 1, 2, 4, 8],
                    help="comma-separated sweep speeds [deg/s]")
    ap.add_argument("--cycles", type=int, default=2, help="back-and-forth cycles per speed")
    ap.add_argument("--range-deg", type=float, default=20.0, help="sweep up to this far each way [deg]")
    ap.add_argument("--min-span-deg", type=float, default=10.0)
    ap.add_argument("--accel-deg", type=float, default=10.0, help="reference acceleration [deg/s^2]")
    ap.add_argument("--clearance", type=float, default=0.05, help="floor clearance along the sweep [m]")
    ap.add_argument("--limit-margin-deg", type=float, default=10.0)
    ap.add_argument("--drive", choices=DRIVES + ["all"], default="spring",
                    help="spring: the cabinet's spring moves the tested joint (default); pc: PC velocity loop; "
                         "bias: breakaway ramps of the PC torque on top of a --bias-nm spring push; "
                         "all: every breakaway ramp pair pc, spring, bias (sweeps: spring)")
    ap.add_argument("--bias-nm", type=float, default=0.1, help="--drive bias: the spring's push [Nm]")
    ap.add_argument("--bandwidth-hz", type=float, default=3.0, help="--drive pc: PID bandwidth of the velocity loop")
    ap.add_argument("--damping", type=float, default=2.0, help="--drive pc: PID damping ratio (stick-slip needs > 1)")
    ap.add_argument("--ff-scale", type=float, default=0.0,
                    help="feedforward = this x breakaway torque (default none: the breakaway after standing is "
                         "4-5x the sliding friction, so 0.7 x it pushed J7 into 15 deg/s slips)")
    ap.add_argument("--no-breakaway", action="store_true", help="skip the breakaway ramps")
    ap.add_argument("--no-sweep", action="store_true", help="breakaway ramps only (--drive pc: no velocity loop)")
    ap.add_argument("--ramps", type=int, default=1, help="breakaway ramp pairs (+, -) per joint")
    ap.add_argument("--ramp-rate", type=float, nargs=7, default=RAMP_RATE, help="breakaway ramps [Nm/s] per joint")
    ap.add_argument("--tau-max", type=float, nargs=7, default=TAU_MAX, help="PC torque limit per joint [Nm]")
    ap.add_argument("--spring-lead-ms", type=float, default=1000 * SPRING_LEAD_S,
                    help="q_cmd = q + lead x qd for the tested joint (default: SPRING_LEAD_S); "
                         "a second run at another lead measures the spring lag (viscous difference / K)")
    ap.add_argument("--settle", type=float, default=1.0, help="spring hold after each stage [s]")
    ap.add_argument("--relax", type=lambda s: [float(v) for v in s.split(",")], default=[1.0],
                    help="spring released, no PC torque, before each ramp [s]; comma-separated: one per ramp "
                         "pair, cycled (standing time before breakaway)")
    ap.add_argument("--hold-seconds", type=float, default=2.0)
    ap.add_argument("--hands-off-nm", type=float, default=1.5)
    ap.add_argument("--max-vel-deg", type=float, default=None, help="freeze above (default 1.5 x top speed + 3)")
    ap.add_argument("--held-deg", type=float, default=1.0)
    ap.add_argument("--stop-nm", type=float, default=8.0,
                    help="freeze above |ext - tool| (low-passed ~25 ms) on a held joint")
    ap.add_argument("--payload", type=Path, default=paths.data("dynamics", "tool_payload.json"))
    ap.add_argument("--model", type=Path, help="model JSON for the loop gains (default: URDF + tool placeholder)")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--cpu", type=int, default=CLIENT_CPU)
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args()
    args.ramp_rate, args.tau_max = np.asarray(args.ramp_rate, dtype=float), np.asarray(args.tau_max, dtype=float)
    if args.joints and (len(set(args.joints)) != len(args.joints) or not set(args.joints) <= set(range(1, 8))):
        raise SystemExit(f"--joints: distinct joints 1..7, got {args.joints}")
    tag = "".join(str(j) for j in (args.joints or [args.joint]))
    log = args.log or paths.out_dir("dyn_id") / f"fri_friction_j{tag}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    record = json.loads(args.payload.read_text())
    theta = record["mass_kg"] * np.r_[1.0, record["com_flange_m"]]
    model = RigidBodyModel.load(args.model) if args.model else RigidBodyModel.placeholder(args.payload)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if args.cpu >= 0:
        print(warm_core(args.cpu, args.timeout + 600), flush=True)
    client = FrictionClient(args, theta, model)
    app = fri.ClientApplication(client)
    if not app.connect(args.port, None):
        raise SystemExit(f"could not open UDP port {args.port}")
    print(f"J{', J'.join(str(j + 1) for j in client.joints)}: {len(client.stages)} stages, {args.drive} drive; "
          f"start DrakeFRITorqueDriver, wait for READY, hold Start", flush=True)
    first = last_print = None
    try:
        while app.step():
            now = time.monotonic()
            first = first or now
            last_print = last_print or now
            state = client.robotState()
            if client.refused:
                print(f"refused: {client.refused}; disconnecting", flush=True)
                break
            if now - last_print >= 1.0:
                j = client.j
                stage = client._stage_text() if client.phase == "run" else ""
                print(f"{state.getSessionState().name:18s} {client.phase:7s} {client.status() if client.phase in ('wait', 'hold') else stage}"
                      f" q{j + 1}={np.degrees(client.q_now[j] if client.q_now is not None else 0):7.2f} deg "
                      f"v={np.degrees(client.qd_filt[j]):6.2f} deg/s tau={client.drive_nm:+6.2f} Nm", flush=True)
                last_print = now
            if state.getSessionState() == fri.ESessionState.IDLE or now - first > args.timeout:
                break
    except KeyboardInterrupt:
        pass
    finally:
        app.disconnect()
        print("disconnected", flush=True)
        if len(client.log):
            print(f"log: {log} ({client.log.save_csv(log)} rows)", flush=True)


if __name__ == "__main__":
    main()
