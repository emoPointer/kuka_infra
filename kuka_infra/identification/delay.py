#!/usr/bin/env python3
"""Command delays of the torque driver, per joint: square waves on DrakeFRITorqueDriver, logged every cycle.

The simulator needs two delays the cabinet adds between what the PC sends and what the joint feels:
  torque    the FRI torque overlay -> the joint (clab.robots.kuka.dynamics.MOTOR_DELAY_S)
  position  the commanded position -> the cabinet's joint spring (SPRING_LAG_S; measured only on J7 so far,
            as damping K x lag in a float)
Every joint stays on the cabinet's spring at the pose the arm stands at, with the tool's weight fed forward
(-Y(q) theta, as fri_teach). One joint at a time gets a square wave around that pose:
  torque    overlay +-amp (--amp-nm per joint), the commanded position held: the joint deflects amp / K
            (J1-J3 1000, J4-J7 500 Nm/rad: 8 Nm on J1 is 0.46 deg, 3 Nm on J7 0.34 deg)
  position  commanded position +-step (--step-deg, 0.15 deg: the step goes straight into the spring), no overlay
Every edge is a ramp of --ramp-ms (20 ms = 4 cycles): the cabinet damps the commanded position's velocity, so a
set-point jump in one cycle kicks the joint (first real run: 0.13 deg on J4 in one cycle -> 10 Nm).
Half periods vary randomly in [0.75, 1.25] x --half-period so no periodic disturbance lines up with the
edges. The joint's response to each edge (encoder position, and the joint torque sensor) gives the delay;
delay_fit.py fits it offline. Both waves on every joint take about 11 s per joint.

Inside COMMANDING_ACTIVE (every activation starts at hold; a stage interrupted by a release is redone):
  hold    the spring holds the activation pose (the anchor of every stage, never re-taken); after --hold-seconds and 0.5 s with |external torque - tool|
          below --hands-off-nm on every joint, the stages start (REFUSED if any joint is within
          --limit-margin-deg of its limit)
  run     stage = (joint, wave): --lead-in s quiet, the square wave, --settle s quiet
  freeze  every joint on the spring where it is, latched until Start is released (AUT: the app paused): a
          joint other than the tested one more than --held-deg off the pose, the tested one more than
          --tested-deg, any joint faster than --max-vel-deg, |external torque - tool| (low-passed, ~25 ms)
          above --stop-nm on a joint other than the tested one, or the floor guard (stopping distance included)
  done    all stages finished; the spring holds

Run (FRI environment; arm first moved to the test pose, e.g. fri_move down):
  fri_delay
"""
import argparse
import json
import os
import signal
import time
from pathlib import Path

# Before numpy loads: OpenBLAS worker threads (one per CPU) stall a 5 ms FRI cycle (see friction.py).
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pyfri as fri  # noqa: E402

from kuka_infra import paths  # noqa: E402
from kuka_infra.fri.log import session_names  # noqa: E402
from kuka_infra.fri.log import CycleLog, joint_cols  # noqa: E402
from kuka_infra.fri.move import floor_guard  # noqa: E402
from kuka_infra.model.payload import regressor  # noqa: E402
from kuka_infra.fri.rt import CLIENT_CPU, warm_core  # noqa: E402
from kuka_infra.fri.guard import Q_LIMIT  # noqa: E402

TAU_CAP = 0.25 * np.array([176, 176, 110, 110, 110, 40, 40.0])  # as fri_teach
AMP_NM = np.array([8.0, 8.0, 5.0, 5.0, 3.0, 3.0, 3.0])  # torque wave amplitude per joint (default)
VEL_ALPHA = 0.5  # velocity filter weight per cycle, as fri_friction
# The held-joint torque check runs on a ~25 ms low-pass: an edge's inertial reaction is not a push (real J3
# position edge: +-11 Nm on J1, the sign flipping every 5-10 ms, held joints still within 0.03 deg).
HANDS_ALPHA = 0.2
PHASES = ["wait", "hold", "run", "freeze", "done", "refused"]
WAVES = ["none", "torque", "position"]
COLUMNS = (["t", "fri_time", "session", "phase", "stage_index", "joint", "wave", "level"]
           + joint_cols("q", "qcmd", "qd", "taucmd", "tau", "ext"))


def schedule(half_period, cycles, seed):
    """Levels of one wave: list of (duration [s], level), alternating +1 and -1, 2 x cycles half periods."""
    rng = np.random.default_rng(seed)
    return [(half_period * rng.uniform(0.75, 1.25), 1.0 if k % 2 == 0 else -1.0) for k in range(2 * cycles)]


class DelayClient(fri.LBRClient):
    def __init__(self, args, theta):
        super().__init__()
        self.args, self.theta = args, theta
        self.guard = floor_guard()
        self.stages = [(j - 1, wave) for j in args.joints for wave in args.waves]
        self.waves = [schedule(args.half_period, args.cycles, args.seed + i) for i in range(len(self.stages))]
        self.stage_i = 0
        self.phase, self.refused, self.refusal = "wait", None, None
        self.anchor = self.freeze_q = self.q_prev = self.t_active = self.t_quiet = None
        self.qd_filt, self.q_now, self.hands_filt = np.zeros(7), None, None
        self.t_stage, self.level = 0.0, 0.0
        self.log = CycleLog(COLUMNS, labels={"session": session_names(), "phase": PHASES, "wave": WAVES})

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

    def _record(self, state, q, q_cmd, tau, joint=0, wave="none"):
        self.q_now = q
        self.log.add(np.concatenate([
            [time.monotonic(), state.getTimestampSec() + 1e-9 * state.getTimestampNanoSec(),
             int(state.getSessionState()), PHASES.index(self.phase), self.stage_i, joint, WAVES.index(wave),
             self.level], q, q_cmd, self.qd_filt, tau, state.getMeasuredTorque(), state.getExternalTorque()]))

    def monitor(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        self._record(state, q, q, np.zeros(7))

    def onStateChange(self, old_state, new_state):
        print(f"session {old_state.name} -> {new_state.name}", flush=True)
        if new_state == fri.ESessionState.COMMANDING_WAIT:
            self.anchor = self.freeze_q = self.q_prev = self.t_active = self.t_quiet = None
            self.qd_filt, self.hands_filt = np.zeros(7), None
            if self.phase not in ("done", "refused"):
                self.phase = "hold"
            self.t_stage, self.level = 0.0, 0.0

    def waitForCommand(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        if not self._accepted(state):
            return self._record(state, q, q, np.zeros(7))
        if self.anchor is None:
            self.anchor = q.copy()
        tau = self._send(self.anchor, -self._tool(q))
        self._record(state, q, self.anchor, tau)

    def _freeze(self, q, reason):
        self.phase, self.freeze_q, self.level = "freeze", q.copy(), 0.0
        print(f"FREEZE: {reason}; spring holds every joint. Release Start / pause the app, then Ctrl+C to save "
              f"the log (the stage is redone on the next activation).", flush=True)

    def _freeze_reason(self, q, hands, j):
        a = self.args
        off = np.degrees(np.abs(q - self.anchor))
        held = np.ones(7, dtype=bool)
        held[j] = False
        if off[held].max() > a.held_deg:
            return f"held joint J{np.flatnonzero(held)[off[held].argmax()] + 1} moved {off[held].max():.2f} deg"
        if off[j] > a.tested_deg:
            return f"J{j + 1} moved {off[j]:.2f} deg"
        fast = np.degrees(np.abs(self.qd_filt))
        if fast.max() > a.max_vel_deg:
            return f"J{fast.argmax() + 1} at {fast.max():.1f} deg/s"
        if np.abs(hands[held]).max() > a.stop_nm:
            return f"external torque {np.abs(hands[held]).max():.1f} Nm on a held joint"
        status = self.guard.update(q, self.qd_filt)
        if status.frozen:
            self.guard.frozen = False  # the guard latches; this client latches its own freeze
            return f"floor guard: {status.reason}"
        return None

    def _wave_level(self, dt):
        """Level of the running stage's wave after another dt; None once the stage is over."""
        a = self.args
        self.t_stage += dt
        t = self.t_stage - a.lead_in
        if t < 0:
            return 0.0
        for duration, level in self.waves[self.stage_i]:
            if t < duration:
                return level
            t -= duration
        return 0.0 if t < a.settle else None

    def command(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        if not self._accepted(state):
            return self._record(state, q, q, np.zeros(7))
        now, dt = time.monotonic(), state.getSampleTime()
        if self.q_prev is not None:
            self.qd_filt += VEL_ALPHA * ((q - self.q_prev) / dt - self.qd_filt)
        self.q_prev = q
        tool = self._tool(q)
        hands = np.array(state.getExternalTorque(), dtype=float) - tool
        if self.hands_filt is None:
            self.hands_filt = hands.copy()
        self.hands_filt += HANDS_ALPHA * (hands - self.hands_filt)
        if self.anchor is None:
            self.anchor = q.copy()
        if self.t_active is None:
            self.t_active = now
        q_cmd, tau = self.anchor.copy(), -tool
        joint, wave = 0, "none"
        if self.phase == "hold":
            margin = np.radians(self.args.limit_margin_deg)
            if np.any(np.abs(q) > Q_LIMIT - margin):
                self.phase = "refused"
                self.refusal = (f"a joint is within {self.args.limit_margin_deg:g} deg of its limit: "
                                f"{np.round(np.degrees(q), 1).tolist()}; move the arm first")
                print(f"REFUSED: {self.refusal}", flush=True)
            else:
                quiet = np.abs(hands).max() < self.args.hands_off_nm
                self.t_quiet = (self.t_quiet or now) if quiet else None
                if self.t_quiet is not None and now - self.t_quiet >= 0.5 and now - self.t_active >= self.args.hold_seconds:
                    self._start_stage()
        if self.phase == "run":
            j, wave = self.stages[self.stage_i]
            joint = j + 1
            level = self._wave_level(dt)
            reason = self._freeze_reason(q, self.hands_filt, j)
            if reason:
                self._freeze(q, reason)
            elif level is None:
                self.stage_i += 1
                self.level = 0.0
                if self.stage_i >= len(self.stages):
                    self.phase = "done"
                    print("DONE: all stages finished; release Start", flush=True)
                else:
                    self._start_stage()
            else:
                swing = 2.0 * dt / max(1e-3 * self.args.ramp_ms, dt)  # a full -1 -> +1 edge takes --ramp-ms
                self.level += float(np.clip(level - self.level, -swing, swing))
                if wave == "torque":
                    tau[j] += self.level * self.args.amp_nm[j]
                else:
                    q_cmd[j] += self.level * np.radians(self.args.step_deg)
        if self.phase == "freeze":
            q_cmd = self.freeze_q  # done / refused stay on the anchor: no set-point jump
        tau = self._send(q_cmd, tau)
        self._record(state, q, q_cmd, tau, joint, wave)

    def _start_stage(self):
        self.phase, self.t_stage, self.level = "run", 0.0, 0.0
        j, wave = self.stages[self.stage_i]
        print(f"STAGE {self.stage_i + 1}/{len(self.stages)}: J{j + 1} {wave}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joints", type=lambda s: [int(v) for v in s.split(",")], default=list(range(1, 8)),
                    help="comma-separated joints, in order (default 1..7)")
    ap.add_argument("--waves", type=lambda s: s.split(","), default=["torque", "position"],
                    help="comma-separated: torque, position")
    ap.add_argument("--port", type=int, default=30200)
    ap.add_argument("--amp-nm", type=float, nargs=7, default=AMP_NM, help="torque wave amplitude per joint [Nm]")
    ap.add_argument("--step-deg", type=float, default=0.15, help="position wave amplitude [deg]")
    ap.add_argument("--ramp-ms", type=float, default=20.0, help="duration of every edge [ms]")
    ap.add_argument("--half-period", type=float, default=0.4, help="mean half period [s]")
    ap.add_argument("--cycles", type=int, default=5, help="full periods per wave")
    ap.add_argument("--seed", type=int, default=0, help="seed of the half-period jitter")
    ap.add_argument("--lead-in", type=float, default=0.5, help="quiet before each wave [s]")
    ap.add_argument("--settle", type=float, default=1.0, help="quiet after each wave [s]")
    ap.add_argument("--hold-seconds", type=float, default=2.0)
    ap.add_argument("--hands-off-nm", type=float, default=1.5)
    ap.add_argument("--held-deg", type=float, default=0.5, help="freeze: another joint this far off the pose")
    ap.add_argument("--tested-deg", type=float, default=2.0, help="freeze: the tested joint this far off the pose")
    ap.add_argument("--max-vel-deg", type=float, default=30.0, help="freeze: any joint faster [deg/s]")
    ap.add_argument("--stop-nm", type=float, default=10.0, help="freeze: |ext - tool| on another joint [Nm]")
    ap.add_argument("--limit-margin-deg", type=float, default=5.0)
    ap.add_argument("--payload", type=Path, default=paths.data("dynamics", "tool_payload.json"))
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--cpu", type=int, default=CLIENT_CPU)
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args()
    args.amp_nm = np.minimum(np.asarray(args.amp_nm, dtype=float), TAU_CAP)
    bad = [w for w in args.waves if w not in WAVES[1:]]
    if bad:
        raise SystemExit(f"unknown waves {bad}")
    log = args.log or paths.out_dir("delay") / f"fri_delay_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(args.payload.read_text())
    theta = record["mass_kg"] * np.r_[1.0, record["com_flange_m"]]
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if args.cpu >= 0:
        print(warm_core(args.cpu, args.timeout + 600), flush=True)
    client = DelayClient(args, theta)
    app = fri.ClientApplication(client)
    if not app.connect(args.port, None):
        raise SystemExit(f"could not open UDP port {args.port}")
    seconds = sum(args.lead_in + sum(d for d, _ in w) + args.settle for w in client.waves)
    print(f"{len(client.stages)} stages, about {seconds:.0f} s; start DrakeFRITorqueDriver and hold Start", flush=True)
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
                stage = ""
                if client.phase == "run":
                    j, wave = client.stages[client.stage_i]
                    stage = f"J{j + 1} {wave} level {client.level:+.0f}"
                print(f"{state.getSessionState().name:18s} {client.phase:7s} {stage}", flush=True)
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
