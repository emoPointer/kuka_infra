#!/usr/bin/env python3
"""Play an excitation trajectory (excitation.py JSON) on DrakeFRIPositionDriver and log every cycle.

For full-joint dynamic identification (identification/dynamics_fit.py). The cabinet runs position control with a joint
POSITION overlay; this client commands the trajectory and records what the joint torque sensors measure.
Other command modes are refused (the torque driver's 1000 Nm/rad spring would not track it).

Phases inside COMMANDING_ACTIVE (T1: only while enabling switch + Start are held; AUT: from one press of Start
until the application is stopped on the smartPAD, so nobody may be within the arm's reach):
  approach  fri_move's checked joint path from wherever the arm stood still to the trajectory pose
            (planned while monitoring; wait for PLANNED, as with fri_move)
  settle    hold that pose for --settle s
  play      the trajectory, time-scaled: the playback rate ramps 0 -> 1 over --ramp s (minimum jerk), so it
            starts smoothly also from the middle of the trajectory; it ends at rest (zero velocity and
            acceleration at every period end)
  stopped   hold the measured position: |external torque - tool weight| above --stop-nm (wrist joints
            --stop-nm-wrist), tracking error above --track-deg, lowest floor check point below --floor-stop
            or a joint within --limit-stop-deg of its limit
  done      hold the end pose; release Start (T1) or stop the application (AUT)
A stop holds until the session leaves COMMANDING_ACTIVE (release Start, T1; stop the application, AUT): it never
plays on by itself. Leaving it remembers the trajectory time: after the arm has been still, a new approach is
planned to the trajectory pose at that time, and the next activation plays on from there.

Before connecting, the trajectory is checked again (excitation.check: limits, speeds, floor clearance
along the whole period with fri/guard.py's floor geometry) and refused if anything fails or its profile
is not --profile. The tool's weight is not commanded (position control); it is subtracted from the
external torque for the stop check (tool_payload.json).

Run (FRI environment):  fri_excite kuka_infra/data/dynamics/excite_t1_s0.json
Writes a per-cycle CSV (also while monitoring): t, fri_time (cabinet timestamp), session, phase, traj_t,
rate, q, qcmd, qipo, tau (measured), ext, taucmd (cabinet's commanded torque).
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
from kuka_infra.identification import excitation as ex  # noqa: E402
from kuka_infra.fri.log import CycleLog, joint_cols, session_names  # noqa: E402
from kuka_infra.fri.move import MoveClient, finish, floor_guard, floor_margin, min_jerk, path_clear  # noqa: E402
from kuka_infra.fri.rt import CLIENT_CPU, warm_core  # noqa: E402
from kuka_infra.fri.guard import Q_LIMIT  # noqa: E402

PHASES = ["monitor", "approach", "settle", "play", "stopped", "done", "refused"]
COLUMNS = ["t", "fri_time", "session", "phase", "traj_t", "rate"] + joint_cols("q", "qcmd", "qipo", "tau", "ext",
                                                                               "taucmd")


NAN7 = np.full(7, np.nan)


class ExciteClient(MoveClient):
    """MoveClient (planning while monitoring, approach, its stop checks) followed by settle and play."""

    def __init__(self, args, traj, theta):
        self.traj, self.t_end = traj, ex.duration(traj)
        super().__init__(args, ex.evaluate(traj, 0.0)[0], theta)
        self.traj_t = 0.0  # trajectory time to play from
        self.phase, self.t_phase, self.rate = "monitor", 0.0, 0.0
        self.q_cmd = self.hold_q = None
        self.stop_nm = np.r_[np.full(4, args.stop_nm), np.full(3, args.stop_nm_wrist)]
        self.refused = None
        self.cab_torque_monitoring = True
        self.log = CycleLog(COLUMNS, labels={"session": session_names(), "phase": PHASES})

    def _resume_at(self, traj_t):
        """Plan anew (while monitoring) to the trajectory pose at traj_t."""
        self.traj_t, self.goal = traj_t, ex.evaluate(self.traj, traj_t)[0]
        self.planner = self.plan_q = self.ready = self.refusal = None
        self.reached = False

    def onStateChange(self, old_state, new_state):
        super().onStateChange(old_state, new_state)
        if old_state == fri.ESessionState.COMMANDING_ACTIVE:
            if self.phase in ("settle", "play", "stopped") and self.traj_t < self.t_end:
                self._resume_at(self.traj_t)
                print(f"paused at trajectory time {self.traj_t:.2f} s of {self.t_end:.0f} s: wait for PLANNED, "
                      "then press Start again to play on", flush=True)
            if self.phase != "done":
                self.phase = "monitor"
            self.hold_q = None  # a new activation holds where the arm is then (Sunrise may reposition it)

    def _record(self, state, q, q_cmd):
        # the cabinet sends the IPO position only while commanding: reading it in monitoring mode throws
        # (FRIException, 2026-10-30 on the real robot), so those rows log NaN
        session = state.getSessionState()
        commanding = session in (fri.ESessionState.COMMANDING_WAIT, fri.ESessionState.COMMANDING_ACTIVE)
        self.log.add(np.concatenate([
            [time.monotonic(), state.getTimestampSec() + 1e-9 * state.getTimestampNanoSec(),
             int(session), PHASES.index(self.phase), self.traj_t, self.rate],
            q, q if q_cmd is None else q_cmd, state.getIpoJointPosition() if commanding else NAN7,
            state.getMeasuredTorque(), state.getExternalTorque(), self._cabinet_torque(state, commanding)]))

    def _cabinet_torque(self, state, commanding):
        """The cabinet's commanded torque; NaN in monitoring mode if the cabinet does not send it there."""
        if not (commanding or self.cab_torque_monitoring):
            return NAN7
        try:
            return state.getCommandedTorque()
        except RuntimeError:
            if commanding:
                raise
            self.cab_torque_monitoring = False
            print("note: no commanded torque in monitoring mode; logged as NaN there", flush=True)
            return NAN7

    def monitor(self):
        super().monitor()
        state = self.robotState()
        self._record(state, np.array(state.getMeasuredJointPosition(), dtype=float), None)

    def _accepted(self, state):
        if state.getClientCommandMode() == fri.EClientCommandMode.POSITION:
            return True
        if self.refused is None:
            self.refused = f"command_mode={state.getClientCommandMode().name} (needs DrakeFRIPositionDriver)"
            print(f"REFUSED: {self.refused}", flush=True)
        self.phase = "refused"
        self.robotCommand().setJointPosition(np.asarray(state.getIpoJointPosition(), dtype=np.float32))
        if state.getClientCommandMode() == fri.EClientCommandMode.TORQUE:
            self.robotCommand().setTorque(np.zeros(7, dtype=np.float32))
        elif state.getClientCommandMode() == fri.EClientCommandMode.WRENCH:
            self.robotCommand().setWrench(np.zeros(6, dtype=np.float32))
        return False

    def waitForCommand(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        if self._accepted(state):
            super().waitForCommand()
        self._record(state, q, None)

    def _stop_reason(self, state, q):
        hands = np.array(state.getExternalTorque(), dtype=float) - self._tool(q)
        over = np.abs(hands) / self.stop_nm
        if over.max() > 1.0:
            j = int(over.argmax())
            return f"external torque {hands[j]:+.1f} Nm on J{j + 1}"
        err = np.degrees(np.abs(self.q_cmd - q)).max() if self.q_cmd is not None else 0.0
        if err > self.args.track_deg:
            return f"tracking error {err:.2f} deg"
        label, margin = floor_margin(self.guard, q)
        if margin < self.args.floor_stop:
            return f"{label} {margin * 1000:.0f} mm above z = 0"
        near = np.degrees(Q_LIMIT - np.abs(q))
        if near.min() < self.args.limit_stop_deg:
            return f"J{near.argmin() + 1} {near.min():.1f} deg from its limit"
        return None

    def command(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        if not self._accepted(state):
            return self._record(state, q, None)
        if self.phase in ("monitor", "refused"):
            self.phase = "approach"
        if self.phase == "approach":
            MoveClient.command(self)
            q_cmd = self.hold if self.hold is not None else self._target(time.monotonic() - self.t0) \
                if self.segments is not None else q
            if self.reached and self.hold is None:
                self.phase, self.t_phase = "settle", 0.0
            self.q_cmd = q_cmd
            return self._record(state, q, q_cmd)
        dt = state.getSampleTime()
        if self.phase == "settle":
            q_cmd = self.goal
            self.t_phase += dt
            if self.t_phase >= self.args.settle:
                self.phase, self.t_phase = "play", 0.0
                print(f"PLAY from {self.traj_t:.2f} s ({self.t_end - self.traj_t:.0f} s to go)", flush=True)
        if self.phase == "play":
            self.t_phase += dt
            self.rate = float(min_jerk(self.t_phase / self.args.ramp))
            self.traj_t = min(self.traj_t + self.rate * dt, self.t_end)
            q_cmd = ex.evaluate(self.traj, self.traj_t)[0]
            if self.traj_t >= self.t_end:
                self.phase, self.hold_q = "done", q_cmd
                print("DONE: trajectory finished; release Start (T1) or stop the application (AUT)", flush=True)
        if self.phase in ("settle", "play"):
            reason = self._stop_reason(state, q)
            if reason:
                self.phase, self.hold_q, self.rate = "stopped", q.copy(), 0.0
                print(f"STOPPED at trajectory time {self.traj_t:.2f} s: {reason}; holding here. "
                      "Release Start (T1) or stop the application (AUT); starting again plays on from here after a "
                      "new approach.", flush=True)
        if self.phase in ("stopped", "done"):
            if self.hold_q is None:
                self.hold_q = q.copy()
            q_cmd = self.hold_q
        self.q_cmd = q_cmd
        self._send(state, q_cmd, q)
        self._record(state, q, q_cmd)

    def status(self):
        if self.phase in ("monitor", "approach"):
            return f"{self.phase}: {MoveClient.status(self)}"
        return f"{self.phase}: trajectory {self.traj_t:6.1f} / {self.t_end:.0f} s, rate {self.rate:.2f}"


def check_trajectory(traj, args):
    """Refusal reason for a trajectory file, or None."""
    if traj.get("profile") != args.profile:
        return f"trajectory profile {traj.get('profile')!r} is not --profile {args.profile}"
    checks = ex.check(traj, cond=False)
    if not checks["ok"]:
        return "; ".join(checks["reasons"])
    ok, why = finish(path_clear(floor_guard(), [ex.evaluate(traj, 0.0)[0]], args.clearance,
                                np.radians(args.limit_margin_deg)))
    return None if ok else f"start pose: {why}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trajectory", type=Path, help="excitation.py JSON")
    ap.add_argument("--profile", choices=sorted(ex.PROFILES), default="t1",
                    help="the trajectory must have been made for this profile (t1: <= 0.2 m/s)")
    ap.add_argument("--port", type=int, default=30200)
    ap.add_argument("--settle", type=float, default=1.0, help="hold at the trajectory pose before playing [s]")
    ap.add_argument("--ramp", type=float, default=1.0, help="playback rate ramp 0 -> 1 [s]")
    ap.add_argument("--stop-nm", type=float, default=8.0, help="stop above this |external torque - tool| (J1-J4)")
    ap.add_argument("--stop-nm-wrist", type=float, default=4.0, help="the same for J5-J7")
    ap.add_argument("--track-deg", type=float, default=2.0, help="stop above this |commanded - measured|")
    ap.add_argument("--floor-stop", type=float, default=0.02, help="stop if the lowest point is below this [m]")
    ap.add_argument("--limit-stop-deg", type=float, default=3.0)
    # approach (fri_move's planner)
    ap.add_argument("--speed-deg", type=float, default=10.0, help="approach: peak joint speed [deg/s]")
    ap.add_argument("--tcp-speed", type=float, default=0.1, help="approach: peak TCP speed [m/s]")
    ap.add_argument("--clearance", type=float, default=0.02, help="approach: floor clearance along the path [m]")
    ap.add_argument("--limit-margin-deg", type=float, default=5.0)
    ap.add_argument("--lift", type=float, default=0.15)
    ap.add_argument("--pullback", type=float, default=0.10)
    ap.add_argument("--payload", type=Path, default=paths.data("dynamics", "tool_payload.json"))
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds after the first packet")
    ap.add_argument("--cpu", type=int, default=CLIENT_CPU, help="pin to this CPU (fri/rt.py); -1: off")
    ap.add_argument("--log", type=Path, default=paths.out_dir("dyn_id") / f"fri_excite_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    args = ap.parse_args()
    traj = ex.load(args.trajectory)
    why = check_trajectory(traj, args)
    if why:
        raise SystemExit(f"trajectory refused: {why}")
    record = json.loads(args.payload.read_text())
    theta = record["mass_kg"] * np.r_[1.0, record["com_flange_m"]]
    print(f"trajectory {args.trajectory}: {traj['periods']} x {traj['period_s']:.0f} s, profile {traj['profile']}, "
          f"start [deg] {np.round(np.degrees(ex.evaluate(traj, 0.0)[0]), 1).tolist()}", flush=True)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if args.cpu >= 0:
        print(warm_core(args.cpu, args.timeout + 600), flush=True)

    client = ExciteClient(args, traj, theta)
    app = fri.ClientApplication(client)
    if not app.connect(args.port, None):
        raise SystemExit(f"could not open UDP port {args.port}")
    print("start DrakeFRIPositionDriver; wait for PLANNED, then hold enabling switch + Start", flush=True)
    first = last_print = None
    try:
        while app.step():
            now = time.monotonic()
            first = first or now
            last_print = last_print or now
            state = client.robotState()
            if now - last_print >= 1.0:
                q = np.array(state.getMeasuredJointPosition(), dtype=float)
                label, low = floor_margin(client.guard, q)
                hands = np.abs(np.array(state.getExternalTorque(), dtype=float) - client._tool(q)).max()
                print(f"{state.getSessionState().name:18s} {client.status()}  max|ext - tool| {hands:4.1f} Nm  "
                      f"lowest {label} {low * 1000:.0f} mm", flush=True)
                last_print = now
            if state.getSessionState() == fri.ESessionState.IDLE or now - first > args.timeout:
                break
    except KeyboardInterrupt:
        pass
    finally:
        app.disconnect()
        print("disconnected", flush=True)
        if len(client.log):
            print(f"log: {args.log} ({client.log.save_csv(args.log)} rows)", flush=True)


if __name__ == "__main__":
    main()
