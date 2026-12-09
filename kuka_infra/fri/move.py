#!/usr/bin/env python3
"""Move the arm to a joint target (e.g. home) along a checked, slow joint-space path.

Works on DrakeFRITorqueDriver (joint TORQUE overlay on joint impedance: the commanded joint
position moves along the path and the tool's weight is fed forward, as in fri_teach) and on
DrakeFRIPositionDriver (joint POSITION overlay). The robot only moves while the session is
COMMANDING_ACTIVE, i.e. in T1 while enabling switch and Start are held. The path is planned while
monitoring, from wherever the arm stands still (wait for PLANNED); releasing Start stops, and
pressing it again continues along a new plan from where it stopped.

Planning (before anything moves): a straight joint-space path to the target; if that is not
clear, or the start itself is low, a path that first lifts the TCP by --lift and pulls it
--pullback towards the robot's base axis (orientation kept; at the edge of the reach a pure
lift is out of reach; along the lift the lowest point may only rise), and then goes.
Clear means every floor check point of fri/guard.py (TCP, tool, media flange, links 2-7)
stays --clearance above z = 0 and every joint --limit-margin-deg inside its limit at every
sample (a start already closer to a limit, e.g. hand-guided there, is allowed: no sample may come closer
than the start). The x/y workspace box is not enforced here (a return move may start outside it).
Timing: minimum-jerk, peak joint speed <= --speed-deg, peak TCP speed <= --tcp-speed.
Stops (holds where it is, until Start is released) on: |external torque - tool weight| above
--stop-nm on any joint, |commanded - measured| above --track-deg, or the lowest point below
z = 0 (or, from a low start, 5 mm below where it started).

Run (FRI environment):  fri_move down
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
from kuka_infra.model.payload import regressor  # noqa: E402
from kuka_infra.fri.rt import CLIENT_CPU, warm_core  # noqa: E402
from kuka_infra.fri.guard import Q_LIMIT, WorkspaceGuard, link_frames, point_jacobian  # noqa: E402

# degrees; clab_home: CLab description.HOME_POSE_DEG, the sim's reset joints (deploy_policy starts there)
NAMED = {"down": [0, 30, 0, -90, 0, 60, 0], "flange_up": [0, 0, 0, -90, 0, -90, 0],
         "clab_home": [0.0, 12.69, 0.0, -109.87, 0.0, 57.45, 0.0]}
TAU_CAP = 0.25 * np.array([176, 176, 110, 110, 110, 40, 40.0])


def floor_guard():
    """Workspace guard with the tool whose x/y box and arc never bind: floor checks only, all at z = 0
    (planned paths keep the fingers off the table too)."""
    return WorkspaceGuard(x=(-5.0, 5.0), y=(-5.0, 5.0), r_max=None, finger_floor=None)


def floor_margin(guard, q):
    """(label, height above z_min [m]) of the lowest floor check point (TCP, tool, media flange,
    links 2-7): heights only, several times cheaper than guard.update (no Jacobians)."""
    rots, origins, _ = link_frames(q)
    label, z = "TCP floor", (origins[7] + rots[7] @ guard.tcp)[2]
    for name, frame, local in guard.bodies:
        low = (local @ rots[frame][2]).min() + origins[frame][2]
        if low < z:
            label, z = f"{name} floor", low
    return label, z - guard.z_min


# Planning runs as generators that yield after every small step, so the client can spread it over
# monitoring cycles (BUDGET_S per 5 ms cycle) instead of stalling the FRI loop (a 60 ms stall in a
# commanding cycle makes the cabinet drop the session).
BUDGET_S = 0.001


def finish(gen):
    """Run a planning generator to the end and return its result."""
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


def path_clear(guard, Q, clearance, limit_margin, rising=False):
    """Generator returning (ok, reason) for joint samples Q: joint-limit margin at every sample, and
    floor clearance at every sample, or with rising=True a lowest point that never drops (1 mm slack)."""
    previous = -np.inf
    for q in Q:
        if np.any(np.abs(q) > Q_LIMIT - limit_margin):
            j = int(np.argmax(np.abs(q) - (Q_LIMIT - limit_margin)))
            return False, f"J{j + 1} at {np.degrees(q[j]):.1f} deg is within the limit margin"
        label, margin = floor_margin(guard, q)
        if (margin < previous - 0.001) if rising else (margin < clearance):
            return False, f"{label} {margin * 1000:.0f} mm above z = 0 at {np.round(np.degrees(q), 1).tolist()} deg"
        previous = margin
        yield
    return True, ""


def lift_pose(q, lift, pullback, tcp):
    """Generator returning the joint pose with the TCP `lift` higher and `pullback` closer to the
    base axis [m], the same flange orientation (damped least squares); None if out of reach."""
    rots, origins, _ = link_frames(q)
    p0 = origins[7] + rots[7] @ tcp
    radial = np.r_[p0[:2], 0.0] / max(np.linalg.norm(p0[:2]), 1e-6)
    target, R0 = p0 + [0, 0, lift] - pullback * radial, rots[7]
    q = q.copy()
    for _ in range(500):
        rots, origins, axes = link_frames(q)
        p = origins[7] + rots[7] @ tcp
        err_rot = 0.5 * sum(np.cross(rots[7][:, i], R0[:, i]) for i in range(3))
        e = np.r_[target - p, err_rot]
        J = np.vstack([point_jacobian(origins, axes, p, 7), np.array(axes).T])
        q = q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e), -0.05, 0.05)
        yield
    return q if np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < np.radians(0.5) else None


def plan(q0, goal, args, guard):
    """Generator returning a list of (start, end) joint segments; raises ValueError with the reason."""
    # a start already inside the margin (hand-guided there; 2026-10-30 J5 at 167.4 deg) is allowed, but no
    # sample may come closer to a limit than the start: a straight joint segment to a goal inside the margin
    # moves away from it at once
    margin = Q_LIMIT - np.maximum(Q_LIMIT - np.radians(args.limit_margin_deg), np.abs(q0))
    line = lambda a, b: a + np.linspace(0, 1, 101)[:, None] * (b - a)  # noqa: E731
    label0, low0 = floor_margin(guard, q0)
    if low0 >= args.clearance:
        ok, why = yield from path_clear(guard, line(q0, goal), args.clearance, margin)
        if ok:
            return [(q0, goal)]
    else:
        why = f"start is low ({label0} {low0 * 1000:.0f} mm)"
    up = yield from lift_pose(q0, args.lift, args.pullback, guard.tcp)
    if up is not None:
        ok_up, why_up = yield from path_clear(guard, line(q0, up), args.clearance, margin, rising=True)
        if ok_up and floor_margin(guard, up)[1] < args.clearance:
            ok_up, why_up = False, f"still only {floor_margin(guard, up)[1] * 1000:.0f} mm up after the lift"
        ok_go, why_go = yield from path_clear(guard, line(up, goal), args.clearance, margin)
        if ok_up and ok_go:
            return [(q0, up), (up, goal)]
        why += f"; via the lift: {why_up or why_go}"
    else:
        why += f"; no pose with the TCP {args.lift * 1000:.0f} mm up and {args.pullback * 1000:.0f} mm back"
    raise ValueError(why)


def segment_time(a, b, args, tcp):
    """Generator returning the duration of a minimum-jerk segment a -> b (peak speed = 1.875 x mean)."""
    dq = b - a
    t_joint = 1.875 * np.abs(dq).max() / np.radians(args.speed_deg)
    v_tcp = 0.0
    for s in np.linspace(0, 1, 51):
        rots, origins, axes = link_frames(a + s * dq)
        v_tcp = max(v_tcp, np.linalg.norm(point_jacobian(origins, axes, origins[7] + rots[7] @ tcp, 7) @ dq))
        yield
    return max(t_joint, 1.875 * v_tcp / args.tcp_speed, 0.5)


def prepare(q0, goal, args, guard):
    """Generator returning [(start, end, duration)] from q0 to goal; raises ValueError if refused."""
    timed = []
    for a, b in (yield from plan(q0, goal, args, guard)):
        timed.append((a, b, (yield from segment_time(a, b, args, guard.tcp))))
    return timed


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


class MoveClient(fri.LBRClient):
    """Plans while monitoring (once the arm has been still for 0.3 s, again whenever it has moved);
    an activation moves only along a finished plan whose start is within 0.5 deg of the arm."""

    def __init__(self, args, goal, theta):
        super().__init__()
        self.args, self.goal, self.theta = args, goal, theta
        self.guard = floor_guard()
        self.planner = self.plan_q = self.ready = self.refusal = None
        self.q_last, self.t_moved = None, 0.0
        self.segments = self.t0 = self.hold = None
        self.floor_stop = 0.0
        self.reached = False

    def onStateChange(self, old_state, new_state):
        print(f"session {old_state.name} -> {new_state.name}", flush=True)
        if new_state == fri.ESessionState.COMMANDING_WAIT:
            self.segments = self.t0 = self.hold = None

    def status(self):
        if self.ready is not None:
            return f"PLANNED ({sum(T for _, _, T in self.ready):.1f} s): hold Start to move"
        if self.refusal:
            return f"REFUSED: {self.refusal}"
        return "planning" if self.planner is not None else "waiting for the arm to stand still"

    def monitor(self):
        q = np.array(self.robotState().getMeasuredJointPosition(), dtype=float)
        now = time.monotonic()
        if self.q_last is None or np.abs(q - self.q_last).max() > np.radians(0.01):
            self.t_moved = now
        self.q_last = q
        if self.plan_q is not None and np.abs(q - self.plan_q).max() > np.radians(0.2):
            self.planner = self.plan_q = self.ready = self.refusal = None  # moved since planning
        if self.plan_q is None and now - self.t_moved > 0.3:  # still: plan from here
            self.planner, self.plan_q = prepare(q, self.goal, self.args, self.guard), q.copy()
        if self.planner is None:
            return
        t_end = time.perf_counter() + BUDGET_S
        try:
            while time.perf_counter() < t_end:
                next(self.planner)
        except StopIteration as stop:
            self.planner, self.ready = None, stop.value
            print(self.status() + (" (lift first)" if len(self.ready) > 1 else ""), flush=True)
        except ValueError as exc:
            self.planner, self.refusal = None, str(exc)
            print(self.status() + ". Jog by hand instead.", flush=True)

    def _tool(self, q):
        return np.zeros(7) if self.theta is None else regressor(q) @ self.theta

    def _send(self, state, q_cmd, q):
        self.robotCommand().setJointPosition(q_cmd.astype(np.float32))
        mode = state.getClientCommandMode()
        if mode == fri.EClientCommandMode.TORQUE:
            self.robotCommand().setTorque(np.clip(-self._tool(q), -TAU_CAP, TAU_CAP).astype(np.float32))
        elif mode == fri.EClientCommandMode.WRENCH:
            self.robotCommand().setWrench(np.zeros(6, dtype=np.float32))

    def _start(self, q):
        if self.ready is None or np.abs(q - self.plan_q).max() > np.radians(0.5):
            self.hold = q.copy()
            why = self.refusal or "no finished plan for this position yet"
            print(f"NOT MOVING: {why}. Release Start, wait for PLANNED, press it again.", flush=True)
            return
        _, end, T = self.ready[0]
        self.segments = [(q, end, T)] + self.ready[1:]
        self.floor_stop = min(0.0, floor_margin(self.guard, q)[1] - 0.005)
        self.t0 = time.monotonic()
        print(f"MOVE: {len(self.segments)} segment(s), {sum(T for _, _, T in self.segments):.1f} s", flush=True)

    def _target(self, t):
        for a, b, T in self.segments:
            if t < T:
                return a + min_jerk(t / T) * (b - a)
            t -= T
        return self.goal

    def waitForCommand(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        self._send(state, q if self.hold is None else self.hold, q)

    def command(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        if self.segments is None and self.hold is None:
            self._start(q)
        if self.hold is not None:
            return self._send(state, self.hold, q)
        q_cmd = self._target(time.monotonic() - self.t0)
        hands = np.array(state.getExternalTorque(), dtype=float) - self._tool(q)
        reason = None
        if np.abs(hands).max() > self.args.stop_nm:
            j = int(np.abs(hands).argmax())
            reason = f"external torque {hands[j]:+.1f} Nm on J{j + 1}"
        elif np.degrees(np.abs(q_cmd - q)).max() > self.args.track_deg:
            reason = f"tracking error {np.degrees(np.abs(q_cmd - q)).max():.1f} deg"
        else:
            label, margin = floor_margin(self.guard, q)
            if margin < self.floor_stop:
                reason = f"{label} {margin * 1000:.0f} mm above z = 0"
        if reason:
            self.hold = q.copy()
            print(f"STOPPED: {reason}; holding here. Release Start; pressing it again continues from here.", flush=True)
            return self._send(state, self.hold, q)
        done = time.monotonic() - self.t0 >= sum(T for _, _, T in self.segments)
        if not self.reached and done and np.degrees(np.abs(self.goal - q)).max() < 0.5:
            self.reached = True
            print("REACHED the target: release Start", flush=True)
        self._send(state, q_cmd, q)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="+", help=f"7 joint angles [deg] or a name: {', '.join(NAMED)}")
    ap.add_argument("--port", type=int, default=30200)
    ap.add_argument("--speed-deg", type=float, default=10.0, help="peak joint speed [deg/s]")
    ap.add_argument("--tcp-speed", type=float, default=0.1, help="peak TCP speed [m/s]")
    ap.add_argument("--clearance", type=float, default=0.02, help="floor clearance along the path [m]")
    ap.add_argument("--limit-margin-deg", type=float, default=5.0)
    ap.add_argument("--lift", type=float, default=0.15, help="TCP lift before going if the direct path is blocked [m]")
    ap.add_argument("--pullback", type=float, default=0.10, help="TCP pull towards the base axis with the lift [m]")
    ap.add_argument("--stop-nm", type=float, default=8.0, help="stop above this |external torque - tool weight|")
    ap.add_argument("--track-deg", type=float, default=3.0, help="stop above this |commanded - measured|")
    ap.add_argument("--payload", type=Path, default=paths.data("dynamics", "tool_payload.json"))
    ap.add_argument("--no-payload", action="store_true", help="no tool weight feedforward / correction")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds after the first packet")
    ap.add_argument("--cpu", type=int, default=CLIENT_CPU,
                    help="pin to this CPU and keep its core busy (fri/rt.py); -1: off")
    args = ap.parse_args()
    goal_deg = NAMED[args.target[0]] if len(args.target) == 1 else [float(v) for v in args.target]
    if len(goal_deg) != 7:
        raise SystemExit("target needs 7 joint angles or a name")
    goal = np.radians(goal_deg)
    ok, why = finish(path_clear(floor_guard(), [goal], args.clearance, np.radians(args.limit_margin_deg)))
    if not ok:
        raise SystemExit(f"target itself is not clear: {why}")
    theta = None
    if not args.no_payload:
        record = json.loads(args.payload.read_text())
        theta = record["mass_kg"] * np.r_[1.0, record["com_flange_m"]]
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if args.cpu >= 0:
        print(warm_core(args.cpu, args.timeout + 600), flush=True)

    client = MoveClient(args, goal, theta)
    app = fri.ClientApplication(client)
    if not app.connect(args.port, None):
        raise SystemExit(f"could not open UDP port {args.port}")
    print(f"target [deg] {goal_deg}; start the FRI app and hold enabling switch + Start", flush=True)
    first = last_print = None
    try:
        while app.step():
            now = time.monotonic()
            first = first or now
            last_print = last_print or now
            state = client.robotState()
            if now - last_print >= 1.0:
                q = np.degrees(np.array(state.getMeasuredJointPosition(), dtype=float))
                print(f"{state.getSessionState().name:18s} now [deg]={np.round(q, 1).tolist()} "
                      f"to go [deg]={np.round(np.array(goal_deg) - q, 1).tolist()}  {client.status()}", flush=True)
                last_print = now
            if state.getSessionState() == fri.ESessionState.IDLE or now - first > args.timeout:
                break
    except KeyboardInterrupt:
        pass
    finally:
        app.disconnect()
        print("disconnected", flush=True)


if __name__ == "__main__":
    main()
