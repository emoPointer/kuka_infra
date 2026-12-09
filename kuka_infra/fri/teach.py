#!/usr/bin/env python3
"""Hand-guided workspace teaching on DrakeFRITorqueDriver: float some joints, log the flange path.

The server app runs a PositionHold in
JointImpedanceControlMode with a joint TORQUE overlay; commanding the measured position
cancels the spring, so floating joints are held only by the controller's gravity
compensation (plus friction). Joints not in --float-joints stay on the spring at the
position measured at activation. Default 1,2,4,6 with 3,5,7 held: the arm stays in a
vertical plane, J1/J2/J4 place the flange and J6 tilts it, so it can be kept pointing down.

Phases inside COMMANDING_ACTIVE (every activation starts again at hold):
  hold:   the spring holds the activation position for --hold-seconds and until every
          |external torque| has stayed below --hands-off-nm for --hands-off-seconds
  float:  floating joints command their measured position
  freeze: every joint commands where it was when freezing; floats again once the hands
          are off, the arm is still and every guard point is at least 5 mm inside
  retreat: hands off and still but a guard point outside or within 5 mm of its boundary: the
          holding position moves it 5 mm inside at --retreat-speed (stops if pushed), then freeze
          (a low tool or flange is lifted straight up, orientation kept)
Freeze triggers: any joint faster than --max-vel-deg, the flange faster than
--max-flange-speed (both low-pass filtered), or the workspace guard. Joint walls: a
floating joint's command is clipped to its limit minus --limit-margin-deg (or to where it
started floating if it was already closer), so past a wall the spring pushes it back.

Tool (default; --no-tool for the bare flange): every command adds -Y(q) theta, the joint torque
that carries the tool's weight (mass and centre of mass from --payload, model/payload.py), because
the cabinet's gravity compensation has no tool; the hands-off and retreat-abort checks use the
external torque minus the tool's weight (at rest the cabinet reports the weight as external).

Workspace guard (fri/guard.py, off with --no-guard; limits in docs/safety.md):
x/y box and far arc (--r-max) for the gripper TCP (flange centre with --no-tool); floor
z >= --z-min for the tool body, the media flange and links 2-7, and the lower --finger-floor (with
its own wall band) for the fingertips and the TCP, so the fingers may touch the table. Inside
the boundaries no torque is commanded; in a wall band (--band-xy outside the box and arc, the
finger band below the finger floor) the guard's wall pushes back (capped per joint); beyond the
band, or when a point could not stop before it, the arm freezes and retreats back inside.

Run (FRI environment):  fri_teach
Writes a per-cycle CSV (joints, torques, flange position in the robot base frame) and
prints the flange bounding box of the floating phases at the end.
"""
import argparse
import csv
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
from kuka_infra.fri.guard import (BAND_FLOOR, BAND_XY, FINGER_FLOOR, FLOOR_Z, Q_LIMIT, WORKSPACE_R, WORKSPACE_X,  # noqa: E402
                             WORKSPACE_Y, WorkspaceGuard, flange_pose)

# a quarter of the KUKA data-sheet joint torques: bounds the wall push if anything is off
TAU_CAP = 0.25 * np.array([176, 176, 110, 110, 110, 40, 40.0])


class TeachClient(fri.LBRClient):
    def __init__(self, args, guard, theta=None):
        super().__init__()
        self.args = args
        self.guard = guard
        self.theta = theta  # tool [m, m cx, m cy, m cz] in the flange frame, or None
        self.hands = np.zeros(7)  # external torque minus the tool's weight
        self.mask = np.zeros(7, dtype=bool)
        self.mask[[j - 1 for j in args.float_joints]] = True
        self.phase = "wait"
        self.refused = None
        self.anchor = None
        self.lo = self.hi = None
        self.t_active = None
        self.t_quiet = None
        self.q_prev = None
        self.p_prev = None
        self.qd_filt = np.zeros(7)
        self.v_flange = 0.0
        self.flange = None
        self.margins = {}
        self.freezes = 0
        self.rows = []

    def onStateChange(self, old_state, new_state):
        state = self.robotState()
        print(f"session {old_state.name} -> {new_state.name} | overlay={state.getOverlayType().name} "
              f"command_mode={state.getClientCommandMode().name} control_mode={state.getControlMode().name}",
              flush=True)
        if new_state == fri.ESessionState.COMMANDING_WAIT:
            self.anchor = self.t_active = self.t_quiet = self.q_prev = None
            self.qd_filt, self.v_flange = np.zeros(7), 0.0

    def monitor(self):
        q = np.array(self.robotState().getMeasuredJointPosition(), dtype=float)
        self.flange, _ = flange_pose(q)
        if self.guard:
            self.margins = self.guard.update(q, np.zeros(7)).margins

    def _tool(self, q):
        """Joint torque the tool's weight applies (zero without a payload)."""
        return np.zeros(7) if self.theta is None else regressor(q) @ self.theta

    def _send(self, q_cmd, tau):
        self.robotCommand().setJointPosition(q_cmd.astype(np.float32))
        self.robotCommand().setTorque(np.clip(tau, -TAU_CAP, TAU_CAP).astype(np.float32))

    def _guard_clear(self, q):
        # inside and nowhere closer than the retreat clearance: a freeze right at a boundary would
        # otherwise float again, sag back out and freeze again (seen at the floor on the real robot)
        return self.guard is None or (self.guard.reset(q) and not self.guard.retreat_step(q, 0.005).any())

    def _float(self, q, label):
        # walls: limit minus margin, or where the joint is now if it is already closer (no jump)
        margin = np.radians(self.args.limit_margin_deg)
        self.lo = np.minimum(-Q_LIMIT + margin, q)
        self.hi = np.maximum(Q_LIMIT - margin, q)
        self.phase, self.t_quiet = "float", None
        print(f"{label}: joints {self.args.float_joints} command the measured position (spring cancelled)", flush=True)

    def _freeze(self, q, reason):
        # floating joints stop where they are (inside their walls), held joints keep their anchor
        self.anchor = np.where(self.mask, np.clip(q, self.lo, self.hi), self.anchor)
        self.phase, self.t_quiet = "freeze", None
        self.freezes += 1
        print(f"FREEZE #{self.freezes}: {reason}", flush=True)

    def _accepted(self, state):
        if (state.getOverlayType() == fri.EOverlayType.JOINT
                and state.getClientCommandMode() == fri.EClientCommandMode.TORQUE):
            return True
        self.refused = f"overlay={state.getOverlayType().name} command_mode={state.getClientCommandMode().name}"
        self.robotCommand().setJointPosition(state.getIpoJointPosition().astype(np.float32))
        if state.getClientCommandMode() == fri.EClientCommandMode.TORQUE:
            self.robotCommand().setTorque(np.zeros(7, dtype=np.float32))
        elif state.getClientCommandMode() == fri.EClientCommandMode.WRENCH:
            self.robotCommand().setWrench(np.zeros(6, dtype=np.float32))
        return False

    def waitForCommand(self):
        state = self.robotState()
        if not self._accepted(state):
            return
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        if self.anchor is None:
            self.anchor, self.phase = q.copy(), "hold"
        self._send(self.anchor, -self._tool(q))

    def command(self):
        state = self.robotState()
        if not self._accepted(state):
            return
        now = time.monotonic()
        dt = state.getSampleTime()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        ext = np.array(state.getExternalTorque(), dtype=float)
        tool = self._tool(q)
        self.hands = ext - tool
        p, _ = flange_pose(q)
        if self.q_prev is not None:
            self.qd_filt += 0.2 * ((q - self.q_prev) / dt - self.qd_filt)
            self.v_flange += 0.2 * (np.linalg.norm(p - self.p_prev) / dt - self.v_flange)
        self.q_prev, self.p_prev, self.flange = q, p, p
        if self.anchor is None:
            self.anchor, self.phase = q.copy(), "hold"
        if self.t_active is None:
            self.t_active = now
        status = self.guard.update(q, self.qd_filt) if self.guard else None
        if status:
            self.margins = status.margins

        quiet = np.abs(self.hands).max() < self.args.hands_off_nm
        if self.phase == "freeze":
            quiet = quiet and np.degrees(np.abs(self.qd_filt)).max() < 2.0
        if not quiet:
            self.t_quiet = None
        elif self.t_quiet is None:
            self.t_quiet = now
        ready = self.t_quiet is not None and now - self.t_quiet >= self.args.hands_off_seconds
        held_enough = self.phase == "freeze" or now - self.t_active >= self.args.hold_seconds
        if self.phase in ("hold", "freeze") and ready and held_enough:
            if self._guard_clear(q):
                self._float(q, "FLOAT" if self.phase == "hold" else "FLOAT again")
            elif not self.args.no_retreat:
                self.phase = "retreat"
                print(f"RETREAT: {self.guard.reason or 'closer than 5 mm to a boundary'}; "
                      f"moving back inside at {self.args.retreat_speed * 1000:.0f} mm/s",
                      flush=True)
        elif self.phase == "retreat":
            dq = self.guard.retreat_step(q, dt, self.args.retreat_speed)
            if np.abs(self.hands).max() > self.args.retreat_abort_nm:
                self.phase, self.t_quiet = "freeze", None
                print(f"RETREAT stopped: external torque {np.abs(self.hands).max():.1f} Nm", flush=True)
            elif not dq.any() and self.guard.reset(q):
                self.anchor, self.phase, self.t_quiet = q.copy(), "freeze", None
                print("RETREAT done: back inside the boundaries", flush=True)
            else:
                self.anchor = self.anchor + dq
        elif self.phase == "float":
            vel = np.degrees(np.abs(self.qd_filt))
            if status and status.frozen:
                self._freeze(q, f"guard: {status.reason}")
            elif vel.max() > self.args.max_vel_deg:
                self._freeze(q, f"J{vel.argmax() + 1} at {vel.max():.1f} deg/s")
            elif self.v_flange > self.args.max_flange_speed:
                self._freeze(q, f"flange at {self.v_flange:.2f} m/s")

        tau = -tool
        if self.phase == "float":
            q_cmd = np.where(self.mask, np.clip(q, self.lo, self.hi), self.anchor)
            if status:
                tau = tau + status.tau_wall
        else:
            q_cmd = self.anchor
        tau = np.clip(tau, -TAU_CAP, TAU_CAP)
        self._send(q_cmd, tau)
        margin = min(self.margins.values()) if self.margins else np.nan
        self.rows.append([now, self.phase, *q, *q_cmd, *state.getMeasuredTorque(), *ext, *tau, *p, margin])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=30200)
    ap.add_argument("--float-joints", type=lambda s: sorted({int(j) for j in s.split(",")}), default=[1, 2, 4, 6],
                    help="comma-separated joints (1-7) that float; the others stay held")
    ap.add_argument("--hold-seconds", type=float, default=3.0)
    ap.add_argument("--hands-off-nm", type=float, default=1.5,
                    help="float (again) only after every |external torque| stays below this")
    ap.add_argument("--hands-off-seconds", type=float, default=0.5)
    ap.add_argument("--max-vel-deg", type=float, default=20.0)
    ap.add_argument("--max-flange-speed", type=float, default=0.15, help="m/s")
    ap.add_argument("--limit-margin-deg", type=float, default=10.0)
    ap.add_argument("--no-guard", action="store_true", help="disable the workspace guard")
    ap.add_argument("--no-tool", action="store_true", help="bare flange: no tool in the guard, no payload")
    ap.add_argument("--payload", type=Path, default=paths.data("dynamics", "tool_payload.json"),
                    help="tool mass and centre of mass (model/payload.py result)")
    ap.add_argument("--x", type=float, nargs=2, default=WORKSPACE_X, metavar=("MIN", "MAX"), help="TCP x box [m]")
    ap.add_argument("--y", type=float, nargs=2, default=WORKSPACE_Y, metavar=("MIN", "MAX"), help="TCP y box [m]")
    ap.add_argument("--r-max", type=float, default=WORKSPACE_R,
                    help="far arc: TCP distance from the base axis sqrt(x^2 + y^2) [m]; 0: none")
    ap.add_argument("--z-min", type=float, default=FLOOR_Z, help="floor for the tool body, flange, links 2-7 [m]")
    ap.add_argument("--finger-floor", type=float, nargs=2, default=FINGER_FLOOR, metavar=("Z_MIN", "BAND"),
                    help="floor and wall band of the fingertips and the TCP [m] (they may touch the table)")
    ap.add_argument("--band-xy", type=float, default=BAND_XY, help="wall band outside the x/y box [m]")
    ap.add_argument("--band-floor", type=float, default=BAND_FLOOR, help="wall band below the floor [m]")
    ap.add_argument("--no-retreat", action="store_true", help="stay frozen outside instead of retreating")
    ap.add_argument("--retreat-speed", type=float, default=0.01, help="m/s")
    ap.add_argument("--retreat-abort-nm", type=float, default=5.0, help="pause the retreat above this |external torque|")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds after the first packet")
    ap.add_argument("--cpu", type=int, default=CLIENT_CPU,
                    help="pin to this CPU and keep its core busy (fri/rt.py); -1: off")
    ap.add_argument("--log", type=Path, default=paths.out_dir("teach") / f"fri_teach_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    args = ap.parse_args()
    # a client started in the background (nohup ... &) inherits SIGINT ignored; restore it so pkill -INT writes the log
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if args.cpu >= 0:
        print(warm_core(args.cpu, args.timeout + 600), flush=True)
    if not set(args.float_joints) <= set(range(1, 8)):
        raise SystemExit("--float-joints must be in 1..7")
    guard = None if args.no_guard else WorkspaceGuard(x=args.x, y=args.y, z_min=args.z_min, r_max=args.r_max or None,
                                                      finger_floor=args.finger_floor,
                                                      tool=not args.no_tool,
                                                      band_xy=args.band_xy, band_floor=args.band_floor)
    theta = None
    if not args.no_tool:
        record = json.loads(args.payload.read_text())
        theta = record["mass_kg"] * np.r_[1.0, record["com_flange_m"]]
        print(f"tool payload {record['mass_kg']:.3f} kg, centre of mass {np.round(np.array(record['com_flange_m']) * 1000, 1).tolist()} mm "
              f"(flange frame, {record.get('date', '?')}) from {args.payload}", flush=True)
    if guard:
        print(f"workspace guard: TCP {np.round(guard.tcp * 1000).astype(int).tolist()} mm in the flange frame, "
              f"x {tuple(args.x)} y {tuple(args.y)}, reach r <= {args.r_max or None} m, floor z >= {args.z_min} m "
              f"(fingertips and TCP >= {args.finger_floor[0]} m, band {args.finger_floor[1]} m), "
              f"wall bands outside: x/y {args.band_xy} m, floor {args.band_floor} m", flush=True)

    print("FRI client version", fri.FRI_CLIENT_VERSION, flush=True)
    client = TeachClient(args, guard, theta)
    app = fri.ClientApplication(client)
    if not app.connect(args.port, None):
        raise SystemExit(f"could not open UDP port {args.port}")
    print(f"listening on UDP {args.port}; start DrakeFRITorqueDriver on the smartPAD", flush=True)

    first = last_print = None
    try:
        while app.step():
            now = time.monotonic()
            first = first or now
            last_print = last_print or now
            state = client.robotState()
            if client.refused:
                print(f"refused: {client.refused} (needs a joint TORQUE overlay); disconnecting", flush=True)
                break
            if now - last_print >= 0.5:
                xyz = np.round(client.flange * 1000).astype(int).tolist() if client.flange is not None else None
                nearest = min(client.margins.items(), key=lambda kv: kv[1]) if client.margins else ("-", np.nan)
                print(f"{state.getSessionState().name:18s} {state.getConnectionQuality().name:9s} phase={client.phase:6s} "
                      f"flange[mm]={xyz} nearest={nearest[0]} {nearest[1] * 1000:.0f} mm "
                      f"max_vel={np.degrees(np.abs(client.qd_filt)).max():5.1f} deg/s v_flange={client.v_flange:4.2f} m/s "
                      f"freezes={client.freezes} max|ext - tool|={np.abs(client.hands).max():4.1f} Nm", flush=True)
                last_print = now
            if state.getSessionState() == fri.ESessionState.IDLE or now - first > args.timeout:
                break
    except KeyboardInterrupt:
        pass
    finally:
        app.disconnect()
        print("disconnected", flush=True)
        if client.rows:
            with open(args.log, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["t", "phase"] + [f"q{i}" for i in range(1, 8)] + [f"qcmd{i}" for i in range(1, 8)]
                                + [f"tau{i}" for i in range(1, 8)] + [f"ext{i}" for i in range(1, 8)]
                                + [f"taucmd{i}" for i in range(1, 8)] + ["x", "y", "z", "guard_margin"])
                writer.writerows(client.rows)
            print(f"log: {args.log} ({len(client.rows)} rows)", flush=True)
            xyz = np.array([r[-4:-1] for r in client.rows if r[1] == "float"]) * 1000
            if len(xyz):
                lo, hi = xyz.min(0), xyz.max(0)
                print(f"flange while floating [mm, base frame]: x {lo[0]:.0f}..{hi[0]:.0f}  "
                      f"y {lo[1]:.0f}..{hi[1]:.0f}  z {lo[2]:.0f}..{hi[2]:.0f}", flush=True)


if __name__ == "__main__":
    main()
