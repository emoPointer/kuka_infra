#!/usr/bin/env python3
"""Read-only FRI status: joint angles, flange pose, workspace-guard readings and, with --target,
what is left to jog per joint.

The client never moves the robot (if a commanding session starts it only sends the cabinet's
interpolated position with zero torque or wrench: release Start). Jog with the smartPAD and
watch the "target minus now" numbers go to 0. Guard readings (fri/guard.py, with the tool):
gripper TCP position, lowest point of the tool body (may not touch the table) and of the
fingertips (may touch it a little; guard assumes closed fingers), fingertip height with the fingers
open / closed, and the nearest boundary with its margin (positive = inside).

Run (FRI environment):  fri_monitor --target 0 0 0 -90 0 -90 0
"""
import argparse
import signal
import time

import numpy as np
import pyfri as fri

from kuka_infra.fri.guard import FLOOR_Z, WorkspaceGuard, flange_pose

TIP_OPEN_M, TIP_CLOSED_M = 0.1595, 0.1735  # 2F-85 pad tips along the flange z axis: open measured, closed + CAD 14 mm
NAMED = {"flange_up": [0, 0, 0, -90, 0, -90, 0], "down": [0, 30, 0, -90, 0, 60, 0]}  # degrees


class MonitorClient(fri.LBRClient):
    def __init__(self):
        super().__init__()
        self.warned = False

    def onStateChange(self, old_state, new_state):
        print(f"session {old_state.name} -> {new_state.name}", flush=True)

    def monitor(self):
        pass

    def waitForCommand(self):
        self._hold()

    def command(self):
        self._hold()

    def _hold(self):
        state = self.robotState()
        self.robotCommand().setJointPosition(state.getIpoJointPosition().astype(np.float32))
        if state.getClientCommandMode() == fri.EClientCommandMode.TORQUE:
            self.robotCommand().setTorque(np.zeros(7, dtype=np.float32))
        elif state.getClientCommandMode() == fri.EClientCommandMode.WRENCH:
            self.robotCommand().setWrench(np.zeros(6, dtype=np.float32))
        if not self.warned:
            print("commanding session: this client only holds the cabinet's position; release Start", flush=True)
            self.warned = True


def status_line(q, target, guard=None):
    p, R = flange_pose(q)
    text = (f"now [deg]={np.round(np.degrees(q), 1).tolist()}  flange[mm]={np.round(p * 1000).astype(int).tolist()} "
            f"flange z-axis={np.round(R[:, 2], 2).tolist()}")
    if guard is not None:
        margins = guard.update(q, np.zeros(7)).margins
        tcp = p + R @ guard.tcp
        tips = [(p + R @ [0, 0, d])[2] * 1000 for d in (TIP_OPEN_M, TIP_CLOSED_M)]
        label, margin = min(margins.items(), key=lambda kv: kv[1])
        text += (f"\n    TCP[mm]={np.round(tcp * 1000).astype(int).tolist()}  lowest z body={(margins['tool floor'] + guard.z_min) * 1000:.0f} "
                 f"fingers={(margins['fingers floor'] + guard.finger_floor[0]) * 1000:.0f} mm  "
                 f"tips z open/closed={tips[0]:.0f}/{tips[1]:.0f} mm  nearest={label} {margin * 1000:.0f} mm")
    if target is not None:
        text += f"\n    target minus now [deg]={np.round(np.asarray(target) - np.degrees(q), 1).tolist()}"
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=30200)
    ap.add_argument("--target", nargs="+", default=None,
                    help=f"7 joint angles [deg] or a name: {', '.join(f'{k} {v}' for k, v in NAMED.items())}")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds after the first packet")
    args = ap.parse_args()
    target = None
    if args.target:
        target = NAMED[args.target[0]] if len(args.target) == 1 else [float(v) for v in args.target]
        if len(target) != 7:
            raise SystemExit("--target needs 7 joint angles or a name")
    signal.signal(signal.SIGINT, signal.default_int_handler)

    guard = WorkspaceGuard()
    print(f"guard: TCP {np.round(guard.tcp * 1000).astype(int).tolist()} mm (flange frame), x {guard.x} y {guard.y} r <= {guard.r_max}, "
          f"floor z >= {FLOOR_Z} m", flush=True)
    client = MonitorClient()
    app = fri.ClientApplication(client)
    if not app.connect(args.port, None):
        raise SystemExit(f"could not open UDP port {args.port}")
    print(f"listening on UDP {args.port}; target [deg] {target}", flush=True)
    first = last_print = None
    try:
        while app.step():
            now = time.monotonic()
            first = first or now
            last_print = last_print or now
            state = client.robotState()
            if now - last_print >= 0.5:
                q = np.array(state.getMeasuredJointPosition(), dtype=float)
                print(f"{state.getSessionState().name:18s} {state.getConnectionQuality().name:9s} "
                      + status_line(q, target, guard), flush=True)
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
