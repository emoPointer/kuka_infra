#!/usr/bin/env python3
"""Read-only snapshot of the arm pose for a scene capture (e.g. a phone video for Gaussian splatting):
joint angles averaged over --seconds, flange and TCP pose, and the wrist (D405) and environment (D455)
camera poses from the hand-eye results, all in the robot base frame, written to a JSON file.

Uses fri_monitor.MonitorClient, so it never moves the robot (a commanding session only gets the cabinet's
own interpolated position back). Needs an FRI app running on the cabinet (DrakeFRI*Driver).

Run (FRI environment):  pose_snapshot --out outputs/poses/NAME.json
"""
import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
import pyfri as fri

from kuka_infra import paths
from kuka_infra.fri.monitor import MonitorClient
from kuka_infra.fri.guard import WorkspaceGuard, flange_pose



def homogeneous(p, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=30200)
    ap.add_argument("--seconds", type=float, default=2.0, help="average the joint angles over this long")
    ap.add_argument("--note", default="", help="free text stored with the pose (gripper state, scene, ...)")
    ap.add_argument("--wrist", type=Path, default=paths.data("calibration", "hand_eye", "wrist_d405_result.json"))
    ap.add_argument("--env", type=Path, default=paths.data("calibration", "hand_eye", "env_d455_result.json"))
    args = ap.parse_args()
    signal.signal(signal.SIGINT, signal.default_int_handler)

    client = MonitorClient()
    app = fri.ClientApplication(client)
    if not app.connect(args.port, None):
        raise SystemExit(f"could not open UDP port {args.port}")
    Q, first, session = [], None, None
    try:
        while app.step():
            state = client.robotState()
            now = time.monotonic()
            first = first or now
            Q.append(np.array(state.getMeasuredJointPosition(), dtype=float))
            session = state.getSessionState().name
            if now - first >= args.seconds or state.getSessionState() == fri.ESessionState.IDLE:
                break
    finally:
        app.disconnect()
    if not Q:
        raise SystemExit("no FRI data: start an FRI app on the cabinet first")
    Q = np.array(Q)
    q = Q.mean(axis=0)
    p, R = flange_pose(q)
    T_base_flange = homogeneous(p, R)
    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": args.note,
        "session": session,
        "samples": len(Q),
        "q_rad": q.tolist(),
        "q_deg": np.degrees(q).tolist(),
        "q_std_deg": np.degrees(Q.std(axis=0)).tolist(),
        "frame": "robot base (iiwa link_0), metres",
        "T_base_flange": T_base_flange.tolist(),
        "tcp_m": (p + R @ WorkspaceGuard().tcp).tolist(),
    }
    for key, path, name in (("wrist", args.wrist, "T_flange_cam"), ("env", args.env, "T_base_cam")):
        if not path.exists():
            continue
        he = json.loads(path.read_text())
        T = np.array(he[name])
        record[f"{key}_camera"] = {
            "model": he["camera"]["model"], "serial": he["camera"]["serial"], "source": str(path),
            "T_base_cam": (T_base_flange @ T if key == "wrist" else T).tolist(),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"{len(Q)} samples ({session}), joint spread max {np.degrees(Q.std(axis=0)).max():.4f} deg")
    print(f"q [deg] = {np.round(np.degrees(q), 3).tolist()}")
    print(f"flange [mm] = {np.round(p * 1000, 1).tolist()}, TCP [mm] = {np.round(np.array(record['tcp_m']) * 1000, 1).tolist()}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
