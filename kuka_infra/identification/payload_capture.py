#!/usr/bin/env python3
"""Record static samples for the tool payload fit (model/payload.py). FRI monitoring only.

The client never moves the robot. Move the arm (smartPAD jog, or hand guiding as in the
workspace teaching) through model.payload.SUGGESTED_POSES; at each pose let go and stay clear.
A sample is taken once every joint has stayed within --still-deg of its mean and every
external torque has had a standard deviation below --steady-nm for --window seconds, and the
pose is within --at-pose-deg of a suggested pose not sampled yet, or else differs from every
earlier sample by at least --new-pose-deg in some joint (samples on the way). Each sample
(window means of joints, measured and external torque) is appended to the CSV at once; from
three samples on, a live fit of the external torque (mass, centre of mass in the flange
frame) is printed with the next suggested pose. The status line (every second) shows the
joint angles and, per joint, the next suggested pose minus the current angle: jog each joint
until its number is near 0 (a few degrees off is fine).
If a commanding session starts (Start pressed on an FRI app), the client only sends the
cabinet's interpolated position with zero torque or wrench: release Start.

Run (FRI environment):  fri_payload_capture
Fit again later:  python -m kuka_infra.model.payload SAMPLES.csv
"""
import argparse
import csv
import signal
import time
from collections import deque
from pathlib import Path

import numpy as np
import pyfri as fri

from kuka_infra import paths
from kuka_infra.model.payload import SUGGESTED_POSES, describe, fit_external
from kuka_infra.fri.guard import flange_pose

CHECK_EVERY = 20  # cycles between stillness checks (0.1 s at 5 ms)


class CaptureClient(fri.LBRClient):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.buf = None
        self.cycle = 0
        self.samples = []
        self.still = self.steady = False
        self.ext_std = np.nan
        self.warned = False

    def onStateChange(self, old_state, new_state):
        print(f"session {old_state.name} -> {new_state.name}", flush=True)

    def monitor(self):
        self._record()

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

    def _pending(self):
        """Suggested poses (1-based index, degrees) with no sample within --at-pose-deg."""
        tol = np.radians(self.args.at_pose_deg)
        return [(i + 1, pose) for i, pose in enumerate(SUGGESTED_POSES)
                if all(np.abs(np.radians(pose) - s[0]).max() >= tol for s in self.samples)]

    def next_pose(self):
        pending = self._pending()
        return pending[0] if pending else (None, None)

    def _record(self):
        state = self.robotState()
        if self.buf is None:
            self.buf = deque(maxlen=max(int(round(self.args.window / state.getSampleTime())), 10))
        self.buf.append(np.r_[state.getMeasuredJointPosition(), state.getMeasuredTorque(), state.getExternalTorque()])
        self.cycle += 1
        if len(self.buf) < self.buf.maxlen or self.cycle % CHECK_EVERY:
            return
        W = np.array(self.buf)
        q, tau, ext = W[:, :7], W[:, 7:14], W[:, 14:]
        q_mean = q.mean(0)
        self.ext_std = ext.std(0).max()
        self.still = np.degrees(np.abs(q - q_mean).max()) < self.args.still_deg
        self.steady = self.ext_std < self.args.steady_nm
        at_pending = any(np.abs(q_mean - np.radians(pose)).max() < np.radians(self.args.at_pose_deg)
                         for _, pose in self._pending())
        new = at_pending or all(np.abs(q_mean - s[0]).max() >= np.radians(self.args.new_pose_deg)
                                for s in self.samples)
        if self.still and self.steady and new:
            self._capture(q_mean, tau.mean(0), ext.mean(0), ext.std(0))

    def _capture(self, q, tau, ext, ext_std):
        self.samples.append((q, tau, ext))
        new_file = not self.args.log.exists()
        with open(self.args.log, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["t"] + [f"{name}{i}" for name in ("q", "tau", "ext", "extstd") for i in range(1, 8)])
            writer.writerow([time.time(), *q, *tau, *ext, *ext_std])
        p, _ = flange_pose(q)
        print(f"SAMPLE {len(self.samples)}: q[deg] {np.round(np.degrees(q), 1).tolist()} flange[mm] "
              f"{np.round(p * 1000).astype(int).tolist()}\n    ext[Nm] {np.round(ext, 2).tolist()}", flush=True)
        if len(self.samples) >= 3:
            Q, _, E = (np.array(v) for v in zip(*self.samples))
            print("    " + describe(fit_external(Q, E), "live fit"), flush=True)
        k, pose = self.next_pose()
        print(f"    next suggested pose {k}/{len(SUGGESTED_POSES)}: {pose}" if pose else "    all suggested poses done",
              flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=30200)
    ap.add_argument("--window", type=float, default=1.5, help="seconds of stillness averaged into one sample")
    ap.add_argument("--still-deg", type=float, default=0.02)
    ap.add_argument("--steady-nm", type=float, default=0.1, help="max std of every external torque in the window")
    ap.add_argument("--at-pose-deg", type=float, default=3.0, help="counts as being at a suggested pose")
    ap.add_argument("--new-pose-deg", type=float, default=5.0, help="min distance between samples on the way")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds after the first packet")
    ap.add_argument("--log", type=Path,
                    default=paths.out_dir("payload") / f"payload_samples_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    args = ap.parse_args()
    # a client started in the background (nohup ... &) inherits SIGINT ignored; restore it
    signal.signal(signal.SIGINT, signal.default_int_handler)

    print("FRI client version", fri.FRI_CLIENT_VERSION, flush=True)
    client = CaptureClient(args)
    app = fri.ClientApplication(client)
    if not app.connect(args.port, None):
        raise SystemExit(f"could not open UDP port {args.port}")
    print(f"listening on UDP {args.port}; samples -> {args.log}", flush=True)
    print(f"first suggested pose 1/{len(SUGGESTED_POSES)}: {SUGGESTED_POSES[0]}", flush=True)

    first = last_print = None
    try:
        while app.step():
            now = time.monotonic()
            first = first or now
            last_print = last_print or now
            state = client.robotState()
            if now - last_print >= 1.0:
                q = np.array(state.getMeasuredJointPosition(), dtype=float)
                p, _ = flange_pose(q)
                k, pose = client.next_pose()
                to_go = (f"pose {k} minus now [deg]={np.round(np.array(pose) - np.degrees(q)).astype(int).tolist()}"
                         if pose else "all poses done")
                print(f"{state.getSessionState().name:18s} {state.getConnectionQuality().name:9s} "
                      f"samples={len(client.samples)} still={'yes' if client.still else 'no ':3s} "
                      f"steady={'yes' if client.steady else 'no ':3s} max ext std={client.ext_std:4.2f} Nm "
                      f"flange[mm]={np.round(p * 1000).astype(int).tolist()}\n"
                      f"    now [deg]={np.round(np.degrees(q)).astype(int).tolist()}  {to_go}", flush=True)
                last_print = now
            if state.getSessionState() == fri.ESessionState.IDLE or now - first > args.timeout:
                break
    except KeyboardInterrupt:
        pass
    finally:
        app.disconnect()
        print(f"disconnected; {len(client.samples)} samples in {args.log}", flush=True)


if __name__ == "__main__":
    main()
