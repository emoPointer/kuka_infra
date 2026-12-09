#!/usr/bin/env python3
"""Record hand-eye calibration data: camera images + joint angles at still poses (solve offline
with calibration/solve.py).

  eye_in_hand: D405 on the wrist, ChArUco board lying still on the table
  eye_to_hand: D455 fixed in the cell, board held by the gripper (board_mount_clip.json)

The FRI client (this process, pinned to CPU 2 by fri/rt.py) only reads joints
and, in --tour mode, moves; the camera runs in a separate process (calibration/camera_process.py, --camera-python,
pinned away from CPUs 2/3) so image work never delays
the 5 ms cycle.

A sample is taken once every joint has stayed within --still-deg for --window s: the camera saves
the next frame, and the sample is kept only if the arm is still still --settle s after that frame
(joint mean / std over the whole interval). Saved per sample (samples.jsonl, summary samples.csv):
mean joint angles, their std and range, the flange pose from fri/guard.py FK (= URDF),
timestamps, image files, ChArUco corners found and a quick board pose. meta.json and
camera_<model>.json hold the setup, board, factory intrinsics with distortion and the SDK
deprojection grid. Running again with the same --out continues the dataset.

Modes
  monitor (default): never moves the robot. Jog (smartPAD) or fri_move to a pose, let go:
    a sample is taken at every still pose that differs by --new-pose-deg from the earlier ones.
    If Start is pressed the client only holds the cabinet's position (release Start).
  --teach: hand guiding as fri_teach on DrakeFRITorqueDriver (enabling switch + Start held by a
    second person; --float-joints, default all), sampled like monitor mode. Once the arm has slowed
    below --park-deg-s for --park-seconds it is parked: held on the spring where it stopped, so it
    cannot creep or sag while the sample is taken; pushing it more than --unpark-deg away floats it
    again. Floors as fri_teach (fingertips may touch the table), no x/y limits unless --box.
    eye_to_hand: the board is not in tool_payload.json; without its weight the floating arm sinks and
    the board's weight reads as a hand on the arm. --extra-mass auto (the default there) measures it:
    once the arm has stood still for 1 s (before Start or held on the spring) the external torque left
    after the tool's weight is fitted as a mass at the TCP; the arm floats only after that. Or give
    --extra-mass KG (weighed board + plate).
  --tour POSES.json (calibration/poses.py): the arm visits the poses on DrakeFRITorqueDriver (or
    Position) while enabling switch + Start are held, stops at each, takes the sample, goes on.
    Paths are planned while monitoring (fri_move.prepare: floor clearance of the TCP, fingers,
    tool, flange, links 2-7 and, eye_to_hand, the plate; joint-limit margin; lift if needed), before
    anything moves: wait for PLANNED. The TCP x/y box and reach arc are only checked with --box
    (postponed limits). Stops (holds) on |external torque - tool| > --stop-nm, tracking error >
    --track-deg, a floor point below z = 0 (--box: the TCP out of the box). After releasing Start the cabinet may first
    drive back to where the app started; then wait for PLANNED again and press Start again.

Run, e.g.:
  hand_eye_record eye_in_hand --out outputs/hand_eye/wrist1
  hand_eye_record eye_in_hand --out outputs/hand_eye/wrist1 --tour outputs/hand_eye/wrist1/poses.json
  hand_eye_record eye_in_hand --out outputs/hand_eye/wrist1 --teach
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

# Before numpy loads (see fri_move): single-threaded OpenBLAS keeps the 5 ms cycle on time.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pyfri as fri  # noqa: E402

from kuka_infra import paths  # noqa: E402
from kuka_infra.fri import move as fm  # noqa: E402
from kuka_infra.fri.teach import TeachClient  # noqa: E402
from kuka_infra.calibration.hand_eye import load_board, read_jsonl, rotation_spread_deg  # noqa: E402
from kuka_infra.model.payload import regressor  # noqa: E402
from kuka_infra.fri.rt import CLIENT_CPU, warm_core  # noqa: E402
from kuka_infra.fri import guard as guard_module  # noqa: E402
from kuka_infra.fri.guard import WorkspaceGuard, flange_pose  # noqa: E402

SETUPS = {"eye_in_hand": "D405", "eye_to_hand": "D455"}
MIN_CORNERS = 6
MASS_WINDOW_S = 1.0  # --extra-mass auto: still this long, external torque averaged over it
MASS_MAX_KG = 1.5
MASS_RESID_NM = 0.5  # rms of what a mass at the TCP does not explain: more means a hand on the arm


def guards(mount, box=False):
    """(floor-only guard for fri_move planning: every floor at z = 0, the board's points from the
    mount file added as a flange body; the workspace guard for the TCP x/y box and reach arc, or None
    unless box)."""
    floor_g, box_g = fm.floor_guard(), WorkspaceGuard() if box else None
    points = np.asarray(mount["guard_points_flange_m"], dtype=float) if mount else None
    for g in (floor_g, box_g):
        if g is not None and points is not None:
            g.bodies.append(("board", 7, points))
    return floor_g, box_g


def box_margin(box_g, q):
    """(label, margin [m]) of the TCP to the nearest x/y wall or the reach arc (positive inside)."""
    if box_g is None:
        return "no x/y box", np.inf
    return min(((label, m) for label, m, *_ in box_g._checks(q, np.zeros(7))
                if label.startswith("TCP ") and label != "TCP floor"), key=lambda kv: kv[1])


def box_clear(box_g, segments, margin=0.0):
    """Generator returning (ok, reason): the TCP stays `margin` inside the x/y box and the arc along
    the segments (always ok without a box guard)."""
    if box_g is None:
        return True, ""
    for a, b, _ in segments:
        for s in np.linspace(0, 1, 41):
            label, m = box_margin(box_g, a + s * (b - a))
            if m < margin:
                return False, f"{label} {m * 1000:.0f} mm on the way"
            yield
    return True, ""


class JointLog:
    """(t, q) of every cycle (appended in the FRI callbacks: cheap); read in the main loop."""

    def __init__(self, seconds=20.0):
        self.buf = collections.deque(maxlen=int(seconds / 0.005))

    def add(self, q):
        self.buf.append((time.monotonic(), q))

    def since(self, t0):
        rows = []
        for t, q in reversed(self.buf):  # newest first, stop at t0: a short walk, not the whole buffer
            if t < t0:
                break
            rows.append(q)
        return np.array(rows[::-1]) if rows else np.zeros((0, 7))


class MonitorClient(fri.LBRClient):
    def __init__(self, log):
        super().__init__()
        self.log, self.warned = log, False

    def onStateChange(self, old_state, new_state):
        print(f"session {old_state.name} -> {new_state.name}", flush=True)

    def monitor(self):
        self.log.add(np.array(self.robotState().getMeasuredJointPosition(), dtype=float))

    def waitForCommand(self):
        self._hold()

    def command(self):
        self._hold()

    def _hold(self):
        state = self.robotState()
        self.log.add(np.array(state.getMeasuredJointPosition(), dtype=float))
        self.robotCommand().setJointPosition(state.getIpoJointPosition().astype(np.float32))
        if state.getClientCommandMode() == fri.EClientCommandMode.TORQUE:
            self.robotCommand().setTorque(np.zeros(7, dtype=np.float32))
        elif state.getClientCommandMode() == fri.EClientCommandMode.WRENCH:
            self.robotCommand().setWrench(np.zeros(6, dtype=np.float32))
        if not self.warned:
            print("commanding session: monitor mode only holds the cabinet's position; release Start", flush=True)
            self.warned = True


# fri_teach's defaults for what --teach does not expose
TEACH_DEFAULTS = dict(hold_seconds=3.0, hands_off_seconds=0.5, max_vel_deg=20.0, max_flange_speed=0.15,
                      limit_margin_deg=10.0, no_retreat=False, retreat_speed=0.01, retreat_abort_nm=5.0)


class TeachRecordClient(TeachClient):
    """fri_teach's hand guiding (hold, float, freeze, retreat, tool feedforward) plus a park phase:
    a floating arm that has been slow for a while is held on the spring where it stopped, and floats
    again only when pushed away from where it settled."""

    def __init__(self, args, guard, theta, log):
        teach = argparse.Namespace(float_joints=args.float_joints, hands_off_nm=args.hands_off_nm,
                                   **{**TEACH_DEFAULTS, "max_vel_deg": args.max_vel_deg,
                                      "max_flange_speed": args.max_flange_speed})
        super().__init__(teach, guard, theta)
        self.rec, self.log = args, log
        self.rows = collections.deque(maxlen=1)  # TeachClient logs every cycle; here the samples are the record
        self.t_slow = self.t_park = self.q_settled = None
        self.parks = 0
        self.extra_mass = getattr(args, "extra_mass", None)
        self.mass_pending = self.extra_mass == "auto"
        if self.mass_pending:
            self.extra_mass = None
        self.mass_buf = np.zeros((int(round(MASS_WINDOW_S / 0.005)), 14))  # ring of [q, external torque]
        self.mass_n, self.t_mass_check, self.t_mass_note = 0, 0.0, -np.inf

    def _q(self):
        return np.array(self.robotState().getMeasuredJointPosition(), dtype=float)

    def _measure_mass(self, q, now):
        """--extra-mass auto: board + plate = the external torque left after the tool's weight, fitted as
        a mass at the TCP, over MASS_WINDOW_S of a still arm; floating waits for it (see command)."""
        self.mass_buf[self.mass_n % len(self.mass_buf)] = np.r_[q, self.robotState().getExternalTorque()]
        self.mass_n += 1
        if self.mass_n < len(self.mass_buf) or now - self.t_mass_check < 0.1:
            return
        self.t_mass_check = now
        Q, E = self.mass_buf[:, :7], self.mass_buf[:, 7:]
        if np.degrees(np.ptp(Q, axis=0)).max() > self.rec.still_deg:
            return
        qm = Q.mean(0)
        tau = E.mean(0) - self._tool(qm)
        r = regressor(qm) @ np.r_[1.0, self.guard.tcp]
        m = float(r @ tau / (r @ r))
        resid = float(np.sqrt(np.mean(np.square(tau - m * r))))
        if not (-0.05 <= m <= MASS_MAX_KG and resid <= MASS_RESID_NM):
            if now - self.t_mass_note > 2.0:
                self.t_mass_note = now
                print(f"extra mass: fit {m:.3f} kg, residual {resid:.2f} Nm: not a load at the TCP, "
                      f"hands off the arm (measuring again)", flush=True)
            return
        m = max(m, 0.0)
        self.theta = (0.0 if self.theta is None else self.theta) + m * np.r_[1.0, self.guard.tcp]
        self.extra_mass, self.mass_pending = m, False
        print(f"EXTRA MASS {m:.3f} kg at the TCP (fit residual {resid:.2f} Nm), in the tool's weight from now on", flush=True)

    def monitor(self):
        super().monitor()
        q = self._q()
        self.log.add(q)
        if self.mass_pending:
            self._measure_mass(q, time.monotonic())

    def waitForCommand(self):
        super().waitForCommand()
        q = self._q()
        self.log.add(q)
        if self.mass_pending:
            self._measure_mass(q, time.monotonic())

    def command(self):
        if self.mass_pending and self.t_active is not None:
            self.t_active = time.monotonic()  # keeps TeachClient in "hold" (on the spring) until the mass is known
        super().command()  # sends this cycle's command; a park / float change applies from the next one
        q, now = self._q(), time.monotonic()
        self.log.add(q)
        if self.mass_pending:
            self._measure_mass(q, now)
        if self.phase == "float":
            slow = np.degrees(np.abs(self.qd_filt)).max() < self.rec.park_deg_s
            self.t_slow = (self.t_slow or now) if slow else None
            if self.t_slow is not None and now - self.t_slow >= self.rec.park_seconds:
                self.anchor = np.where(self.mask, np.clip(q, self.lo, self.hi), self.anchor)
                self.phase, self.t_park, self.q_settled, self.t_slow = "park", now, None, None
                self.parks += 1
                print(f"PARK #{self.parks}: held where it stopped; push it to move on", flush=True)
        elif self.phase == "park":
            if self.q_settled is None:
                if now - self.t_park >= 0.3:  # the spring has taken the load over
                    self.q_settled = q
            elif np.degrees(np.abs(q - self.q_settled)).max() > self.rec.unpark_deg:
                self._float(q, "FLOAT (pushed)")
        else:
            self.t_slow = None


class TourClient(fri.LBRClient):
    """Visits poses[0..N-1]: legs between consecutive poses planned once while monitoring, the
    approach from wherever the arm stands still to the next pose planned again after every stop."""

    def __init__(self, args, poses, theta, floor_g, box_g, log):
        super().__init__()
        self.args, self.poses, self.theta, self.floor_g, self.box_g, self.log = args, poses, theta, floor_g, box_g, log
        self.legs, self.skipped = {}, set()
        self.leg_planner, self.legs_done = self._plan_legs(), False
        self.next_k, self.captured = 0, -1
        self.approach = self.approach_q = self.approach_planner = None
        self.refusal = None
        self.q_last, self.t_moved = None, 0.0
        self.segments = self.t0 = self.hold = self.target_k = self.at_stop = None
        self.floor_stop, self.done = 0.0, False

    # -- planning (generators stepped with fri_move.BUDGET_S per monitoring cycle) --
    def _check(self, q0, goal):
        timed = yield from fm.prepare(q0, goal, self.args, self.floor_g)
        ok, why = yield from box_clear(self.box_g, timed)
        if not ok:
            raise ValueError(why)
        return timed

    def _plan_legs(self):
        prev = None
        for k, pose in enumerate(self.poses):
            label, m = box_margin(self.box_g, pose)
            low = fm.floor_margin(self.floor_g, pose)
            if m < 0 or low[1] < self.args.clearance:
                print(f"pose {k}: skipped ({label} {m * 1000:.0f} mm, {low[0]} {low[1] * 1000:.0f} mm)", flush=True)
                self.skipped.add(k)
                continue
            if prev is not None:
                try:
                    self.legs[k] = yield from self._check(self.poses[prev], pose)
                except ValueError as exc:
                    print(f"pose {k}: skipped, no path from pose {prev}: {exc}", flush=True)
                    self.skipped.add(k)
                    continue
            prev = k
        return True

    def _plan_approach(self, q):
        for k in range(self.next_k, len(self.poses)):
            if k in self.skipped:
                continue
            try:
                return k, (yield from self._check(q, self.poses[k]))
            except ValueError as exc:
                print(f"pose {k}: no path from here ({exc}); skipped", flush=True)
                self.skipped.add(k)
        return None

    def _step(self, gen):
        """Advance a planning generator within the budget; (finished, value)."""
        t_end = time.perf_counter() + fm.BUDGET_S
        try:
            while time.perf_counter() < t_end:
                next(gen)
        except StopIteration as stop:
            return True, stop.value
        return False, None

    def status(self):
        if self.done:
            return "TOUR DONE"
        if not self.legs_done:
            return f"planning legs ({len(self.legs)}/{len(self.poses) - 1})"
        if self.at_stop is not None:
            return f"at pose {self.at_stop}/{len(self.poses) - 1}, sampling"
        if self.segments is not None:
            return f"moving to pose {self.target_k}/{len(self.poses) - 1}"
        if self.approach is not None:
            k, timed = self.approach
            return f"PLANNED to pose {k} ({sum(T for _, _, T in timed):.1f} s), then the tour: hold Start"
        return self.refusal or ("planning the approach" if self.approach_planner else "waiting for the arm to stand still")

    def onStateChange(self, old_state, new_state):
        print(f"session {old_state.name} -> {new_state.name}", flush=True)
        if new_state == fri.ESessionState.COMMANDING_WAIT:
            self.segments = self.t0 = self.hold = self.at_stop = None

    def monitor(self):
        q = np.array(self.robotState().getMeasuredJointPosition(), dtype=float)
        self.log.add(q)
        now = time.monotonic()
        if self.q_last is None or np.abs(q - self.q_last).max() > np.radians(0.01):
            self.t_moved = now
        self.q_last = q
        if not self.legs_done:
            self.legs_done = self._step(self.leg_planner)[0]
            if self.legs_done:
                kept = len(self.poses) - len(self.skipped)
                total = sum(T for leg in self.legs.values() for _, _, T in leg)
                print(f"legs planned: {kept} of {len(self.poses)} poses, {total:.0f} s of motion", flush=True)
            return
        if self.done:
            return
        if self.approach_q is not None and np.abs(q - self.approach_q).max() > np.radians(0.2):
            self.approach = self.approach_q = self.approach_planner = None  # moved since planning
        if self.approach_q is None and now - self.t_moved > 0.3:
            self.approach_planner, self.approach_q, self.refusal = self._plan_approach(q), q.copy(), None
        if self.approach_planner is not None:
            finished, value = self._step(self.approach_planner)
            if finished:
                self.approach_planner = None
                if value is None:
                    self.refusal, self.done = "no reachable pose left", True
                else:
                    self.approach = value
                print(self.status(), flush=True)

    def _tool(self, q):
        return np.zeros(7) if self.theta is None else regressor(q) @ self.theta

    def _send(self, state, q_cmd, q):
        self.robotCommand().setJointPosition(q_cmd.astype(np.float32))
        mode = state.getClientCommandMode()
        if mode == fri.EClientCommandMode.TORQUE:
            self.robotCommand().setTorque(np.clip(-self._tool(q), -fm.TAU_CAP, fm.TAU_CAP).astype(np.float32))
        elif mode == fri.EClientCommandMode.WRENCH:
            self.robotCommand().setWrench(np.zeros(6, dtype=np.float32))

    def _go(self, q, k, timed):
        _, end, T = timed[0]
        self.segments = [(q, end, T)] + timed[1:]
        self.target_k, self.at_stop, self.t0 = k, None, time.monotonic()
        self.floor_stop = min(0.0, fm.floor_margin(self.floor_g, q)[1] - 0.005)

    def _start(self, q):
        if self.done or self.approach is None or np.abs(q - self.approach_q).max() > np.radians(0.5):
            self.hold = q.copy()
            why = "tour done" if self.done else "no finished plan for this position yet"
            print(f"NOT MOVING: {why}. Release Start, wait for PLANNED, press it again.", flush=True)
            return
        k, timed = self.approach
        self.approach = self.approach_q = None
        self._go(q, k, timed)
        print(f"MOVE to pose {k}", flush=True)

    def _advance(self, q):
        """After pose at_stop was sampled: start the leg to the next kept pose (or finish)."""
        self.next_k = self.at_stop + 1
        following = [k for k in range(self.next_k, len(self.poses)) if k not in self.skipped]
        if not following:
            self.done, self.hold = True, q.copy()
            print("TOUR DONE: release Start", flush=True)
            return
        k = following[0]
        leg = self.legs.get(k)
        if leg is None or np.abs(q - leg[0][0]).max() > np.radians(0.5):
            self.hold = q.copy()
            print(f"pose {k}: its leg does not start here. Release Start, wait for PLANNED, press it again.", flush=True)
            return
        self._go(q, k, leg)

    def waitForCommand(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        self.log.add(q)
        self._send(state, q if self.hold is None else self.hold, q)

    def command(self):
        state = self.robotState()
        q = np.array(state.getMeasuredJointPosition(), dtype=float)
        self.log.add(q)
        if self.segments is None and self.hold is None and self.at_stop is None:
            self._start(q)
        if self.hold is not None:
            return self._send(state, self.hold, q)
        if self.at_stop is not None and self.captured == self.at_stop:
            self._advance(q)
            if self.hold is not None:
                return self._send(state, self.hold, q)
        if self.at_stop is not None:
            q_cmd = self.poses[self.at_stop]
        else:
            q_cmd = self._target(time.monotonic() - self.t0)
        hands = np.array(state.getExternalTorque(), dtype=float) - self._tool(q)
        reason = None
        if np.abs(hands).max() > self.args.stop_nm:
            j = int(np.abs(hands).argmax())
            reason = f"external torque {hands[j]:+.1f} Nm on J{j + 1}"
        elif np.degrees(np.abs(q_cmd - q)).max() > self.args.track_deg:
            reason = f"tracking error {np.degrees(np.abs(q_cmd - q)).max():.1f} deg"
        else:
            label, margin = fm.floor_margin(self.floor_g, q)
            if margin < self.floor_stop:
                reason = f"{label} {margin * 1000:.0f} mm above z = 0"
            else:
                label, margin = box_margin(self.box_g, q)
                if margin < -0.005:
                    reason = f"{label} {-margin * 1000:.0f} mm outside"
        if reason:
            self.hold = q.copy()
            print(f"STOPPED: {reason}; holding here. Release Start; it continues after a new PLANNED.", flush=True)
            return self._send(state, self.hold, q)
        if self.at_stop is None and time.monotonic() - self.t0 >= sum(T for _, _, T in self.segments) \
                and np.degrees(np.abs(self.poses[self.target_k] - q)).max() < 0.5:
            self.at_stop = self.target_k
            print(f"AT POSE {self.at_stop}/{len(self.poses) - 1}", flush=True)
        self._send(state, q_cmd, q)

    def _target(self, t):
        for a, b, T in self.segments:
            if t < T:
                return a + fm.min_jerk(t / T) * (b - a)
            t -= T
        return self.poses[self.target_k]


class Camera:
    """The camera subprocess and its JSON-lines pipe (non-blocking reads in the main loop)."""

    def __init__(self, args, model, out):
        cmd = [args.camera_python, "-m", "kuka_infra.calibration.camera_process", "--model", model, "--out", str(out),
               "--width", str(args.width), "--height", str(args.height), "--fps", str(args.fps)]
        cmd += (["--depth"] if args.depth else []) + (["--show"] if args.show else [])
        if args.board:
            cmd += ["--board", str(args.board)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.fd, self.buf = self.proc.stdout.fileno(), b""
        os.set_blocking(self.fd, False)

    def send(self, record):
        self.proc.stdin.write((json.dumps(record) + "\n").encode())
        self.proc.stdin.flush()

    def poll(self):
        """Complete JSON lines received so far."""
        out = []
        while select.select([self.fd], [], [], 0)[0]:
            chunk = os.read(self.fd, 65536)
            if not chunk:
                raise SystemExit("camera process ended")
            *lines, self.buf = (self.buf + chunk).split(b"\n")
            out += [json.loads(line) for line in lines if line.strip()]
        return out

    def wait_ready(self, timeout=20.0):
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            for msg in self.poll():
                if msg.get("event") == "ready":
                    return msg
            if self.proc.poll() is not None:
                raise SystemExit("camera process failed to start")
            time.sleep(0.05)
        raise SystemExit("camera not ready")

    def close(self):
        try:
            self.send({"cmd": "quit"})
            self.proc.wait(3)
        except Exception:  # noqa: BLE001 - best effort on the way out
            self.proc.kill()


class Capturer:
    """Still pose -> camera frame -> still again -> sample (all in the main loop, never in a callback)."""

    def __init__(self, args, out, camera, log, client, tour):
        self.args, self.out, self.camera, self.log, self.client, self.tour = args, out, camera, log, client, tour
        self.samples = [s for s in read_jsonl(out / "samples.jsonl")]
        self.index = 1 + max([s["index"] for s in self.samples], default=-1)
        self.state, self.request, self.reply, self.t_check = "idle", None, None, 0.0
        self.last_still = False

    def accepted(self):
        return [s for s in self.samples if s.get("accepted")]

    def _still(self, t0):
        Q = self.log.since(t0)
        if len(Q) < 0.8 * (time.monotonic() - t0) / 0.005:
            return False, Q
        return bool(np.degrees(np.ptp(Q, axis=0)).max() < self.args.still_deg), Q

    def poll(self, now):
        for msg in self.camera.poll():
            if msg.get("event") == "captured" and self.request and msg["index"] == self.request["index"]:
                self.reply, self.state = msg, "settling"
            elif msg.get("event") == "error":
                print(f"camera: {msg['error']}", flush=True)
        if now - self.t_check < 0.1:
            return
        self.t_check = now
        if self.state == "idle":
            still, Q = self._still(now - self.args.window)
            self.last_still = still
            if not still or not self._wanted(Q.mean(0)):
                return
            self.request = {"cmd": "capture", "index": self.index, "t_request": now,
                            "pose_index": self.client.at_stop if self.tour else None}
            self.camera.send(self.request)
            self.state = "requested"
        elif self.state == "requested" and now - self.request["t_request"] > 5.0:
            print("camera did not answer in 5 s; trying again", flush=True)
            self.state = "idle"
        elif self.state == "settling" and now >= self.reply["t_frame_arrival"] + self.args.settle:
            self._finish(now)
            self.state = "idle"

    def _wanted(self, q):
        if self.tour:
            k = self.client.at_stop
            return k is not None and self.client.captured != k
        tol = np.radians(self.args.new_pose_deg)
        return all(np.abs(q - np.asarray(s["q_rad"])).max() >= tol for s in self.accepted())

    def _finish(self, now):
        t0 = self.request["t_request"] - self.args.window
        still, Q = self._still(t0)
        q, q_std, q_range = Q.mean(0), np.degrees(Q.std(0)), np.degrees(np.ptp(Q, axis=0))
        p, R = flange_pose(q)
        sample = {"index": self.index, "accepted": still, "mode": "tour" if self.tour else "monitor",
                  "pose_index": self.request["pose_index"],
                  "t_request": self.request["t_request"], "t_frame_arrival": self.reply["t_frame_arrival"],
                  "t_done": now, "wall_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "q_rad": q.tolist(), "q_std_deg": q_std.tolist(), "q_range_deg": q_range.tolist(), "n_joint_samples": len(Q),
                  "extra_mass_kg": getattr(self.client, "extra_mass", None),
                  "T_base_flange": [list(map(float, row)) for row in np.vstack([np.c_[R, p], [0, 0, 0, 1]])],
                  "camera_reply": {k: v for k, v in self.reply.items() if k not in ("event",)}}
        with open(self.out / "samples.jsonl", "a") as f:
            f.write(json.dumps(sample) + "\n")
        self._csv(sample)
        self.samples.append(sample)
        self.index += 1
        n = self.reply.get("corners", 0)
        if not still:
            print(f"sample {sample['index']} rejected: the arm moved (range {q_range.max():.3f} deg)", flush=True)
            return
        rots = [np.asarray(s["T_base_flange"])[:3, :3] for s in self.accepted()]
        spread = rotation_spread_deg(rots)
        board = (f"board {self.reply['board_distance_m']:.2f} m, tilt {self.reply['board_tilt_deg']:.0f} deg, "
                 f"quick PnP {self.reply['board_rms_px']:.2f} px" if "board_distance_m" in self.reply else "no board pose")
        print(f"SAMPLE {sample['index']}: {n} corners ({board}); {len(rots)} samples, rotation spread "
              f"{spread[0]:.0f}/{spread[1]:.0f}/{spread[2]:.0f} deg (want the 2nd > 10)"
              + ("" if n >= MIN_CORNERS else "  ** board not seen: check the view **"), flush=True)
        if self.tour:
            self.client.captured = self.request["pose_index"]

    def _csv(self, s):
        path = self.out / "samples.csv"
        new = not path.exists()
        T = np.asarray(s["T_base_flange"])
        r = s["camera_reply"]
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["index", "accepted", "mode", "pose_index", "corners", "board_distance_m", "board_tilt_deg"]
                           + [f"q{i}_deg" for i in range(1, 8)] + ["q_range_max_deg", "flange_x", "flange_y", "flange_z", "color"])
            w.writerow([s["index"], int(s["accepted"]), s["mode"], s["pose_index"], r.get("corners", 0),
                        r.get("board_distance_m", ""), r.get("board_tilt_deg", "")]
                       + np.round(np.degrees(s["q_rad"]), 4).tolist() + [round(max(s["q_range_deg"]), 4)]
                       + np.round(T[:3, 3], 5).tolist() + [r["files"]["color"]])


def write_meta(args, out, model, ready, mount, board):
    meta_path = out / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["setup"] != args.setup or meta["camera_model"] != model:
            raise SystemExit(f"{out} holds a {meta['setup']} / {meta['camera_model']} dataset")
        meta.setdefault("sessions", []).append(time.strftime("%Y-%m-%d %H:%M:%S"))
    else:
        guard = WorkspaceGuard()
        meta = {"setup": args.setup, "camera_model": model, "camera_file": ready["camera_file"],
                "board": {k: v for k, v in board.items() if k not in ("corners", "outline", "center")},
                "robot": {"base_frame": "iiwa_link_0", "flange_frame": "iiwa_link_flange",
                          "fk": "workspace_guard.link_frames (lbr-stack iiwa7 URDF)",
                          "workspace_guard_md5": hashlib.md5(Path(guard_module.__file__).read_bytes()).hexdigest(),
                          "tool_tcp_flange_m": guard.tcp.tolist()},
                "mount": mount, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "sessions": [time.strftime("%Y-%m-%d %H:%M:%S")], "note": "joint angles in rad, lengths in m"}
    meta["camera_file"] = ready["camera_file"]
    meta.setdefault("camera_devices", []).append(ready["camera"])
    meta.setdefault("args", []).append({k: str(v) for k, v in vars(args).items()})
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("setup", choices=sorted(SETUPS))
    ap.add_argument("--out", type=Path, required=True, help="dataset directory (continued if it exists)")
    ap.add_argument("--tour", type=Path, help="poses JSON from calibration/poses.py: move through them")
    ap.add_argument("--camera-model", help="default: D405 eye_in_hand, D455 eye_to_hand")
    ap.add_argument("--board", type=Path, help="board JSON (default charuco_a4_7x7_25mm.json)")
    ap.add_argument("--mount", type=Path, help="eye_to_hand: board mount JSON (default board_mount_clip.json)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--depth", action="store_true", help="also save depth frames")
    ap.add_argument("--show", action="store_true", help="camera preview window (needs DISPLAY)")
    ap.add_argument("--camera-python", default=sys.executable,
                    help="Python of the camera process (pyrealsense2, OpenCV, kuka_infra); default this one")
    ap.add_argument("--window", type=float, default=1.0, help="still this long before a frame [s]")
    ap.add_argument("--settle", type=float, default=0.3, help="and this long after it [s]")
    ap.add_argument("--still-deg", type=float, default=0.02)
    ap.add_argument("--new-pose-deg", type=float, default=3.0, help="monitor mode: min joint change between samples")
    ap.add_argument("--port", type=int, default=30200)
    ap.add_argument("--cpu", type=int, default=CLIENT_CPU, help="rt_core.warm_core CPU; -1: off")
    ap.add_argument("--timeout", type=float, default=3600.0)
    # tour motion (as fri_move)
    ap.add_argument("--speed-deg", type=float, default=10.0)
    ap.add_argument("--tcp-speed", type=float, default=0.1)
    ap.add_argument("--clearance", type=float, default=0.02)
    ap.add_argument("--limit-margin-deg", type=float, default=5.0)
    ap.add_argument("--lift", type=float, default=0.15)
    ap.add_argument("--pullback", type=float, default=0.10)
    ap.add_argument("--stop-nm", type=float, default=8.0)
    ap.add_argument("--track-deg", type=float, default=3.0)
    ap.add_argument("--payload", type=Path, default=paths.data("dynamics", "tool_payload.json"))
    ap.add_argument("--no-payload", action="store_true")
    ap.add_argument("--box", action="store_true", help="also keep the TCP in the x/y box and reach arc")
    # hand guiding (as fri_teach)
    ap.add_argument("--teach", action="store_true", help="hand guiding on DrakeFRITorqueDriver, sampled like monitor mode")
    ap.add_argument("--float-joints", type=lambda s: sorted({int(j) for j in s.split(",")}), default=list(range(1, 8)),
                    help="--teach: comma-separated joints (1-7) that float; the others stay held")
    ap.add_argument("--hands-off-nm", type=float, default=1.5,
                    help="--teach: float (again) only after every |external torque - tool| stays below this")
    ap.add_argument("--park-deg-s", type=float, default=0.5, help="--teach: park below this joint speed ...")
    ap.add_argument("--park-seconds", type=float, default=0.3, help="... held this long")
    ap.add_argument("--unpark-deg", type=float, default=0.25,
                    help="--teach: push a parked joint this far to float again (1000 Nm/rad: 4.4 Nm, 500: 2.2 Nm)")
    ap.add_argument("--max-vel-deg", type=float, default=TEACH_DEFAULTS["max_vel_deg"],
                    help="--teach: freeze above this joint speed [deg/s] (inf: never)")
    ap.add_argument("--max-flange-speed", type=float, default=TEACH_DEFAULTS["max_flange_speed"],
                    help="--teach: freeze above this flange speed [m/s] (inf: never)")
    ap.add_argument("--extra-mass", type=lambda s: s if s == "auto" else float(s),
                    help="board + plate held by the gripper [kg], centre of mass taken at the TCP, or auto: measured "
                         "from the external torque while the arm stands still, before it floats (default eye_to_hand --teach)")
    args = ap.parse_args()
    if args.tour and args.teach:
        raise SystemExit("--tour or --teach, not both")
    if args.teach and args.setup == "eye_to_hand" and args.extra_mass is None:
        args.extra_mass = "auto"
    if args.extra_mass == "auto" and not args.teach:
        raise SystemExit("--extra-mass auto only with --teach (--tour: give the weighed mass in kg)")
    if args.extra_mass == "auto" and args.no_payload:
        raise SystemExit("--extra-mass auto needs the tool payload (it measures what the tool's weight leaves)")
    if not set(args.float_joints) <= set(range(1, 8)):
        raise SystemExit("--float-joints must be in 1..7")
    model = args.camera_model or SETUPS[args.setup]
    mount_path = args.mount or (paths.data("tool", "board_mount_clip.json") if args.setup == "eye_to_hand" else None)
    mount = json.loads(mount_path.read_text()) if mount_path else None
    board = load_board(args.board)
    args.out = args.out.expanduser()
    args.out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, signal.default_int_handler)

    camera = Camera(args, model, args.out)  # before warm_core: the camera process must not start on CPU 2
    ready = camera.wait_ready()
    c = ready["color"]
    print(f"camera {ready['camera']['name']} {ready['camera']['serial']}: {c['width']}x{c['height']} fx {c['fx']:.1f} "
          f"{c['model']} {np.round(c['coeffs'], 4).tolist()}", flush=True)
    write_meta(args, args.out, model, ready, mount, board)
    if args.cpu >= 0:
        print(warm_core(args.cpu, args.timeout + 600), flush=True)

    log = JointLog()
    theta = None
    if (args.tour or args.teach) and not args.no_payload:
        record = json.loads(args.payload.read_text())
        theta = record["mass_kg"] * np.r_[1.0, record["com_flange_m"]]
    if (args.tour or args.teach) and args.extra_mass not in (None, "auto"):
        theta = (0.0 if theta is None else theta) + args.extra_mass * np.r_[1.0, WorkspaceGuard().tcp]
    if args.tour:
        spec = json.loads(args.tour.read_text())
        if spec.get("setup") not in (None, args.setup):
            raise SystemExit(f"{args.tour} is for {spec['setup']}")
        poses = [np.radians(p) for p in spec["poses_deg"]]
        floor_g, box_g = guards(mount, args.box)
        client = TourClient(args, poses, theta, floor_g, box_g, log)
        print(f"tour: {len(poses)} poses from {args.tour}; planning while monitoring, then hold enabling switch + Start",
              flush=True)
    elif args.teach:
        # the postponed x/y limits only with --box; floors as fri_teach (fingertips may touch the table)
        guard = WorkspaceGuard() if args.box else WorkspaceGuard(x=(-5.0, 5.0), y=(-5.0, 5.0), r_max=None)
        client = TeachRecordClient(args, guard, theta, log)
        mass = "none" if theta is None else f"{theta[0]:.3f} kg"
        if args.extra_mass == "auto":
            mass += " + the board's, measured once the arm stands still for 1 s (hands off; it floats only after)"
        print(f"teach mode: joints {args.float_joints} float on DrakeFRITorqueDriver (payload {mass}); hold enabling "
              f"switch + Start (T1) or press Start (AUT), guide the arm, let go: it parks and a sample is taken when still",
              flush=True)
    else:
        client = MonitorClient(log)
        print("monitor mode: jog to a pose and let go; a sample is taken when the arm is still", flush=True)
    capturer = Capturer(args, args.out, camera, log, client, tour=bool(args.tour))
    app = fri.ClientApplication(client)
    if not app.connect(args.port, None):
        raise SystemExit(f"could not open UDP port {args.port}")
    print(f"listening on UDP {args.port}; dataset {args.out} ({len(capturer.accepted())} samples so far)", flush=True)
    first = last_print = None
    try:
        while app.step():
            now = time.monotonic()
            first, last_print = first or now, last_print or now
            capturer.poll(now)
            state = client.robotState()
            if getattr(client, "refused", None):
                print(f"refused: {client.refused} (--teach needs DrakeFRITorqueDriver); disconnecting", flush=True)
                break
            if now - last_print >= 1.0:
                status = client.status() if args.tour else ("still" if capturer.last_still else "moving")
                if args.teach:
                    status += f" phase={client.phase} max|ext - tool|={np.abs(client.hands).max():.1f} Nm"
                print(f"{state.getSessionState().name:18s} samples={len(capturer.accepted())} {capturer.state:9s} {status}",
                      flush=True)
                last_print = now
            if state.getSessionState() == fri.ESessionState.IDLE or now - first > args.timeout:
                break
    except KeyboardInterrupt:
        pass
    finally:
        app.disconnect()
        camera.close()
        print(f"disconnected; {len(capturer.accepted())} accepted samples in {args.out}", flush=True)


if __name__ == "__main__":
    main()
