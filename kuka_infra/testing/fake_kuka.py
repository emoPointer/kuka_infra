#!/usr/bin/env python3
"""Stand-in for fri_imp --gripper, to try deploy/robot.py / deploy_policy without the robot (numpy only).

fri_imp's own ImpClient runs in real time (200 Hz) on testing/mock_robot.py's PositionPlant (the arm follows the
commanded joints with a 5 ms lag; external torque = the tool's weight, so hands are off), with the real UDP
targets in (fri/targets.py) and state out (fri/state.py) on the configured ports, and a simulated 2F-85 (position count
COUNT_OPEN .. COUNT_CLOSED at the requested speed; --object-at stops a close there, as on an object). It starts
at the sim's home joints and goes wait -> hold -> handover -> run like the cabinet with Start held.

    fake_kuka [--seconds 600] [--object-at 150]
    deploy_policy --policy pi05 --task square --no-cameras ...     # in another terminal, with a policy server
Never run it next to the real fri_imp: both bind the target port.
"""
import argparse
import json
import time
import types
from pathlib import Path

import numpy as np

from kuka_infra.testing import mock_robot as mock  # installs the fake pyfri if the real one is missing
from kuka_infra.fri import config, impedance
from kuka_infra.fri.state import StatePublisher
from kuka_infra.fri.targets import TargetReceiver
from kuka_infra.deploy.robot import HOME_DEG
from kuka_infra.gripper.robotiq_2f import COUNT_CLOSED, COUNT_OPEN, Status


class FakeGripper:
    """GripperProcess's interface: move() / status(); the count moves at the requested speed (255: ~0.6 s full
    stroke, 128: ~1 s, as the 2F-85's 20..150 mm/s)."""

    def __init__(self, object_at=None):
        self.object_at = object_at
        self.pos, self.request, self.speed = float(COUNT_OPEN), 0, 128
        self.t = time.monotonic()

    def _advance(self):
        now = time.monotonic()
        rate = (COUNT_CLOSED - COUNT_OPEN) * (20 + 130 * self.speed / 255) / 85.0  # counts/s
        goal = float(min(max(self.request, COUNT_OPEN), COUNT_CLOSED))
        if self.object_at is not None and self.request > self.pos:
            goal = min(goal, self.object_at)
        step = rate * (now - self.t)
        self.pos = goal if abs(goal - self.pos) <= step else self.pos + np.sign(goal - self.pos) * step
        self.t = now
        return goal

    def move(self, pos, speed=128, force=64):
        self._advance()
        self.request, self.speed = int(pos), int(speed)

    def status(self):
        goal = self._advance()
        if self.pos != goal:
            obj = 0
        elif self.object_at is not None and goal == self.object_at and self.request > self.object_at:
            obj = 2
        else:
            obj = 3
        return 0.01, True, 0, Status(1, 1, 3, obj, 0, 0, self.request, int(round(self.pos)), 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--object-at", type=int, help="a close stops at this count (object in the fingers)")
    args = ap.parse_args()
    cfg = config.load()
    model, _ = impedance.load_model(cfg)
    payload = json.loads(Path(cfg["payload"]).read_text())
    theta = payload["mass_kg"] * np.r_[1.0, payload["com_flange_m"]]
    targets = TargetReceiver(cfg["target_host"], cfg["target_port"])
    states = StatePublisher(cfg["state_host"], cfg["state_port"])
    client = impedance.ImpClient(cfg, model, theta, targets, types.SimpleNamespace(hold_seconds=1.0, hands_off_nm=1.5),
                                 FakeGripper(args.object_at), None, states)
    fri = mock.fri
    state = mock.FakeState(np.radians(HOME_DEG), mode=fri.EClientCommandMode.TORQUE,
                           control=fri.EControlMode.JOINT_IMP_CONTROL_MODE)
    command = mock.attach(client, state)
    plant = mock.PositionPlant(theta=theta, lag=state.dt)
    print("fake fri_imp: targets UDP %d, state UDP %d, %.0f s" % (cfg["target_port"], cfg["state_port"], args.seconds),
          flush=True)
    t_next = t0 = last_print = time.monotonic()
    try:
        while time.monotonic() - t0 < args.seconds:
            elapsed = time.monotonic() - t0
            if elapsed < 0.5:
                client.monitor()
            elif state.session != fri.ESessionState.COMMANDING_ACTIVE:
                client.onStateChange(fri.ESessionState.MONITORING_READY, fri.ESessionState.COMMANDING_WAIT)
                state.session = fri.ESessionState.COMMANDING_WAIT
                client.waitForCommand()
                client.onStateChange(fri.ESessionState.COMMANDING_WAIT, fri.ESessionState.COMMANDING_ACTIVE)
                state.session = fri.ESessionState.COMMANDING_ACTIVE
            else:
                client.command()
            plant.step(state, command, state.dt)
            now = time.monotonic()
            if now - last_print >= 2.0:
                print(client.status(), flush=True)
                last_print = now
            t_next += state.dt
            time.sleep(max(0.0, t_next - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        targets.close()
        states.close()


if __name__ == "__main__":
    main()
