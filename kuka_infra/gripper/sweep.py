#!/usr/bin/env python3
"""Step the Robotiq 2F-85 through several openings and log its position, for appearance captures.

Runs next to rs_capture and a fri_imp replay (its own process: fri_imp runs WITHOUT --gripper, so this script
owns the serial port). Every --hold seconds it commands the next level of a shuffled cycle through --levels
(counts 0 open .. 255 closed); the status is polled at ~20 Hz throughout and logged with time.monotonic(), the clock
of rs_capture's frames.csv t_mono and of the fri_imp log's t. The empty fingers only close in the air: keep hands
and objects out of the gripper. Stops after --duration s or Ctrl-C and opens the gripper.

    gripper_sweep --out outputs/capture/NAME/gripper.csv
writes OUT (t_mono,pos_request,pos,obj,current,flt), one row per poll.
"""
import argparse
import csv
import random
import time
from pathlib import Path

from kuka_infra.gripper.robotiq_2f import DEFAULT_PORT, Robotiq2F


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 40, 80, 120, 160, 200, 255])
    ap.add_argument("--hold", type=float, default=2.5, help="seconds per level, including the motion")
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--speed", type=int, default=200, help="0..255")
    ap.add_argument("--force", type=int, default=64, help="0..255")
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--yes", action="store_true", help="do not ask before moving the fingers")
    args = ap.parse_args()

    gripper = Robotiq2F(args.port)
    status = gripper.status()
    print("status:", status.describe())
    if not status.activated:
        raise SystemExit("gripper not activated: run robotiq_2f activate first")
    print("WARNING: THE FINGERS WILL OPEN AND CLOSE for %.0f s. Keep hands and objects out of the gripper." % args.duration)
    if not args.yes and input("type yes to continue: ").strip().lower() != "yes":
        raise SystemExit("cancelled")

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["t_mono", "pos_request", "pos", "obj", "current", "flt"])

        def poll(until, check=True):
            while time.monotonic() < until:
                s = gripper.status()
                log.writerow(["%.6f" % time.monotonic(), s.pos_request, s.pos, s.obj, s.current, s.flt])
                if check and s.flt:
                    raise RuntimeError("gripper fault: " + s.describe())
                time.sleep(0.04)

        t_end = time.monotonic() + args.duration
        steps, cycle = 0, []
        try:
            while time.monotonic() + args.hold <= t_end:
                if not cycle:
                    cycle = list(args.levels)
                    rng.shuffle(cycle)
                level = cycle.pop()
                gripper.command(act=1, gto=1, pos=level, speed=args.speed, force=args.force)
                steps += 1
                print("%6.1f s  level %3d" % (args.duration - (t_end - time.monotonic()), level), flush=True)
                poll(time.monotonic() + args.hold)
        except KeyboardInterrupt:
            print("stopped")
        finally:
            gripper.command(act=1, gto=1, pos=0, speed=args.speed, force=args.force)
            poll(time.monotonic() + 1.5, check=False)
    print("%d steps; gripper opened; log %s" % (steps, args.out))


if __name__ == "__main__":
    main()
