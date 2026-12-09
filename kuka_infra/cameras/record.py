#!/usr/bin/env python3
"""Record the KUKA cell's wrist D405 and environment D455 colour streams for appearance fitting, until Ctrl-C.

Both cameras are found by model, not serial (other models stay untouched), stream colour at 1280x720 @ 30 fps on
the locked exposure, gain and white balance of rs_fixed.json, and every --every-th frame is saved as JPEG
(unrectified: rectify later with clab.robots.kuka.calibration.Rectifier and the stream intrinsics in meta.json).
frames.csv has per saved frame the host time.monotonic() at arrival, the same clock fri_imp logs as column
t, so the robot's joints come from the client's log of the same run (both run on the robot PC).

    rs_capture --out outputs/capture/NAME
writes OUT/D405/*.jpg, OUT/D455/*.jpg, OUT/frames.csv (camera,index,t_mono,t_hw_ms,frame_number,file),
OUT/meta.json (stream intrinsics, locked values, start/stop time).
"""
import argparse
import json
import signal
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

from kuka_infra.cameras.lock import FIXED, apply_fixed
from kuka_infra.cameras.view import find_cameras, intrinsics_record

MODELS = ("D405", "D455")


class Recorder(threading.Thread):
    def __init__(self, model, serial, args, stop):
        super().__init__(daemon=True)
        self.model, self.args, self.stop = model, args, stop
        self.rows, self.error, self.received = [], None, 0
        self.folder = args.out / model
        self.folder.mkdir(parents=True, exist_ok=True)
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, 30)
        profile = self.pipeline.start(cfg)
        sensor = rs.sensor.from_frame(self.pipeline.wait_for_frames(5000).get_color_frame())
        self.locked = json.loads(FIXED.read_text())[model]
        apply_fixed(sensor, self.locked)
        self.intrinsics = intrinsics_record(profile.get_stream(rs.stream.color))
        print("%s locked: exposure %g gain %g white balance %g K; fx %.2f" % (
            model, sensor.get_option(rs.option.exposure), sensor.get_option(rs.option.gain),
            sensor.get_option(rs.option.white_balance), self.intrinsics["fx"]), flush=True)

    def run(self):
        n = 0
        while not self.stop.is_set():
            try:
                frame = self.pipeline.wait_for_frames(2000).get_color_frame()
            except RuntimeError as exc:
                self.error = str(exc)
                continue
            t = time.monotonic()
            self.received += 1
            if self.received % self.args.every:
                continue
            name = "%06d.jpg" % n
            image = np.asanyarray(frame.get_data())
            cv2.imwrite(str(self.folder / name), image, [cv2.IMWRITE_JPEG_QUALITY, self.args.quality])
            self.rows.append((self.model, n, t, frame.get_timestamp(), frame.get_frame_number(),
                              self.model + "/" + name))
            n += 1
        self.pipeline.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=3, help="save every n-th frame (3: 10 Hz)")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit("%s is not empty" % args.out)
    stop = threading.Event()
    serials = find_cameras(list(MODELS))
    recorders = [Recorder(m, serials[m], args, stop) for m in MODELS]
    start = time.monotonic()
    for r in recorders:
        r.start()
    signal.signal(signal.SIGINT, lambda *a: stop.set())
    print("recording to %s; Ctrl-C stops" % args.out, flush=True)
    while not stop.is_set():
        time.sleep(2.0)
        print("  %.0f s: " % (time.monotonic() - start) + ", ".join(
            "%s %d saved%s" % (r.model, len(r.rows), " ERROR " + r.error if r.error else "") for r in recorders),
            flush=True)
    for r in recorders:
        r.join(5.0)
    rows = sorted((row for r in recorders for row in r.rows), key=lambda row: row[2])
    with open(str(args.out / "frames.csv"), "w") as f:
        f.write("camera,index,t_mono,t_hw_ms,frame_number,file\n")
        for row in rows:
            f.write("%s,%d,%.6f,%.3f,%d,%s\n" % row)
    meta = {"start_mono": start, "stop_mono": time.monotonic(), "every": args.every, "quality": args.quality,
            "cameras": {r.model: {"intrinsics": r.intrinsics, "locked": r.locked, "saved": len(r.rows),
                                  "received": r.received} for r in recorders},
            "clock": "time.monotonic() on the robot PC, as fri_imp's log column t"}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("saved %d frames; %s" % (len(rows), args.out / "frames.csv"), flush=True)


if __name__ == "__main__":
    main()
