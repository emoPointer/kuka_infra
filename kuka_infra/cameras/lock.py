#!/usr/bin/env python3
"""Fix the exposure, gain and white balance of the KUKA cell RealSense cameras and store them in rs_fixed.json.

For each camera (by model, cameras.view.find_cameras; other models stay closed): let auto exposure settle on the current
scene for the record, then switch it off at --exposure-ms (a multiple of 10 ms does not beat with 50 Hz lighting).
A neutral surface (--neutral, a white sheet) sets the rest: the white balance that makes its channels equal, then the
gain that brings it to --white. Auto white balance cannot be the reference, the blue cloth fills the view and pulls
it to yellow.
apply_fixed() sets the stored values on a running sensor. RealSense options do not survive a power cycle, so every
program that wants the locked look applies them after pipeline.start().

Run (system python3):  rs_lock
"""
import argparse
import json
import time

import numpy as np
import pyrealsense2 as rs

from kuka_infra import paths
from kuka_infra.cameras.view import find_cameras

FIXED = paths.data("cameras", "rs_fixed.json")
EXPOSURE_UNIT_US = {"D405": 1.0, "D455": 100.0}  # option units of the colour sensor's exposure


def mean_rgb(pipeline, frames=8, settle=10, roi=None):
    for _ in range(settle):
        pipeline.wait_for_frames()
    values = []
    for _ in range(frames):
        image = np.asanyarray(pipeline.wait_for_frames().get_color_frame().get_data())
        if roi is not None:
            image = image[roi[1]:roi[3], roi[0]:roi[2]]
        values.append(image.reshape(-1, 3).mean(0))
    return np.mean(values, axis=0)  # B, G, R


def colour_sensor(pipeline):
    return rs.sensor.from_frame(pipeline.wait_for_frames().get_color_frame())


def option_range(sensor, option):
    r = sensor.get_option_range(option)
    return {"min": r.min, "max": r.max, "step": r.step, "default": r.default}


def apply_fixed(sensor, record):
    """Manual exposure, gain and white balance from a rs_fixed.json camera record."""
    sensor.set_option(rs.option.enable_auto_exposure, 0)
    sensor.set_option(rs.option.enable_auto_white_balance, 0)
    sensor.set_option(rs.option.exposure, record["exposure"])
    sensor.set_option(rs.option.gain, record["gain"])
    sensor.set_option(rs.option.white_balance, record["white_balance"])


def lock(model, serial, roi, args):
    """roi: x0, y0, x1, y1 of a neutral surface in the colour image."""
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    pipeline.start(cfg)
    try:
        sensor = colour_sensor(pipeline)
        sensor.set_option(rs.option.enable_auto_exposure, 1)
        sensor.set_option(rs.option.enable_auto_white_balance, 1)
        reference = mean_rgb(pipeline, frames=16, settle=int(args.settle * args.fps))
        ranges = {name: option_range(sensor, option) for name, option in
                  (("exposure", rs.option.exposure), ("gain", rs.option.gain),
                   ("white_balance", rs.option.white_balance))}
        print(f"{model} {serial}: auto mean BGR {np.round(reference, 1).tolist()}, ranges {ranges}", flush=True)
        sensor.set_option(rs.option.enable_auto_exposure, 0)
        sensor.set_option(rs.option.enable_auto_white_balance, 0)
        exposure = args.exposure_ms * 1000 / EXPOSURE_UNIT_US[model]
        if not ranges["exposure"]["min"] <= exposure <= ranges["exposure"]["max"]:
            raise SystemExit(f"{model}: exposure {exposure} outside {ranges['exposure']}")
        sensor.set_option(rs.option.exposure, exposure)

        def fit_gain():
            """Gain that brings the neutral surface's brightest channel to --white (it grows with gain)."""
            low, high = ranges["gain"]["min"], ranges["gain"]["max"]
            step = max(ranges["gain"]["step"], 1)
            while high - low > step:
                mid = low + round((high - low) / 2 / step) * step
                sensor.set_option(rs.option.gain, mid)
                if mean_rgb(pipeline, roi=roi).max() < args.white:
                    low = mid
                else:
                    high = mid
            sensor.set_option(rs.option.gain, low)
            return low

        fit_gain()  # the white balance search needs unclipped channels
        best = None
        wb = ranges["white_balance"]
        for kelvin in np.arange(wb["min"], wb["max"] + 1, max(wb["step"], 100)):
            sensor.set_option(rs.option.white_balance, float(kelvin))
            bgr = mean_rgb(pipeline, roi=roi)
            error = abs(np.log(bgr[0] / bgr[1])) + abs(np.log(bgr[2] / bgr[1]))
            if best is None or error < best[0]:
                best = (error, float(kelvin))
        sensor.set_option(rs.option.white_balance, best[1])
        gain = fit_gain()
        fixed = mean_rgb(pipeline, frames=16)
        neutral = mean_rgb(pipeline, frames=16, settle=0, roi=roi)
        for _ in range(10):
            pipeline.wait_for_frames()
        luma = [np.asanyarray(pipeline.wait_for_frames().get_color_frame().get_data()).mean() for _ in range(60)]
    finally:
        pipeline.stop()
    record = {"model": model, "serial_at_lock": serial, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "exposure": exposure, "exposure_ms": args.exposure_ms, "gain": float(gain),
              "white_balance": best[1], "auto_mean_bgr": reference.tolist(), "fixed_mean_bgr": fixed.tolist(),
              "neutral_roi": list(roi), "neutral_mean_bgr": neutral.tolist(),
              "temporal_luma_std": float(np.std(luma)), "ranges": ranges}
    print(f"{model}: exposure {exposure:g} ({args.exposure_ms} ms), gain {gain:g}, white balance {best[1]:g} K; "
          f"neutral BGR {np.round(neutral, 1).tolist()}, mean BGR {np.round(fixed, 1).tolist()} "
          f"(auto {np.round(reference, 1).tolist()}), "
          f"frame-to-frame luma std {np.std(luma):.2f}", flush=True)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--neutral", nargs=5, action="append", required=True, metavar=("MODEL", "X0", "Y0", "X1", "Y1"),
                    help="a neutral surface in the camera's colour image (repeat per camera)")
    ap.add_argument("--exposure-ms", type=float, default=10.0)
    ap.add_argument("--white", type=float, default=235.0, help="highest mean channel of the neutral surface")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--settle", type=float, default=4.0)
    args = ap.parse_args()
    rois = {model: tuple(int(v) for v in roi) for model, *roi in args.neutral}
    cameras = find_cameras(list(rois))
    records = {model: lock(model, serial, rois[model], args) for model, serial in cameras.items()}
    stored = json.loads(FIXED.read_text()) if FIXED.exists() else {}
    stored.update(records)
    FIXED.write_text(json.dumps(stored, indent=2) + "\n")
    print(f"saved {FIXED}")


if __name__ == "__main__":
    main()
