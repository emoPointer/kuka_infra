#!/usr/bin/env python3
"""Read-only colour + depth snapshot of the KUKA cell RealSense cameras, for colour calibration of the Gaussian domain.

Opens the cameras by model (cameras.view.find_cameras: D405 wrist, D455 environment; other models stay closed), applies
the locked exposure, gain and white balance of rs_fixed.json (--auto: auto exposure instead), lets the image settle,
averages --frames colour frames and takes the median aligned depth. Writes to --out:
<model>_color.png, <model>_depth.npy (metres, aligned to colour) and meta.json (time, serial, intrinsics, the
settings used and the auto exposure / white balance state).

Run (system python3):  rs_snapshot --out outputs/color_cal/NAME
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

from kuka_infra.cameras.lock import FIXED, apply_fixed
from kuka_infra.cameras.view import find_cameras, intrinsics_record

METADATA = {"exposure_us": rs.frame_metadata_value.actual_exposure, "gain": rs.frame_metadata_value.gain_level,
            "white_balance_k": rs.frame_metadata_value.white_balance}
OPTIONS = {"auto_exposure": rs.option.enable_auto_exposure, "auto_white_balance": rs.option.enable_auto_white_balance}


def snapshot(model, serial, args):
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    profile = pipeline.start(cfg)
    try:
        device = profile.get_device()
        align = rs.align(rs.stream.color)
        fixed = None if args.auto else json.loads(FIXED.read_text())[model]
        if fixed:
            apply_fixed(rs.sensor.from_frame(pipeline.wait_for_frames().get_color_frame()), fixed)
        for _ in range(int(args.settle * args.fps)):
            pipeline.wait_for_frames()
        colors, depths, color = [], [], None
        for _ in range(args.frames):
            frames = align.process(pipeline.wait_for_frames())
            color = frames.get_color_frame()
            colors.append(np.asanyarray(color.get_data()).astype(np.float32))
            depths.append(np.asanyarray(frames.get_depth_frame().get_data()).copy())
        record = {"model": model, "serial": serial, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "frames": args.frames, "color": intrinsics_record(profile.get_stream(rs.stream.color)),
                  "settings": None if fixed is None else {k: fixed[k] for k in ("exposure", "gain", "white_balance")}}
        for key, field in METADATA.items():
            if color.supports_frame_metadata(field):
                record[key] = color.get_frame_metadata(field)
        sensor = rs.sensor.from_frame(color)
        for key, option in OPTIONS.items():
            if sensor.supports(option):
                record[key] = bool(sensor.get_option(option))
        scale = device.first_depth_sensor().get_depth_scale()
    finally:
        pipeline.stop()
    image = np.clip(np.mean(colors, axis=0).round(), 0, 255).astype(np.uint8)
    cv2.imwrite(str(args.out / f"{model}_color.png"), image)
    np.save(args.out / f"{model}_depth.npy", (np.median(depths, axis=0) * scale).astype(np.float32))
    print(f"{model} {serial}: mean BGR {np.round(image.mean((0, 1)), 1).tolist()}, "
          + ", ".join(f"{k} {record[k]}" for k in (*METADATA, *OPTIONS) if k in record), flush=True)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", action="append", help="camera model (repeat); default: D405 and D455")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--settle", type=float, default=4.0, help="seconds of auto exposure settling")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--auto", action="store_true", help="keep auto exposure and white balance")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cameras = find_cameras(args.model or ["D405", "D455"])
    records = [snapshot(model, serial, args) for model, serial in cameras.items()]
    (args.out / "meta.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
