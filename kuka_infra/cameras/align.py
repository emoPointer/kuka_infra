#!/usr/bin/env python3
"""Live camera over a Gaussian-domain reference render, for placing the real table cloth (or props) where the
reconstruction has them.

The camera (found by model, not serial) streams colour at 1280x720 on the locked exposure,
gain and white balance of rs_fixed.json, undistorted to the sim's pinhole K (--k, data/calibration/rect_env_K.json;
the maps are rebuilt from the live stream intrinsics, as clab.robots.kuka.calibration.Rectifier does), and is shown
with the reference image (a render of the CLab Gaussian scene, same K and size).
Keys: 1..9 live weight 10..90 %, 0 live only, r reference only, e reference edges (red) on the live image,
d |live - reference|, s save the current live frame (rectified) beside the reference, q / Esc quit.

Run (system python3), from an ssh shell on the robot PC's screen :1:
DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority rs_align \\
    --ref REF.png --k kuka_infra/data/calibration/rect_env_K.json
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

from kuka_infra.calibration.hand_eye import distort_normalized
from kuka_infra.cameras.lock import FIXED, apply_fixed
from kuka_infra.cameras.view import find_cameras


def rectify_to(intr, K, width, height):
    """remap maps: live stream (intr) -> pinhole K at width x height (both 16:9 at the same size here)."""
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    xu = np.c_[((u - K[0][2]) / K[0][0]).ravel(), ((v - K[1][2]) / K[1][1]).ravel()]
    xd = distort_normalized(xu, intr["coeffs"], intr["model"])
    return ((xd[:, 0] * intr["fx"] + intr["ppx"]).reshape(height, width).astype(np.float32),
            (xd[:, 1] * intr["fy"] + intr["ppy"]).reshape(height, width).astype(np.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--k", type=Path, required=True, help="JSON with the sim's pinhole K, width, height")
    ap.add_argument("--model", default="D455")
    args = ap.parse_args()
    ref = cv2.imread(str(args.ref))
    target = json.loads(args.k.read_text())
    width, height = target["width"], target["height"]
    if ref is None or ref.shape[:2] != (height, width):
        raise SystemExit("reference must be a %dx%d image: %s" % (width, height, args.ref))
    serial = find_cameras([args.model])[args.model]
    pipeline, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)
    profile = pipeline.start(cfg)
    sensor = rs.sensor.from_frame(pipeline.wait_for_frames(5000).get_color_frame())
    apply_fixed(sensor, json.loads(FIXED.read_text())[args.model])
    i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    intr = {"fx": i.fx, "fy": i.fy, "ppx": i.ppx, "ppy": i.ppy, "coeffs": list(i.coeffs), "model": str(i.model)}
    maps = rectify_to(intr, target["K"], width, height)
    print("%s locked; live fx %.2f -> sim fx %.2f; keys: 1-9 blend, 0 live, r ref, e edges, d diff, s save, q quit"
          % (args.model, i.fx, target["K"][0][0]), flush=True)
    edges = cv2.dilate(cv2.Canny(cv2.GaussianBlur(ref, (5, 5), 0), 30, 90), np.ones((2, 2), np.uint8)) > 0
    mode, weight = "blend", 0.5
    name = "align %s (rectified) vs %s" % (args.model, args.ref.name)
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, width, height)
    try:
        while True:
            live = np.asanyarray(pipeline.wait_for_frames(2000).get_color_frame().get_data())
            live = cv2.remap(live, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if mode == "blend":
                view = cv2.addWeighted(live, weight, ref, 1.0 - weight, 0.0)
                label = "live %d %% / reference %d %%" % (100 * weight, 100 - 100 * weight)
            elif mode == "edges":
                view = live.copy()
                view[edges] = (0, 0, 255)
                label = "live + reference edges"
            elif mode == "diff":
                view = cv2.absdiff(live, ref)
                label = "|live - reference|"
            else:
                view = ref.copy()
                label = "reference"
            cv2.putText(view, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(name, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("1") <= key <= ord("9"):
                mode, weight = "blend", (key - ord("0")) / 10.0
            elif key == ord("0"):
                mode, weight = "blend", 1.0
            elif key == ord("r"):
                mode = "ref"
            elif key == ord("e"):
                mode = "edges"
            elif key == ord("d"):
                mode = "diff"
            elif key == ord("s"):
                path = args.ref.with_name("live_%s_%s.png" % (args.model, time.strftime("%H%M%S")))
                cv2.imwrite(str(path), live)
                print("saved", path, flush=True)
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
