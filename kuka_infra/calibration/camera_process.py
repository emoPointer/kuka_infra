#!/usr/bin/env python3
"""Camera process of hand_eye_record: streams one RealSense camera and saves a frame on request.

Runs under the robot PC's system python3 (pyrealsense2, OpenCV 4.2), in its own process so
image work never touches the FRI client's GIL, and pinned away from CPUs 2/3 (the FRI core, rt_core).
The camera is found by product name (--model D405 / D455), never by serial: cameras get swapped;
exactly one camera of that model must be connected, D435s are never opened.

Protocol (JSON lines): stdout prints {"event": "ready", "camera_file": ...} once streaming, then one
{"event": "captured", ...} per request; stdin takes {"cmd": "capture", "index": k, "t_request": t}
(t: time.monotonic() of the requesting process, same clock) and {"cmd": "quit"}. A capture uses the
first frame that arrived at least --after s after t_request, saves images/<k>_color.png (lossless)
and images/<k>_depth.png (uint16, --depth) and reports the ChArUco detection and a quick board pose.
At start it writes camera_<model>.json: device, colour/depth intrinsics with distortion model and
coefficients, depth-to-colour extrinsics, depth scale, and librealsense's own deprojection of a
pixel grid (to check the distortion convention offline).
"""
import argparse
import json
import os
import select
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

from kuka_infra.calibration.hand_eye import charuco_detector, load_board, quick_board_pose  # noqa: E402

FRI_CPUS = {2, 3}


def intrinsics_record(profile):
    i = profile.as_video_stream_profile().get_intrinsics()
    return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx, "ppy": i.ppy,
            "model": str(i.model), "coeffs": list(i.coeffs)}


def deprojection_grid(profile, step=40):
    """librealsense's pixel -> normalised undistorted coordinates on a grid (incl. the borders)."""
    i = profile.as_video_stream_profile().get_intrinsics()
    us = np.unique(np.r_[np.arange(0, i.width, step), i.width - 1])
    vs = np.unique(np.r_[np.arange(0, i.height, step), i.height - 1])
    pixels, normalized = [], []
    for v in vs:
        for u in us:
            x, y, z = rs.rs2_deproject_pixel_to_point(i, [float(u), float(v)], 1.0)
            pixels.append([float(u), float(v)])
            normalized.append([x / z, y / z])
    return {"pixels": pixels, "normalized": normalized}


def find_camera(model):
    found = [d for d in rs.context().query_devices() if model in d.get_info(rs.camera_info.name)]
    if len(found) != 1:
        names = [d.get_info(rs.camera_info.name) for d in rs.context().query_devices()]
        raise SystemExit(f"expected exactly one {model}, found {len(found)} (connected: {names})")
    if "D435" in found[0].get_info(rs.camera_info.name):
        raise SystemExit("refusing to open a D435 (not a camera of this cell)")
    return found[0].get_info(rs.camera_info.serial_number)


def emit(record):
    sys.stdout.write(json.dumps(record) + "\n")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="D405 or D455")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--board", type=Path, default=None)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--depth", action="store_true", help="also save the depth frame")
    ap.add_argument("--after", type=float, default=0.1, help="use a frame arriving this long after the request [s]")
    ap.add_argument("--show", action="store_true", help="preview window with the detection (needs DISPLAY)")
    args = ap.parse_args()
    os.sched_setaffinity(0, set(range(os.cpu_count())) - FRI_CPUS)
    board = load_board(args.board)
    detect = charuco_detector(board)
    (args.out / "images").mkdir(parents=True, exist_ok=True)

    serial = find_camera(args.model)
    pipeline, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    if args.depth:
        cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    profile = pipeline.start(cfg)
    device = profile.get_device()
    color_profile = profile.get_stream(rs.stream.color)
    record = {"model": args.model, "name": device.get_info(rs.camera_info.name), "serial": serial,
              "firmware": device.get_info(rs.camera_info.firmware_version),
              "color": intrinsics_record(color_profile), "deprojection_grid": deprojection_grid(color_profile),
              "read_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if args.depth:
        depth_profile = profile.get_stream(rs.stream.depth)
        extr = depth_profile.get_extrinsics_to(color_profile)
        record.update(depth=intrinsics_record(depth_profile), depth_scale_m=device.first_depth_sensor().get_depth_scale(),
                      depth_to_color={"rotation_col_major": list(extr.rotation), "translation_m": list(extr.translation)})
    camera_file = args.out / f"camera_{args.model}.json"
    camera_file.write_text(json.dumps(record, indent=1) + "\n")
    intr = record["color"]
    emit({"event": "ready", "camera_file": camera_file.name, "camera": {k: record[k] for k in ("model", "name", "serial")},
          "color": intr})

    pending, buffered, stdin = [], b"", sys.stdin.fileno()
    last_show = 0.0
    while True:
        try:
            frames = pipeline.wait_for_frames(2000)
        except RuntimeError as exc:
            emit({"event": "error", "error": str(exc)})
            continue
        t_arrival = time.monotonic()
        color = frames.get_color_frame()
        while select.select([stdin], [], [], 0)[0]:  # raw reads: a buffered readline could hide a 2nd line
            chunk = os.read(stdin, 65536)
            if not chunk:
                return
            *lines, buffered = (buffered + chunk).split(b"\n")
            for line in lines:
                cmd = json.loads(line)
                if cmd.get("cmd") == "quit":
                    return
                pending.append(cmd)
        if pending and t_arrival >= pending[0]["t_request"] + args.after:
            cmd = pending.pop(0)
            k = int(cmd["index"])
            image = np.asanyarray(color.get_data()).copy()
            names = {"color": f"images/{k:03d}_color.png"}
            cv2.imwrite(str(args.out / names["color"]), image)
            if args.depth:
                names["depth"] = f"images/{k:03d}_depth.png"
                cv2.imwrite(str(args.out / names["depth"]), np.asanyarray(frames.get_depth_frame().get_data()))
            ids, corners = detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            reply = {"event": "captured", "index": k, "t_frame_arrival": t_arrival,
                     "rs_timestamp_ms": color.get_timestamp(), "rs_timestamp_domain": str(color.get_frame_timestamp_domain()),
                     "frame_number": color.get_frame_number(), "corners": int(len(ids)), "files": names}
            reply.update(quick_board_pose(ids, corners, board, intr))
            emit(reply)
        if args.show and t_arrival - last_show > 0.1:
            last_show = t_arrival
            image = np.asanyarray(color.get_data()).copy()
            ids, corners = detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            for u, v in corners:
                cv2.circle(image, (int(u), int(v)), 4, (0, 255, 0), -1)
            text = f"{args.model}: {len(ids)} / {len(board['corners'])} corners"
            for colour, width in (((0, 0, 0), 5), ((0, 255, 0), 2)):  # green on a black outline
                cv2.putText(image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, width, cv2.LINE_AA)
            cv2.imshow(f"hand-eye {args.model}", image)
            cv2.waitKey(1)


if __name__ == "__main__":
    main()
