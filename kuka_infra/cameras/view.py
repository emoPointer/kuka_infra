#!/usr/bin/env python3
"""Live colour + depth view of the KUKA cell RealSense cameras: local windows, or a browser with --web.

Opens only the cameras of the models named by --model (default D405 wrist camera and D455
environment camera), found by product name, not serial: cameras get swapped. Exactly one
camera per model must be connected; other models stay untouched. For each camera: colour and depth
at --width x --height @ --fps, depth aligned to colour for display, shown side by side with
the depth colourised over its useful range. The colour sensor runs on the locked exposure, gain
and white balance of rs_fixed.json (--auto: auto instead). --rectify shows colour and depth undistorted to the
same K (calibration.hand_eye.rectify_maps, the pinhole camera CLab renders). At start the factory intrinsics of every stream
(and the depth-to-colour extrinsics) are printed and written to
$KUKA_OUT/cameras/rs_intrinsics_<model>_<serial>_<w>x<h>.json (serial recorded for traceability only).
Default: one OpenCV window per camera on the local display (q or Esc in a window quits).
--web: MJPEG over HTTP instead, page http://<robot PC>:<port>/, stream /stream/<serial>,
single frame /snapshot/<serial>.jpg (slower: every frame is JPEG-encoded and sent).

Run (system python3 with pyrealsense2), from an ssh shell on the robot PC's screen :1:
DISPLAY=:1 XAUTHORITY=/run/user/$(id -u)/gdm/Xauthority rs_view
"""
import argparse
import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pyrealsense2 as rs

from kuka_infra import paths

CAMERAS = {"D405": ("D405 wrist", (0.07, 0.5)), "D455": ("D455 environment", (0.3, 3.0))}  # model: label, depth colours [m]


def intrinsics_record(profile):
    i = profile.as_video_stream_profile().get_intrinsics()
    return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx, "ppy": i.ppy,
            "model": str(i.model), "coeffs": list(i.coeffs)}


class Camera(threading.Thread):
    def __init__(self, model, serial, args):
        super().__init__(daemon=True)
        self.serial, self.args = serial, args
        self.label, self.depth_range = CAMERAS.get(model, (model, (0.1, 3.0)))
        self.image = self.jpeg = self.error = None
        self.fps = 0.0
        self.cond = threading.Condition()
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
        profile = self.pipeline.start(cfg)
        if not args.auto:
            from kuka_infra.cameras.lock import FIXED, apply_fixed  # rs_lock imports this module
            sensor = rs.sensor.from_frame(self.pipeline.wait_for_frames(5000).get_color_frame())
            apply_fixed(sensor, json.loads(FIXED.read_text())[model])
            print(f"{self.label} locked: exposure {sensor.get_option(rs.option.exposure):g}, "
                  f"gain {sensor.get_option(rs.option.gain):g}, "
                  f"white balance {sensor.get_option(rs.option.white_balance):g} K, "
                  f"auto exposure {sensor.get_option(rs.option.enable_auto_exposure):g}, "
                  f"auto white balance {sensor.get_option(rs.option.enable_auto_white_balance):g}", flush=True)
        device = profile.get_device()
        self.depth_scale = device.first_depth_sensor().get_depth_scale()
        color, depth = profile.get_stream(rs.stream.color), profile.get_stream(rs.stream.depth)
        extr = depth.get_extrinsics_to(color)
        record = {"camera": device.get_info(rs.camera_info.name), "serial": serial,
                  "firmware": device.get_info(rs.camera_info.firmware_version),
                  "color": intrinsics_record(color), "depth": intrinsics_record(depth),
                  "depth_to_color": {"rotation_col_major": list(extr.rotation), "translation_m": list(extr.translation)},
                  "depth_scale_m": self.depth_scale, "read_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        path = paths.out_dir("cameras") / f"rs_intrinsics_{model}_{serial}_{args.width}x{args.height}.json"
        path.write_text(json.dumps(record, indent=2) + "\n")
        c, d = record["color"], record["depth"]
        print(f"{self.label} {serial} fw {record['firmware']}: color fx {c['fx']:.2f} fy {c['fy']:.2f} "
              f"cx {c['ppx']:.2f} cy {c['ppy']:.2f} {c['model']} coeffs {np.round(c['coeffs'], 4).tolist()}; "
              f"depth fx {d['fx']:.2f} cx {d['ppx']:.2f}; depth->color t {np.round(extr.translation, 4).tolist()} m "
              f"-> {path}", flush=True)
        self.align = rs.align(rs.stream.color)
        self.maps = None
        if args.rectify:
            from kuka_infra.calibration.hand_eye import rectify_maps
            self.maps = rectify_maps(record["color"])

    def run(self):
        lo, hi = self.depth_range
        t_prev, n = time.monotonic(), 0
        while True:
            try:
                frames = self.align.process(self.pipeline.wait_for_frames(2000))
            except RuntimeError as exc:
                self.error = str(exc)
                continue
            color = np.asanyarray(frames.get_color_frame().get_data())
            depth_m = np.asanyarray(frames.get_depth_frame().get_data()) * self.depth_scale
            if self.maps is not None:
                color = cv2.remap(color, *self.maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                depth_m = cv2.remap(depth_m, *self.maps, cv2.INTER_NEAREST)
            scaled = np.clip((depth_m - lo) / (hi - lo), 0, 1)
            vis = cv2.applyColorMap((255 * (1 - scaled)).astype(np.uint8), cv2.COLORMAP_JET)
            vis[depth_m == 0] = 0
            h, w = depth_m.shape
            centre = depth_m[h // 2 - 2:h // 2 + 3, w // 2 - 2:w // 2 + 3]
            centre = centre[centre > 0]
            n += 1
            now = time.monotonic()
            if now - t_prev >= 1.0:
                self.fps, t_prev, n = n / (now - t_prev), now, 0
            image = np.hstack([color, vis])
            text = (f"{self.label} {self.serial}{'  rectified' if self.maps is not None else ''}  {self.fps:4.1f} fps  centre depth "
                    + (f"{np.median(centre) * 1000:.0f} mm" if centre.size else "--")
                    + f"  (depth colours {lo:g}-{hi:g} m)")
            cv2.putText(image, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            for img_x in (w // 2, w + w // 2):
                cv2.drawMarker(image, (img_x, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
            jpeg = None
            if self.args.web:
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                jpeg = encoded.tobytes() if ok else None
            with self.cond:
                self.image, self.jpeg, self.error = image, jpeg, None
                self.cond.notify_all()


def make_handler(cameras):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                imgs = "".join(f'<h3>{c.label} {s}</h3><img src="/stream/{s}" style="max-width:100%">'
                               for s, c in cameras.items())
                body = f"<html><head><title>KUKA cell cameras</title></head><body style='background:#222;color:#eee;font-family:sans-serif'>{imgs}</body></html>"
                self._send(200, "text/html; charset=utf-8", body.encode())
            elif self.path.startswith("/snapshot/"):
                cam = cameras.get(self.path[len("/snapshot/"):].replace(".jpg", ""))
                if cam is None or cam.jpeg is None:
                    return self._send(404, "text/plain", b"no frame")
                self._send(200, "image/jpeg", cam.jpeg)
            elif self.path.startswith("/stream/"):
                cam = cameras.get(self.path[len("/stream/"):])
                if cam is None:
                    return self._send(404, "text/plain", b"unknown camera")
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with cam.cond:
                            cam.cond.wait(2.0)
                            jpeg = cam.jpeg
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self._send(404, "text/plain", b"not found")

        def _send(self, code, kind, body):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def find_cameras(models):
    """{model: serial} for the connected cameras whose product name ends with each model."""
    found = {model: [] for model in models}
    for device in rs.context().query_devices():
        name = device.get_info(rs.camera_info.name)
        for model in models:
            if name.endswith(model):
                found[model].append(device.get_info(rs.camera_info.serial_number))
    for model, serials in found.items():
        if len(serials) != 1:
            raise SystemExit(f"need exactly one {model}, found {serials or 'none'}")
    return {model: serials[0] for model, serials in found.items()}


def show_windows(cameras):
    names = {serial: f"{cam.label} {serial}" for serial, cam in cameras.items()}
    for i, (serial, name) in enumerate(names.items()):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, 2 * cameras[serial].args.width, cameras[serial].args.height)  # the first one opens at 320x240
        cv2.moveWindow(name, 0, 30 + 530 * i)  # stacked: two 480-px rows fit a 1080-px screen
    print("windows open; q or Esc in a window quits", flush=True)
    shown = set()  # windows seen visible: some OpenCV GTK builds report -1 for unsupported properties
    while True:
        for serial, cam in cameras.items():
            if cam.image is not None:
                cv2.imshow(names[serial], cam.image)
        if cv2.waitKey(15) & 0xFF in (ord("q"), 27):
            break
        visible = {name: cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1 for name in names.values()}
        if any(name in shown and not v for name, v in visible.items()):
            break  # a window was closed
        shown.update(name for name, v in visible.items() if v)
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", help="camera model, e.g. D405 (repeat); default: D405 and D455")
    ap.add_argument("--width", type=int, default=848)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--auto", action="store_true", help="auto exposure and white balance instead of rs_fixed.json")
    ap.add_argument("--rectify", action="store_true", help="undistort colour and depth to the pinhole camera")
    ap.add_argument("--web", action="store_true", help="serve MJPEG over HTTP instead of local windows")
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()
    signal.signal(signal.SIGINT, signal.default_int_handler)
    cameras = {}
    try:
        for model, serial in find_cameras(args.model or list(CAMERAS)).items():
            cameras[serial] = Camera(model, serial, args)
        for cam in cameras.values():
            cam.start()
        if args.web:
            server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(cameras))
            server.daemon_threads = True
            print(f"serving http://0.0.0.0:{args.port}/", flush=True)
            server.serve_forever()
        else:
            show_windows(cameras)
    except KeyboardInterrupt:
        pass
    finally:
        for cam in cameras.values():
            cam.pipeline.stop()
        print("cameras stopped", flush=True)


if __name__ == "__main__":
    main()
