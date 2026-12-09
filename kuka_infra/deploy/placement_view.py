#!/usr/bin/env python3
"""Live D455 view with a task's placement regions, for setting the scene on the real table (system python3).

The regions are those of the sim's resets (CLab scripts/kuka_task_regions.py -> placement_layouts.json, drawn by
placement_overlay.py; both come from CLab, test_robot_client.py compares the layouts with CLAB_ROOT set): object-centre areas, yaw fans,
legend. They go onto a separate 1280x720 rectification of the newest raw D455 frame; the policy's 320x180 frames
(Cameras.read()) are never drawn on. The overlay is rendered once per setting onto black and onto white, which gives
its colour and transparency, so each displayed frame costs one blend. The policy's two input frames show as insets.

    placement_view --task square              # window on the robot PC's screen (DISPLAY, else :1)
    placement_view --task square --view web   # http://<robot PC>:8091/ (e.g. on a phone at the table)
Window keys: o regions on/off, l legend on/off, c next case (mirrored layouts, if any), p insets on/off,
q quits (only the standalone view). deploy_policy shows the same view (--view) with its status line.
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, ImageDraw

from kuka_infra import paths
from kuka_infra.deploy.placement_overlay import Projector, font, render
from kuka_infra.cameras.stream import Rectifier, load_calibration, scaled_intrinsic

LAYOUTS = paths.data("deploy", "placement_layouts.json")
INSET = 0.75  # scale of the policy-input insets (320x180 -> 240x135)


def tasks(path=LAYOUTS):
    return sorted(json.loads(Path(path).read_text())["tasks"])


class PlacementView:
    """Composes display frames: the rectified D455 view, the task's regions, the policy's inputs, a status line."""

    def __init__(self, cams, task, size=(1280, 720), layouts=LAYOUTS):
        layout = json.loads(Path(layouts).read_text())
        if task not in layout["tasks"]:
            raise ValueError("no placement layout for %r (have: %s)" % (task, ", ".join(sorted(layout["tasks"]))))
        self.cams, self.task, self.size, self.layout = cams, task, size, layout
        self.env = cams.cameras["env"]
        self.env.keep_raw = True
        calib = load_calibration("env")
        self.rectify = Rectifier(calib["intrinsics"], self.env.stream, *size)
        self.projector = Projector(scaled_intrinsic(calib["intrinsics"], *size), calib["parent_from_optical"],
                                   layout["table_z"])
        self.cases = len(layout["tasks"][task])
        self.case, self.regions, self.legend, self.insets = 0, True, True, True
        self.status = ""
        self._layers = {}

    def layer(self, case, legend):
        """(colour premultiplied by alpha, 1 - alpha) of the overlay, float32 HxWx3; cached."""
        key = (case, legend)
        if key not in self._layers:
            w, h = self.size
            spec = self.layout["tasks"][self.task][case]
            black = render(np.zeros((h, w, 3), np.uint8), self.layout, spec, self.projector, legend).astype(np.float32)
            white = render(np.full((h, w, 3), 255, np.uint8), self.layout, spec, self.projector, legend)
            self._layers[key] = (black, (white.astype(np.float32) - black) / 255.0)
        return self._layers[key]

    def frame(self, case=None, regions=None, legend=None, insets=None):
        """One BGR display frame (arguments default to the view's current settings)."""
        case = self.case if case is None else case % self.cases
        raw, _ = self.env.raw()
        image = self.rectify(raw)[:, :, ::-1]  # RGB stream -> BGR display
        if self.regions if regions is None else regions:
            colour, keep = self.layer(case, self.legend if legend is None else legend)
            image = np.clip(colour + image * keep, 0, 255).astype(np.uint8)
        else:
            image = np.ascontiguousarray(image)
        h, w = image.shape[:2]
        notes = []
        if self.insets if insets is None else insets:  # top right, under the status: robot base, no regions
            policy, _ = self.cams.read()
            x, top = w - 8, 80
            for name in ("wrist", "env"):
                sh, sw = policy[name].shape[:2]
                sh, sw = int(sh * INSET), int(sw * INSET)
                x -= sw
                image[top:top + sh, x:x + sw] = cv2.resize(policy[name], (sw, sh), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                cv2.rectangle(image, (x - 1, top - 1), (x + sw, top + sh), (255, 255, 255), 1)
                notes.append((x, top - 32, "策略输入 %s（无标注）" % name))  # above, off the frame
                x -= 8
        if self.status or notes:
            pil = Image.fromarray(image[:, :, ::-1])
            draw = ImageDraw.Draw(pil)
            small = font(20)
            for x, y, text in notes:
                draw.text((x, y), text, font=small, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            if self.status:
                width = draw.textlength(self.status, font=small)
                draw.rectangle((w - width - 24, 8, w - 8, 40), fill=(0, 0, 0))
                draw.text((w - width - 16, 10), self.status, font=small, fill=(80, 255, 80))
            image = np.asarray(pil)[:, :, ::-1]
        return image

    def key(self, k):
        if k == ord("o"):
            self.regions = not self.regions
        elif k == ord("l"):
            self.legend = not self.legend
        elif k == ord("c"):
            self.case = (self.case + 1) % self.cases
        elif k == ord("p"):
            self.insets = not self.insets


class WindowView(threading.Thread):
    """An OpenCV window refreshed at `fps` from its own thread (all HighGUI calls stay in it)."""

    def __init__(self, view, fps=15.0, title="placement"):
        super().__init__(daemon=True, name="placement-window")
        if not os.environ.get("DISPLAY"):
            os.environ["DISPLAY"] = ":1"  # the robot PC's desktop session, as rs_view
            os.environ.setdefault("XAUTHORITY", "/run/user/%d/gdm/Xauthority" % os.getuid())
        self.view, self.period, self.title = view, 1.0 / fps, title
        self.quit = threading.Event()
        self.error = None
        self.on_key = None  # deploy_policy: its keys work in this window too, which may hold the focus

    def run(self):
        try:
            cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
            while not self.quit.is_set():
                t = time.monotonic()
                try:
                    cv2.imshow(self.title, self.view.frame())
                except RuntimeError as exc:  # a camera hiccup: keep the window, try again
                    self.error = str(exc)
                k = cv2.waitKey(max(1, int(1000 * (self.period - (time.monotonic() - t))))) & 0xFF
                if self.on_key is not None and k in (ord("s"), ord("f"), ord("q"), ord("k"), 10, 13):
                    self.on_key("\n" if k in (10, 13) else chr(k))
                elif k == ord("q"):
                    self.quit.set()
                elif k != 0xFF:
                    self.view.key(k)
        except cv2.error as exc:
            self.error = "window failed: %s" % exc
            print("placement view: " + self.error, flush=True)
        finally:
            cv2.destroyAllWindows()

    def close(self):
        self.quit.set()
        if self.is_alive():
            self.join(2.0)


class WebView(threading.Thread):
    """MJPEG over HTTP: / (page), /stream?case=N&regions=0&legend=0&insets=0, /snapshot.jpg (same parameters)."""

    def __init__(self, view, port=8091, fps=10.0):
        super().__init__(daemon=True, name="placement-web")
        self.view, self.period = view, 1.0 / fps
        self.server = ThreadingHTTPServer(("0.0.0.0", port), self._handler())
        self.server.daemon_threads = True
        self.error = None

    def _handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _jpeg(self, query):
                flag = lambda name: None if name not in query else query[name][0] != "0"  # noqa: E731
                case = int(query["case"][0]) - 1 if "case" in query else None
                image = outer.view.frame(case, flag("regions"), flag("legend"), flag("insets"))
                return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

            def do_GET(self):
                url = urlparse(self.path)
                query = parse_qs(url.query)
                try:
                    if url.path == "/":
                        cases = " ".join('<a href="/?case=%d">case %d</a>' % (i + 1, i + 1)
                                         for i in range(outer.view.cases)) if outer.view.cases > 1 else ""
                        body = ('<html><body style="margin:0;background:#000;color:#fff">%s %s'
                                '<img style="width:100%%" src="/stream?%s"></body></html>'
                                % (outer.view.task, cases, url.query)).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.end_headers()
                        self.wfile.write(body)
                    elif url.path == "/snapshot.jpg":
                        data = self._jpeg(query)
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.end_headers()
                        self.wfile.write(data)
                    elif url.path == "/stream":
                        self.send_response(200)
                        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                        self.end_headers()
                        while True:
                            t = time.monotonic()
                            data = self._jpeg(query)
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                             % len(data) + data + b"\r\n")
                            time.sleep(max(0.0, outer.period - (time.monotonic() - t)))
                    else:
                        self.send_error(404)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except RuntimeError as exc:  # camera: report, the next request tries again
                    outer.error = str(exc)

        return Handler

    def run(self):
        self.server.serve_forever(poll_interval=0.2)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def open_view(cams, task, mode="window", port=8091, size=(1280, 720)):
    """Start a WindowView or WebView of the task (mode window | web); its .view takes status and settings."""
    view = PlacementView(cams, task, size)
    view.layer(0, True)  # render once now, not in the first displayed frame
    runner = WindowView(view) if mode == "window" else WebView(view, port)
    runner.start()
    if mode == "web":
        print("placement view: http://<this PC>:%d/" % port, flush=True)
    return runner


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=tasks())
    ap.add_argument("--view", choices=["window", "web"], default="window")
    ap.add_argument("--port", type=int, default=8091)
    args = ap.parse_args()
    from kuka_infra.cameras.stream import Cameras

    with Cameras() as cams:
        runner = open_view(cams, args.task, args.view, args.port)
        runner.view.status = "%s：按物体中心范围摆放" % args.task
        if args.view == "window":
            print("window keys: o regions, l legend, c case, p insets, q quit", flush=True)
        try:
            while runner.is_alive():
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            runner.close()


if __name__ == "__main__":
    main()
