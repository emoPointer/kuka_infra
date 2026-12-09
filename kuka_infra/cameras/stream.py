"""The cell's two RealSense colour cameras as the policy sees them (system python3: pyrealsense2, OpenCV,
numpy >= 1.17).

    from kuka_infra.cameras.stream import Cameras
    with Cameras() as cams:                    # D455 "env" + D405 "wrist", found by model
        images, times = cams.read()            # {"env": (180, 320, 3) RGB uint8, "wrist": ...}, monotonic [s]

Each camera streams 1280x720 RGB at 30 fps on the locked exposure, gain and white balance of rs_fixed.json
(rs_lock.apply_fixed after the pipeline starts: RealSense options do not survive a power cycle), and every frame
is rectified to the sim's pinhole camera and area-resized to `size`, exactly as CLab
clab.robots.kuka.calibration.Rectifier: remap at the stream size to the calibrated K (calibration/*.json, copies
of data/calibration, also used by CLab; tests/test_robot_client.py checks both), then INTER_AREA.
A capture thread per camera keeps only the newest frame: wait_for_frames() blocks for up to a frame period, so
two cameras read in turn would take most of a 50 ms policy step and drift apart in time. read() returns at once
(cv2 and pyrealsense2 release the GIL, so the threads cost the caller nothing).
"""
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from kuka_infra import paths

CALIBRATION = paths.data("calibration")
CAMERAS = {"env": ("D455", "env_d455.json"), "wrist": ("D405", "wrist_d405.json")}  # name: model, calibration


def scaled_intrinsic(intr, width, height):
    """K of a calibrated intrinsics record scaled to width x height (same aspect; pixel centres kept)."""
    sx, sy = width / intr["width"], height / intr["height"]
    if not np.isclose(sx, sy, rtol=1e-3):
        raise ValueError("%dx%d changes the %dx%d aspect ratio" % (width, height, intr["width"], intr["height"]))
    return np.array([[intr["fx"] * sx, 0.0, (intr["ppx"] + 0.5) * sx - 0.5],
                     [0.0, intr["fy"] * sy, (intr["ppy"] + 0.5) * sy - 0.5],
                     [0.0, 0.0, 1.0]])


def distort(xy, coeffs):
    """Undistorted -> distorted normalised coordinates of a RealSense colour stream: its "inverse Brown-Conrady"
    coefficients applied FORWARD, as librealsense 2.55 does (CLab calibration.distort)."""
    k1, k2, p1, p2, k3 = coeffs
    x, y = xy[..., 0], xy[..., 1]
    r2 = x * x + y * y
    f = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    x, y = x * f, y * f
    return np.stack((x + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)), -1)


class Rectifier:
    """Colour frames of `stream` (RealSense intrinsics: width, height, fx, fy, ppx, ppy, coeffs; default the
    calibrated stream) -> the calibrated pinhole camera at width x height (CLab calibration.Rectifier)."""

    def __init__(self, calibrated, stream=None, width=None, height=None):
        stream = stream or calibrated
        sw, sh = stream["width"], stream["height"]
        self.size = (width or sw, height or sh)
        self.intrinsic = scaled_intrinsic(calibrated, *self.size)
        K = scaled_intrinsic(calibrated, sw, sh)
        u, v = np.meshgrid(np.arange(sw, dtype=float), np.arange(sh, dtype=float))
        xy = distort(np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]), -1), stream["coeffs"])
        self.map_x = (xy[..., 0] * stream["fx"] + stream["ppx"]).astype(np.float32)
        self.map_y = (xy[..., 1] * stream["fy"] + stream["ppy"]).astype(np.float32)
        outside = max(-self.map_x.min(), self.map_x.max() - (sw - 1), -self.map_y.min(), self.map_y.max() - (sh - 1))
        if outside > 1.0:
            raise ValueError("the %dx%d stream misses %.1f px of the calibrated view" % (sw, sh, outside))

    def __call__(self, image):
        out = cv2.remap(image, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if out.shape[1::-1] != self.size:
            out = cv2.resize(out, self.size, interpolation=cv2.INTER_AREA)
        return out


def load_calibration(name, directory=CALIBRATION):
    return json.loads((Path(directory) / CAMERAS[name][1]).read_text())


class Camera(threading.Thread):
    """One RealSense colour stream in a capture thread; read() gives the newest rectified frame at once."""

    def __init__(self, name, serial, size=(320, 180), stream=(1280, 720), fps=30, lock=True, calibration=CALIBRATION):
        import pyrealsense2 as rs

        super().__init__(daemon=True, name="camera-" + name)
        self.name, self.serial = name, serial
        model = CAMERAS[name][0]
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, stream[0], stream[1], rs.format.rgb8, fps)
        profile = self.pipeline.start(cfg)
        try:
            if lock:
                from kuka_infra.cameras.lock import FIXED, apply_fixed

                sensor = rs.sensor.from_frame(self.pipeline.wait_for_frames(5000).get_color_frame())
                apply_fixed(sensor, json.loads(FIXED.read_text())[model])
            i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.stream = {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx, "ppy": i.ppy,
                           "coeffs": list(i.coeffs)}
            self.rectify = Rectifier(load_calibration(name, calibration)["intrinsics"], self.stream, *size)
        except Exception:
            self.pipeline.stop()
            raise
        self.error = None
        self.frames = 0
        self.keep_raw = False  # also keep the newest unrectified frame (raw(): a display at another size)
        self._image = self._t = self._raw = None
        self._cond = threading.Condition()
        self._quit = threading.Event()  # not _stop: threading.Thread has its own

    def run(self):
        while not self._quit.is_set():
            try:
                frame = self.pipeline.wait_for_frames(1000).get_color_frame()
            except RuntimeError as exc:  # timeout or a USB hiccup: report through read(), keep trying
                self.error = str(exc)
                continue
            t = time.monotonic()
            data = np.asanyarray(frame.get_data())
            image = self.rectify(data)
            raw = data.copy() if self.keep_raw else None
            with self._cond:
                self._image, self._t, self._raw, self.error = image, t, raw, None
                self.frames += 1
                self._cond.notify_all()

    def read(self, max_age=0.2, timeout=2.0):
        """(newest rectified RGB frame, its host arrival time [monotonic s]); waits up to `timeout` for a
        frame younger than max_age, else RuntimeError."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._t is None or time.monotonic() - self._t > max_age:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise RuntimeError("%s camera: no frame younger than %.2f s (%s)" % (self.name, max_age, self.error))
                self._cond.wait(left)
            return self._image, self._t

    def raw(self, max_age=0.2, timeout=2.0):
        """(newest unrectified stream frame, time) once keep_raw is set; as read() otherwise."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._raw is None or time.monotonic() - self._t > max_age:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise RuntimeError("%s camera: no raw frame younger than %.2f s (keep_raw %s, %s)"
                                       % (self.name, max_age, self.keep_raw, self.error))
                self._cond.wait(left)
            return self._raw, self._t

    def close(self):
        self._quit.set()
        if self.is_alive():
            self.join(2.0)
        self.pipeline.stop()


class Cameras:
    """The env (D455) and wrist (D405) cameras; read() -> ({name: image}, {name: time})."""

    def __init__(self, names=("env", "wrist"), size=(320, 180), fps=30, lock=True, settle_s=0.5):
        from kuka_infra.cameras.view import find_cameras

        serials = find_cameras([CAMERAS[n][0] for n in names])
        self.cameras = {}
        try:
            for n in names:
                self.cameras[n] = Camera(n, serials[CAMERAS[n][0]], size=size, fps=fps, lock=lock)
                self.cameras[n].start()
            for camera in self.cameras.values():
                camera.read(timeout=5.0)
            time.sleep(settle_s)  # the first frames after apply_fixed may still carry the old exposure
        except Exception:
            self.close()
            raise

    def read(self, max_age=0.2):
        images, times = {}, {}
        for name, camera in self.cameras.items():
            images[name], times[name] = camera.read(max_age)
        return images, times

    def read_raw(self, max_age=0.2):
        """{name: newest unrectified stream frame} (an episode's video); turns keep_raw on, the first call waits a frame."""
        images = {}
        for name, camera in self.cameras.items():
            camera.keep_raw = True
            images[name], _ = camera.raw(max_age)
        return images

    def close(self):
        for camera in self.cameras.values():
            camera.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
