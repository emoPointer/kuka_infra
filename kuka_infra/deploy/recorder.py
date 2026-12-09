"""An episode's video for the experiment record: both cameras side by side, env left, wrist right, at real-time speed.

The frames are the cameras' full stream frames (Cameras.read_raw: 1280x720 each, unrectified), so the video is what
the cameras saw, not what the policy got (deploy_policy keeps those lossless in its npz). A thread samples the newest
frames at a fixed rate and ffmpeg, its own niced process in its own session, encodes them: Ctrl+C in the terminal
leaves it alive to finish the file, and a stalled disk or a dead encoder stops only the video, never the episode.
Written as .recording_<name>.mp4 beside the final folders; the operator's verdict key moves it there, or deletes it.
    <root>/<task>/success/<task>_<YYYYmmdd_HHMMSS>.mp4
    <root>/<task>/failure/...
ASCII names: the record disk is vfat with iocharset=iso8859-1.
"""
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from kuka_infra import paths

RECORD_DIR = paths.RECORD_ROOT  # $KUKA_RECORD_ROOT
LOW_SPACE_GB = 5.0


def open_record_dir(root, task):
    """The task's folder, with success/ and failure/; SystemExit before anything moves if it cannot be written. root
    must exist: creating it would fill the system disk if the record disk is not mounted."""
    root = Path(root)
    if not root.is_dir():
        raise SystemExit("--record-dir %s does not exist (is the CLEARLAB disk mounted?)" % root)
    if shutil.which("ffmpeg") is None:
        raise SystemExit("--record needs ffmpeg")
    folder = root / task
    try:
        for sub in ("success", "failure"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        probe = folder / ".write_test"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        raise SystemExit("--record-dir %s cannot be written: %s" % (root, exc))
    free_gb = shutil.disk_usage(str(root)).free / 1e9
    if free_gb < LOW_SPACE_GB:
        print("WARNING: only %.1f GB free on %s" % (free_gb, root), flush=True)
    return folder


class EpisodeVideo(threading.Thread):
    """read_images() -> {"env": (H, W, 3) RGB uint8, "wrist": ...}, newest frames. start(), then file() or discard()."""

    def __init__(self, read_images, folder, task, fps=20, t=None):
        super().__init__(daemon=True, name="episode_video")
        self.read_images, self.folder, self.fps = read_images, Path(folder), fps
        self.name_stem = "%s_%s" % (task, time.strftime("%Y%m%d_%H%M%S", time.localtime(t)))
        self.temp = self.folder / (".recording_%s.mp4" % self.name_stem)
        self.error = None
        self.frames = 0
        self._quit = threading.Event()
        self._ffmpeg = None
        self._log = None
        self._finished = None

    def _open(self, height, width):
        self._log = tempfile.TemporaryFile()
        self._ffmpeg = subprocess.Popen(
            ["nice", "-n", "10", "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (width, height), "-r", str(self.fps), "-i", "pipe:0",
             "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "4",
             "-movflags", "+faststart", str(self.temp)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log, start_new_session=True)

    def run(self):
        frame, start = None, None
        while not self._quit.is_set():
            try:
                images = self.read_images()
                frame = np.concatenate((images["env"], images["wrist"]), 1)
            except RuntimeError as exc:  # a camera hiccup: the last frame again, the video keeps its clock
                self.error = str(exc)
            if frame is None:
                continue
            try:
                if self._ffmpeg is None:
                    self._open(*frame.shape[:2])
                    start = time.monotonic()
                due = int((time.monotonic() - start) * self.fps) + 1  # late: repeat, so the length stays real time
                while self.frames < due:
                    self._ffmpeg.stdin.write(frame.data)
                    self.frames += 1
            except (OSError, ValueError) as exc:  # encoder gone or disk full: only the video ends
                self.error = "encoder: %s" % exc
                return
            self._quit.wait(max(0.0, start + self.frames / self.fps - time.monotonic()))

    def finish(self):
        """Stop and let ffmpeg finish the file (a second or two). True if it is a complete video."""
        if self._finished is None:
            self._quit.set()
            if self.is_alive():
                self.join(30.0)
            self._finished = self._close_encoder()
        return self._finished

    def _close_encoder(self):
        if self._ffmpeg is None:
            print("video: no frames (%s)" % self.error, flush=True)
            return False
        try:
            self._ffmpeg.stdin.close()
        except OSError:
            pass
        try:
            code = self._ffmpeg.wait(120.0)
        except subprocess.TimeoutExpired:
            self._ffmpeg.kill()
            code = self._ffmpeg.wait()
        self._log.seek(0)
        message = self._log.read().decode(errors="replace").strip()
        self._log.close()
        if code:
            print("video: ffmpeg exited with %s: %s" % (code, message[-300:]), flush=True)
        return code == 0 and self.temp.exists()

    def discard(self):
        """The operator's q: no video at all."""
        self.finish()
        if self.temp.exists():
            self.temp.unlink()

    def file(self, subfolder=None, suffix=""):
        """Move the video to folder/subfolder/<name><suffix>.mp4; returns its path, or None without a video. An
        unfinished file stays in the folder as <name>_incomplete.mp4."""
        complete = self.finish()
        if not self.temp.exists():
            return None
        if not complete:
            subfolder, suffix = None, "_incomplete"
        path = self.folder / (subfolder or "") / (self.name_stem + suffix + ".mp4")
        self.temp.replace(path)
        print("video: %s" % path, flush=True)
        return path
