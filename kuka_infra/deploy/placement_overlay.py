"""Draw a KUKA task's placement regions into an env camera (D455) image, for placing the props on the real table.

scripts/kuka_task_regions.py samples the regions and writes them as layouts (base-frame geometry and legend text,
docs/images/kuka_task_regions/layouts.json); render() draws one into any image of the sim's pinhole D455 at any 16:9
size, given a Projector for that size. The same module draws the documentation images and, on the robot PC, the live
D455 view while the policy gets the clean frames (deploy/placement_view.py runs this file, a copy of CLab's).
Standalone on purpose: numpy, OpenCV and Pillow only, Python 3.8 and numpy 1.17 compatible.

layouts.json: {"table_z": m, "fan_m": m, "object_region": [[x, y], ...], "tasks": {task: [case, ...]}}, one case per
mirrored layout (the current layouts have one), each {"title": str, "regions": [
{"entity", "fixed": bool, "color": BGR, "alpha", "polygon": [[x, y], ...] or null (a fixed position: a cross),
"centre": [x, y], "fans": [[start_deg, width_deg], ...]}], "lines": [[text, BGR], ...]}. Positions in iiwa_link_0 [m];
yaw about +z, 0 = the part's x axis along base +x.
"""

import functools

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
REGION = (255, 255, 255)  # BGR outline of the object region
HINT = "白线：物体区（含近端弧），物体整个放在线内、互不接触  色块：该物体中心可在的范围  扇形：零件 x 轴可取的朝向"
BASE_WIDTH = 1280  # sizes below are for this width and scale with the image


class Projector:
    """Base-frame points on the table -> pixels of a pinhole camera (K, parent_from_optical = base_from_optical)."""

    def __init__(self, K, parent_from_optical, z):
        self.K = np.asarray(K, dtype=float)
        self.optical_from_base = np.linalg.inv(np.asarray(parent_from_optical, dtype=float))
        self.z = z

    def __call__(self, xy):
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        p = np.c_[xy, np.full(len(xy), self.z), np.ones(len(xy))] @ self.optical_from_base.T
        uv = p[:, :3] @ self.K.T
        return uv[:, :2] / uv[:, 2:]


@functools.lru_cache(maxsize=8)
def font(size):
    return ImageFont.truetype(FONT, size)


def _fill(image, cam, color, poly, alpha, width):
    layer = image.copy()
    pts = np.round(cam(poly)).astype(np.int32)
    cv2.fillPoly(layer, [pts], color, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, image, 1 - alpha, 0, image)
    cv2.polylines(image, [pts], True, color, width, cv2.LINE_AA)


def _fan(image, cam, color, centre, start, width, radius, line):
    angles = np.radians(np.linspace(start, start + width, 40))
    arc = centre + radius * np.stack((np.cos(angles), np.sin(angles)), -1)
    pts = np.round(cam(np.vstack((centre, arc, centre)))).astype(np.int32)
    cv2.polylines(image, [pts], False, color, line, cv2.LINE_AA)
    mid = np.radians(start + width / 2)
    tip = np.round(cam(np.array([centre, centre + 1.25 * radius * np.array([np.cos(mid), np.sin(mid)])]))).astype(int)
    cv2.arrowedLine(image, tuple(int(v) for v in tip[0]), tuple(int(v) for v in tip[1]), color, line, cv2.LINE_AA,
                    tipLength=0.25)


def render(image, layout, case, cam, legend=True):
    """Copy of the BGR `image` with the case's regions, yaw fans, labels and (legend=True) the legend box."""
    image = image.copy()
    s = image.shape[1] / BASE_WIDTH
    line = max(1, int(round(2 * s)))
    cv2.polylines(image, [np.round(cam(layout["object_region"])).astype(np.int32)], True, REGION,
                  max(1, int(round(s))), cv2.LINE_AA)
    labels = []
    for region in case["regions"]:
        color, centre = tuple(region["color"]), np.asarray(region["centre"], dtype=float)
        if region["polygon"] is not None:
            _fill(image, cam, color, region["polygon"], region["alpha"], line)
        else:
            cv2.drawMarker(image, tuple(int(v) for v in np.round(cam(centre)[0])), color, cv2.MARKER_CROSS,
                           int(round(22 * s)), max(1, int(round(3 * s))), cv2.LINE_AA)
        for start, width in region["fans"]:
            _fan(image, cam, color, centre, start, width, layout["fan_m"], line)
        labels.append((cam(centre)[0], region["entity"], color))
    pil = Image.fromarray(image[:, :, ::-1])
    draw = ImageDraw.Draw(pil)
    small, big = font(int(round(18 * s))), font(int(round(26 * s)))
    if legend:
        lines = case["lines"]
        draw.rectangle((8 * s, 8 * s, 760 * s, (8 + 44 + 26 * len(lines)) * s), fill=(0, 0, 0))
        draw.text((18 * s, 12 * s), case["title"], font=big, fill=(255, 255, 255))
        for i, (text, color) in enumerate(lines):
            draw.text((18 * s, (48 + 26 * i) * s), text, font=small, fill=tuple(color[::-1]))
    for (u, v), entity, color in labels:
        draw.text((u + 8 * s, v - 30 * s), entity, font=small, fill=tuple(color[::-1]), stroke_width=2,
                  stroke_fill=(0, 0, 0))
    if legend:
        draw.text((18 * s, pil.height - 34 * s), HINT, font=small, fill=(255, 255, 255), stroke_width=2,
                  stroke_fill=(0, 0, 0))
    return np.asarray(pil)[:, :, ::-1]
