#!/usr/bin/env python3
"""Build guard_points.npz: the check points fri/guard.py tests against the floor.

For iiwa_link_2..7: the convex-hull vertices of the URDF collision mesh, in the link frame
(the URDF collision origin applied), so the lowest hull vertex is the lowest point of the
link. For the media flange (26 mm between iiwa_link_ee and iiwa_link_flange, not in the
meshes): two 16-point rings in the iiwa_link_flange frame at z = -0.026 and 0, with the
radius of the link_7 hull at its flange end.
For the tool (iiwa_link_flange frame), two point sets from the CAD assembly in tool_meshes/
(Robotiq gripper frame, mm), the coupling's bottom face (z_g = -13.9 mm) on the flange face (the
longest the tool can be): "fingers" = the fingertip links (inner finger + pad) at every opening,
which may touch the table (fri/guard.py gives them a lower floor); "tool" = everything else:
coupling + 2F-85 body, knuckles and outer fingers at every opening + D405 mount v2 + D405.
Each is revolved about the flange axis in 10 degree steps before taking the convex hull, so the
points hold for any rotation of the gripper on the flange.
The finger links are moved FINGER_SHIFT_MM along the gripper axis to the measured fingertips:
2026-10-29, fingers open, the tips touched the table with the flange pointing down at z = 152 mm
in the right-bottom and left-bottom corners, where the bare flange had touched at z = -7 / -8 mm
on 2026-10-28, so the open tips are 159.5 mm from the flange, not the CAD's 192.7 mm. The body,
mount and camera keep their CAD place (on the safe side whichever part the CAD has too long).

Run in the CLab environment (needs trimesh):
  python -m kuka_infra.calibration.guard_points
"""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

from kuka_infra import paths

URDF = paths.data("robot", "iiwa7_r800.urdf")
MEDIA_FLANGE_M = 0.026
TOOL_MESHES = paths.data("tool")
COUPLING_MM = 13.9  # Robotiq coupling height: gripper frame z = 0 is this far out from the flange face
TOOL_PARTS = ["gripper", "coupling", "mount", "d405", "spacers", "screws_new"]
FINGER_SHIFT_MM = 159.5 - 192.7
FINGER_LINKS = ["outer_knuckle", "outer_finger", "inner_knuckle", "inner_finger", "pad"]
FINGERTIP_LINKS = ["inner_finger", "pad"]  # the "fingers" points; the other finger links go with the body


def _tf(xyz_m, yaw=0.0):
    out = np.eye(4)
    out[:3, :3] = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])[:3, :3]
    out[:3, 3] = np.asarray(xyz_m) * 1000.0
    return out


def _rx(q):
    return trimesh.transformations.rotation_matrix(q, [1, 0, 0])


def finger_poses(q):
    """robotiq_arg2f_85_model_macro.xacro finger kinematics in the gripper frame (mm): [(link, 4x4)]."""
    poses = []
    for reflect, knuckle in ((1.0, _tf([0, -0.0306011, 0.054904], np.pi)), (-1.0, _tf([0, 0.0306011, 0.054904]))):
        outer_knuckle = knuckle @ _rx(q)
        outer_finger = outer_knuckle @ _tf([0, 0.0315, -0.0041])
        inner_finger = outer_finger @ _tf([0, 0.0061, 0.0471]) @ _rx(-q)
        pad = inner_finger @ _tf([0, -0.0220203446692936, 0.03242])
        inner_knuckle = _tf([0, reflect * -0.0127, 0.06142], (1 + reflect) * np.pi / 2) @ _rx(q)
        poses += zip(FINGER_LINKS, (outer_knuckle, outer_finger, inner_knuckle, inner_finger, pad))
    return poses


def tool_points():
    """Convex-hull vertices [m, iiwa_link_flange frame] of the tool body and of the fingertips, each
    revolved about the flange axis: {"tool": ..., "fingers": ...}."""
    body = [trimesh.load(TOOL_MESHES / f"{name}.stl").vertices for name in TOOL_PARTS]
    tips = []
    links = {name: trimesh.load(TOOL_MESHES / f"link_{name}.stl").vertices for name in FINGER_LINKS}
    for q in np.linspace(0.0, 0.8, 9):  # open .. closed
        for name, T in finger_poses(q):
            (tips if name in FINGERTIP_LINKS else body).append(links[name] @ T[:3, :3].T + T[:3, 3]
                                                               + [0.0, 0.0, FINGER_SHIFT_MM])
    out = {}
    for key, pts in (("tool", body), ("fingers", tips)):
        hull = trimesh.convex.convex_hull(np.vstack(pts)).vertices + [0.0, 0.0, COUPLING_MM]
        revolved = [hull @ trimesh.transformations.rotation_matrix(a, [0, 0, 1])[:3, :3].T
                    for a in np.radians(np.arange(0, 360, 10))]
        out[key] = trimesh.convex.convex_hull(np.vstack(revolved)).vertices / 1000.0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.data("dynamics", "guard_points.npz"))
    args = ap.parse_args()

    robot = ET.parse(URDF).getroot()
    points = {}
    for link in robot.iter("link"):
        name = link.get("name")
        if name not in [f"iiwa_link_{k}" for k in range(2, 8)]:
            continue
        (collision,) = link.findall("collision")
        origin = collision.find("origin")
        assert origin.get("rpy", "0 0 0").split() == ["0", "0", "0"], name
        mesh = trimesh.load(URDF.parent / collision.find("geometry/mesh").get("filename"))
        points[name.replace("iiwa_", "")] = mesh.convex_hull.vertices + np.array(origin.get("xyz").split(), dtype=float)

    link7 = points["link_7"]
    end = link7[link7[:, 2] > link7[:, 2].max() - 0.005]
    radius = np.hypot(end[:, 0], end[:, 1]).max()
    angle = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.c_[radius * np.cos(angle), radius * np.sin(angle), np.zeros(16)]
    points["flange"] = np.r_[ring + [0, 0, -MEDIA_FLANGE_M], ring]
    points.update(tool_points())

    np.savez(args.out, **points)
    for name, p in points.items():
        print(f"{name}: {len(p)} points, local z {p[:, 2].min():+.4f}..{p[:, 2].max():+.4f}")
    print(f"media flange radius {radius:.4f} m -> {args.out}")


if __name__ == "__main__":
    main()
