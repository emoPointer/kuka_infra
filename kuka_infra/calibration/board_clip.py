#!/usr/bin/env python3
"""Printable clip that lets the 2F-85 hold the ChArUco plate for eye-to-hand calibration, and the
matching board_mount_clip.json (board pose guess and guard points in the flange frame).

The clip slides over the middle of one plate edge (slot --plate-mm + --clearance-mm wide,
--slot-mm deep; glue or tape it), and leaves a --tab-mm long, --grip-mm thick tab beyond the edge
for the fingers; lips at the tab's end stop it sliding out. Grip the tab in the middle, fingers
closing on its flat faces, so the plate hangs straight out along the flange axis, past the
fingertips, in the plane between the fingers.

Board frame guess (only seeds calibration/poses.py; the solver estimates it): clip on the board's
top edge (the row with marker 0), printed side towards flange +y, board centre plate/2 beyond the
plate edge. Guard points: the plate (--plate-size-mm, plus margin) and the clip, so the tour keeps
them above the table.

Run:  python -m kuka_infra.calibration.board_clip
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Polygon

from kuka_infra import paths

TCP_M = 0.155  # gripper TCP along the flange z axis (fri.guard.TOOL_TCP)


def clip_mesh(plate, clearance, slot, tab, grip, length, lip=3.0, lip_h=2.0):
    """Clip profile in (u, v) [mm] (u: out of the plate edge, v: across the plate), extruded along the edge."""
    s, g = (plate + clearance) / 2, grip / 2
    outline = [(-slot, -g), (tab - lip, -g), (tab - lip, -g - lip_h), (tab, -g - lip_h), (tab, g + lip_h),
               (tab - lip, g + lip_h), (tab - lip, g), (-slot, g), (-slot, s), (0, s), (0, -s), (-slot, -s)]
    mesh = trimesh.creation.extrude_polygon(Polygon(outline), length)
    mesh.apply_translation([0, 0, -length / 2])
    assert mesh.is_watertight and mesh.is_volume
    return mesh


def mount_record(args):
    """Board pose guess and guard points in iiwa_link_flange [m]."""
    edge_z = TCP_M + args.tab_mm / 2 / 1000  # gripping the tab's middle at the TCP: plate edge this far out
    half = args.board_mm / 2 / 1000
    R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # board x = flange x, y = flange z, z (into board) = -flange y
    centre = np.array([0.0, args.plate_mm / 2 / 1000, edge_z + args.plate_size_mm / 2 / 1000])
    origin = centre - R @ [half, half, 0]
    m, size, g = 0.01, args.plate_size_mm / 1000, (args.grip_mm / 2 + 2) / 1000
    xs, ys, zs = [-size / 2 - m, size / 2 + m], [-g - m, g + m], [edge_z - args.tab_mm / 1000 - m, edge_z + size + m]
    points = [[x, y, z] for x in xs for y in ys for z in zs]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, origin
    return {"name": "board_clip", "T_flange_board_guess": T.round(6).tolist(),
            "guard_points_flange_m": np.round(points, 4).tolist(),
            "note": (f"clip on the board's top edge, printed side towards flange +y, tab gripped in its middle; "
                     f"plate {args.plate_size_mm:.0f} mm square, {args.plate_mm} mm thick (guess for the pose "
                     f"generator; the solver estimates T_flange_board)")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plate-mm", type=float, default=5.0, help="plate thickness")
    ap.add_argument("--plate-size-mm", type=float, default=190.0, help="plate side length (for the guard)")
    ap.add_argument("--board-mm", type=float, default=175.0)
    ap.add_argument("--clearance-mm", type=float, default=0.4)
    ap.add_argument("--slot-mm", type=float, default=15.0)
    ap.add_argument("--tab-mm", type=float, default=45.0)
    ap.add_argument("--grip-mm", type=float, default=20.0, help="tab thickness the fingers close on")
    ap.add_argument("--length-mm", type=float, default=60.0, help="along the plate edge")
    ap.add_argument("--stl", type=Path, default=paths.out_dir("prints") / "board_clip_5mm.stl")
    ap.add_argument("--json", type=Path, default=paths.data("tool", "board_mount_clip.json"))
    args = ap.parse_args()
    mesh = clip_mesh(args.plate_mm, args.clearance_mm, args.slot_mm, args.tab_mm, args.grip_mm, args.length_mm)
    args.stl.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.stl)
    args.json.write_text(json.dumps(mount_record(args), indent=1) + "\n")
    print(f"{args.stl}: {np.round(mesh.extents, 1).tolist()} mm, {mesh.volume / 1000:.1f} cm3; {args.json}")


if __name__ == "__main__":
    main()
