#!/usr/bin/env python3
"""Calibration poses for hand_eye_record --tour, generated around a recorded view of the board.

Needs a dataset with at least one sample in which the camera saw the board (record one in monitor
mode: jog until the board is in view, roughly centred, and let go). The camera / board mount is
taken from the samples when there are 3 or more views with the board (rough AX = XB solve), else
from a guess: eye_in_hand the D405 position on the wrist from the CAD (roll unknown, so the view
check is done in a circle that does not depend on it), eye_to_hand the clip mount file.

  --probe: 6 small moves (12 deg tilts, 20 deg rolls about the board centre) that keep the board in
           view even with the guess; record them, then generate the full set from the better estimate.
  default: candidate views that rotate the camera about the board centre (eye_in_hand: tilts up to
           --max-tilt about axes across the line of sight, rolls about it, closer / farther) or
           move and rotate the board in front of the fixed camera (eye_to_hand); kept if the whole
           board stays in the image and faces the camera, the pose is reachable (damped least squares
           IK from the seed, joints --joint-margin-deg inside their limits) and every floor point
           (TCP, fingers, tool, flange, links 2-7, eye_to_hand the plate) >= --clearance above z = 0;
           the TCP x/y box and reach arc only with --box (limits postponed until they are fixed before
           the OSC). Then the most different --n views (rotation + 1 deg per cm), ordered by joint
           distance, every leg checked with fri_move's planner as the tour will plan it.

Run:  python -m kuka_infra.calibration.poses DATASET [--probe] [--n 20]   -> DATASET/poses*.json
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from kuka_infra.calibration.hand_eye import (axis_angle_R, board_geometry, camera_matrix, ensure_pyfri_importable, inv_T,  # noqa: E402
                             make_T, read_dataset, rotation_deg, rough_hand_eye, rotvec_to_R)

ensure_pyfri_importable()
from kuka_infra.fri import move as fm  # noqa: E402
from kuka_infra.calibration.record import box_clear, box_margin, guards  # noqa: E402
from kuka_infra.fri.guard import Q_LIMIT, flange_pose, link_frames, point_jacobian  # noqa: E402

# D405 colour optical frame in iiwa_link_flange from the CAD (tool_meshes, gripper rotated 180 deg
# about the flange axis as mounted 2026-10-29): front of the camera 76 mm off axis, looking 34 deg
# inwards. Roll about the optical axis is not known from the CAD.
D405_POS = np.array([0.0759 - 0.564 * 0.0115, 0.0004, 0.0502 + 0.824 * 0.0115])
D405_AXIS = np.array([-0.564, 0.045, 0.824])
# board centre distance [m]: D405 close range; D455 at 1280 x 720 the 25 mm squares are 21 px at 0.75 m
DISTANCE = {"eye_in_hand": (0.20, 0.42), "eye_to_hand": (0.40, 0.75)}


def d405_guess():
    z = D405_AXIS / np.linalg.norm(D405_AXIS)
    x = np.array([0.0, 1.0, 0.0]) - z[1] * z
    x /= np.linalg.norm(x)
    return make_T(np.c_[x, np.cross(z, x), z], D405_POS)


def ik(T, q0, iters=300, tol_m=2e-4, tol_rad=1e-3):
    """Damped least squares to the flange pose T from q0 (joints clipped 1 deg inside the limits)."""
    q, lim = q0.copy(), Q_LIMIT - np.radians(1)
    for _ in range(iters):
        rots, origins, axes = link_frames(q)
        e = np.r_[T[:3, 3] - origins[7], 0.5 * sum(np.cross(rots[7][:, i], T[:3, i]) for i in range(3))]
        if np.linalg.norm(e[:3]) < tol_m and np.linalg.norm(e[3:]) < tol_rad:
            return q
        J = np.vstack([point_jacobian(origins, axes, origins[7], 7), np.array(axes).T])
        q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e), -0.1, 0.1), -lim, lim)
    return None


def board_views(samples):
    """(sample, T_base_flange, T_cam_board) of the samples with a quick board pose."""
    out = []
    for s in samples:
        r = s["camera_reply"]
        if "board_rvec" in r and r.get("board_rms_px", 99) < 3.0:
            out.append((s, np.asarray(s["T_base_flange"]), make_T(rotvec_to_R(r["board_rvec"]), r["board_tvec"])))
    return out


def in_view(T_cb, board, intr, margin_px, circular):
    pts = (T_cb[:3, :3] @ board["outline"].T).T + T_cb[:3, 3]
    if np.any(pts[:, 2] < 0.05):
        return False
    uv = (camera_matrix(intr) @ (pts / pts[:, 2:3]).T).T[:, :2]
    if circular:  # any roll of the camera about its axis: stay inside the inscribed circle
        r = np.hypot(uv[:, 0] - intr["ppx"], uv[:, 1] - intr["ppy"])
        return bool(np.all(r < min(intr["width"], intr["height"]) / 2 - margin_px))
    return bool(np.all((uv > margin_px) & (uv < [intr["width"] - margin_px, intr["height"] - margin_px])))


def candidates(setup, T_bf0, T_cb0, X, board, args, probe):
    """(T_base_flange target, T_cam_board predicted) around the seed view."""
    P = T_cb0[:3, :3] @ board["center"] + T_cb0[:3, 3]
    d0 = np.linalg.norm(P)
    ray = P / d0
    e1 = np.cross(ray, [0, 1.0, 0] if abs(ray[1]) < 0.9 else [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ray, e1)
    lo, hi = DISTANCE[setup]
    if probe:
        moves = [(12, phi, 0, 0, 0) for phi in (0, 90, 180, 270)] + [(0, 0, psi, 0, 0) for psi in (-20, 20)]
    else:
        rng = np.random.default_rng(0)
        moves = [(t, p, r, d, sh) for t in (0, 12, 22, 32, args.max_tilt) for p in range(0, 360, 45)
                 for r in (-40, -20, 0, 20, 40) for d in (-0.06, 0, 0.06) for sh in range(5 if setup == "eye_to_hand" else 1)
                 if t or p == 0]
        moves = [moves[i] for i in rng.permutation(len(moves))[:args.candidates]]
    shifts = [np.zeros(3), 0.08 * e1, -0.08 * e1, 0.06 * e2, -0.06 * e2]
    T_bc0 = T_bf0 @ X if setup == "eye_in_hand" else None
    T_b_cam = T_bf0 @ X @ inv_T(T_cb0) if setup == "eye_to_hand" else None
    out = []
    for theta, phi, psi, dd, sh in moves:
        axis = math.cos(math.radians(phi)) * e1 + math.sin(math.radians(phi)) * e2
        Rm = axis_angle_R(axis, math.radians(theta)) @ axis_angle_R(ray, math.radians(psi))
        if setup == "eye_in_hand":  # camera rotates about the board centre P, then moves along the new ray
            d1 = min(hi, max(lo, d0 + dd))
            C = make_T(Rm, P - Rm @ P * (d1 / d0))  # new camera in the seed camera frame
            T_cb, T_bf = inv_T(C) @ T_cb0, T_bc0 @ C @ inv_T(X)
        else:  # board rotates about its centre and moves, in front of the fixed camera
            move = shifts[sh] + dd * ray
            D = make_T(Rm, P + move - Rm @ P)
            T_cb = D @ T_cb0
            T_bf = T_b_cam @ T_cb @ inv_T(X)
        out.append((T_bf, T_cb, (theta, phi, psi, dd, sh)))
    return out


def view_ok(setup, T_cb, board, intr, args, circular):
    c = T_cb[:3, :3] @ board["center"] + T_cb[:3, 3]
    dist = np.linalg.norm(c)
    tilt = math.degrees(math.acos(min(1.0, abs(T_cb[:3, 2] @ c) / dist)))
    facing = T_cb[:3, 2] @ c > 0  # board z points into the board: away from the camera
    lo, hi = DISTANCE[setup]
    return (facing and tilt <= args.max_tilt + 10 and lo - 0.01 <= dist <= hi + 0.01
            and in_view(T_cb, board, intr, args.margin_px, circular)), dist, tilt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--use-guess", action="store_true", help="ignore the samples' rough estimate of the mount")
    ap.add_argument("--max-tilt", type=float, default=40.0, help="deg")
    ap.add_argument("--candidates", type=int, default=400)
    ap.add_argument("--margin-px", type=float, default=40.0)
    ap.add_argument("--joint-margin-deg", type=float, default=8.0)
    ap.add_argument("--clearance", type=float, default=0.03, help="floor points above z = 0 at the poses [m]")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--box", action="store_true", help="also keep the TCP in the x/y box and reach arc")
    # leg checks as hand_eye_record --tour plans them (fri_move defaults)
    ap.add_argument("--speed-deg", type=float, default=10.0)
    ap.add_argument("--tcp-speed", type=float, default=0.1)
    ap.add_argument("--limit-margin-deg", type=float, default=5.0)
    ap.add_argument("--lift", type=float, default=0.15)
    ap.add_argument("--pullback", type=float, default=0.10)
    args = ap.parse_args()
    meta, camera, samples = read_dataset(args.dataset)
    setup, intr, board = meta["setup"], camera["color"], board_geometry(meta["board"])
    mount = meta.get("mount")
    floor_g, box_g = guards(mount, args.box)
    views = board_views(samples)
    if not views:
        raise SystemExit("no sample with the board in view: record one in monitor mode first")
    if len(views) >= 3 and not args.use_guess:
        X, Z = rough_hand_eye(setup, [v[1] for v in views], [v[2] for v in views])
        source, circular = f"rough AX = XB from {len(views)} views", False
    else:
        X = d405_guess() if setup == "eye_in_hand" else np.asarray(mount["T_flange_board_guess"])
        source, circular = "guess (CAD / mount file)", setup == "eye_in_hand"
    seed, T_bf0, T_cb0 = max(views, key=lambda v: (v[0]["camera_reply"]["corners"], v[0]["index"]))
    q_seed = np.asarray(seed["q_rad"])
    print(f"{setup}: {len(views)} views with the board, seed sample {seed['index']}; mount from {source}:\n"
          f"  X =\n{np.round(X, 4)}", flush=True)

    t0, kept = time.time(), []
    cands = candidates(setup, T_bf0, T_cb0, X, board, args, args.probe)
    margin = np.radians(args.joint_margin_deg)
    for T_bf, T_cb, move in cands:
        ok, dist, tilt = view_ok(setup, T_cb, board, intr, args, circular)
        if not ok:
            continue
        q = ik(T_bf, q_seed)
        if q is None or np.any(np.abs(q) > Q_LIMIT - margin):
            continue
        if fm.floor_margin(floor_g, q)[1] < args.clearance or box_margin(box_g, q)[1] < 0.01:
            continue
        kept.append({"q": q, "T_cb": T_cb, "dist": dist, "tilt": tilt, "move": move})
    print(f"{len(kept)} of {len(cands)} candidate views usable ({time.time() - t0:.1f} s)", flush=True)
    if not kept:
        raise SystemExit("no usable view: start from a pose with the board closer to the image centre, "
                         "or loosen --max-tilt / --margin-px")

    # most different views: rotation of the board in the camera + 1 deg per cm of board position
    def dist(a, b):
        return rotation_deg(a[:3, :3].T @ b[:3, :3]) + 100 * np.linalg.norm(a[:3, 3] - b[:3, 3])
    chosen, have = [], [v[2] for v in views]
    n = len(kept) if args.probe else args.n
    while kept and len(chosen) < n:
        i = max(range(len(kept)), key=lambda i: min(dist(kept[i]["T_cb"], h) for h in have))
        chosen.append(kept.pop(i))
        have.append(chosen[-1]["T_cb"])

    # order by joint distance from the newest sample, check every leg like the tour will
    order, q_prev = [], np.asarray(samples[-1]["q_rad"])
    while chosen:
        c = chosen.pop(min(range(len(chosen)), key=lambda i: np.abs(chosen[i]["q"] - q_prev).max()))
        try:
            timed = fm.finish(fm.prepare(q_prev, c["q"], argparse.Namespace(clearance=0.02, **{
                k: getattr(args, k) for k in ("speed_deg", "tcp_speed", "limit_margin_deg", "lift", "pullback")}), floor_g))
            ok, why = fm.finish(box_clear(box_g, timed))
            if not ok:
                raise ValueError(why)
        except ValueError as exc:
            print(f"  dropped a view: no path ({exc})", flush=True)
            continue
        c["T_motion"] = sum(T for _, _, T in timed)
        order.append(c)
        q_prev = c["q"]
    rots = [v[2][:3, :3] for v in views] + [c["T_cb"][:3, :3] for c in order]
    spread = max(rotation_deg(a.T @ b) for a in rots for b in rots)
    out = args.out or args.dataset / ("poses_probe.json" if args.probe else "poses.json")
    record = {"setup": setup, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "mount_estimate": source,
              "X": np.round(X, 6).tolist(), "seed_sample": seed["index"],
              "poses_deg": [np.round(np.degrees(c["q"]), 3).tolist() for c in order],
              "predicted": [{"board_distance_m": round(c["dist"], 3), "board_tilt_deg": round(c["tilt"], 1),
                             "move_theta_phi_psi_dd_shift": c["move"]} for c in order]}
    out.write_text(json.dumps(record, indent=1) + "\n")
    for k, c in enumerate(order):
        p, _ = flange_pose(c["q"])
        print(f"  pose {k:2d}: board {c['dist']:.2f} m tilt {c['tilt']:4.1f} deg  flange {np.round(p * 1000).astype(int).tolist()} mm"
              f"  joints {np.round(np.degrees(c['q']), 1).tolist()}")
    print(f"{len(order)} poses, about {sum(c['T_motion'] for c in order) / 60:.1f} min of motion, largest rotation "
          f"between views {spread:.0f} deg -> {out}", flush=True)


if __name__ == "__main__":
    main()
