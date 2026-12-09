#!/usr/bin/env python3
"""Offline hand-eye solve for a hand_eye_record dataset (OpenCV >= 4.10, scipy).

1. ChArUco corners in every accepted colour image (cv2.aruco.CharucoDetector, sub-pixel).
2. Corners undistorted with the RealSense inverse Brown-Conrady model (calibration/hand_eye.py: the
   iterative inverse of librealsense's projection polynomial, exactly as it deprojects; checked
   against the SDK grid stored by the camera process), then per-view PnP with K and zero
   distortion (IPPE, Levenberg-Marquardt refinement).
3. Hand-eye from the flange poses (fri/guard.py FK of the mean joint angles) and board poses:
   cv2.calibrateHandEye (Tsai, Park, Horaud, Andreff, Daniilidis), cv2.calibrateRobotWorldHandEye
   (Shah, Li) and a numpy AX = XB (Park), each scored by the reprojection error of the whole chain.
4. Bundle refinement from the best one: the camera mount X and the other fixed transform Z that
   reproject all corners of all views best (robust soft-L1 loss, residuals in pixels).
     eye_in_hand: X = T_flange_cam, Z = T_base_board;  T_cam_board_i = X^-1 T_base_flange_i^-1 Z
     eye_to_hand: X = T_flange_board, Z = T_base_cam;  T_cam_board_i = Z^-1 T_base_flange_i X
5. Validation: chain reprojection RMS per view, spread of the per-view board (eye_in_hand) or
   board-on-flange (eye_to_hand) poses, leave-one-out (refit without a view, predict it).

Writes DATASET/solution/: hand_eye_result.json (everything above), views.csv, overlays/ with
--overlays, and clab/<name>/ in the layout clab.cameras.calibration.load_calibrations reads. That
loader accepts only zero distortion: the files give the factory K with zero distortion, i.e. the
camera AFTER rectifying its images with calibration.hand_eye.rectify_maps (same K, distortion removed).

Run:  python -m kuka_infra.calibration.solve DATASET [--name wrist_d405] [--board-scale KX KY]
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from kuka_infra.calibration.hand_eye import (board_geometry, camera_matrix, charuco_detector, check_deprojection_grid,  # noqa: E402
                             distort_normalized, inv_T, make_T, pixels_to_normalized, read_dataset,
                             rotation_deg, rough_hand_eye, rotvec_to_R, R_to_rotvec)
from kuka_infra.fri.guard import flange_pose  # noqa: E402

NAMES = {"eye_in_hand": ("T_flange_cam", "T_base_board"), "eye_to_hand": ("T_flange_board", "T_base_cam")}
DEFAULT_NAME = {"eye_in_hand": "wrist_d405", "eye_to_hand": "env_d455"}


def views_from_dataset(directory, board, intr, min_corners):
    meta, camera, samples = read_dataset(directory)
    detect = charuco_detector(board)
    views, skipped = [], []
    for s in samples:
        image = cv2.imread(str(Path(directory) / s["camera_reply"]["files"]["color"]), cv2.IMREAD_GRAYSCALE)
        ids, px = detect(image)
        if len(ids) < min_corners:
            skipped.append((s["index"], f"{len(ids)} corners"))
            continue
        obj, xy = board["corners"][ids], pixels_to_normalized(px, intr)
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, xy.reshape(-1, 1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            skipped.append((s["index"], "PnP failed"))
            continue
        rvec, tvec = cv2.solvePnPRefineLM(obj, xy.reshape(-1, 1, 2), np.eye(3), None, rvecs[0], tvecs[0])
        T_cb = make_T(rotvec_to_R(rvec.ravel()), tvec.ravel())
        q = np.asarray(s["q_rad"])
        p, R = flange_pose(q)
        views.append({"index": s["index"], "q": q, "T_bf": make_T(R, p), "ids": ids, "px": px, "xy": xy, "obj": obj,
                      "T_cb": T_cb, "pnp_rms_px": reprojection_rms(T_cb, obj, px, intr), "q_range_deg": max(s["q_range_deg"])})
    return meta, camera, views, skipped


def reprojection_px(T_cb, obj, intr):
    """Board points -> distorted pixels (the camera's own model)."""
    pts = obj @ T_cb[:3, :3].T + T_cb[:3, 3]
    xd = distort_normalized(pts[:, :2] / pts[:, 2:3], intr["coeffs"], intr["model"])
    return np.c_[xd[:, 0] * intr["fx"] + intr["ppx"], xd[:, 1] * intr["fy"] + intr["ppy"]]


def reprojection_rms(T_cb, obj, px, intr):
    return float(np.sqrt(np.mean(np.sum((reprojection_px(T_cb, obj, intr) - px) ** 2, 1))))


def chain(setup, X, Z, T_bf):
    """Predicted T_cam_board for a flange pose."""
    return inv_T(X) @ inv_T(T_bf) @ Z if setup == "eye_in_hand" else inv_T(Z) @ T_bf @ X


def average_T(Ts):
    U, _, Vt = np.linalg.svd(sum(T[:3, :3] for T in Ts))
    return make_T(U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt, np.mean([T[:3, 3] for T in Ts], axis=0))


def other_from_X(setup, X, views):
    """Z given X, averaged over the views."""
    if setup == "eye_in_hand":
        return average_T([v["T_bf"] @ X @ v["T_cb"] for v in views])
    return average_T([v["T_bf"] @ X @ inv_T(v["T_cb"]) for v in views])


def X_from_other(setup, Z, views):
    if setup == "eye_in_hand":
        return average_T([inv_T(v["T_bf"]) @ Z @ inv_T(v["T_cb"]) for v in views])
    return average_T([inv_T(v["T_bf"]) @ Z @ v["T_cb"] for v in views])


def opencv_solutions(setup, views):
    """{method: (X, Z)} from OpenCV's hand-eye and robot-world-hand-eye solvers and the numpy one."""
    R_bf = [v["T_bf"][:3, :3] for v in views]
    t_bf = [v["T_bf"][:3, 3] for v in views]
    R_fb_inv = [inv_T(v["T_bf"])[:3, :3] for v in views]
    t_fb_inv = [inv_T(v["T_bf"])[:3, 3] for v in views]
    R_cb = [v["T_cb"][:3, :3] for v in views]
    t_cb = [v["T_cb"][:3, 3] for v in views]
    out = {}
    for name in ("TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"):
        method = getattr(cv2, f"CALIB_HAND_EYE_{name}")
        try:
            if setup == "eye_in_hand":  # cam2gripper = T_flange_cam
                R, t = cv2.calibrateHandEye(R_bf, t_bf, R_cb, t_cb, method=method)
                X = make_T(R, t.ravel())
                out[f"handeye_{name.lower()}"] = (X, other_from_X(setup, X, views))
            else:  # robot poses inverted: the result is cam2base = T_base_cam
                R, t = cv2.calibrateHandEye(R_fb_inv, t_fb_inv, R_cb, t_cb, method=method)
                Z = make_T(R, t.ravel())
                out[f"handeye_{name.lower()}"] = (X_from_other(setup, Z, views), Z)
        except cv2.error as exc:
            print(f"  {name}: {exc}")
    for name in ("SHAH", "LI"):
        method = getattr(cv2, f"CALIB_ROBOT_WORLD_HAND_EYE_{name}")
        # A_i W = C B_i with A = world2cam (T_cam_board), B = base2gripper; eye_to_hand: B = T_base_flange
        R_b, t_b = (R_fb_inv, t_fb_inv) if setup == "eye_in_hand" else (R_bf, t_bf)
        try:
            Rw, tw, Rc, tc = cv2.calibrateRobotWorldHandEye(R_cb, t_cb, R_b, t_b, method=method)
        except cv2.error as exc:
            print(f"  {name}: {exc}")
            continue
        W, C = make_T(Rw, tw.ravel()), make_T(Rc, tc.ravel())
        if setup == "eye_in_hand":  # W = T_board_base, C = T_cam_flange
            out[f"robotworld_{name.lower()}"] = (inv_T(C), inv_T(W))
        else:  # W = T_board_flange, C = T_cam_base
            out[f"robotworld_{name.lower()}"] = (inv_T(W), inv_T(C))
    out["numpy_park"] = rough_hand_eye(setup, [v["T_bf"] for v in views], [v["T_cb"] for v in views])
    return out


def _unpack(x):
    return make_T(rotvec_to_R(x[:3]), x[3:6]), make_T(rotvec_to_R(x[6:9]), x[9:12])


def residuals(x, setup, views, intr):
    X, Z = _unpack(x)
    out = []
    for v in views:
        T = chain(setup, X, Z, v["T_bf"])
        pts = v["obj"] @ T[:3, :3].T + T[:3, 3]
        out.append(((pts[:, :2] / pts[:, 2:3]) - v["xy"]) * [intr["fx"], intr["fy"]])
    return np.concatenate(out).ravel()


def refine(setup, views, X0, Z0, intr, max_nfev=200):
    x0 = np.r_[R_to_rotvec(X0[:3, :3]), X0[:3, 3], R_to_rotvec(Z0[:3, :3]), Z0[:3, 3]]
    res = least_squares(residuals, x0, args=(setup, views, intr), loss="soft_l1", f_scale=1.0, max_nfev=max_nfev,
                        x_scale=np.r_[[0.01] * 3, [0.005] * 3, [0.01] * 3, [0.005] * 3])
    return _unpack(res.x)


def chain_rms(setup, X, Z, views, intr):
    return [reprojection_rms(chain(setup, X, Z, v["T_bf"]), v["obj"], v["px"], intr) for v in views]


def pose_error(A, B):
    """(translation [mm], rotation [deg]) between two transforms."""
    return 1000 * float(np.linalg.norm(A[:3, 3] - B[:3, 3])), rotation_deg(A[:3, :3].T @ B[:3, :3])


def spread(Ts):
    """RMS translation [mm] and rotation [deg] of transforms about their average."""
    mean = average_T(Ts)
    errors = np.array([pose_error(T, mean) for T in Ts])
    return mean, float(np.sqrt(np.mean(errors[:, 0] ** 2))), float(np.sqrt(np.mean(errors[:, 1] ** 2)))


def leave_one_out(setup, views, X, Z, intr):
    out = []
    for i, v in enumerate(views):
        Xi, Zi = refine(setup, views[:i] + views[i + 1:], X, Z, intr, max_nfev=50)
        T = chain(setup, Xi, Zi, v["T_bf"])
        mm, deg = pose_error(T, v["T_cb"])
        out.append({"index": v["index"], "translation_mm": mm, "rotation_deg": deg,
                    "reprojection_rms_px": reprojection_rms(T, v["obj"], v["px"], intr)})
    return out


def write_clab(directory, name, setup, X, Z, intr, holdout_mm, holdout_deg):
    """clab.cameras.calibration layout: <name>/session_config.json + <parent>_to_<camera>_optical.json."""
    optical, topic = f"{name}_color_optical_frame", f"/{name}/color/image_rect"
    out = Path(directory) / name
    out.mkdir(parents=True, exist_ok=True)
    K = camera_matrix(intr)
    session = {"robot_parameters": {"pose_source": "urdf", "base_link": "iiwa_link_0", "end_link": "iiwa_link_flange"},
               "charuco_parameters": {"camera_frame": optical, "image_topic": topic,
                                      "image_width": int(intr["width"]), "image_height": int(intr["height"])},
               "bag_topics": [topic], "distortion": [0.0] * 5, "camera_matrix": K.tolist(),
               "note": ("K of the colour stream after rectification with calibration.hand_eye.rectify_maps (factory "
                        f"{intr['model']} coefficients {intr['coeffs']} removed); image_topic is a label, not a ROS topic")}
    result = {"valid": True, "translation_unit": "meter", "robot_frame": "iiwa_link_0", "end_link": "iiwa_link_flange",
              "camera_frame": optical, "optical_axes": "x right, y down, z forward",
              "holdout_translation_rms_mm": holdout_mm, "holdout_rotation_rms_deg": holdout_deg}
    if setup == "eye_in_hand":
        result.update(T_end_camera=X.tolist(), transform_direction="p_end=T_end_camera*p_camera")
        parent = "iiwa_link_flange"
    else:
        result.update(T_base_camera=Z.tolist(), transform_direction="p_base=T_base_camera*p_camera")
        parent = "iiwa_link_0"
    (out / "session_config.json").write_text(json.dumps(session, indent=1) + "\n")
    (out / f"{parent}_to_{name}_optical.json").write_text(json.dumps(result, indent=1) + "\n")
    return out


def overlay(directory, out, setup, X, Z, views, intr):
    out.mkdir(parents=True, exist_ok=True)
    for v in views:
        s = cv2.imread(str(Path(directory) / "images" / f"{v['index']:03d}_color.png"))
        for (u, w) in v["px"]:
            cv2.circle(s, (int(round(u)), int(round(w))), 5, (0, 255, 0), 1)
        for (u, w) in reprojection_px(chain(setup, X, Z, v["T_bf"]), v["obj"], intr):
            cv2.drawMarker(s, (int(round(u)), int(round(w))), (0, 0, 255), cv2.MARKER_CROSS, 8, 1)
        cv2.imwrite(str(out / f"{v['index']:03d}.jpg"), s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--name", help="camera name in the CLab files (default wrist_d405 / env_d455)")
    ap.add_argument("--min-corners", type=int, default=8)
    ap.add_argument("--max-grid-px", type=float, default=0.05, help="allowed difference to the SDK deprojection")
    ap.add_argument("--drop", type=int, nargs="*", default=[], help="sample indices to leave out")
    ap.add_argument("--overlays", action="store_true", help="write detection / reprojection images")
    ap.add_argument("--no-loo", action="store_true")
    ap.add_argument("--board-scale", type=float, nargs=2, metavar=("KX", "KY"),
                    help="printed / designed length along board x and y (caliper), e.g. 1 1.00667 for "
                         "6 squares measuring 150.0 / 151.0 mm")
    args = ap.parse_args(argv)
    meta = json.loads((args.dataset / "meta.json").read_text())
    setup, board = meta["setup"], board_geometry(meta["board"], args.board_scale)
    camera = json.loads((args.dataset / meta["camera_file"]).read_text())
    intr = camera["color"]
    grid_px = check_deprojection_grid(camera["deprojection_grid"], intr) if "deprojection_grid" in camera else None
    if grid_px is not None and grid_px > args.max_grid_px:
        raise SystemExit(f"distortion convention differs from librealsense by {grid_px:.3f} px: not solving")
    _, _, views, skipped = views_from_dataset(args.dataset, board, intr, args.min_corners)
    views = [v for v in views if v["index"] not in args.drop]
    print(f"{setup}: {len(views)} views ({len(skipped)} skipped: {skipped}); SDK deprojection check "
          + (f"{grid_px:.4f} px" if grid_px is not None else "not available")
          + f"; board print scale x {board.get('print_scale', [1, 1])[0]:.5f} y {board.get('print_scale', [1, 1])[1]:.5f}")
    if len(views) < 4:
        raise SystemExit("need at least 4 views with the board")

    candidates = opencv_solutions(setup, views)
    scores = {k: float(np.sqrt(np.mean(np.square(chain_rms(setup, X, Z, views, intr))))) for k, (X, Z) in candidates.items()}
    best = min(scores, key=scores.get)
    X, Z = refine(setup, views, *candidates[best], intr)
    rms = chain_rms(setup, X, Z, views, intr)
    total_rms = float(np.sqrt(np.mean(np.square(rms))))
    per_view_fixed = [v["T_bf"] @ X @ v["T_cb"] if setup == "eye_in_hand" else inv_T(v["T_bf"]) @ Z @ v["T_cb"]
                      for v in views]
    _, spread_mm, spread_deg = spread(per_view_fixed)
    loo = [] if args.no_loo else leave_one_out(setup, views, X, Z, intr)
    hold_mm = float(np.sqrt(np.mean([r["translation_mm"] ** 2 for r in loo]))) if loo else float("nan")
    hold_deg = float(np.sqrt(np.mean([r["rotation_deg"] ** 2 for r in loo]))) if loo else float("nan")
    rot_span = max(rotation_deg(a["T_bf"][:3, :3].T @ b["T_bf"][:3, :3]) for a in views for b in views)

    x_name, z_name = NAMES[setup]
    print("methods, chain reprojection RMS [px] (best = start of the refinement):")
    for k in sorted(scores, key=scores.get):
        mm, deg = pose_error(candidates[k][0], X)
        print(f"  {k:22s} {scores[k]:7.3f} px   {x_name} differs from the refined one by {mm:6.2f} mm {deg:5.2f} deg")
    print(f"refined: chain RMS {total_rms:.3f} px (per view max {max(rms):.3f}); {'board' if setup == 'eye_in_hand' else 'board on flange'} "
          f"pose spread {spread_mm:.2f} mm / {spread_deg:.3f} deg; largest flange rotation between views {rot_span:.0f} deg")
    if loo:
        print(f"leave-one-out: board pose prediction RMS {hold_mm:.2f} mm / {hold_deg:.3f} deg, reprojection "
              f"RMS {np.sqrt(np.mean([r['reprojection_rms_px'] ** 2 for r in loo])):.3f} px")
    print(f"{x_name} =\n{np.round(X, 5)}\n{z_name} =\n{np.round(Z, 5)}")
    suspicious = [v["index"] for v, r in zip(views, rms) if r > max(2.0, 3 * np.median(rms))]
    if suspicious:
        print(f"views with a large chain error (check them, --drop to leave out): {suspicious}")

    out = args.dataset / "solution"
    out.mkdir(exist_ok=True)
    result = {"setup": setup, x_name: X.tolist(), z_name: Z.tolist(),
              "frames": {"base": "iiwa_link_0", "flange": "iiwa_link_flange", "cam": "colour optical (x right, y down, z forward)",
                         "board": "OpenCV ChArUco (origin top-left corner, z into the board)", "convention": "T_a_b: p_a = T_a_b p_b"},
              "camera": {k: camera[k] for k in ("model", "name", "serial", "firmware") if k in camera}, "intrinsics": intr,
              "sdk_deprojection_check_px": grid_px, "board_print_scale": board.get("print_scale", [1.0, 1.0]),
              "views": len(views), "skipped": skipped, "dropped": args.drop,
              "chain_rms_px": total_rms, "board_pose_spread_mm": spread_mm, "board_pose_spread_deg": spread_deg,
              "holdout_translation_rms_mm": hold_mm, "holdout_rotation_rms_deg": hold_deg, "leave_one_out": loo,
              "largest_rotation_between_views_deg": rot_span,
              "methods": {k: {"chain_rms_px": scores[k], x_name: candidates[k][0].tolist(), z_name: candidates[k][1].tolist()}
                          for k in candidates}, "start_of_refinement": best}
    (out / "hand_eye_result.json").write_text(json.dumps(result, indent=1) + "\n")
    with open(out / "views.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "corners", "pnp_rms_px", "chain_rms_px", "distance_m", "q_range_deg"])
        for v, r in zip(views, rms):
            w.writerow([v["index"], len(v["ids"]), round(v["pnp_rms_px"], 4), round(r, 4),
                        round(float(np.linalg.norm(v["T_cb"][:3, 3])), 4), round(v["q_range_deg"], 4)])
    clab_dir = None
    if loo:  # the CLab files carry the leave-one-out errors
        clab_dir = write_clab(out / "clab", args.name or DEFAULT_NAME[setup], setup, X, Z, intr, hold_mm, hold_deg)
    if args.overlays:
        overlay(args.dataset, out / "overlays", setup, X, Z, views, intr)
    print(f"-> {out / 'hand_eye_result.json'}" + (f", {clab_dir}" if clab_dir else " (no CLab files without leave-one-out)"))
    return result


if __name__ == "__main__":
    main()
