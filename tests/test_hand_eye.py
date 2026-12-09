"""Synthetic end-to-end test of the hand-eye tools: board images rendered through the real FK and a
RealSense-like camera with inverse Brown-Conrady distortion, a dataset written in the recorder's
format, poses from calibration/poses.py (starting from one seed view and the CAD / mount guess, as on
the robot), then calibration/solve.py must recover the true camera mount, and its CLab files must load
with clab.cameras.calibration.load_calibrations. Also: the distortion helpers, the ChArUco corner
model against OpenCV, the 2-image probe -> estimate path.

Needs OpenCV >= 4.10 with aruco (4.8 misses corners in the probe views) and scipy; the CLab load check runs
only where clab is importable.
    pytest -q tests/test_hand_eye.py  (~1 min)
"""
import json
import sys

import cv2
import numpy as np
import pytest

from kuka_infra import paths  # noqa: E402
from kuka_infra.calibration import hand_eye as he  # noqa: E402

he.ensure_pyfri_importable()
from kuka_infra.calibration import poses as hp  # noqa: E402
from kuka_infra.calibration import solve as hs  # noqa: E402
from kuka_infra.fri.guard import flange_pose  # noqa: E402

D405 = {"width": 848, "height": 480, "fx": 435.70, "fy": 435.07, "ppx": 424.69, "ppy": 240.00,
        "model": "distortion.inverse_brown_conrady", "coeffs": [-0.0544, 0.0602, -0.0001, 0.0013, -0.0203]}
# D455 at the recorder's 1280 x 720 (the 848 x 480 factory values scaled): at 0.65 m the 25 mm squares are
# 25 px wide; at 848 x 480 they are 17 px and the markers are not found reliably
D455 = {"width": 1280, "height": 720, "fx": 644.2, "fy": 643.6, "ppx": 644.8, "ppy": 355.8,
        "model": "distortion.inverse_brown_conrady", "coeffs": [-0.0556, 0.0642, 0.0002, 0.0010, -0.0209]}
HOME = np.radians([0, 30, 0, -90, 0, 60, 0])
MOUNT = json.loads(paths.data("tool", "board_mount_clip.json").read_text())


def board_texture(board, px_per_m=6000, plate=0.19):
    """Grey-level texture of the board on a white plate; returns (image, px_per_m, offset_m)."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board["dictionary"]))
    b = cv2.aruco.CharucoBoard((board["squares_x"], board["squares_y"]), board["square_length"], board["marker_length"], d)
    side = board["squares_x"] * board["square_length"]
    img = b.generateImage((int(round(side * px_per_m)),) * 2, marginSize=0, borderBits=1)
    margin = int(round((plate - side) / 2 * px_per_m))
    return cv2.copyMakeBorder(img, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255), px_per_m, margin / px_per_m


def render(T_cb, intr, texture, ss=2):
    """Exact distorted rendering: every (super-sampled) pixel's ray, undistorted with the inverse
    Brown-Conrady polynomial, intersected with the board plane, textured, then box-filtered."""
    img, ppm, off = texture
    W, H = intr["width"] * ss, intr["height"] * ss
    u, v = np.meshgrid((np.arange(W) + 0.5) / ss - 0.5, (np.arange(H) + 0.5) / ss - 0.5)
    xd = np.c_[((u - intr["ppx"]) / intr["fx"]).ravel(), ((v - intr["ppy"]) / intr["fy"]).ravel()]
    xu = he.undistort_normalized(xd, intr["coeffs"], intr["model"])
    d = np.c_[xu, np.ones(len(xu))]
    R, t = T_cb[:3, :3], T_cb[:3, 3]
    s = (R[:, 2] @ t) / (d @ R[:, 2])
    p = (d * s[:, None] - t) @ R  # board coordinates
    mx = ((p[:, 0] + off) * ppm - 0.5).astype(np.float32)
    my = ((p[:, 1] + off) * ppm - 0.5).astype(np.float32)
    mx[s <= 0] = -10
    out = cv2.remap(img, mx.reshape(H, W), my.reshape(H, W), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=110)
    return cv2.resize(out, (intr["width"], intr["height"]), interpolation=cv2.INTER_AREA)


def new_dataset(path, setup, intr, board, mount=None):
    path.mkdir(parents=True)
    (path / "images").mkdir()
    grid = {"pixels": [[u, v] for v in range(0, intr["height"], 40) for u in range(0, intr["width"], 40)]}
    grid["normalized"] = he.pixels_to_normalized(grid["pixels"], intr).tolist()  # stands in for librealsense
    model = "D405" if setup == "eye_in_hand" else "D455"
    (path / f"camera_{model}.json").write_text(json.dumps({"model": model, "name": f"Intel RealSense {model}",
                                                           "serial": "synthetic", "color": intr, "deprojection_grid": grid}))
    meta = {"setup": setup, "camera_model": model, "camera_file": f"camera_{model}.json", "mount": mount,
            "board": {k: v for k, v in board.items() if k not in ("corners", "outline", "center")}}
    (path / "meta.json").write_text(json.dumps(meta))


def add_sample(path, index, q, image, board, intr, detect):
    name = f"images/{index:03d}_color.png"
    cv2.imwrite(str(path / name), image)
    ids, px = detect(image)
    reply = {"index": index, "corners": int(len(ids)), "files": {"color": name}}
    reply.update(he.quick_board_pose(ids, px, board, intr))
    p, R = flange_pose(q)
    sample = {"index": index, "accepted": True, "mode": "synthetic", "q_rad": list(q), "q_std_deg": [0.0] * 7,
              "q_range_deg": [0.0] * 7, "T_base_flange": he.pose_to_list(he.make_T(R, p)), "camera_reply": reply}
    with open(path / "samples.jsonl", "a") as f:
        f.write(json.dumps(sample) + "\n")
    return reply


def look_at(eye, target, up=(0, 0, 1.0)):
    """Camera (optical frame) at eye looking at target."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return he.make_T(np.c_[x, np.cross(z, x), z], eye)


def run_poses(dataset, extra=()):
    sys.argv = ["hand_eye_poses.py", str(dataset), *extra]
    hp.main()
    name = "poses_probe.json" if "--probe" in extra else "poses.json"
    return [np.radians(p) for p in json.loads((dataset / name).read_text())["poses_deg"]]


def test_distortion_helpers_and_board_model():
    rng = np.random.default_rng(1)
    xy = rng.uniform(-1, 1, (500, 2))
    for model in ("distortion.inverse_brown_conrady", "distortion.brown_conrady"):
        back = he.undistort_normalized(he.distort_normalized(xy, D405["coeffs"], model), D405["coeffs"], model)
        assert np.abs(back - xy).max() < 1e-12
    # inverse model = librealsense 2.55: projection is the polynomial with the tangential terms on the radially
    # scaled coordinates (pyrealsense2 rs2_project_point_to_pixel, D405 colour), and
    # deprojection its inverse
    coeffs = [-0.054787538945674896, 0.06388674676418304, 0.00029941514367237687, 0.000606013520155102,
              -0.02185656689107418]
    sdk_projection = {(0.6, -0.4): (0.5920268215491704, -0.3943187629071045),  # SDK pixels, normalised (float32)
                      (-0.9, 0.5): (-0.8875719570374758, 0.4937697330334616)}
    for (x, y), d in sdk_projection.items():
        assert np.allclose(he.distort_normalized([[x, y]], coeffs, D405["model"]), [d], atol=1e-6)
        assert np.allclose(he.undistort_normalized([d], coeffs, D405["model"]), [[x, y]], atol=1e-6)
    board = he.load_board()
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    cv_board = cv2.aruco.CharucoBoard((7, 7), 0.025, 0.018, d)
    assert np.allclose(board["corners"], cv_board.getChessboardCorners(), atol=1e-7)
    stretched = he.board_geometry(he.load_board(), [1.0, 151 / 150])  # caliper: 6 squares 150.0 / 151.0 mm
    assert np.allclose(stretched["corners"][:, 0], board["corners"][:, 0])
    assert np.allclose(stretched["corners"][:, 1], board["corners"][:, 1] * 151 / 150)
    assert np.allclose(stretched["center"], [0.0875, 0.0875 * 151 / 150, 0])
    mx, my = he.rectify_maps(D405)
    assert mx.shape == (480, 848) and abs(mx[240, 424] - 424) < 0.5


def _eye_in_hand_truth():
    X_true = hp.d405_guess() @ he.make_T(he.axis_angle_R([0.3, 1, 0.2], np.radians(4)), [0.004, -0.006, 0.003])
    X_true = X_true @ he.make_T(he.axis_angle_R([0, 0, 1], np.radians(90)))  # camera roll unknown to the guess
    centre = np.array([0.56, 0.04, 0.003])
    R_board = he.axis_angle_R([0, 0, 1], np.radians(25)) @ np.diag([1.0, -1, -1])  # printed side up
    T_b_board = he.make_T(R_board, centre - R_board @ he.load_board()["center"])
    return X_true, T_b_board, centre


def test_eye_in_hand_end_to_end(tmp_path):
    board = he.load_board()
    X_true, T_b_board, centre = _eye_in_hand_truth()
    texture, detect = board_texture(board), he.charuco_detector(board)
    seed_cam = look_at(centre + [-0.12, 0.03, 0.30], centre, up=(0, 1.0, 0))  # near home, looking forward-down
    q_seed = hp.ik(seed_cam @ he.inv_T(X_true), HOME)
    assert q_seed is not None
    data = tmp_path / "wrist"
    new_dataset(data, "eye_in_hand", D405, board)

    def shoot(index, q):
        p, R = flange_pose(q)
        T_cb = he.inv_T(he.make_T(R, p) @ X_true) @ T_b_board
        return add_sample(data, index, q, render(T_cb, D405, texture), board, D405, detect)
    assert shoot(0, q_seed)["corners"] == 36
    poses = run_poses(data, ["--n", "16"])
    assert len(poses) >= 14
    seen = [shoot(k + 1, q)["corners"] for k, q in enumerate(poses)]
    assert min(seen) >= 24, f"generated views must keep the board in the image: {seen}"  # 36 when fully seen; tilted views lose a few
    result = hs.main([str(data)])
    mm, deg = hs.pose_error(np.asarray(result["T_flange_cam"]), X_true)
    bmm, bdeg = hs.pose_error(np.asarray(result["T_base_board"]), T_b_board)
    print(f"eye_in_hand error: camera {mm:.3f} mm {deg:.4f} deg, board {bmm:.3f} mm {bdeg:.4f} deg")
    assert mm < 1.0 and deg < 0.1 and bmm < 1.0 and bdeg < 0.1
    assert result["chain_rms_px"] < 0.5 and result["holdout_translation_rms_mm"] < 3.0
    _check_clab(data / "solution/clab", "wrist_d405", "iiwa_link_flange", X_true)


def test_eye_to_hand_with_probe(tmp_path):
    board = he.load_board()
    T_fb_true = np.asarray(MOUNT["T_flange_board_guess"]) @ he.make_T(he.axis_angle_R([1, 0.5, 0], np.radians(6)), [0.01, 0.004, -0.012])
    cam = look_at(np.array([1.25, -0.35, 0.70]), np.array([0.55, 0.0, 0.30]))  # D455 at the cell's far side
    texture, detect = board_texture(board), he.charuco_detector(board)
    # seed: board 0.65 m in front of the camera, facing it, flange found by IK
    centre = cam[:3, 3] + 0.65 * cam[:3, 2]
    R_board = cam[:3, :3] @ he.axis_angle_R([1, 0, 0], np.radians(15))  # z into the board, roughly away from the camera
    T_b_board = he.make_T(R_board, centre - R_board @ board["center"])
    q_seed = hp.ik(T_b_board @ he.inv_T(T_fb_true), HOME, iters=600)
    assert q_seed is not None
    data = tmp_path / "env"
    new_dataset(data, "eye_to_hand", D455, board, MOUNT)

    def shoot(index, q):
        p, R = flange_pose(q)
        T_cb = he.inv_T(cam) @ he.make_T(R, p) @ T_fb_true
        return add_sample(data, index, q, render(T_cb, D455, texture), board, D455, detect)
    assert shoot(0, q_seed)["corners"] == 36
    probes = run_poses(data, ["--probe"])
    assert len(probes) >= 4
    assert min(shoot(k + 1, q)["corners"] for k, q in enumerate(probes)) >= 30
    poses = run_poses(data, ["--n", "16"])
    assert len(poses) >= 12
    seen = [shoot(len(probes) + k + 1, q)["corners"] for k, q in enumerate(poses)]
    assert min(seen) >= 24, seen
    result = hs.main([str(data)])
    mm, deg = hs.pose_error(np.asarray(result["T_base_cam"]), cam)
    fmm, fdeg = hs.pose_error(np.asarray(result["T_flange_board"]), T_fb_true)
    print(f"eye_to_hand error: camera {mm:.3f} mm {deg:.4f} deg, board on flange {fmm:.3f} mm {fdeg:.4f} deg")
    assert mm < 2.0 and deg < 0.1 and fmm < 2.0 and fdeg < 0.1
    _check_clab(data / "solution/clab", "env_d455", "iiwa_link_0", cam)


def _check_clab(directory, name, parent, T_true):
    clab = pytest.importorskip("clab.cameras.calibration")
    (camera,) = clab.load_calibrations(directory)
    assert camera.name == name and camera.parent_frame == parent
    mm, deg = hs.pose_error(np.asarray(camera.parent_from_optical), T_true)
    assert mm < 2.0 and deg < 0.1
