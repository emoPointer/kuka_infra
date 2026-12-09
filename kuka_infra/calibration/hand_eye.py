"""Shared pieces of the hand-eye tools: ChArUco board model, RealSense distortion, rigid transforms,
dataset files. numpy only (Python 3.8); OpenCV is imported only by the detection helpers.

Distortion. RealSense colour streams report "inverse Brown-Conrady" coefficients (k1 k2 p1 p2 k3).
Despite the name, librealsense 2.55 treats them as a FORWARD model: rs2_project_point_to_pixel
distorts undistorted coordinates with the polynomial, radial factor first and the tangential terms on
the radially scaled coordinates (_rs), and rs2_deproject_pixel_to_point inverts it by iteration
(measured 2026-10-29 with the D405's coefficients: both match _rs and its inverse to 0.0001 px; the
polynomial applied to the distorted coordinates, as older SDK documentation describes, is 19 px off
at the image corners; OpenCV's forward model, _bc, is 0.02 px off). Detected corners are undistorted
this way and then used with K and zero distortion. The camera process also stores the SDK's own
deprojection of a pixel grid, so the solver checks this convention against librealsense
(check_deprojection_grid) before solving.

Frames: T_a_b maps points from frame b into frame a (p_a = T_a_b p_b). Robot base = iiwa_link_0,
flange = iiwa_link_flange (fri/guard.py FK = lbr-stack URDF), camera = colour optical frame
(x right, y down, z forward), board = OpenCV ChArUco frame (origin at the top-left board corner,
x along the squares, y down the rows, z into the board).
"""
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

from kuka_infra import paths

BOARD_NAME = "charuco_a4_7x7_25mm.json"
BOARD_FILES = [paths.data("calibration", BOARD_NAME)]


# ---- board ----------------------------------------------------------------------------------
def load_board(path=None):
    """Board spec (the JSON written by scripts/make_charuco_board.py) with corner geometry added."""
    path = Path(path) if path else next(p for p in BOARD_FILES if p.exists())
    return board_geometry(json.loads(Path(path).read_text()))


def board_geometry(spec, print_scale=None):
    """Board spec dict (squares_x/y, square_length, ...) with corners, outline and centre added.
    print_scale (or spec["print_scale"]): [printed / designed length] along board x and y, measured
    with a caliper (printers scale the two page directions differently); the corner model is
    stretched by it, detection keeps the designed board (a fraction of a percent does not matter there)."""
    spec = dict(spec)
    if print_scale is not None:
        spec["print_scale"] = [float(v) for v in print_scale]
    kx, ky = spec.get("print_scale", (1.0, 1.0))
    sx, sy, sq = spec["squares_x"], spec["squares_y"], spec["square_length"]
    k = np.arange((sx - 1) * (sy - 1))
    spec["corners"] = np.c_[(k % (sx - 1) + 1) * sq * kx, (k // (sx - 1) + 1) * sq * ky, np.zeros(len(k))]  # OpenCV >= 4.6 order
    w, h = sx * sq * kx, sy * sq * ky
    spec["outline"] = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], dtype=float)
    spec["center"] = np.array([w / 2, h / 2, 0.0])
    return spec


def charuco_detector(spec):
    """Function gray image -> (corner ids, Nx2 pixel corners) for this board, OpenCV 4.2 or >= 4.7."""
    import cv2
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, spec["dictionary"]))
    sx, sy, sq, mk = spec["squares_x"], spec["squares_y"], spec["square_length"], spec["marker_length"]
    if hasattr(aruco, "CharucoDetector"):
        board = aruco.CharucoBoard((sx, sy), sq, mk, dictionary)
        board.setLegacyPattern(bool(spec.get("legacy_pattern", False)))
        detector = aruco.CharucoDetector(board)

        def detect(gray):
            corners, ids, _, _ = detector.detectBoard(gray)
            return _pack(ids, corners)
    else:  # OpenCV 4.2 (the robot PC's system python): same pattern for an odd number of rows
        if sy % 2 == 0 and not spec.get("legacy_pattern", False):
            raise ValueError("OpenCV < 4.6 draws even-row boards in the legacy pattern")
        board = aruco.CharucoBoard_create(sx, sy, sq, mk, dictionary)
        params = aruco.DetectorParameters_create()

        def detect(gray):
            markers, marker_ids, _ = aruco.detectMarkers(gray, dictionary, parameters=params)
            if marker_ids is None or len(marker_ids) == 0:
                return _pack(None, None)
            _, corners, ids = aruco.interpolateCornersCharuco(markers, marker_ids, gray, board)
            if ids is None or len(ids) == 0:
                return _pack(None, None)
            # OpenCV < 4.6 numbers the corner rows from the board's bottom edge (its y axis points up);
            # renumber them as >= 4.7 does (same pixels, checked with 4.2 against 4.14)
            ids = np.asarray(ids, dtype=int).ravel()
            ids = (sy - 2 - ids // (sx - 1)) * (sx - 1) + ids % (sx - 1)
            return _pack(ids, corners)
    return detect


def _pack(ids, corners):
    if ids is None or corners is None or len(ids) == 0:
        return np.zeros(0, dtype=int), np.zeros((0, 2))
    return np.asarray(ids, dtype=int).ravel(), np.asarray(corners, dtype=float).reshape(-1, 2)


# ---- RealSense distortion ---------------------------------------------------------------------
def _bc(x, y, c):
    """OpenCV / librealsense brown_conrady: undistorted -> distorted."""
    k1, k2, p1, p2, k3 = c
    r2 = x * x + y * y
    f = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    return x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * f + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)


def _rs(x, y, c):
    """librealsense inverse_brown_conrady projection: undistorted -> distorted, tangential terms on the
    radially scaled coordinates (r2 of the undistorted ones)."""
    k1, k2, p1, p2, k3 = c
    r2 = x * x + y * y
    f = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    x, y = x * f, y * f
    return x + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)


def _inverse(forward, x, y, c, iterations=20):
    """(a, b) with forward(a, b) = (x, y), Newton with a numerical Jacobian (well within 1e-12 here)."""
    a, b = np.array(x, dtype=float), np.array(y, dtype=float)
    h = 1e-7
    for _ in range(iterations):
        fx, fy = forward(a, b, c)
        ex, ey = fx - x, fy - y
        ax, ay = forward(a + h, b, c)
        bx, by = forward(a, b + h, c)
        j11, j21, j12, j22 = (ax - fx) / h, (ay - fy) / h, (bx - fx) / h, (by - fy) / h
        det = j11 * j22 - j12 * j21
        a, b = a - (j22 * ex - j12 * ey) / det, b - (-j21 * ex + j11 * ey) / det
    return a, b


def is_inverse_model(model):
    return "inverse" in str(model).lower()


def _forward(model):
    return _rs if is_inverse_model(model) else _bc


def undistort_normalized(xy, coeffs, model="inverse_brown_conrady"):
    """Distorted -> undistorted normalised image coordinates (N x 2), as rs2_deproject_pixel_to_point."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    c = list(coeffs) + [0.0] * (5 - len(coeffs))
    if not any(c) or "none" in str(model).lower():
        return xy.copy()
    x, y = _inverse(_forward(model), xy[:, 0], xy[:, 1], c)
    return np.c_[x, y]


def distort_normalized(xy, coeffs, model="inverse_brown_conrady"):
    """Undistorted -> distorted normalised image coordinates (N x 2), as rs2_project_point_to_pixel."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    c = list(coeffs) + [0.0] * (5 - len(coeffs))
    if not any(c) or "none" in str(model).lower():
        return xy.copy()
    x, y = _forward(model)(xy[:, 0], xy[:, 1], c)
    return np.c_[x, y]


def camera_matrix(intr):
    return np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1.0]])


def pixels_to_normalized(uv, intr):
    """Pixels -> undistorted normalised coordinates with the camera's own distortion model."""
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    xd = np.c_[(uv[:, 0] - intr["ppx"]) / intr["fx"], (uv[:, 1] - intr["ppy"]) / intr["fy"]]
    return undistort_normalized(xd, intr["coeffs"], intr["model"])


def project(points_cam, intr, distort=True):
    """Camera-frame points (N x 3) -> pixels (N x 2), with the camera's distortion unless distort=False."""
    p = np.asarray(points_cam, dtype=float).reshape(-1, 3)
    xy = p[:, :2] / p[:, 2:3]
    if distort:
        xy = distort_normalized(xy, intr["coeffs"], intr["model"])
    return np.c_[xy[:, 0] * intr["fx"] + intr["ppx"], xy[:, 1] * intr["fy"] + intr["ppy"]]


def check_deprojection_grid(grid, intr):
    """Largest difference [px] between this module's undistortion and librealsense's deprojection
    stored by the camera process (grid: dict with 'pixels' N x 2 and 'normalized' N x 2)."""
    ours = pixels_to_normalized(grid["pixels"], intr)
    return float(np.abs((ours - np.asarray(grid["normalized"])) * [intr["fx"], intr["fy"]]).max())


# ---- rigid transforms ---------------------------------------------------------------------
def make_T(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = np.ravel(t)
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def rotvec_to_R(v):
    v = np.asarray(v, dtype=float).ravel()
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def R_to_rotvec(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    angle = math.acos(c)
    if angle < 1e-9:
        return np.zeros(3)
    if angle > math.pi - 1e-6:  # near 180 deg: axis from the symmetric part
        w, v = np.linalg.eigh((R + R.T) / 2)
        return v[:, np.argmax(w)] * angle
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(angle))
    return axis * angle


def rotation_deg(R):
    """Rotation angle of R [deg]."""
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def axis_angle_R(axis, angle):
    axis = np.asarray(axis, dtype=float)
    return rotvec_to_R(axis / np.linalg.norm(axis) * angle)


def rotation_spread_deg(rotations):
    """Singular values [deg] of the rotation vectors of R_0^T R_i: how much, and about how many
    independent axes, the samples rotate (hand-eye wants the second value well above ~10 deg)."""
    if len(rotations) < 2:
        return [0.0, 0.0, 0.0]
    V = np.array([R_to_rotvec(rotations[0].T @ R) for R in rotations[1:]])
    return (np.degrees(np.linalg.svd(V, compute_uv=False)) / math.sqrt(len(V))).tolist() + [0.0] * (3 - min(3, len(V)))


# ---- dataset ------------------------------------------------------------------------------
def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_dataset(directory):
    """(meta, camera record, accepted samples) of a recorder dataset directory."""
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text())
    camera = json.loads((directory / meta["camera_file"]).read_text())
    samples = [s for s in read_jsonl(directory / "samples.jsonl") if s.get("accepted")]
    return meta, camera, samples


def pose_to_list(T):
    return [list(map(float, row)) for row in T]


# ---- rough hand-eye (numpy only; the pose generator's estimate, the solver's cross-check) -------
def solve_ax_xb(As, Bs):
    """X with A_k X = X B_k (4x4 lists): rotation from the rotation vectors (Park & Martin, Kabsch
    form), translation by linear least squares."""
    alpha = np.array([R_to_rotvec(A[:3, :3]) for A in As])
    beta = np.array([R_to_rotvec(B[:3, :3]) for B in Bs])
    U, _, Vt = np.linalg.svd(beta.T @ alpha)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    M = np.vstack([A[:3, :3] - np.eye(3) for A in As])
    rhs = np.concatenate([R @ B[:3, 3] - A[:3, 3] for A, B in zip(As, Bs)])
    return make_T(R, np.linalg.lstsq(M, rhs, rcond=None)[0])


def motion_pairs(setup, T_bf, T_cb):
    """(A_k, B_k) for A X = X B from flange poses T_base_flange and board poses T_cam_board.
    eye_in_hand: X = T_flange_cam; eye_to_hand: X = T_flange_board."""
    As, Bs = [], []
    for i in range(len(T_bf)):
        for j in range(i + 1, len(T_bf)):
            As.append(inv_T(T_bf[j]) @ T_bf[i])
            Bs.append(T_cb[j] @ inv_T(T_cb[i]) if setup == "eye_in_hand" else inv_T(T_cb[j]) @ T_cb[i])
    return As, Bs


def rough_hand_eye(setup, T_bf, T_cb):
    """(X, Z): eye_in_hand X = T_flange_cam, Z = T_base_board; eye_to_hand X = T_flange_board,
    Z = T_base_cam (Z averaged over the views by a rotation SVD and a mean translation)."""
    X = solve_ax_xb(*motion_pairs(setup, T_bf, T_cb))
    Zs = [A @ X @ B if setup == "eye_in_hand" else A @ X @ inv_T(B) for A, B in zip(T_bf, T_cb)]
    U, _, Vt = np.linalg.svd(sum(Z[:3, :3] for Z in Zs))
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return X, make_T(R, np.mean([Z[:3, 3] for Z in Zs], axis=0))


def ensure_pyfri_importable():
    """Let offline tools import fri_move / hand_eye_record where pyfri is not installed (planning
    only: a stand-in module whose LBRClient is a plain class; nothing can connect)."""
    try:
        import pyfri  # noqa: F401
    except ImportError:
        sys.modules["pyfri"] = types.SimpleNamespace(LBRClient=object, FRI_CLIENT_VERSION="none (offline)")


def quick_board_pose(ids, corners, board, intr, min_corners=6):
    """Board pose from detected corners (undistorted with the camera's model, then PnP with zero
    distortion) as the fields the camera process reports, or {} with too few corners."""
    import cv2
    if len(ids) < min_corners:
        return {}
    obj = board["corners"][ids]
    xy = pixels_to_normalized(corners, intr)
    ok, rvec, tvec = cv2.solvePnP(obj, xy.reshape(-1, 1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return {}
    proj, _ = cv2.projectPoints(obj, rvec, tvec, np.eye(3), None)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - xy) ** 2, 1))) * intr["fx"])
    R, t = rotvec_to_R(rvec.ravel()), tvec.ravel()
    centre = R @ board["center"] + t
    return {"board_rvec": rvec.ravel().tolist(), "board_tvec": t.tolist(), "board_rms_px": rms,
            "board_center_cam_m": centre.tolist(), "board_distance_m": float(np.linalg.norm(centre)),
            "board_tilt_deg": float(np.degrees(np.arccos(min(1.0, abs(R[:, 2] @ centre) / np.linalg.norm(centre)))))}


def rectify_maps(intr):
    """cv2.remap maps (float32) that undistort a colour image to the same K with zero distortion,
    the pinhole camera CLab renders: rectified = cv2.remap(image, *rectify_maps(intr), cv2.INTER_LINEAR)."""
    u, v = np.meshgrid(np.arange(intr["width"], dtype=float), np.arange(intr["height"], dtype=float))
    xu = np.c_[((u - intr["ppx"]) / intr["fx"]).ravel(), ((v - intr["ppy"]) / intr["fy"]).ravel()]
    xd = distort_normalized(xu, intr["coeffs"], intr["model"])
    shape = (intr["height"], intr["width"])
    return ((xd[:, 0] * intr["fx"] + intr["ppx"]).reshape(shape).astype(np.float32),
            (xd[:, 1] * intr["fy"] + intr["ppy"]).reshape(shape).astype(np.float32))
