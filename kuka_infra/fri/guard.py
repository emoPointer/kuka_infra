"""Layer-2 workspace guard for the iiwa FRI clients: keep the arm inside a box (numpy only).

Every client cycle, independently of the controller, the guard maps the measured joints to
check points and decides what may be sent. Boundaries: x/y box and a far arc (reach: horizontal
distance from the base axis sqrt(x^2 + y^2) <= r_max) for the TCP; floor z >= z_min for
the lowest hull vertex of iiwa_link_2..7, the media flange and (tool=True, the default since
2026-10-29) the tool body: coupling + 2F-85 body, knuckles and outer fingers + D405 mount + D405,
revolved about the flange axis so any mounting rotation is covered. The fingertips ("fingers":
inner fingers + pads at every opening) and the TCP have their own, lower floor with a soft band
(finger_floor), so the fingers may touch the table while the body and camera may not. With the
tool the TCP is the 2F-85 fingertip pad centre with the fingers closed (TOOL_TCP); tool=False is
the bare flange (its floor is z_min).
Each boundary has a band outside it (band_xy, band_floor):
  inside       nothing happens: no force anywhere inside the boundaries
  in the band  a spring-damper force pushes the point back towards the boundary; the joint
               torque J^T F is returned for torque clients to add to their command
  hard limit   (boundary + band) a point beyond it, or one whose stopping distance at its
               current outward speed (t_react plus braking at a_stop) would carry it beyond,
               freezes the guard. The freeze latches until reset() finds every point back
               inside its boundary; retreat_step() gives the joint increments that move the
               holding position back in (to `clearance` inside).
  clamp_target put a TCP target inside the boundaries (for planners/OSC goals).
  check_path   the same checks along a planned joint trajectory.
The caller turns a freeze into holding the measured position at the freeze (q_cmd = anchor,
zero extra torque). Kinematics: lbr-stack iiwa7_r800.urdf (base iiwa_link_0, flange
iiwa_link_flange = Sunrise getFlange()). Check points: iiwa7_guard_points.npz from
calibration/guard_points.py. Python 3.8 compatible (runs in the FRI environment).
"""
from collections import namedtuple

import numpy as np

from kuka_infra import paths

# lbr-stack iiwa7_r800.urdf: joint origins (all rpy 0) and axes; flange = iiwa_link_flange (KUKA media flange)
JOINT_XYZ = np.array([[0, 0, 0.1475], [0, -0.0105, 0.1925], [0, 0.0105, 0.2075], [0, 0.0105, 0.1925],
                      [0, -0.0105, 0.2075], [0, -0.0707, 0.1925], [0, 0.0707, 0.091]])
JOINT_AXIS = [("z", 1), ("y", 1), ("z", 1), ("y", -1), ("z", 1), ("y", 1), ("z", 1)]
FLANGE_XYZ = np.array([0, 0, 0.035 + 0.026])
Q_LIMIT = np.radians([170, 120, 170, 120, 170, 120, 175])
# frame index in link_frames(): iiwa_link_1..7 -> 0..6, iiwa_link_flange -> 7
BODY_FRAMES = {"link_2": 1, "link_3": 2, "link_4": 3, "link_5": 4, "link_6": 5, "link_7": 6, "flange": 7,
               "tool": 7, "fingers": 7}
# 2F-85 fingertip pad centre, fingers closed, in iiwa_link_flange: CAD 188 mm (13.9 mm coupling + 174 mm)
# moved with the fingers to the measured tips (make_guard_points.FINGER_SHIFT_MM, -33.2 mm)
TOOL_TCP = (0.0, 0.0, 0.155)
POINTS_FILE = paths.data("dynamics", "guard_points.npz")
# Cell workspace (docs/safety.md): TCP x/y box, far arc and floor in iiwa_link_0 [m].
# Near edge x = 0.400: the closest the TCP gets with the gripper pointing down at the table (J4 at its
# 120 deg limit, J3 = J5 = 0: 399 mm from z = 8.5 to 50 mm); y = +-0.611, the taught side limits; far arc
# r = 0.760: the D455 stands at x 0.853 m. No x_max line.
WORKSPACE_X = (0.400, np.inf)
WORKSPACE_Y = (-0.611, 0.611)
WORKSPACE_R = 0.760
TABLE_Z = -0.010  # table top (bare-flange touches read -4 .. -8 mm)
FLOOR_Z = 0.0  # tool body, camera, flange and links 2-7 keep 10 mm above the table
BAND_XY = 0.03  # wall band outside the x/y box and the far arc
BAND_FLOOR = 0.0  # no wall below the body floor
# fingertips and TCP (they may touch the table): floor at the table, then a 15 mm wall band.
# The points assume closed fingers (14 mm lower than open): closed tips touch the table without any force;
# open tips reach it about 14 mm into the band (wall ~20 N up).
FINGER_FLOOR = (TABLE_Z, 0.015)  # (z_min, band) [m]

GuardStatus = namedtuple("GuardStatus", "frozen reason tau_wall margins")


def _rot(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def link_frames(q):
    """Rotations and origins of iiwa_link_1..7 and iiwa_link_flange, and the 7 joint axes (base frame)."""
    R, p = np.eye(3), np.zeros(3)
    rots, origins, axes = [], [], []
    for xyz, (axis, sign), qi in zip(JOINT_XYZ, JOINT_AXIS, q):
        p = p + R @ xyz
        axes.append(sign * R[:, 2 if axis == "z" else 1])
        R = R @ _rot(axis, sign * qi)
        rots.append(R)
        origins.append(p)
    rots.append(R)
    origins.append(p + R @ FLANGE_XYZ)
    return rots, origins, axes


def flange_pose(q):
    """Flange position [m] and rotation in the robot base frame."""
    rots, origins, _ = link_frames(q)
    return origins[7], rots[7]


def point_jacobian(origins, axes, point, frame):
    """3x7 linear Jacobian of a point fixed to frame `frame` (joints 1..frame+1 move it)."""
    n = min(frame + 1, 7)
    J = np.zeros((3, 7))
    J[:, :n] = np.cross(np.asarray(axes[:n]), point - np.asarray(origins[:n])).T  # one call: np.cross is slow per vector
    return J


class WorkspaceGuard:
    def __init__(self, x=WORKSPACE_X, y=WORKSPACE_Y, z_min=FLOOR_Z, r_max=WORKSPACE_R, finger_floor=FINGER_FLOOR,
                 tool=True, tcp=None, band_xy=BAND_XY,
                 band_floor=BAND_FLOOR, k_wall=1500.0, d_wall=40.0, f_wall_max=60.0, a_stop=1.0, t_react=0.02,
                 points_file=POINTS_FILE):
        data = np.load(points_file)
        self.bodies = [(name, frame, data[name]) for name, frame in BODY_FRAMES.items()
                       if tool or name not in ("tool", "fingers")]
        self.x, self.y, self.z_min, self.r_max = tuple(x), tuple(y), z_min, r_max  # r_max None: no arc
        self.tcp = np.asarray(TOOL_TCP if tcp is None and tool else (0.0, 0.0, 0.0) if tcp is None else tcp,
                              dtype=float)
        self.band_xy, self.band_floor = band_xy, band_floor
        # (z_min, band) of the fingers and the TCP; None or no tool: the common floor
        self.finger_floor = tuple(finger_floor) if tool and finger_floor is not None else (z_min, band_floor)
        self.k_wall, self.d_wall, self.f_wall_max = k_wall, d_wall, f_wall_max
        self.a_stop, self.t_react = a_stop, t_react
        self.frozen, self.reason = False, ""

    def _checks(self, q, qd):
        """(label, margin to the boundary [m] (positive inside), band, outward speed [m/s], 3x7 Jacobian,
        inward normal) for every boundary."""
        rots, origins, axes = link_frames(q)
        tcp = origins[7] + rots[7] @ self.tcp
        J_tcp = point_jacobian(origins, axes, tcp, 7)
        bxy, bz = self.band_xy, self.band_floor
        fz, fb = self.finger_floor
        limits = [("TCP x_min", tcp[0] - self.x[0], bxy, J_tcp, np.array([1.0, 0, 0])),
                  ("TCP x_max", self.x[1] - tcp[0], bxy, J_tcp, np.array([-1.0, 0, 0])),
                  ("TCP y_min", tcp[1] - self.y[0], bxy, J_tcp, np.array([0, 1.0, 0])),
                  ("TCP y_max", self.y[1] - tcp[1], bxy, J_tcp, np.array([0, -1.0, 0])),
                  ("TCP floor", tcp[2] - fz, fb, J_tcp, np.array([0, 0, 1.0]))]
        limits = [limit for limit in limits if np.isfinite(limit[1])]  # an infinite side is no boundary
        if self.r_max is not None:
            r = np.hypot(tcp[0], tcp[1])
            limits.append(("TCP reach", self.r_max - r, bxy, J_tcp, -np.r_[tcp[:2], 0.0] / max(r, 1e-9)))
        for name, frame, local in self.bodies:
            low = local[np.argmin(local @ rots[frame][2])] @ rots[frame].T + origins[frame]  # heights only, then one point
            floor, band = (fz, fb) if name == "fingers" else (self.z_min, bz)
            limits.append((f"{name} floor", low[2] - floor, band, point_jacobian(origins, axes, low, frame),
                           np.array([0, 0, 1.0])))
        return [(label, margin, band, max(0.0, -n @ (J @ qd)), J, n) for label, margin, band, J, n in limits]

    def _stop_distance(self, v_out):
        return v_out * self.t_react + v_out ** 2 / (2 * self.a_stop)

    def update(self, q, qd):
        """Check measured joints (rad) and joint velocities (rad/s); freeze or return wall torques."""
        q, qd = np.asarray(q, dtype=float), np.asarray(qd, dtype=float)
        checks = self._checks(q, qd)
        margins = {label: margin for label, margin, _, _, _, _ in checks}
        if not self.frozen:
            for label, margin, band, v_out, _, _ in checks:
                if margin < -band:
                    self.frozen, self.reason = True, f"{label}: {-margin * 1000:.0f} mm outside"
                elif margin + band < self._stop_distance(v_out):
                    self.frozen, self.reason = True, (f"{label}: {v_out:.2f} m/s would stop "
                                                      f"{(self._stop_distance(v_out) - margin) * 1000:.0f} mm outside")
                if self.frozen:
                    break
        tau = np.zeros(7)
        if not self.frozen:
            for label, margin, band, v_out, J, n in checks:
                if margin < 0:
                    force = min(self.f_wall_max, self.k_wall * -margin + self.d_wall * v_out)
                    tau += J.T @ (force * n)
        return GuardStatus(self.frozen, self.reason, tau, margins)

    def reset(self, q):
        """Whether every check point is inside its boundary; if so, also clear a freeze. A guard that
        never froze still answers False outside, so callers can use it before floating."""
        inside = all(margin >= 0 for _, margin, _, _, _, _ in self._checks(np.asarray(q, dtype=float), np.zeros(7)))
        if inside:
            self.frozen, self.reason = False, ""
        return inside

    def retreat_step(self, q, dt, speed=0.01, clearance=0.005, max_step=np.radians(0.02)):
        """Joint increment for one cycle of dt that moves every point closer than `clearance` to (or
        outside) its boundary back in at `speed` [m/s]; zeros once all are at least `clearance` inside,
        so a retreat ends clearly inside rather than on the boundary. The TCP moves straight back along
        the inward normals of its violated boundaries, and straight up if a point that moves with the
        flange (tool, flange, links 6-7) is low; then the flange orientation is held, since tilting
        cannot lift the revolved tool hull (its other side drops). A low link 2-5 moves up with the TCP
        held (orientation free). Damped least squares, scaled down as a whole (direction kept) so that
        no joint moves more than `max_step` per cycle."""
        q = np.asarray(q, dtype=float)
        checks = self._checks(q, np.zeros(7))
        J_tcp = next(J for label, _, _, _, J, _ in checks if label.startswith("TCP"))
        frames = {f"{name} floor": frame for name, frame, _ in self.bodies}
        near = [(label, n, J) for label, margin, _, _, J, n in checks if margin < clearance]
        with_flange = [n for label, n, _ in near if label.startswith("TCP") or frames[label] >= 5]
        links = [n @ J for label, n, J in near if not label.startswith("TCP") and frames[label] < 5]
        if not with_flange and not links:
            return np.zeros(7)
        n_tcp = sum(with_flange, np.zeros(3))
        v_tcp = speed * n_tcp / np.linalg.norm(n_tcp) if n_tcp.any() else np.zeros(3)
        hold_rotation = [] if links else [np.array(link_frames(q)[2]).T]  # angular Jacobian: axes as columns
        A = np.vstack([J_tcp] + hold_rotation + links)
        b = np.r_[v_tcp, np.zeros(3 * len(hold_rotation)), np.full(len(links), speed)] * dt
        dq = A.T @ np.linalg.solve(A @ A.T + 1e-6 * np.eye(len(b)), b)
        return dq * min(1.0, max_step / np.abs(dq).max())  # clipping single joints would bend the path

    def clamp_target(self, p):
        """A TCP target position moved inside the boundaries (onto the arc along its radius)."""
        x, y = np.clip(p[0], *self.x), np.clip(p[1], *self.y)
        r = np.hypot(x, y)
        if self.r_max is not None and r > self.r_max:
            x, y = x * self.r_max / r, y * self.r_max / r
        return np.array([max(x, self.x[0]), y, max(p[2], self.z_min)])

    def check_path(self, Q, dt, clearance=0.0):
        """Checks along joint samples Q (N x 7) spaced dt apart: every point must stay `clearance` inside
        its boundary and be able to stop before its hard limit. Returns (ok, first bad index or None,
        reason, smallest margin per boundary)."""
        Q = np.asarray(Q, dtype=float)
        Qd = np.gradient(Q, dt, axis=0) if len(Q) > 1 else np.zeros_like(Q)
        worst = {}
        bad = None
        for i, (q, qd) in enumerate(zip(Q, Qd)):
            for label, margin, band, v_out, _, _ in self._checks(q, qd):
                worst[label] = min(worst.get(label, np.inf), margin)
                if bad is None and (margin < clearance or margin + band < self._stop_distance(v_out)):
                    bad = (i, f"{label}: margin {margin * 1000:.0f} mm at {v_out:.2f} m/s outward")
        if bad is None:
            return True, None, "", worst
        return False, bad[0], bad[1], worst
