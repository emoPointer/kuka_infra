"""TCP pose math and the rate-limited setpoint the impedance controller tracks (numpy only, Python 3.8).

  rotvec / rotation        rotation vector <-> rotation matrix (accurate near 0 and near pi)
  quat_to_rot / rot_to_quat  unit quaternion (w, x, y, z) <-> rotation matrix
  pose_error               position error p_d - p and orientation error rotvec(R_d R^T), base frame, saturated
  approach                 one bounded-speed, bounded-acceleration step towards a goal that stops on it
  Setpoint                 the commanded TCP pose: follows the latest target at bounded linear / angular speed and
                           acceleration (trapezoidal, stopping at the target), clamped into the workspace by the
                           guard (FastWorkspaceGuard.clamp_target); holds where it is when the target is stale

    sp = Setpoint(config.load(), guard); sp.reset(p, R); p_d, R_d = sp.update(target_p, target_R, age, dt)
"""
import numpy as np


def rotvec(R):
    """Rotation vector (axis x angle) of a rotation matrix, accurate near 0 and near pi."""
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-6:
        return 0.5 * w
    if np.pi - angle > 1e-4:
        return angle / (2.0 * np.sin(angle)) * w
    # near pi: axis from the symmetric part, sign from w
    B = (R + R.T) / 2.0 - cos * np.eye(3)
    axis = B[np.argmax(np.diag(B))]
    axis = axis / np.linalg.norm(axis)
    return angle * (axis if axis @ w >= 0 else -axis)


def rotation(v):
    """Rotation matrix of a rotation vector (Rodrigues)."""
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def quat_to_rot(q):
    """Rotation matrix of a unit quaternion (w, x, y, z)."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_to_quat(R):
    """Unit quaternion (w, x, y, z), w >= 0."""
    v = rotvec(R)
    angle = np.linalg.norm(v)
    q = np.r_[np.cos(angle / 2), (v / angle * np.sin(angle / 2)) if angle > 1e-12 else 0.5 * v]
    return q if q[0] >= 0 else -q


def _saturate(v, limit):
    n = np.linalg.norm(v)
    return v * (limit / n) if n > limit else v


def pose_error(p, R, p_d, R_d, max_pos=np.inf, max_rot=np.inf):
    """(position error p_d - p, orientation error rotvec(R_d R^T)) in the base frame, saturated."""
    return _saturate(p_d - p, max_pos), _saturate(rotvec(R_d @ R.T), max_rot)


def approach(error, velocity, v_max, a_max, dt):
    """Velocity for the next step towards `error` (goal - current, any dimension): speed <= v_max, change
    <= a_max dt, braking so that it stops at the goal. Returns (step, new velocity); never passes the goal."""
    d = np.linalg.norm(error)
    if d < 1e-12:
        return np.zeros_like(error), np.zeros_like(error)
    # fastest speed from which braking by a_max dt per step still stops at the goal (u^2/2a + u dt/2 = d);
    # the continuous sqrt(2 a d) brakes one step late and ends with a velocity jump of ~5 a dt
    u = a_max * (np.sqrt(0.25 * dt * dt + 2.0 * d / a_max) - 0.5 * dt)
    v_goal = error * (min(v_max, u) / d)
    dv = v_goal - velocity
    n = np.linalg.norm(dv)
    v_new = velocity + (dv * (a_max * dt / n) if n > a_max * dt else dv)
    step = v_new * dt
    if np.linalg.norm(step) >= d:  # the last step lands on the goal
        return error.copy(), error / dt
    return step, v_new


class Setpoint:
    """The pose the OSC tracks: follows the latest target with bounded speed and acceleration (trapezoidal,
    stopping at the target), inside the workspace."""

    def __init__(self, cfg, guard):
        self.v, self.w = cfg["setpoint_speed"], cfg["setpoint_ang_speed"]
        self.a, self.alpha = cfg["setpoint_accel"], cfg["setpoint_ang_accel"]
        self.timeout = cfg["target_timeout_s"]
        self.guard = guard
        self.p = self.R = None
        self.stale = True
        self.velocity = np.zeros(6)  # of the setpoint itself over the last update (linear, angular)
        self.acceleration = np.zeros(6)

    def reset(self, p, R):
        self.p, self.R = np.array(p, dtype=float), np.array(R, dtype=float)
        self.velocity, self.acceleration = np.zeros(6), np.zeros(6)

    def update(self, target_p, target_R, age, dt):
        """Step towards (target_p, target_R) if the target is younger than the timeout, else hold."""
        self.stale = target_p is None or age is None or age > self.timeout
        if self.stale:
            self.velocity, self.acceleration = np.zeros(6), np.zeros(6)
            return self.p, self.R
        goal = self.guard.clamp_target(np.asarray(target_p, dtype=float))
        step, v = approach(goal - self.p, self.velocity[:3], self.v, self.a, dt)
        turn, w = approach(rotvec(np.asarray(target_R, dtype=float) @ self.R.T), self.velocity[3:], self.w,
                           self.alpha, dt)
        self.p, self.R = self.p + step, rotation(turn) @ self.R
        velocity = np.r_[v, w]
        self.acceleration = (velocity - self.velocity) / dt
        self.velocity = velocity
        return self.p, self.R
