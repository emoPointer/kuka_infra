"""Joint-impedance TCP trajectory for the cabinet's spring, NumPy only, Python 3.8; no hardware or I/O.

Also owns the TCP kinematics the controller uses (tcp_pose, jacobian; frames from guard.link_frames)
and tool_weight, the joint torque of the tool's weight (fed forward by the client).

Use ImpCore(model, config.load()), reset(hold_anchor), then step(q,
p_d, R_d, xdot_d, posture, dt). setpoint.Setpoint supplies the pose
at the START of the integration interval and the twist over that interval.
FK/Jacobian and the IK error are evaluated at q_des, never measured q.
The only measured-position input to the trajectory is the spring/contact bound.
Measured q may still be used by the caller for tool weight, guards and logging.

The scaled geometric Jacobian uses metres for both linear and angular rows
(rotation_length metres per radian). DLS damping grows quadratically below the
singular-value threshold. I-J_dls^+J projects posture/limit repulsion; this is a
damped projector, so near singularities the secondary task can leak into TCP
motion. Unreachable targets remain bounded, not necessarily accurate.

Discrete braking envelopes constrain q_des and q_cmd=q_des+lead*qd_des before
joint/contact boundaries. The final command velocity w is limited, then
v_des_new = (dt*w + lead*v_des_old)/(dt+lead). Thus delta(q_cmd)=dt*w, both
q_des and q_cmd respect the SAME velocity/acceleration bounds, and changing
q_des acceleration cannot bypass smoothing through the lead term. q_des is
also a convex combination of its old position and the new q_cmd, so both stay
inside the joint bounds. This governor changes the IK velocity only when a
speed, acceleration, joint or contact bound is active.
For a stationary obstacle the envelope caps K*(q_cmd-q) without a step. If an
external disturbance moves the bound inside the stopping distance, hard torque
and smooth motion are incompatible: acceleration takes priority, infeasible is
reported for the client to freeze. This is not a total cabinet torque limiter:
the cabinet damper, overlay and its delayed setpoint also contribute torque.
"""
from collections import namedtuple

import numpy as np

from kuka_infra.fri.guard import Q_LIMIT, TOOL_TCP, link_frames
from kuka_infra.fri.setpoint import pose_error
from kuka_infra.model.dynamics import cross
from kuka_infra.model.payload import G

_GX = np.array([[0, -G[2], G[1]], [G[2], 0, -G[0]], [-G[1], G[0], 0]])

# Measured TCP state of one cycle: position, rotation, pose error (6), twist J qd (6), the scaled Jacobian's
# condition (lambda_cond log column) and the 6x7 geometric Jacobian
TcpInfo = namedtuple("TcpInfo", "p R e xdot lambda_cond jacobian")


def tool_weight(frames, theta):
    """Joint torque the tool's weight applies: payload.regressor(q) @ theta (tests check they agree),
    from frames already computed this cycle."""
    if theta is None:
        return np.zeros(7)
    rots, origins, axes = frames
    A, O = np.asarray(axes), np.asarray(origins[:7])
    mass_column = np.sum(A * cross(origins[7] - O, G), axis=1)
    return mass_column * theta[0] - A @ _GX @ (rots[7] @ theta[1:])


def stopping_speed(distance, accel, dt):
    """Conservative discrete stop envelope for the final command velocity.

    dt*sum(max(v-n*a*dt, 0), n>=0) <= v*v/(2*a) + v*dt/2 + a*dt*dt/8.
    Reserve the last term. Zero distance gives zero speed. The rationalized
    root avoids cancellation at rest.
    """
    d = np.maximum(distance - accel * dt * dt / 8.0, 0.0)
    b = dt / 2.0
    return 2.0 * d / (np.sqrt(b * b + 2.0 * d / accel) + b)


class ImpCore:
    """The IK trajectory q_des and the command q_cmd for the cabinet's joint impedance, plus the TCP kinematics."""

    def __init__(self, model, cfg):
        """model: dynamics.RigidBodyModel (inertia/Coriolis feedforward); cfg: config.load()."""
        self.model = model
        self.tcp = np.asarray(TOOL_TCP if cfg["tcp"] is None else cfg["tcp"], dtype=float)  # in the flange frame
        self.armature = np.asarray(cfg["armature"], dtype=float)
        self.imp = cfg["impedance"]
        self.vmax = np.radians(self.imp["joint_speed_deg"])
        self.amax = np.radians(self.imp["joint_accel_deg"])
        self.soft = Q_LIMIT - np.radians(self.imp["limit_margin_deg"])
        self.push_start = self.soft - np.radians(self.imp["limit_band_deg"])
        self.K = np.asarray(self.imp["spring_k"], dtype=float)
        self.cap = np.asarray(self.imp["spring_torque_limit"], dtype=float)
        self.lead = self.imp["lead_s"]
        self.scale = np.array([1, 1, 1] + [self.imp["rotation_length"]] * 3)
        self.q_des = self.q_cmd = None
        self._frames = None  # FK of the current q_des; shared by feedforward and the next IK tick
        self.qdot_des, self.qddot_des = np.zeros(7), np.zeros(7)
        self.command_velocity = np.zeros(7)
        self.ik_error = np.zeros(6)
        self.contact = np.zeros(7, dtype=bool)
        self.contact_s, self.infeasible, self.condition = 0.0, False, 1.0

    def tcp_pose(self, frames):
        rots, origins, _ = frames
        return origins[7] + rots[7] @ self.tcp, rots[7]

    def jacobian(self, frames, p):
        """6x7 geometric Jacobian of the TCP (linear velocity, angular velocity; base frame)."""
        _, origins, axes = frames
        A = np.asarray(axes)
        return np.vstack([cross(A, p - np.asarray(origins[:7])).T, A.T])

    def reset(self, anchor):
        anchor = np.asarray(anchor, dtype=float)
        if anchor.shape != (7,) or not np.isfinite(anchor).all():
            raise ValueError("impedance anchor must contain seven finite angles")
        # Do not clip a hold anchor: that would kick the cabinet damper. The
        # client checks limits and retreats/freezes before normal tracking.
        self.q_des = anchor.copy()
        self.q_cmd = anchor.copy()
        self._frames = None
        self.qdot_des, self.qddot_des = np.zeros(7), np.zeros(7)
        self.command_velocity = np.zeros(7)
        self.ik_error = np.zeros(6)
        self.contact[:] = False
        self.contact_s, self.infeasible = 0.0, False

    def _integrate(self, velocity, q, dt):
        """Brake against joint limits and the spring deflection box, no windup."""
        lead, a = self.lead, self.amax
        joint_lo = -stopping_speed(self.soft + self.q_cmd, a, dt)
        joint_hi = stopping_speed(self.soft - self.q_cmd, a, dt)
        # The lead would otherwise amplify acceleration reversals into an
        # abrupt change of cabinet damping torque. Limit the actually sent
        # position trajectory, then invert the lead relation for q_des.
        requested = velocity + lead * (velocity - self.qdot_des) / dt
        desired = np.clip(requested, np.maximum(-self.vmax, joint_lo), np.minimum(self.vmax, joint_hi))
        low, high = q - self.cap / self.K, q + self.cap / self.K
        contact_lo = -stopping_speed(self.q_cmd - low, a, dt)
        contact_hi = stopping_speed(high - self.q_cmd, a, dt)
        limited = np.clip(desired, contact_lo, contact_hi)
        self.contact = (np.abs(limited - desired) > 1e-10) | (np.abs(self.q_cmd - q) * self.K >= self.cap)
        self.contact_s = self.contact_s + dt if self.contact.any() else 0.0
        w = np.clip(limited, self.command_velocity - a * dt, self.command_velocity + a * dt)
        # A bound that suddenly moved cannot be restored by a discontinuous
        # command. Report the incompatibility, keep the acceleration bound.
        self.infeasible = bool(np.any(w < np.maximum(joint_lo, contact_lo) - 1e-9)
                               or np.any(w > np.minimum(joint_hi, contact_hi) + 1e-9))
        v = (dt * w + lead * self.qdot_des) / (dt + lead)
        self.qddot_des = (v - self.qdot_des) / dt
        self.qdot_des = v
        self.command_velocity = w
        self.q_des = self.q_des + dt * v
        self._frames = None
        self.q_cmd = self.q_des + lead * v
        self.infeasible = self.infeasible or bool(np.any(self.q_cmd < low - 1e-9)
                                                 or np.any(self.q_cmd > high + 1e-9))
        return self.q_cmd.copy()

    def step(self, q, p_d, R_d, xdot_d, posture, dt):
        """Advance the autonomous IK state; q is used only in _integrate's contact bound."""
        if self.q_des is None:
            raise RuntimeError("reset the impedance trajectory at the hold anchor first")
        if not np.isfinite(dt) or dt <= 0 or self.imp["k_ik"] * dt >= 1:
            raise ValueError("invalid impedance cycle time (requires 0 < k_ik*dt < 1)")
        frames = self._frames or link_frames(self.q_des)
        p, R = self.tcp_pose(frames)
        J = self.scale[:, None] * self.jacobian(frames, p)
        U, singular, Vt = np.linalg.svd(J, full_matrices=False)
        ratio = max(0.0, 1.0 - (singular[-1] / self.imp["singular_value"]) ** 2)
        damping = self.imp["dls_min"] + (self.imp["dls_max"] - self.imp["dls_min"]) * ratio
        inverse = (Vt.T * (singular / (singular ** 2 + damping ** 2))) @ U.T
        self.condition = float(singular[0] / max(singular[-1], damping))
        error = np.concatenate(pose_error(p, R, p_d, R_d))
        self.ik_error = error
        v0 = (self.imp["k_null"] * (posture - self.q_des)
              - self.imp["limit_push"] * np.sign(self.q_des) * np.maximum(np.abs(self.q_des) - self.push_start, 0))
        velocity = inverse @ (self.scale * (xdot_d + self.imp["k_ik"] * error))
        velocity += v0 - inverse @ (J @ v0)
        if not np.isfinite(velocity).all():
            raise ValueError("non-finite IK velocity")
        return self._integrate(velocity, np.asarray(q), dt)

    def measured_info(self, q, qd, p_d, R_d, frames=None):
        """Unsaturated measured TCP error as a TcpInfo; lambda_cond is the scaled Jacobian's condition with the
        damping floor (the log column of that name)."""
        frames = frames or link_frames(q)
        p, R = self.tcp_pose(frames)
        J = self.jacobian(frames, p)
        e = np.concatenate(pose_error(p, R, p_d, R_d))
        return TcpInfo(p, R, e, J @ qd, self.condition, J)

    def trajectory_feedforward(self):
        """Optional inertia+Coriolis along q_des; excludes gravity and friction.

        mass_matrix already includes model.armature; cfg.armature is additional
        (separately identified) rotor inertia. rnea is rigid-body only, so add
        each rotor term once.
        """
        if not self.imp["dynamics_ff"]:
            return np.zeros(7)
        self._frames = self._frames or link_frames(self.q_des)
        return (self.model.rnea(self.q_des, self.qdot_des, self.qddot_des, gravity=np.zeros(3), frames=self._frames)
                + (self.model.armature + self.armature) * self.qddot_des)


def joint_ramp(position, velocity, goal, dt, vmax, amax):
    """Smooth safety/retreat ramp, no lead; can brake a faster incoming command.

    Bounded acceleration takes priority if goal changes abruptly. A moving
    target can therefore be crossed during braking. The stationary target is
    approached with a conservative stopping envelope, without a final snap.
    """
    error = goal - position
    speed = np.minimum(vmax, stopping_speed(np.abs(error), amax, dt))
    wanted = np.sign(error) * speed
    new_velocity = np.clip(wanted, velocity - amax * dt, velocity + amax * dt)
    return position + dt * new_velocity, new_velocity
