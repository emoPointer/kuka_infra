"""Configuration of the impedance controller (fri_imp): every gain, limit, workspace bound and port in one place
(numpy only, Python 3.8).

DEFAULT holds the values; `fri_imp --config FILE.json` overrides any of them without editing code (load(); nested
dicts are merged, unknown keys are refused). The floor checks (tool body, fingers, flange, links 2-7) cannot be
switched off: validate() refuses a configuration without a finite floor.

What the cabinet already does (DrakeFRITorqueDriver): joint impedance PositionHold (spring 1000/1000/1000/
500/500/500/500 Nm/rad, damping ratio 1.0) with gravity compensation of the BARE links (Sunrise "No tool
attached"), plus our torque overlay. The client commands the spring's set point q_cmd and adds only what the cabinet
misses: the tool's weight (tool_payload.json) and the optional trajectory feedforward; never the links' gravity again.

    cfg = config.load()                       # DEFAULT, validated
    cfg = config.load("my.json", gripper=True)
"""
import copy
import json
from pathlib import Path

import numpy as np

from kuka_infra import paths
from kuka_infra.fri.guard import BAND_FLOOR, BAND_XY, FINGER_FLOOR, FLOOR_Z, WORKSPACE_R, WORKSPACE_X, WORKSPACE_Y

DATASHEET_TORQUE = [176, 176, 110, 110, 110, 40, 40.0]

DEFAULT = {
    # ---- model
    # identified rigid-body model (identification/dynamics_fit.py): inertia / Coriolis feedforward of the trajectory
    "model": str(paths.data("dynamics", "iiwa_model.json")),
    "payload": str(paths.data("dynamics", "tool_payload.json")),  # tool mass and COM (identification/payload)
    # rotor inertia through the gears added to the feedforward's mass matrix [kg m^2], on top of the model's own
    "armature": [0.0] * 7,
    # ---- what to add to the cabinet's own compensation
    "cabinet_link_gravity": True,  # the cabinet compensates the bare links (required: never add them again)
    "tool_gravity": True,  # -Y(q) theta, the tool's weight, fed forward and taken off the external torque
    "tcp": None,  # TCP in the flange frame [m]; None: guard.TOOL_TCP (closed fingertips)
    "posture_deg": None,  # null-space posture: None = the joints at the handover; else 7 joint angles
    # ---- limits
    "tau_cap": [0.25 * t for t in DATASHEET_TORQUE],  # overlay torque cap per joint [Nm]
    "qd_freeze_deg": [45, 45, 45, 60, 60, 75, 75],  # freeze above these joint speeds [deg/s]
    "tcp_speed_freeze": 0.24,  # [m/s]; Sunrise stops at 0.25 m/s in T1
    "limit_freeze_deg": 2.0,  # freeze closer than this to a joint limit
    "ext_freeze_nm": None,  # freeze above |external torque - tool| on any joint (None: off, e.g. 20 for tests)
    "setpoint_speed": 0.10, "setpoint_ang_speed": 0.5,  # rate limit of the setpoint towards the target [m/s, rad/s]
    "setpoint_accel": 0.5, "setpoint_ang_accel": 2.5,  # its acceleration limit [m/s^2, rad/s^2]
    "target_timeout_s": 0.25,  # stale target -> the setpoint stops where it is (hold)
    "start_ramp_s": 1.0,  # handover ramp of the setpoint's clock at activation (and after a freeze)
    # ---- the cabinet joint impedance tracks an independently integrated IK trajectory.
    # Engineering limits/gains, not hardware identification.
    "impedance": {
        "k_ik": 12.0,  # pose-error correction [1/s]; dt*k=0.06 at 5 ms: non-oscillatory local IK decay
        "k_null": 0.5,  # posture attraction [1/s], projected through I - J_dls^+ J
        "rotation_length": 0.25,  # [m/rad] scales angular Jacobian/error for DLS conditioning
        "dls_min": 0.0001, "dls_max": 0.05,  # [m/rad] damping away from / at a singularity
        "singular_value": 0.06,  # [m/rad] below this smallest scaled singular value, increase damping
        "joint_speed_deg": [25, 25, 25, 35, 35, 40, 40],  # q_des AND final q_cmd speed [deg/s]
        # Braking must fit inside the spring deflection cap even if a joint
        # suddenly stops. Lower caps falsely contact-limit free rotations.
        # Normal motion follows Setpoint's acceleration; these are hard bounds.
        "joint_accel_deg": [400, 400, 500, 600, 800, 2000, 2000],  # both trajectories' acceleration [deg/s^2]
        "limit_margin_deg": 5.0,  # q_des AND q_cmd stay this far inside Q_LIMIT (brake before boundary)
        "limit_band_deg": 15.0,  # inward null-space push starts this far inside the command boundary
        "limit_push": 1.0,  # [1/s] times penetration into limit_band_deg, projected with the posture
        "lead_s": 0.0045,  # q_cmd = q_des + lead*qdot_des; trajectory only; <= measured minimum lag
        "spring_k": [1000, 1000, 1000, 500, 500, 500, 500],  # [Nm/rad], must match DrakeFRITorqueDriver
        "spring_torque_limit": [30, 30, 20, 20, 15, 8, 8],  # [Nm], spring only (not damper/overlay)
        "contact_timeout_s": 0.5,  # continuously contact-limited this long => latched freeze
        "freeze_speed_deg": 4.0,  # [deg/s] ramp q_cmd towards measured q; same acceleration limit
        "dynamics_ff": True,  # M(q_des)*qdd_des + C(q_des,qd_des)*qd_des; no measured-velocity feedback
    },
    # ---- workspace (TCP x/y box, far arc; wall stiffness, damping, force cap), guard.py's constants
    "workspace": {"x": list(WORKSPACE_X), "y": list(WORKSPACE_Y), "r_max": WORKSPACE_R, "band_xy": BAND_XY,
                  "k_wall": 1500.0, "d_wall": 40.0, "f_wall_max": 60.0},
    # floor: always on (load() refuses non-finite values)
    "floor": {"z_min": FLOOR_Z, "band": BAND_FLOOR, "finger_floor": list(FINGER_FLOOR)},
    # ---- I/O
    "target_host": "127.0.0.1", "target_port": 30210,  # where targets arrive (targets.py)
    "state_host": "127.0.0.1", "state_port": 30211,  # where the FRI client publishes its state (state.py)
    "gripper": False,  # own a robotiq_2f.GripperProcess (commands come with the targets)
    "gripper_port": None,
}


def load(path=None, **overrides):
    """DEFAULT updated from a JSON file and keyword overrides (nested dicts merged), validated."""
    cfg = copy.deepcopy(DEFAULT)
    updates = [json.loads(Path(path).read_text())] if path else []
    updates.append(overrides)
    for update in updates:
        for key, value in update.items():
            if key not in cfg:
                raise KeyError(f"unknown config entry {key!r}")
            if isinstance(cfg[key], dict):
                unknown = set(value) - set(cfg[key])
                if unknown:
                    raise KeyError(f"unknown {key} entries {sorted(unknown)}")
                cfg[key].update(value)
            else:
                cfg[key] = value
    validate(cfg)
    return cfg


def validate(cfg):
    floor = cfg["floor"]
    if not (np.isfinite(floor["z_min"]) and np.all(np.isfinite(floor["finger_floor"]))):
        raise ValueError("the floor checks cannot be disabled")
    for key in ("armature", "tau_cap", "qd_freeze_deg"):
        if len(cfg[key]) != 7:
            raise ValueError(f"{key} needs 7 values")
    if np.any(np.asarray(cfg["tau_cap"]) > np.asarray(DATASHEET_TORQUE)):
        raise ValueError("tau_cap above the data sheet")
    if cfg["tcp_speed_freeze"] > 0.25 or cfg["setpoint_speed"] >= cfg["tcp_speed_freeze"]:
        raise ValueError("tcp_speed_freeze must stay <= 0.25 m/s (T1) and above setpoint_speed")
    imp = cfg["impedance"]
    for key in ("k_ik", "rotation_length", "dls_min", "dls_max", "singular_value", "limit_margin_deg",
                "limit_band_deg", "contact_timeout_s", "freeze_speed_deg"):
        if not np.isscalar(imp[key]) or not np.isfinite(imp[key]) or imp[key] <= 0:
            raise ValueError("impedance.%s must be finite and positive" % key)
    for key in ("k_null", "limit_push", "lead_s"):
        if not np.isscalar(imp[key]) or not np.isfinite(imp[key]) or imp[key] < 0:
            raise ValueError("impedance.%s must be finite and nonnegative" % key)
    for key in ("joint_speed_deg", "joint_accel_deg", "spring_k", "spring_torque_limit"):
        v = np.asarray(imp[key], dtype=float)
        if v.shape != (7,) or not np.isfinite(v).all() or (v <= 0).any():
            raise ValueError("impedance.%s needs seven finite positive values" % key)
    if imp["lead_s"] > 0.0045:
        raise ValueError("impedance.lead_s must not exceed the smallest measured lag (4.5 ms)")
    if imp["dls_max"] < imp["dls_min"]:
        raise ValueError("impedance.dls_max must be >= dls_min")
    if imp["limit_margin_deg"] >= 120 or imp["limit_band_deg"] + imp["limit_margin_deg"] >= 120:
        raise ValueError("impedance joint-limit margin/band must fit inside every joint range")
    if np.any(np.asarray(imp["spring_torque_limit"]) > np.asarray(cfg["tau_cap"])):
        raise ValueError("impedance.spring_torque_limit must be <= tau_cap")
    if np.any(np.asarray(imp["joint_speed_deg"]) >= np.asarray(cfg["qd_freeze_deg"])):
        raise ValueError("impedance.joint_speed_deg must be below qd_freeze_deg")
    if imp["freeze_speed_deg"] > min(imp["joint_speed_deg"]):
        raise ValueError("impedance.freeze_speed_deg must not exceed joint_speed_deg")
    if type(imp["dynamics_ff"]) is not bool:
        raise ValueError("impedance.dynamics_ff must be a boolean")
    if not np.array_equal(imp["spring_k"], [1000, 1000, 1000, 500, 500, 500, 500]):
        raise ValueError("impedance.spring_k must match the fixed DrakeFRITorqueDriver stiffness")


def guard_kwargs(cfg):
    """WorkspaceGuard arguments of a configuration (tool on, floor always present)."""
    w, f = cfg["workspace"], cfg["floor"]
    return dict(x=tuple(w["x"]), y=tuple(w["y"]), r_max=w["r_max"], band_xy=w["band_xy"], k_wall=w["k_wall"],
                d_wall=w["d_wall"], f_wall_max=w["f_wall_max"], z_min=f["z_min"], band_floor=f["band"],
                finger_floor=tuple(f["finger_floor"]), tool=True, tcp=cfg["tcp"])
