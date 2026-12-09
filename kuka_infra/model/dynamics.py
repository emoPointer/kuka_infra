"""Rigid-body dynamics of the iiwa 7 R800 with its tool, for identification and control (numpy only, Python 3.8).

Kinematics are fri/guard.py's (lbr-stack iiwa7_r800.urdf): link k frame = joint k origin, base iiwa_link_0.
Every link carries 10 standard inertial parameters in its own frame, about its frame origin:
    pi_k = [m, m cx, m cy, m cz, Ixx, Ixy, Ixz, Iyy, Iyz, Izz]       (I about the origin, not the COM)
so the joint torques are linear in them, tau = Y(q, qd, qdd) pi (70 columns, link 1 first). The tool is a
fixed body on iiwa_link_7 and simply adds to pi_7 (tool_params()); identification may treat it as part of
link 7 (lumped) or as a known payload. Y is the Newton-Euler regressor: per link, the wrench needed at its
origin is linear in pi_k (A_k below), and joint i carries the wrenches of links i..7 about its axis.
Gravity enters as an upward acceleration of the base (-G), so Y includes it; gravity=0 gives M qdd + C qd.

Joint friction, per joint: tau_f = fc tanh(qd / v_smooth) + fv qd + fo (Coulomb with a smooth sign, viscous,
offset); friction_regressor() gives its 21 columns (3 per joint, joint 1 first).

RigidBodyModel holds the parameters the controller uses (mass matrix, Coriolis, gravity, friction) and reads
and writes the model JSON (MODEL_FORMAT) that identification exports and fri_imp loads. Until the robot
is identified the model is the URDF links plus the tool payload (tool_payload.json) with a PLACEHOLDER tool
rotational inertia, and zero friction.

Sign convention: tau is what the joints must apply (drive torque, positive along the joint axis). FRI's
measured (sensor) torque reads the opposite (tool payload test 2026-10-29), external torque reads what the
environment applies (same sign as a load), see docs/kuka_real_robot.md.
"""
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from kuka_infra import paths
from kuka_infra.model.payload import G, URDF
from kuka_infra.fri.guard import FLANGE_XYZ, JOINT_AXIS, JOINT_XYZ, link_frames

MODEL_FORMAT = "clab-iiwa7-dynamics-1"
PARAM_NAMES = ("m", "mcx", "mcy", "mcz", "Ixx", "Ixy", "Ixz", "Iyy", "Iyz", "Izz")
FRICTION_NAMES = ("fc", "fv", "fo")
N_INERTIAL = 70
# smooth-sign velocity of the Coulomb term [rad/s]: tanh(qd / v) reaches 0.76 at v, 0.998 at 3.5 v (1 deg/s).
# PLACEHOLDER: the torque-mode friction experiment (fri_friction, sweeps from 0.5 deg/s) shows how sharp
# the real transition is; much wider than the slowest sweep speed it trades off against the viscous term.
FRICTION_V_SMOOTH = np.full(7, 0.005)
# Tool rotational inertia about its COM in the flange frame [kg m^2]. PLACEHOLDER: a 1.12 kg solid cylinder
# r 50 mm, length 170 mm on the flange axis; replace by the identified link-7 parameters (lumped tool) or CAD.
TOOL_INERTIA_COM = np.diag([0.0034, 0.0034, 0.0014])
TOOL_PAYLOAD = paths.data("dynamics", "tool_payload.json")

_AXIS_COL = [2 if axis == "z" else 1 for axis, _ in JOINT_AXIS]
_SIGN = np.array([sign for _, sign in JOINT_AXIS], dtype=float)
_UPPER = np.triu(np.ones((7, 7)))  # [i, k]: joint i carries link k when k >= i
_LOWER = _UPPER.T  # [k, j]: joint j moves link k when j <= k


def cross(a, b):
    """np.cross for (..., 3) arrays without its axis handling (5x faster on the small arrays of one cycle)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a, b = np.broadcast_arrays(a, b)
    out = np.empty(a.shape)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def skew(v):
    """[v]x for (..., 3) vectors."""
    v = np.asarray(v, dtype=float)
    S = np.zeros(v.shape + (3,))
    S[..., 0, 1], S[..., 0, 2], S[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    S[..., 1, 0], S[..., 2, 0], S[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return S


def _inertia_operator(v):
    """L(v) (..., 3, 6) with I v = L(v) [Ixx, Ixy, Ixz, Iyy, Iyz, Izz]."""
    L = np.zeros(v.shape[:-1] + (3, 6))
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    L[..., 0, 0], L[..., 0, 1], L[..., 0, 2] = x, y, z
    L[..., 1, 1], L[..., 1, 3], L[..., 1, 4] = x, y, z
    L[..., 2, 2], L[..., 2, 4], L[..., 2, 5] = x, y, z
    return L


def batch_frames(Q):
    """link_frames() for joint samples Q (N, 7) at once: rotations (N, 8, 3, 3) and origins (N, 8, 3) of
    iiwa_link_1..7 and iiwa_link_flange, joint axes (N, 7, 3), all in the base frame."""
    Q = np.atleast_2d(np.asarray(Q, dtype=float))
    n = len(Q)
    R, p = np.broadcast_to(np.eye(3), (n, 3, 3)), np.zeros((n, 3))
    rots, origins, axes = np.empty((n, 8, 3, 3)), np.empty((n, 8, 3)), np.empty((n, 7, 3))
    for k in range(7):
        p = p + R @ JOINT_XYZ[k]
        axes[:, k] = _SIGN[k] * R[:, :, _AXIS_COL[k]]
        c, s = np.cos(_SIGN[k] * Q[:, k]), np.sin(_SIGN[k] * Q[:, k])
        Rj = np.zeros((n, 3, 3))
        if _AXIS_COL[k] == 2:
            Rj[:, 0, 0], Rj[:, 0, 1], Rj[:, 1, 0], Rj[:, 1, 1], Rj[:, 2, 2] = c, -s, s, c, 1.0
        else:
            Rj[:, 0, 0], Rj[:, 0, 2], Rj[:, 2, 0], Rj[:, 2, 2], Rj[:, 1, 1] = c, s, -s, c, 1.0
        R = R @ Rj
        rots[:, k], origins[:, k] = R, p
    rots[:, 7], origins[:, 7] = R, p + R @ FLANGE_XYZ
    return rots, origins, axes


def regressor(Q, Qd, Qdd, gravity=G):
    """Y (N, 7, 70) with tau = Y @ pi for joint samples (N, 7) each (or single (7,) vectors -> (1, 7, 70))."""
    Q, Qd, Qdd = (np.atleast_2d(np.asarray(x, dtype=float)) for x in (Q, Qd, Qdd))
    n = len(Q)
    rots, origins, Z = batch_frames(Q)
    R, O = rots[:, :7], origins[:, :7]
    # forward recursion in the base frame: angular velocity / acceleration of link k, acceleration of
    # its origin minus gravity (the base accelerates upwards instead of gravity pulling down)
    w, wd = np.zeros((n, 3)), np.zeros((n, 3))
    a, o_prev = np.broadcast_to(-np.asarray(gravity, dtype=float), (n, 3)), np.zeros((n, 3))
    W, WD, A = np.empty((n, 7, 3)), np.empty((n, 7, 3)), np.empty((n, 7, 3))
    for k in range(7):
        d = O[:, k] - o_prev
        a = a + np.cross(wd, d) + np.cross(w, np.cross(w, d))  # origin k is fixed in link k-1
        wd = wd + Z[:, k] * Qdd[:, k, None] + np.cross(w, Z[:, k]) * Qd[:, k, None]
        w = w + Z[:, k] * Qd[:, k, None]
        W[:, k], WD[:, k], A[:, k], o_prev = w, wd, a, O[:, k]
    to_link = lambda v: np.einsum("nkji,nkj->nki", R, v)  # noqa: E731  R^T v
    wl, wdl, al = to_link(W), to_link(WD), to_link(A)
    # Newton-Euler about the link origin, link frame: wrench = A_k pi_k
    #   f = m a + (wd x + w x w x) mc            n = I wd + w x (I w) + mc x a
    Af = np.zeros((n, 7, 3, 10))
    An = np.zeros((n, 7, 3, 10))
    Af[..., 0] = al
    Sw = skew(wl)
    Af[..., 1:4] = skew(wdl) + Sw @ Sw
    An[..., 1:4] = -skew(al)
    An[..., 4:] = _inertia_operator(wdl) + Sw @ _inertia_operator(wl)
    Fb, Nb = R @ Af, R @ An  # base frame
    # joint i carries link k (k >= i): z_i . (n_k + (o_k - o_i) x f_k) = z_i . n_k + (z_i x d_ik) . f_k
    ZxD = np.cross(Z[:, :, None, :], O[:, None, :, :] - O[:, :, None, :])
    Y = np.einsum("nia,nkab->nikb", Z, Nb) + np.einsum("nika,nkab->nikb", ZxD, Fb)
    return (Y * _UPPER[None, :, :, None]).reshape(n, 7, N_INERTIAL)


def friction_regressor(Qd, v_smooth=FRICTION_V_SMOOTH):
    """(N, 7, 21): tau_f = Yf @ [fc1, fv1, fo1, fc2, ...] (Coulomb with smooth sign, viscous, offset)."""
    Qd = np.atleast_2d(np.asarray(Qd, dtype=float))
    Yf = np.zeros((len(Qd), 7, 7, 3))
    idx = np.arange(7)
    Yf[:, idx, idx, 0] = np.tanh(Qd / v_smooth)
    Yf[:, idx, idx, 1] = Qd
    Yf[:, idx, idx, 2] = 1.0
    return Yf.reshape(len(Qd), 7, 21)


def link_params(mass, com, inertia_com):
    """Standard parameters (10,) of a body: mass [kg], COM [m] and inertia about the COM [kg m^2], both
    in the link frame."""
    c, Ic = np.asarray(com, dtype=float), np.asarray(inertia_com, dtype=float)
    Io = Ic + mass * (c @ c * np.eye(3) - np.outer(c, c))  # parallel axis to the link origin
    return np.r_[mass, mass * c, Io[0, 0], Io[0, 1], Io[0, 2], Io[1, 1], Io[1, 2], Io[2, 2]]


def link_physical(pi):
    """(mass, COM, inertia about the COM) of standard parameters (10,)."""
    pi = np.asarray(pi, dtype=float)
    m, c = pi[0], pi[1:4] / pi[0]
    Ixx, Ixy, Ixz, Iyy, Iyz, Izz = pi[4:]
    Io = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])
    return m, c, Io - m * (c @ c * np.eye(3) - np.outer(c, c))


def pseudo_inertia(pi):
    """4x4 pseudo-inertia [[Sigma, h], [h^T, m]] (Sigma = tr(I)/2 E - I, h = m c); the parameters are
    physically consistent (a real mass distribution exists) iff it is positive definite."""
    pi = np.asarray(pi, dtype=float)
    Ixx, Ixy, Ixz, Iyy, Iyz, Izz = pi[4:]
    Io = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])
    J = np.zeros((4, 4))
    J[:3, :3] = 0.5 * np.trace(Io) * np.eye(3) - Io
    J[:3, 3] = J[3, :3] = pi[1:4]
    J[3, 3] = pi[0]
    return J


def urdf_links(urdf=None):
    """[(mass, COM, inertia about the COM)] of iiwa_link_1..7 in their link frames, from the URDF."""
    urdf = urdf or URDF
    links = {link.get("name"): link for link in ET.parse(str(urdf)).getroot().iter("link")}
    out = []
    for k in range(1, 8):
        inertial = links[f"iiwa_link_{k}"].find("inertial")
        origin = inertial.find("origin")
        rpy = [float(v) for v in (origin.get("rpy") or "0 0 0").split()]
        a = {key: float(v) for key, v in inertial.find("inertia").attrib.items()}
        I = np.array([[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]], [a["ixz"], a["iyz"], a["izz"]]])
        cr, sr, cp, sp, cy, sy = np.cos(rpy[0]), np.sin(rpy[0]), np.cos(rpy[1]), np.sin(rpy[1]), np.cos(rpy[2]), np.sin(rpy[2])
        Rr = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                       [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])
        out.append((float(inertial.find("mass").get("value")),
                    np.array([float(v) for v in origin.get("xyz").split()]), Rr @ I @ Rr.T))
    return out


def tool_params(mass, com_flange, inertia_com=TOOL_INERTIA_COM):
    """Standard parameters of the tool in the iiwa_link_7 frame (flange frame = link 7 frame + FLANGE_XYZ)."""
    return link_params(mass, np.asarray(com_flange, dtype=float) + FLANGE_XYZ, inertia_com)


def load_tool(path=TOOL_PAYLOAD):
    """Tool (mass, COM in the flange frame) from model/payload.py's tool_payload.json."""
    record = json.loads(Path(path).read_text())
    return record["mass_kg"], np.asarray(record["com_flange_m"], dtype=float)


def urdf_parameters(urdf=None, tool=None):
    """Standard parameters (70,) of the URDF links, plus a tool (mass, COM in the flange frame[, inertia])
    lumped into link 7."""
    pi = np.concatenate([link_params(*link) for link in urdf_links(urdf)])
    if tool is not None:
        pi[60:] += tool_params(*tool)
    return pi


class RigidBodyModel:
    """Inertial parameters of the 7 links (tool included in link 7), friction and rotor inertia (armature);
    mass matrix, Coriolis, gravity and friction torques for one configuration at a time (fast enough for
    a 5 ms FRI cycle: mass_matrix ~0.1 ms)."""

    def __init__(self, pi, fc=None, fv=None, fo=None, v_smooth=FRICTION_V_SMOOTH, armature=None, meta=None):
        self.pi = np.asarray(pi, dtype=float).reshape(N_INERTIAL)
        P = self.pi.reshape(7, 10)
        self.mass, self.mc = P[:, 0].copy(), P[:, 1:4].copy()
        Ixx, Ixy, Ixz, Iyy, Iyz, Izz = P[:, 4:].T
        self.inertia_o = np.stack([np.stack([Ixx, Ixy, Ixz], -1), np.stack([Ixy, Iyy, Iyz], -1),
                                   np.stack([Ixz, Iyz, Izz], -1)], 1)  # (7, 3, 3) about the link origins
        # own copies: callers (and identification) edit these arrays in place
        self.fc, self.fv, self.fo = (np.zeros(7) if f is None else np.array(f, dtype=float) for f in (fc, fv, fo))
        self.v_smooth = np.array(v_smooth, dtype=float) * np.ones(7)
        self.armature = np.zeros(7) if armature is None else np.array(armature, dtype=float)
        self.meta = dict(meta or {})

    @classmethod
    def from_urdf(cls, urdf=None, tool=None, **kw):
        """URDF links + optional tool: the placeholder model until identification."""
        meta = {"source": "PLACEHOLDER: lbr-stack URDF inertials" + (" + tool payload" if tool is not None else ""),
                "includes_tool": tool is not None}
        return cls(urdf_parameters(urdf, tool), meta=meta, **kw)

    @classmethod
    def placeholder(cls, payload=TOOL_PAYLOAD):
        """URDF links + the measured tool payload with TOOL_INERTIA_COM, zero friction."""
        return cls.from_urdf(tool=load_tool(payload))

    @classmethod
    def load(cls, path):
        record = json.loads(Path(path).read_text())
        if record.get("format") != MODEL_FORMAT:
            raise ValueError(f"{path}: not a {MODEL_FORMAT} file")
        pi = np.concatenate([link_params(link["mass"], link["com"], link["inertia_com"]) for link in record["links"]])
        f = record.get("friction", {})
        return cls(pi, f.get("coulomb"), f.get("viscous"), f.get("offset"), f.get("v_smooth", FRICTION_V_SMOOTH),
                   record.get("armature"), meta={k: v for k, v in record.items() if k not in ("links", "friction")})

    def to_dict(self, **meta):
        links = []
        for k, p in enumerate(self.pi.reshape(7, 10)):
            m, c, Ic = link_physical(p)
            links.append({"name": f"iiwa_link_{k + 1}", "mass": float(m), "com": c.tolist(), "inertia_com": Ic.tolist()})
        record = {"format": MODEL_FORMAT, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "frames": "lbr-stack iiwa7_r800.urdf link frames; COM and inertia (about the COM) in the link frame",
                  "tool_in_link_7": bool(self.meta.get("includes_tool", False))}
        record.update({k: v for k, v in self.meta.items() if k not in ("format", "date")})
        record.update(meta)
        record["links"] = links
        record["friction"] = {"coulomb": self.fc.tolist(), "viscous": self.fv.tolist(), "offset": self.fo.tolist(),
                              "v_smooth": self.v_smooth.tolist(),
                              "model": "tau_f = coulomb tanh(qd / v_smooth) + viscous qd + offset [Nm, rad/s]"}
        record["armature"] = self.armature.tolist()
        return record

    def save(self, path, **meta):
        Path(path).write_text(json.dumps(self.to_dict(**meta), indent=2))

    def physical(self):
        """Whether every link's pseudo-inertia is positive definite (smallest eigenvalue per link too)."""
        eig = np.array([np.linalg.eigvalsh(pseudo_inertia(p))[0] for p in self.pi.reshape(7, 10)])
        return bool(np.all(eig > 0)), eig

    def mass_matrix(self, q, frames=None):
        """7x7 joint-space inertia (plus armature) at q; pass link_frames(q) if already computed."""
        rots, origins, axes = frames or link_frames(q)
        R, O, Z = np.asarray(rots[:7]), np.asarray(origins[:7]), np.asarray(axes)
        Jw = Z[None, :, :] * _LOWER[:, :, None]  # (link k, joint j, 3): angular velocity of link k per qd_j
        Jv = cross(Jw, O[:, None, :] - O[None, :, :])  # velocity of the link-k origin per qd_j
        mc = np.einsum("kij,kj->ki", R, self.mc)
        Ib = R @ self.inertia_o @ R.transpose(0, 2, 1)
        # kinetic energy per link: m v.v / 2 + v . (w x mc) + w^T I w / 2
        C = np.einsum("kia,kja->ij", Jv, cross(Jw, mc[:, None, :]))
        M = (np.einsum("k,kia,kja->ij", self.mass, Jv, Jv) + C + C.T
             + np.einsum("kia,kab,kjb->ij", Jw, Ib, Jw))
        return M + np.diag(self.armature)

    def rnea(self, q, qd, qdd, gravity=G, frames=None):
        """Rigid-body inverse dynamics (no friction, no armature) for one sample. Newton-Euler in the base
        frame with the recursions written as cumulative sums over the links (no Python loop: ~0.07 ms,
        5x faster than regressor() for one sample)."""
        rots, origins, axes = frames or link_frames(q)
        R, O, Z = np.asarray(rots[:7]), np.asarray(origins[:7]), np.asarray(axes)
        qd, qdd = np.asarray(qd, dtype=float), np.asarray(qdd, dtype=float)
        zero = np.zeros((1, 3))
        zqd = Z * qd[:, None]
        w = np.cumsum(zqd, axis=0)
        w_prev = np.vstack([zero, w[:-1]])
        wd = np.cumsum(Z * qdd[:, None] + cross(w_prev, zqd), axis=0)
        wd_prev = np.vstack([zero, wd[:-1]])
        d = O - np.vstack([zero, O[:-1]])
        a = np.cumsum(cross(wd_prev, d) + cross(w_prev, cross(w_prev, d)), axis=0) - gravity
        mc = np.einsum("kij,kj->ki", R, self.mc)
        Ib = R @ self.inertia_o @ R.transpose(0, 2, 1)
        f = self.mass[:, None] * a + cross(wd, mc) + cross(w, cross(w, mc))
        n = np.einsum("kij,kj->ki", Ib, wd) + cross(w, np.einsum("kij,kj->ki", Ib, w)) + cross(mc, a)
        F = np.cumsum(f[::-1], axis=0)[::-1]  # links i..7
        N = np.cumsum((n + cross(O, f))[::-1], axis=0)[::-1] - cross(O, F)  # about joint i's origin
        return np.sum(Z * N, axis=1)

    def coriolis(self, q, qd, frames=None):
        """C(q, qd) qd."""
        return self.rnea(q, qd, np.zeros(7), np.zeros(3), frames)

    def gravity(self, q, frames=None):
        """Joint torque that holds the links (and the tool, if included) against gravity."""
        return self.rnea(q, np.zeros(7), np.zeros(7), G, frames)

    def friction(self, qd):
        qd = np.asarray(qd, dtype=float)
        return self.fc * np.tanh(qd / self.v_smooth) + self.fv * qd + self.fo

    def inverse_dynamics(self, Q, Qd, Qdd, gravity=G, friction=True):
        """Drive torques (N, 7) for samples (N, 7): rigid body + armature + friction."""
        Q, Qd, Qdd = (np.atleast_2d(np.asarray(x, dtype=float)) for x in (Q, Qd, Qdd))
        tau = regressor(Q, Qd, Qdd, gravity) @ self.pi + Qdd * self.armature
        if friction:
            tau = tau + self.fc * np.tanh(Qd / self.v_smooth) + self.fv * Qd + self.fo
        return tau
