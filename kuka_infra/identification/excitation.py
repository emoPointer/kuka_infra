#!/usr/bin/env python3
"""Excitation trajectories for full-joint dynamic identification: a finite Fourier series per joint.

    q_i(t) = q0_i + sum_l  a_il / (l w) sin(l w t) - b_il / (l w) cos(l w t),   l = 1..L,  w = 2 pi / period
Every joint is periodic, so the trajectory can be repeated; the last harmonic of each joint is fixed so that
velocity and acceleration are zero at t = 0 (and so at every period end): sum_l a_il = 0, sum_l l b_il = 0.
The robot starts and ends a run at rest at q(0), which fri_move's planner reaches first.

optimize() (offline, scipy) chooses q0, a, b for a well-conditioned identification. It maximises the
D-optimality criterion log det(W^T W) of the base regressor + friction columns sampled over one period, each
column scaled by the nominal size of its parameter (URDF + tool), i.e. it minimises the volume of the
parameters' relative confidence ellipsoid. Unlike the condition number (also reported) it rewards motion
that raises the torque signal over the sensor noise, and it is smooth. Subject to (all constants in LIMITS /
PROFILES, conservative to start with):
  joint limits minus LIMIT_MARGIN_DEG, speeds <= a fraction of the data sheet, accelerations <= acc_deg,
  Cartesian speed of the flange, the TCP, the elbow and the wrist <= cart_speed (T1 monitors 250 mm/s),
  floor: tool, fingers, flange and links 2-7 >= floor_clearance above z = 0 (fri/guard.py check points,
         fri_move.floor_guard geometry), predicted torque (URDF + tool) <= torque_fraction of the data sheet,
  a crude self-collision rule: tool and wrist spheres stay off the base column and the upper arm,
  joint ranges ID_RANGE_DEG and KEEP_IN (the cell's workspace): the TCP in the x/y box, the wrist in y, and
  links 5-7, the flange, the tool and the fingers inside the far arc (the D455 stands beyond it).
check() verifies a trajectory densely (every 5 ms, with the guard's stopping-distance rule) and is what
the FRI client (fri_excite) repeats before it plays a file. evaluate() is numpy only (Python 3.8).

  python -m kuka_infra.identification.excitation --profile t1 --period 20 --seed 0 --out excite_t1_s0.json
  python -m kuka_infra.identification.excitation --check excite_t1_s0.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from kuka_infra.model import dynamics as dyn
from kuka_infra.fri.guard import Q_LIMIT, TOOL_TCP, WORKSPACE_R, WORKSPACE_X, WORKSPACE_Y, WorkspaceGuard

TRAJ_FORMAT = "clab-fourier-excitation-1"
SPEED_DATASHEET_DEG = np.array([98, 98, 100, 130, 140, 180, 180.0])
TORQUE_DATASHEET = np.array([176, 176, 110, 110, 110, 40, 40.0])
# Limits per profile. PLACEHOLDERS, start conservative: raise only after a slow run tracked well.
# t1: hold-to-run in T1, where Sunrise stops the robot above 250 mm/s Cartesian speed.
# aut: AUT mode (no hold-to-run; nobody in the cell) for larger accelerations, i.e. better inertia estimates.
PROFILES = {
    "t1": dict(speed_fraction=0.25, acc_deg=60.0, cart_speed=0.20),
    "aut": dict(speed_fraction=0.35, acc_deg=150.0, cart_speed=0.60),
}
LIMITS = dict(limit_margin_deg=10.0, floor_clearance=0.06, torque_fraction=0.5, self_clearance=0.03)
# Where the identification motion may go: joint ranges [deg] (the arm leans forward, elbow up; J1 +-60 deg
# around the table axis; PLACEHOLDERS) and the cell's workspace (fri/guard.py) [m] in
# iiwa_link_0: the TCP in the x/y box (x >= 0.400, |y| <= 0.611), the wrist (joint-6 origin) at |y| <= 0.611
# and x >= 0.25 (it may come closer to the base than the TCP), both under z = 1.25, and the TCP plus every
# guard point of ARC_BODIES inside the far arc r <= 0.760: the D455 stands at x 0.853, nothing goes further.
ID_RANGE_DEG = (np.array([-60, -5, -60, -115, -100, -100, -165.0]), np.array([60, 85, 60, -20, 100, 110, 165.0]))
KEEP_IN = dict(tcp_x=(WORKSPACE_X[0], np.inf), wrist_x=(0.25, np.inf), y=WORKSPACE_Y, z=(-np.inf, 1.25),
               r_max=WORKSPACE_R)
ARC_BODIES = ("link_5", "link_6", "link_7", "flange", "tool", "fingers")
# where the optimiser starts: gripper down, TCP (0.546, 0, 0.179) in the middle of the workspace (the old
# (0, 35, 0, -80, 0, 50, 0) has the arm's end 6 mm inside the far arc: SLSQP got stuck there, cond 3e6)
CENTRE_DEG = (0, 30, 0, -90, 0, 60, 0)
# crude self-collision geometry [m]: spheres on the hand vs capsules on the base column and the upper arm
TOOL_SPHERE = (0.08, 0.11)  # (centre along flange z, radius): covers the 2F-85 + D405 envelope (r 107.5 mm)
WRIST_RADIUS = 0.09  # sphere at the joint-6 origin
BASE_RADIUS, ARM_RADIUS = 0.10, 0.08  # capsules base -> joint 2, joint 2 -> joint 4
SPEED_POINTS = ("flange", "TCP", "elbow", "wrist")
# the optimiser sees the constraints only at its samples: it works with limits this much tighter, and the
# result is then shrunk in fine steps until the dense check() passes with the nominal limits
OPT_TIGHTEN = dict(rate=0.97, distance=0.005, angle_deg=1.0)


def floor_guard():
    """fri_move.floor_guard() (test_excitation checks they agree): imported from there, it would need pyfri
    on the offline PC. Floor checks only, all at z = 0, the tool included."""
    return WorkspaceGuard(x=(-5.0, 5.0), y=(-5.0, 5.0), r_max=None, finger_floor=None)


def unpack(x, L):
    """q0 (7,), a (7, L), b (7, L) from the free variables x = [q0, a[:, :L-1], b[:, :L-1]]; the last
    harmonic gives zero velocity (sum a = 0) and zero acceleration (sum l b = 0) at t = 0."""
    x = np.asarray(x, dtype=float)
    q0, af, bf = x[:7], x[7:7 + 7 * (L - 1)].reshape(7, L - 1), x[7 + 7 * (L - 1):].reshape(7, L - 1)
    l = np.arange(1, L)
    a = np.column_stack([af, -af.sum(1)])
    b = np.column_stack([bf, -(bf * l).sum(1) / L])
    return q0, a, b


def make(q0, a, b, period, periods=1, **info):
    return dict(format=TRAJ_FORMAT, period_s=float(period), periods=int(periods), q0=np.asarray(q0).tolist(),
                a=np.asarray(a).tolist(), b=np.asarray(b).tolist(), **info)


def evaluate(traj, t):
    """Joint position, velocity, acceleration (N, 7) at times t (N,) [s]; a scalar t gives (7,) vectors.
    Past the end (periods x period) the trajectory stays at rest at its start pose."""
    q0, a, b = (np.asarray(traj[k], dtype=float) for k in ("q0", "a", "b"))
    w = 2 * np.pi / traj["period_s"]
    lw = w * np.arange(1, a.shape[1] + 1)
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    t_arr = np.where(t_arr > traj["period_s"] * traj["periods"], 0.0, np.maximum(t_arr, 0.0))
    S, C = np.sin(np.outer(t_arr, lw)), np.cos(np.outer(t_arr, lw))
    q = q0 + (S / lw) @ a.T - (C / lw) @ b.T
    qd = C @ a.T + S @ b.T
    qdd = (C * lw) @ b.T - (S * lw) @ a.T
    return (q[0], qd[0], qdd[0]) if np.ndim(t) == 0 else (q, qd, qdd)


def duration(traj):
    return traj["period_s"] * traj["periods"]


def _point_velocities(rots, origins, axes, Qd):
    """Positions and velocities (N, 3) of the speed-limited points for batch_frames output."""
    R7, O, Z = rots[:, 7], origins[:, :7], axes
    points = {"flange": (origins[:, 7], 7), "TCP": (origins[:, 7] + R7 @ np.asarray(TOOL_TCP), 7),
              "elbow": (origins[:, 3], 3), "wrist": (origins[:, 5], 5)}
    out = {}
    for name, (p, frame) in points.items():
        n = min(frame, 7)  # joints 1..n move the point (a joint origin is not moved by its own joint)
        v = np.cross(Z[:, :n], p[:, None, :] - O[:, :n]) * Qd[:, :n, None]
        out[name] = (p, v.sum(1))
    return out


def _segment_distance(p, a, b):
    """Distance from points p (N, 3) to segments a-b (N, 3)."""
    ab = b - a
    s = np.clip(np.sum((p - a) * ab, 1) / np.maximum(np.sum(ab * ab, 1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - a - s[:, None] * ab, axis=1)


def _self_clearance(rots, origins):
    """Smallest clearance (N,) between the hand spheres and the base column / upper arm capsules."""
    centre = origins[:, 7] + rots[:, 7, :, 2] * TOOL_SPHERE[0]
    base, shoulder, elbow = np.zeros_like(centre), origins[:, 1], origins[:, 3]
    gaps = []
    for p, r in ((centre, TOOL_SPHERE[1]), (origins[:, 5], WRIST_RADIUS)):
        gaps.append(_segment_distance(p, base, shoulder) - r - BASE_RADIUS)
        gaps.append(_segment_distance(p, shoulder, elbow) - r - ARM_RADIUS)
    return np.min(gaps, axis=0)


def _arc_radius(rots, origins, bodies, chunk=256):
    """Largest horizontal distance (N,) from the base axis of the TCP and the ARC_BODIES guard points."""
    tcp = origins[:, 7] + rots[:, 7] @ np.asarray(TOOL_TCP)
    r = np.hypot(tcp[:, 0], tcp[:, 1])
    for name, frame, local in bodies:
        if name not in ARC_BODIES:
            continue
        for i in range(0, len(r), chunk):  # (chunk, points, 2) at a time: the tool has 4608 points
            xy = local @ rots[i:i + chunk, frame, :2, :].transpose(0, 2, 1) + origins[i:i + chunk, frame, None, :2]
            r[i:i + chunk] = np.maximum(r[i:i + chunk], np.hypot(xy[..., 0], xy[..., 1]).max(1))
    return r


def _keep_in_margin(rots, origins, bodies):
    """Smallest distance (N,) inside KEEP_IN (negative outside): the TCP and the wrist boxes, the far arc
    for the TCP and the guard points `bodies` (floor_guard().bodies) of ARC_BODIES."""
    tcp = origins[:, 7] + rots[:, 7] @ np.asarray(TOOL_TCP)
    margins = []
    for p, x_range in ((tcp, KEEP_IN["tcp_x"]), (origins[:, 5], KEEP_IN["wrist_x"])):
        for axis, (lo, hi) in zip(range(3), (x_range, KEEP_IN["y"], KEEP_IN["z"])):
            margins += [p[:, axis] - lo, hi - p[:, axis]]
    margins.append(KEEP_IN["r_max"] - _arc_radius(rots, origins, bodies))
    return np.min(margins, axis=0)


def joint_range():
    """(lower, upper) [rad]: ID_RANGE_DEG within the joint limits minus LIMIT_MARGIN_DEG."""
    margin = Q_LIMIT - np.radians(LIMITS["limit_margin_deg"])
    return np.maximum(np.radians(ID_RANGE_DEG[0]), -margin), np.minimum(np.radians(ID_RANGE_DEG[1]), margin)


def _floor_heights(guard, rots, origins):
    """Lowest floor check point (N,) above z_min for batch_frames output (floor_margin, batched)."""
    tcp = (origins[:, 7] + rots[:, 7] @ guard.tcp)[:, 2]
    lows = [tcp]
    for _, frame, local in guard.bodies:
        lows.append((local @ rots[:, frame, 2, :].T).min(0) + origins[:, frame, 2])
    return np.min(lows, axis=0) - guard.z_min


class Problem:
    """Sampled constraint and objective functions of one optimisation set-up."""

    def __init__(self, profile, L, period, n_samples=100, model=None, base=None):
        self.nominal = dict(PROFILES[profile], **LIMITS)
        p, k = dict(self.nominal), OPT_TIGHTEN
        for key in ("speed_fraction", "acc_deg", "cart_speed"):
            p[key] *= k["rate"]
        p["floor_clearance"] += k["distance"]
        p["self_clearance"] += k["distance"]
        self.p, self.keep_in_pad, self.range_pad = p, k["distance"], np.radians(k["angle_deg"])
        self.L, self.period = L, period
        self.t = np.linspace(0, period, n_samples, endpoint=False)
        self.guard = floor_guard()
        self.model = model or dyn.RigidBodyModel.placeholder()
        self.base = base
        if base is not None:  # nominal parameter sizes: URDF + tool base parameters, friction 0.5 Nm (s/rad)
            nominal = np.abs(base["K"] @ self.model.pi)
            self.scale = np.r_[np.maximum(nominal, 0.02), np.full(21, 0.5)]
        n_x = 7 + 14 * (L - 1)
        # q, qd, qdd are linear in x: evaluate the unit vectors once
        cols = [self._eval(np.eye(n_x)[j]) for j in range(n_x)]
        self.B = [np.stack([c[i].ravel() for c in cols], 1) for i in range(3)]  # (N * 7, n_x) each
        self.n_x = n_x

    def _eval(self, x):
        q0, a, b = unpack(x, self.L)
        return evaluate(make(q0, a, b, self.period), self.t)

    def linear_constraints(self):
        """A x <= ub rows for joint position, velocity and acceleration limits at the samples."""
        n = len(self.t)
        lo, hi = joint_range()
        lo, hi = lo + self.range_pad, hi - self.range_pad
        vmax = np.tile(np.radians(SPEED_DATASHEET_DEG) * self.p["speed_fraction"], n)
        amax = np.full(7 * n, np.radians(self.p["acc_deg"]))
        A = np.vstack([self.B[0], -self.B[0], self.B[1], -self.B[1], self.B[2], -self.B[2]])
        ub = np.concatenate([np.tile(hi, n), -np.tile(lo, n), vmax, vmax, amax, amax])
        return A, ub

    def nonlinear(self, x):
        """Constraint values >= 0 (normalised): floor, Cartesian speed, self clearance, keep-in box, torque."""
        Q, Qd, Qdd = (B @ x for B in self.B)
        Q, Qd, Qdd = Q.reshape(-1, 7), Qd.reshape(-1, 7), Qdd.reshape(-1, 7)
        rots, origins, axes = dyn.batch_frames(Q)
        floor = _floor_heights(self.guard, rots, origins) / self.p["floor_clearance"] - 1.0
        speeds = [1.0 - np.linalg.norm(v, axis=1) / self.p["cart_speed"]
                  for _, v in _point_velocities(rots, origins, axes, Qd).values()]
        self_gap = _self_clearance(rots, origins) / self.p["self_clearance"] - 1.0
        keep_in = (_keep_in_margin(rots, origins, self.guard.bodies) - self.keep_in_pad) / 0.05
        tau = self.model.inverse_dynamics(Q, Qd, Qdd, friction=False)
        torque = 1.0 - np.abs(tau / (TORQUE_DATASHEET * self.p["torque_fraction"])).max(1)
        return np.concatenate([floor, np.min(speeds, 0), self_gap, keep_in, torque])

    def regressor(self, x):
        """Base regressor + friction columns over one period, (7 N, p)."""
        Q, Qd, Qdd = (B @ x for B in self.B)
        Q, Qd, Qdd = Q.reshape(-1, 7), Qd.reshape(-1, 7), Qdd.reshape(-1, 7)
        Y = dyn.regressor(Q, Qd, Qdd)[:, :, self.base["index"]]
        W = np.concatenate([Y, dyn.friction_regressor(Qd)], axis=2)
        return W.reshape(-1, W.shape[2])

    def d_criterion(self, x):
        """-log det(W_s^T W_s) / p with W_s = W diag(nominal parameter sizes) / sqrt(rows)."""
        W = self.regressor(x) * self.scale / np.sqrt(len(self.t))
        sign, logdet = np.linalg.slogdet(W.T @ W)
        return float(-logdet / W.shape[1]) if sign > 0 else 1e3

    def log_cond(self, x):
        W = self.regressor(x)
        s = np.linalg.svd(W / np.maximum(np.linalg.norm(W, axis=0), 1e-12), compute_uv=False)
        return float(np.log(s[0] / max(s[-1], 1e-300)))


def initial_guess(rng, L, centre, amplitude):
    """Random free variables around `centre` with harmonics falling off as 1/l (scaled into the limits later)."""
    x = np.zeros(7 + 14 * (L - 1))
    x[:7] = centre
    x[7:] = rng.normal(size=14 * (L - 1)) * np.tile(np.repeat(1.0 / np.arange(1, L), 1), 14) * amplitude
    return x


def _scale_into(problem, x, A, ub):
    """Shrink the oscillating part of x (q0 kept) until every constraint holds; None if it never does.
    Fine steps first: an optimum usually ends a hair outside a constraint."""
    for s in np.r_[0.998 ** np.arange(60), 0.8 ** np.arange(1, 40)]:
        y = x.copy()
        y[7:] *= s
        if np.all(A @ y <= ub) and problem.nonlinear(y).min() >= 0:
            return y
    return None


def optimize(profile="t1", period=20.0, L=5, seed=0, centre_deg=CENTRE_DEG, iterations=60,
             n_samples=100, periods=1, verbose=True):
    """Optimised trajectory dict (see make()) with its check() result under 'checks'."""
    from scipy.optimize import minimize  # offline only

    from kuka_infra.identification.dynamics_fit import base_parameters

    problem = Problem(profile, L, period, n_samples, base=base_parameters())
    A, ub = problem.linear_constraints()
    rng = np.random.default_rng(seed)
    x0 = None
    for _ in range(20):
        x0 = _scale_into(problem, initial_guess(rng, L, np.radians(centre_deg), 0.3), A, ub)
        if x0 is not None:
            break
    if x0 is None:
        raise ValueError("no feasible start: move centre_deg away from the floor and the joint limits")
    t0 = time.time()
    if verbose:
        print(f"start: cond {np.exp(problem.log_cond(x0)):.1f}, D {problem.d_criterion(x0):.2f}", flush=True)
    res = minimize(problem.d_criterion, x0, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": lambda x: ub - A @ x, "jac": lambda x: -A},
                                {"type": "ineq", "fun": problem.nonlinear}],
                   options={"maxiter": iterations, "ftol": 1e-4})
    x = res.x
    if not (np.all(A @ x <= ub + 1e-9) and problem.nonlinear(x).min() >= -1e-6):
        x = _scale_into(problem, x, A, ub) if problem.nonlinear(x).min() > -0.5 else None
        x = x0 if x is None else x

    def build(x):
        q0, a, b = unpack(x, L)
        return make(q0, a, b, period, periods, profile=profile, limits=dict(problem.nominal), seed=seed,
                    created=time.strftime("%Y-%m-%d %H:%M:%S"),
                    optimizer=f"SLSQP on D-optimality, {res.nit} iterations: {res.message}",
                    d_criterion=problem.d_criterion(x))

    traj = build(x)
    for _ in range(100):  # dense check with the nominal limits; shrink the oscillation 0.5 % at a time
        if check(traj, cond=False)["ok"]:
            break
        x = x.copy()
        x[7:] *= 0.995
        traj = build(x)
    traj["checks"] = check(traj)
    if verbose:
        c = traj["checks"]
        print(f"optimised: cond {c['cond']:.1f}, D {traj['d_criterion']:.2f} ({res.nit} iterations, "
              f"{time.time() - t0:.0f} s), ok {c['ok']} "
              f"{c['reasons']}", flush=True)
    return traj


def check(traj, dt=0.005, profile=None, model=None, cond=True):
    """Dense checks (one period every dt; the trajectory is periodic). Returns a dict with ok, the
    reasons it fails and the worst values; the floor check is fri/guard.py's (stopping distance at the
    outward speed included). cond=False skips the condition number (needs scipy)."""
    p = dict(PROFILES[profile or traj.get("profile", "t1")], **LIMITS)
    p.update(traj.get("limits", {}))
    t = np.arange(0.0, traj["period_s"], dt)
    Q, Qd, Qdd = evaluate(traj, t)
    rots, origins, axes = dyn.batch_frames(Q)
    guard = floor_guard()
    reasons = []
    margin = np.degrees(Q_LIMIT - np.abs(Q)).min(0)
    lo, hi = joint_range()
    outside = np.degrees(np.maximum(lo - Q, Q - hi)).max(0)
    speed = np.degrees(np.abs(Qd)).max(0) / SPEED_DATASHEET_DEG
    acc = np.degrees(np.abs(Qdd)).max(0)
    floor = _floor_heights(guard, rots, origins)
    ok_floor, bad, why, _ = guard.check_path(Q[::4], dt * 4, p["floor_clearance"])  # guard's own rule, 20 ms
    cart = {name: float(np.linalg.norm(v, axis=1).max()) for name, (_, v) in
            _point_velocities(rots, origins, axes, Qd).items()}
    tcp = origins[:, 7] + rots[:, 7] @ np.asarray(TOOL_TCP)
    gap = _self_clearance(rots, origins)
    tau = (model or dyn.RigidBodyModel.placeholder()).inverse_dynamics(Q, Qd, Qdd, friction=False)
    torque = np.abs(tau).max(0) / TORQUE_DATASHEET
    if margin.min() < p["limit_margin_deg"] - 1e-6:
        reasons.append(f"J{margin.argmin() + 1} {margin.min():.1f} deg from its limit")
    if outside.max() > 1e-6:
        reasons.append(f"J{outside.argmax() + 1} {outside.max():.1f} deg outside ID_RANGE_DEG")
    keep_in = _keep_in_margin(rots, origins, guard.bodies)
    if keep_in.min() < 0:
        reasons.append(f"TCP, wrist or the arm's end {-keep_in.min() * 1000:.0f} mm outside KEEP_IN")
    if speed.max() > p["speed_fraction"] + 1e-6:
        reasons.append(f"J{speed.argmax() + 1} at {speed.max() * 100:.0f} % of the data-sheet speed")
    if acc.max() > p["acc_deg"] + 1e-6:
        reasons.append(f"J{acc.argmax() + 1} accelerates at {acc.max():.0f} deg/s^2")
    if floor.min() < p["floor_clearance"] or not ok_floor:
        reasons.append(f"floor: lowest point {floor.min() * 1000:.0f} mm; {why}")
    for name, v in cart.items():
        if v > p["cart_speed"] + 1e-6:
            reasons.append(f"{name} at {v:.2f} m/s")
    if gap.min() < p["self_clearance"]:
        reasons.append(f"hand {gap.min() * 1000:.0f} mm from the base column / upper arm")
    if torque.max() > p["torque_fraction"]:
        reasons.append(f"J{torque.argmax() + 1} predicted at {torque.max() * 100:.0f} % of the data-sheet torque")
    q_start = evaluate(traj, 0.0)
    return dict(ok=not reasons, reasons=reasons, cond=float(np.exp(cond_of(traj))) if cond else None,
                start_deg=np.round(np.degrees(q_start[0]), 2).tolist(),
                limit_margin_deg=margin.round(1).tolist(), speed_fraction=speed.round(3).tolist(),
                acc_deg=acc.round(1).tolist(), floor_min_m=float(floor.min()), cart_speed_max=cart,
                self_clearance_min_m=float(gap.min()), keep_in_min_m=float(keep_in.min()),
                torque_fraction=torque.round(3).tolist(),
                tcp_box_m=[tcp.min(0).round(3).tolist(), tcp.max(0).round(3).tolist()],
                arc_radius_max_m=float(_arc_radius(rots, origins, guard.bodies).max()),
                end_speed=float(np.abs(Qd[0]).max()), end_acc=float(np.abs(Qdd[0]).max()))


def cond_of(traj, n_samples=200):
    """log condition number of the equilibrated base + friction regressor over one period."""
    from kuka_infra.identification.dynamics_fit import base_parameters

    t = np.linspace(0, traj["period_s"], n_samples, endpoint=False)
    Q, Qd, Qdd = evaluate(traj, t)
    Y = dyn.regressor(Q, Qd, Qdd)[:, :, base_parameters()["index"]]
    W = np.concatenate([Y, dyn.friction_regressor(Qd)], axis=2).reshape(-1, Y.shape[2] + 21)
    s = np.linalg.svd(W / np.maximum(np.linalg.norm(W, axis=0), 1e-12), compute_uv=False)
    return float(np.log(s[0] / s[-1]))


def save(traj, path):
    Path(path).write_text(json.dumps(traj, indent=1))


def load(path):
    traj = json.loads(Path(path).read_text())
    if traj.get("format") != TRAJ_FORMAT:
        raise ValueError(f"{path}: not a {TRAJ_FORMAT} file")
    return traj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="t1")
    ap.add_argument("--period", type=float, default=20.0, help="s")
    ap.add_argument("--harmonics", type=int, default=5)
    ap.add_argument("--periods", type=int, default=3, help="repetitions played by fri_excite")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--centre-deg", type=float, nargs=7, default=CENTRE_DEG)
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", type=Path, help="only check an existing trajectory file")
    args = ap.parse_args()
    if args.check:
        print(json.dumps(check(load(args.check)), indent=1))
        return
    traj = optimize(args.profile, args.period, args.harmonics, args.seed, args.centre_deg, args.iterations,
                    periods=args.periods)
    if not traj["checks"]["ok"]:
        raise SystemExit(f"not saved: {traj['checks']['reasons']}")
    out = args.out or Path(f"excite_{args.profile}_s{args.seed}.json")
    save(traj, out)
    print(f"saved {out}: start pose [deg] {traj['checks']['start_deg']}, {duration(traj):.0f} s")


if __name__ == "__main__":
    main()
