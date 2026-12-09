#!/usr/bin/env python3
"""Offline dynamic identification from fri_excite and fri_friction logs (numpy + scipy; cvxpy and
matplotlib are used when installed). Runs on the local PC, not in the FRI process.

Rigid body (fri_excite logs, DrakeFRIPositionDriver, joint torque sensors):
  1. rows of the 'play' phase in COMMANDING_ACTIVE, split where cabinet timestamps jump
  2. zero-phase Butterworth low pass (FILTER_HZ) of q and of the measured torque, central differences for
     qd and qdd, FILTER_TRIM_S cut at both ends of every segment, every DECIMATE-th row kept
  3. drive torque = MEASURED_TORQUE_SIGN x measured torque; with the tool lumped into link 7 (default) or
     its known payload (tool_payload.json + model.dynamics.TOOL_INERTIA_COM) subtracted first
  4. base parameters (QR with pivoting on random samples, base_parameters()) + per-joint friction
     (Coulomb tanh, viscous, offset) by weighted least squares (weights 1 / residual std per joint, two
     passes); standard deviations of every parameter
  5. physically consistent standard parameters: every link's 4x4 pseudo-inertia positive definite,
     friction >= 0, the URDF (+ tool) as a weak prior for directions the data cannot see.
     With cvxpy: the convex LMI problem (Wensing et al. 2018). Without: the same objective over a
     log-Cholesky parametrisation of the pseudo-inertias (Rucker & Wensing 2022), always consistent,
     solved by scipy least_squares from the prior (local optimum of a nonconvex problem; documented
     fallback, compare its residual with the base-parameter fit).
  6. cross validation on held-out logs (--validate), plots, and the model JSON (model.dynamics.MODEL_FORMAT)
     that fri_imp loads. Its 'friction' is the torque-mode friction from friction.py (merge with
     the friction command); the sensor-side friction of step 4 goes to identification.sensor_friction only:
     the joint torque sensors sit behind the gears, they cannot see the motor-side friction a torque
     command has to overcome (J7: 1.29 Nm breakaway, sensor ~0.24 Nm, 2026-10-28).

Torque-mode friction (fri_friction logs, DrakeFRITorqueDriver): per joint, constant-velocity rows of the
sweeps; the PC-side torque (velocity loop + friction feedforward, without the tool feedforward) is fitted
as fc tanh(qd / v_smooth) + fv qd + a Fourier series in q_j (what the cabinet's gravity compensation and
the tool model miss at that pose); breakaway torques from the ramps. The viscous term includes the spring
lag of q_cmd = q_measured (K x delay); the OSC uses the same spring cancellation, so it compensates it.

  python -m kuka_infra.identification.dynamics_fit identify excite_a.csv [excite_b.csv] --validate excite_c.csv --out iiwa_model.json
  python -m kuka_infra.identification.dynamics_fit friction fri_friction_j7.csv [...] --model iiwa_model.json   (adds friction)
  python -m kuka_infra.identification.dynamics_fit synthetic --out-dir /tmp/synthetic   (known model + noise -> logs -> fit)
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy import linalg, optimize, signal

from kuka_infra import paths
from kuka_infra.identification import excitation as ex
from kuka_infra.model import dynamics as dyn
from kuka_infra.fri.guard import Q_LIMIT

MEASURED_TORQUE_SIGN = -1.0  # drive torque = sign x getMeasuredTorque() (tool payload test 2026-10-29)
FILTER_HZ = 4.0  # PLACEHOLDER: >= 10x the highest excitation harmonic (5 / 20 s = 0.25 Hz); check the spectra
FILTER_ORDER = 4
FILTER_TRIM_S = 0.5
DECIMATE = 4  # 200 Hz -> 50 Hz rows: neighbouring rows of filtered data are not independent
PRIOR_WEIGHT = 1e-4  # weight of the URDF prior relative to the mean column energy (scaled parameters)
PARAM_SCALE = np.tile([1.0, 0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01], 7)  # kg, kg m, kg m^2
PSEUDO_EPS = 1e-6  # pseudo-inertia >= eps I
SPEED_TOL_FRICTION = 0.3  # friction fit: |qd - v_ref| <= 0.3 |v_ref| + 0.2 deg/s
FRICTION_SETTLE_S = 0.3
FRICTION_HARMONICS = 2

_BASE = {}


def base_parameters(n=400, seed=0, tol=1e-7):
    """Base parameters of the 70 standard ones: {'index': independent columns, 'K': (r, 70) with
    pi_base = K pi, 'rank': r}. Y[:, :, index] @ pi_base == Y @ pi for every motion."""
    key = (n, seed, tol)
    if key not in _BASE:
        rng = np.random.default_rng(seed)
        Q = rng.uniform(-Q_LIMIT, Q_LIMIT, (n, 7))
        W = dyn.regressor(Q, rng.normal(0, 1.5, (n, 7)), rng.normal(0, 4.0, (n, 7))).reshape(-1, dyn.N_INERTIAL)
        _, R, P = linalg.qr(W, mode="economic", pivoting=True)
        d = np.abs(np.diag(R))
        r = int(np.sum(d > tol * d[0]))
        index, dep = np.sort(P[:r]), np.sort(P[r:])
        beta = np.linalg.lstsq(W[:, index], W[:, dep], rcond=None)[0]
        K = np.zeros((r, dyn.N_INERTIAL))
        K[:, index] = np.eye(r)
        K[:, dep] = beta
        K[np.abs(K) < 1e-9] = 0.0
        _BASE[key] = {"index": index, "K": K, "rank": r}
    return _BASE[key]


def base_names(index):
    return [f"L{i // 10 + 1}.{dyn.PARAM_NAMES[i % 10]}" for i in index]


# ---------------------------------------------------------------- logs

def read_log(path):
    """{column: array} of a client CSV (numbers as float arrays, text columns as str arrays)."""
    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    cols = {}
    for i, name in enumerate(header):
        values = [r[i] for r in rows]
        try:
            cols[name] = np.array(values, dtype=float)
        except ValueError:
            cols[name] = np.array(values)
    return cols


def joints(cols, prefix):
    return np.column_stack([cols[f"{prefix}{i}"] for i in range(1, 8)])


def segments(mask, fri_time, dt=0.005, min_len=1.0):
    """[(start, stop)] index ranges where mask holds and the cabinet time advances by one cycle."""
    breaks = np.r_[True, np.abs(np.diff(fri_time) - dt) > 0.5 * dt]
    out, start = [], None
    for i in range(len(mask) + 1):
        inside = i < len(mask) and mask[i] and not (breaks[i] and start is not None)
        if start is not None and not inside:
            if (i - start) * dt >= min_len:
                out.append((start, i))
            start = None
        if i < len(mask) and mask[i] and start is None:
            start = i
    return out


def lowpass(x, cutoff, dt, order=FILTER_ORDER):
    b, a = signal.butter(order, cutoff * 2 * dt)
    return signal.filtfilt(b, a, x, axis=0)


def prepare(cols, cutoff=FILTER_HZ, decimate=DECIMATE, trim=FILTER_TRIM_S, phase="play"):
    """Q, Qd, Qdd, Tau (drive torque), Ext from the given phase of an fri_excite log."""
    dt = 0.005
    mask = (cols["phase"] == phase) & (cols["session"] == "COMMANDING_ACTIVE")
    t = cols["fri_time"]
    out = {k: [] for k in ("Q", "Qd", "Qdd", "Tau", "Ext")}
    q_all, tau_all, ext_all = joints(cols, "q"), joints(cols, "tau"), joints(cols, "ext")
    for a, b in segments(mask, t, dt, min_len=2 * trim + 1.0):
        q = lowpass(q_all[a:b], cutoff, dt)
        qd = np.gradient(q, dt, axis=0)
        qdd = np.gradient(qd, dt, axis=0)
        tau = MEASURED_TORQUE_SIGN * lowpass(tau_all[a:b], cutoff, dt)
        ext = lowpass(ext_all[a:b], cutoff, dt)
        keep = slice(int(trim / dt), b - a - int(trim / dt), decimate)
        for key, v in zip(out, (q, qd, qdd, tau, ext)):
            out[key].append(v[keep])
    if not out["Q"]:
        raise ValueError("no usable 'play' segment in the log")
    return {k: np.vstack(v) for k, v in out.items()}


# ---------------------------------------------------------------- least squares

def design(data, base=None, tool=None, friction=True, chunk=2000):
    """Rows (7N, p) and drive torques (7N,): base parameter (or, base=None, all 70 standard) columns, then
    21 friction columns. tool: standard parameters (10,) of a known tool on link 7, subtracted."""
    Q, Qd, Qdd, tau = data["Q"], data["Qd"], data["Qdd"], data["Tau"].copy()
    blocks = []
    for s in range(0, len(Q), chunk):
        Y = dyn.regressor(Q[s:s + chunk], Qd[s:s + chunk], Qdd[s:s + chunk])
        if tool is not None:
            tau[s:s + chunk] -= Y[:, :, 60:] @ tool
        Y = Y if base is None else Y[:, :, base["index"]]
        if friction:
            Y = np.concatenate([Y, dyn.friction_regressor(Qd[s:s + chunk])], axis=2)
        blocks.append(Y)
    Y = np.concatenate(blocks)
    return Y.reshape(-1, Y.shape[2]), tau.ravel()


def wls(A, b):
    """Two-pass weighted least squares, rows interleaved per joint. Returns (x, std, sigma per joint)."""
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    r = (b - A @ x).reshape(-1, 7)
    sigma = np.sqrt(np.mean(r ** 2, axis=0)) + 1e-9
    w = np.tile(1.0 / sigma, len(r))
    Aw, bw = A * w[:, None], b * w
    x = np.linalg.lstsq(Aw, bw, rcond=None)[0]
    rw = bw - Aw @ x
    s2 = rw @ rw / max(len(bw) - A.shape[1], 1)
    std = np.sqrt(np.diag(np.linalg.pinv(Aw.T @ Aw)) * s2)
    return x, std, sigma


def rms_per_joint(A, b, x):
    return np.sqrt(np.mean(((b - A @ x).reshape(-1, 7)) ** 2, axis=0))


# ---------------------------------------------------------------- physical consistency

def _pi_from_pseudo(J):
    Sigma = J[:3, :3]
    Io = np.trace(Sigma) * np.eye(3) - Sigma
    return np.r_[J[3, 3], J[:3, 3], Io[0, 0], Io[0, 1], Io[0, 2], Io[1, 1], Io[1, 2], Io[2, 2]]


def _theta_to_pi(theta):
    """Log-Cholesky: theta (10,) -> U upper triangular with exp diagonal, J = U U^T + PSEUDO_EPS I (the LMI's
    J >= eps I: a poorly excited link driven to the boundary stays inside it, not at -1e-16), -> pi (10,)."""
    U = np.zeros((4, 4))
    U[np.diag_indices(4)] = np.exp(theta[:4])
    U[0, 1], U[0, 2], U[0, 3], U[1, 2], U[1, 3], U[2, 3] = theta[4:]
    return _pi_from_pseudo(U @ U.T + PSEUDO_EPS * np.eye(4))


def _pi_to_theta(pi):
    w, V = np.linalg.eigh(dyn.pseudo_inertia(pi) - PSEUDO_EPS * np.eye(4))
    J = (V * np.maximum(w, 1e-12)) @ V.T  # a start closer than eps to the boundary begins just inside
    P = np.eye(4)[::-1]
    U = P @ np.linalg.cholesky(P @ J @ P) @ P  # upper triangular, U U^T = J
    return np.r_[np.log(np.diag(U)), U[0, 1], U[0, 2], U[0, 3], U[1, 2], U[1, 3], U[2, 3]]


def _reduce(A, b, w):
    """||w (A x - b)||^2 = ||R x - c||^2 + const (QR), so the fits below work on p x p systems."""
    Q, R = np.linalg.qr(A * w[:, None])
    return R, Q.T @ (b * w)


def physical_fit(A_std, b, w, prior, method="auto", n_friction=21):
    """Standard parameters (70) + friction (n_friction) minimising ||w (A_std x - b)||^2 + prior term,
    with positive-definite pseudo-inertias and fc, fv >= 0. method: 'lmi' (cvxpy), 'cholesky' or 'auto'."""
    R, c = _reduce(A_std, b, w)
    scale = np.r_[PARAM_SCALE, np.ones(n_friction)]
    Rs = R * scale  # scaled variables y = x / scale
    lam = PRIOR_WEIGHT * np.sum(Rs ** 2) / Rs.shape[1]
    y_prior = prior / PARAM_SCALE
    if method in ("auto", "lmi"):
        try:
            import cvxpy as cp
        except ImportError:
            if method == "lmi":
                raise
        else:
            return _fit_lmi(cp, Rs, c, lam, y_prior, scale, n_friction), "lmi (cvxpy)"
    return _fit_cholesky(Rs, c, lam, y_prior, scale, prior, n_friction), "log-Cholesky (scipy least_squares)"


def _fit_lmi(cp, Rs, c, lam, y_prior, scale, n_friction):
    y = cp.Variable(Rs.shape[1])
    x = cp.multiply(scale, y)
    cons = []
    for k in range(7):
        m, hx, hy, hz, Ixx, Ixy, Ixz, Iyy, Iyz, Izz = (x[10 * k + i] for i in range(10))
        J = cp.bmat([[(-Ixx + Iyy + Izz) / 2, -Ixy, -Ixz, hx], [-Ixy, (Ixx - Iyy + Izz) / 2, -Iyz, hy],
                     [-Ixz, -Iyz, (Ixx + Iyy - Izz) / 2, hz], [hx, hy, hz, m]])
        cons.append(J - PSEUDO_EPS * np.eye(4) >> 0)
    if n_friction:
        f = x[70:]
        cons += [f[0::3] >= 0, f[1::3] >= 0]
    obj = cp.sum_squares(Rs @ y - c) + lam * cp.sum_squares(y[:70] - y_prior)
    prob = cp.Problem(cp.Minimize(obj), cons)
    for solver in ("CLARABEL", "SCS"):
        if solver in cp.installed_solvers():
            prob.solve(solver=solver)
            break
    else:
        prob.solve()
    if y.value is None:
        raise RuntimeError(f"LMI fit failed: {prob.status}")
    return np.asarray(y.value) * scale


def _fit_cholesky(Rs, c, lam, y_prior, scale, prior, n_friction):
    theta0 = np.concatenate([_pi_to_theta(prior[10 * k:10 * k + 10]) for k in range(7)])
    # friction start: least squares with the prior's inertial part fixed
    Rf = Rs[:, 70:]
    f0 = np.linalg.lstsq(Rf, c - Rs[:, :70] @ y_prior, rcond=None)[0] if n_friction else np.zeros(0)
    f0[0::3], f0[1::3] = np.maximum(f0[0::3], 0), np.maximum(f0[1::3], 0)
    sl = np.sqrt(lam)

    def unpack(z):
        pi = np.concatenate([_theta_to_pi(z[10 * k:10 * k + 10]) for k in range(7)])
        return np.r_[pi / PARAM_SCALE, z[70:]]

    def residual(z):
        y = unpack(z)
        return np.r_[Rs @ y - c, sl * (y[:70] - y_prior)]

    lo = np.r_[np.full(70, -np.inf), np.tile([0.0, 0.0, -np.inf], n_friction // 3)]
    z0 = np.r_[theta0, np.clip(f0, lo[70:], np.inf)]
    res = optimize.least_squares(residual, z0, bounds=(lo, np.full(len(z0), np.inf)), x_scale="jac",
                                 max_nfev=2000, xtol=1e-12, ftol=1e-12)
    return unpack(res.x) * scale


# ---------------------------------------------------------------- identification

def identify(train, validate=(), tool_mode="lumped", payload=dyn.TOOL_PAYLOAD, physical="auto",
             cutoff=FILTER_HZ, decimate=DECIMATE, plots=None, verbose=True):
    """Fit on train logs (paths or prepared dicts); returns a result dict incl. 'model' (RigidBodyModel)."""
    def load(item):
        return prepare(read_log(item), cutoff, decimate) if isinstance(item, (str, Path)) else item

    data = [load(item) for item in train]
    merged = {k: np.vstack([d[k] for d in data]) for k in data[0]}
    tool = dyn.tool_params(*dyn.load_tool(payload)) if tool_mode == "known" else None
    prior = dyn.urdf_parameters(tool=dyn.load_tool(payload) if tool_mode == "lumped" else None)
    base = base_parameters()
    A, b = design(merged, base, tool)
    x, std, sigma = wls(A, b)
    rb = base["rank"]
    result = {"base_index": base["index"].tolist(), "base_names": base_names(base["index"]),
              "pi_base": x[:rb].tolist(), "pi_base_std": std[:rb].tolist(), "sigma_nm": sigma.tolist(),
              "sensor_friction": {n: x[rb + i::3].tolist() for i, n in enumerate(("coulomb", "viscous", "offset"))},
              "rows": len(merged["Q"]), "tool_mode": tool_mode, "filter_hz": cutoff, "decimate": decimate,
              "rms_train_base_nm": rms_per_joint(A, b, x).tolist(),
              "cond": float(np.linalg.cond(A / np.maximum(np.linalg.norm(A, axis=0), 1e-12)))}
    pi_phys, how = None, "none"
    if physical != "none":
        A_std, _ = design(merged, None, tool)
        w = np.tile(1.0 / sigma, len(merged["Q"]))
        sol, how = physical_fit(A_std, b, w, prior, method=physical)
        pi_phys, f_phys = sol[:70], sol[70:]
        result.update(rms_train_physical_nm=rms_per_joint(A_std, b, sol).tolist(),
                      physical_method=how, sensor_friction_physical=f_phys.tolist(),
                      pi_base_from_physical=(base["K"] @ pi_phys).tolist())
    result["validation"] = []
    for item in validate:
        d = load(item)
        Av, bv = design(d, base, tool)
        entry = {"log": str(item) if isinstance(item, (str, Path)) else "data", "rows": len(d["Q"]),
                 "rms_base_nm": rms_per_joint(Av, bv, x).tolist(),
                 "relative_base": (np.linalg.norm((bv - Av @ x).reshape(-1, 7), axis=0)
                                   / np.maximum(np.linalg.norm(bv.reshape(-1, 7), axis=0), 1e-9)).tolist()}
        if pi_phys is not None:
            Asv, _ = design(d, None, tool)
            entry["rms_physical_nm"] = rms_per_joint(Asv, bv, np.r_[pi_phys, f_phys]).tolist()
        result["validation"].append(entry)
    model_pi = pi_phys if pi_phys is not None else min_norm_standard(x[:rb], base, prior)
    if tool is not None:
        model_pi = model_pi.copy()
        model_pi[60:] += tool  # the controller's model always includes the tool
    meta = {"source": f"identified {time.strftime('%Y-%m-%d')} from {[str(t) for t in train if isinstance(t, (str, Path))]}",
            "includes_tool": True, "identification": {k: v for k, v in result.items()}}
    result["model"] = dyn.RigidBodyModel(model_pi, meta=meta)
    if plots:
        plot_fit(plots, data + [load(v) for v in validate], ["train"] * len(data) + ["validate"] * len(validate),
                 base, x, tool, np.r_[pi_phys, f_phys] if pi_phys is not None else None)
    if verbose:
        print(describe(result))
    return result


def min_norm_standard(pi_base, base, prior):
    """Standard parameters closest to the prior (scaled) that reproduce pi_base exactly (not necessarily
    physically consistent): used when the physical fit is skipped."""
    K = base["K"] * PARAM_SCALE
    y0 = prior / PARAM_SCALE
    y = y0 + K.T @ np.linalg.solve(K @ K.T, pi_base - K @ y0)
    return y * PARAM_SCALE


def describe(result):
    lines = [f"{result['rows']} rows, {len(result['pi_base'])} base parameters + friction, tool {result['tool_mode']}, "
             f"equilibrated cond {result['cond']:.0f}",
             "train rms [Nm] (base fit): " + " ".join(f"{v:.3f}" for v in result["rms_train_base_nm"])]
    if "rms_train_physical_nm" in result:
        lines.append(f"train rms [Nm] ({result['physical_method']}): "
                     + " ".join(f"{v:.3f}" for v in result["rms_train_physical_nm"]))
    for v in result["validation"]:
        lines.append(f"validation {v['log']}: rms [Nm] " + " ".join(f"{x:.3f}" for x in v["rms_base_nm"])
                     + "  relative " + " ".join(f"{x:.3f}" for x in v["relative_base"]))
        if "rms_physical_nm" in v:
            lines.append("    physical model rms [Nm] " + " ".join(f"{x:.3f}" for x in v["rms_physical_nm"]))
    rel = np.abs(np.array(result["pi_base_std"])) / np.maximum(np.abs(result["pi_base"]), 1e-9)
    worst = np.argsort(rel)[::-1][:5]
    lines.append("least certain base parameters: " + ", ".join(
        f"{result['base_names'][i]} {result['pi_base'][i]:+.4f} +- {result['pi_base_std'][i]:.4f}" for i in worst))
    return "\n".join(lines)


def plot_fit(out_dir, datasets, labels, base, x, tool, x_phys=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plots")
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for n, (d, label) in enumerate(zip(datasets, labels)):
        A, b = design(d, base, tool)
        fig, axes = plt.subplots(7, 1, figsize=(11, 13), sharex=True)
        t = np.arange(len(d["Q"])) * 0.005 * DECIMATE
        pred = (A @ x).reshape(-1, 7)
        meas = b.reshape(-1, 7)
        phys = None
        if x_phys is not None:
            As, _ = design(d, None, tool)
            phys = (As @ x_phys).reshape(-1, 7)
        for j, ax in enumerate(axes):
            ax.plot(t, meas[:, j], lw=1.0, label="measured")
            ax.plot(t, pred[:, j], lw=0.8, label="base fit")
            if phys is not None:
                ax.plot(t, phys[:, j], lw=0.8, ls="--", label="physical model")
            ax.set_ylabel(f"J{j + 1} [Nm]")
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].set_title(f"{label} {n}: drive torque")
        axes[-1].set_xlabel("s (play rows, concatenated)")
        fig.tight_layout()
        fig.savefig(out_dir / f"fit_{label}_{n}.png", dpi=90)
        plt.close(fig)


# ---------------------------------------------------------------- torque-mode friction

def friction_fit(cols, v_smooth=dyn.FRICTION_V_SMOOTH, harmonics=FRICTION_HARMONICS, cutoff=10.0):
    """{joint: fit} from an fri_friction log (one or more joints).

    --drive pc: the PC torque on the cruise rows that move at the reference speed. --drive spring: the spring
    torque (spring_nm) on every cruise row against the reference speed: averaged over stick-slip it is what
    keeps the joint moving at that speed; the viscous term then includes K x the cabinet's set-point lag
    (spring_stiffness_nm_rad, recovered from spring_nm / (qcmd - q), gives K). "offset" is the mean of the
    constant + position-dependent part over the cruise rows (its Fourier terms are collinear with the constant
    over a small range)."""
    dt = 0.005
    out = {}
    stage = cols["stage"]
    joint_col = cols["joint"].astype(int)
    spring = cols["drive"] == "spring" if "drive" in cols else np.zeros(len(stage), dtype=bool)
    for j in sorted(set(joint_col[joint_col > 0])):
        sel = (joint_col == j) & (cols["session"] == "COMMANDING_ACTIVE")
        i = j - 1
        q = cols[f"q{j}"]
        qd = np.gradient(lowpass(q, cutoff, dt), dt) if len(q) > 30 else np.zeros_like(q)
        tau_pc = cols["tau_loop"] + cols["tau_ff"]
        drive = np.where(spring, tau_pc + cols["spring_nm"], tau_pc) if spring.any() else tau_pc
        v_ref = cols["v_ref"]
        cruise = sel & (stage == "sweep") & (np.abs(v_ref) > 0) & (cols["cruise_t"] >= FRICTION_SETTLE_S)
        cruise &= spring | (np.abs(qd - v_ref) <= SPEED_TOL_FRICTION * np.abs(v_ref) + np.radians(0.2))
        if cruise.sum() < 50:
            continue
        qs, vs, ts = q[cruise], np.where(spring, v_ref, qd)[cruise], drive[cruise]
        cols_fit = [np.tanh(vs / v_smooth[i]), vs, np.ones_like(vs)]
        for m in range(1, harmonics + 1):
            cols_fit += [np.cos(m * qs), np.sin(m * qs)]
        A = np.column_stack(cols_fit)
        coef, *_ = np.linalg.lstsq(A, ts, rcond=None)
        r = ts - A @ coef
        breakaway = {}
        for sign, name in ((1, "positive"), (-1, "negative")):
            rows = np.flatnonzero(sel & (stage == "ramp") & (cols["breakaway"] == sign))
            if not len(rows):
                continue
            m = rows[0]
            if spring[m]:  # the largest spring torque of that ramp (its rows up to this one) before it broke loose
                start = m
                while start > 0 and sel[start - 1] and stage[start - 1] == "ramp":
                    start -= 1
                breakaway[name] = float(sign * np.max(sign * drive[start:m + 1]))
            else:
                breakaway[name] = float(tau_pc[m])
        vr = v_ref[cruise]
        means = {}
        speeds = np.round(np.abs(vr), 6)
        for v in np.unique(speeds):
            sides = [ts[(speeds == v) & (s * vr > 0)] for s in (1, -1)]
            means[f"{np.degrees(v):.2f}"] = [float(x.mean()) if len(x) else None for x in sides]
        out[j] = {"coulomb": float(coef[0]), "viscous": float(coef[1]), "offset": float(np.mean(A[:, 2:] @ coef[2:])),
                  "position_terms": coef[2:].tolist(), "rms_nm": float(np.sqrt(np.mean(r ** 2))),
                  "rows": int(cruise.sum()), "v_smooth": float(v_smooth[i]), "breakaway_nm": breakaway,
                  "mean_torque_by_speed_deg_s": means, "drive": "spring" if spring[cruise].all() else "pc",
                  "spring_lead_s": float(cols["spring_lead"][sel][0]) if "spring_lead" in cols else 0.0}
        if out[j]["drive"] == "spring":
            dq = cols[f"qcmd{j}"][cruise] - q[cruise]
            big = np.abs(dq) > 1e-5
            out[j]["spring_stiffness_nm_rad"] = float(np.median(ts[big] / dq[big])) if big.any() else None
    return out


def breakaway_table(cols, moved_deg=0.02, still_deg=0.01):
    """One row per breakaway ramp of an fri_friction log: the torque pushing the joint (PC torque + logged
    spring torque, any drive) when it broke loose (the client's criterion; spring: the largest before it) and
    when it had moved `moved_deg`, and how long the joint had stood within `still_deg` of where its ramp
    started (None: since the log began)."""
    stage, joint_col = cols["stage"], cols["joint"].astype(int)
    t = cols["fri_time"] - cols["fri_time"][0]
    tau_pc = cols["tau_loop"] + cols["tau_ff"]
    kind = cols["drive"] if "drive" in cols else np.full(len(stage), "pc")
    spring = kind == "spring"
    drive = tau_pc + cols["spring_nm"] if "spring_nm" in cols else tau_pc  # what pushes the joint
    out = []
    for m in np.flatnonzero((stage == "ramp") & (cols["breakaway"] != 0)):
        j, sign = joint_col[m], int(cols["breakaway"][m])
        q = cols[f"q{j}"]
        qcmd = cols[f"qcmd{j}"]
        ramping = (lambda k: abs(qcmd[k] - qcmd[k + 1]) > 1e-9) if spring[m] else (lambda k: tau_pc[k] != 0)
        start = m  # back to the end of the relax (no PC torque, or the set point standing still)
        while start > 0 and stage[start - 1] == "ramp" and joint_col[start - 1] == j and ramping(start - 1):
            start -= 1
        moving = np.flatnonzero(np.abs(np.degrees(q[:start + 1] - q[start])) > still_deg)
        moved = np.flatnonzero(np.abs(np.degrees(q[start:m + 1] - q[start])) > moved_deg)
        moved = start + moved[0] if len(moved) else m  # else the client saw its 1 deg/s first
        peak = lambda a, b: float(sign * np.max(sign * drive[a:b + 1])) if spring[m] else float(drive[b])
        out.append({"joint": int(j), "sign": sign, "drive": str(kind[m]),
                    "breakaway_nm": peak(start, m), "moved_nm": peak(start, moved),
                    "standing_s": float(t[start] - t[moving[-1]]) if len(moving) else None,
                    "q_deg": float(np.degrees(q[start]))})
    return out


def sensor_viscous(model):
    """The viscous friction the rigid-body fit saw on the torque sensors (clipped at 0), or None."""
    ident = model.meta.get("identification")
    if isinstance(ident, str):  # older saves wrote the record's repr
        import ast
        ident = ast.literal_eval(ident)
    f = (ident or {}).get("sensor_friction")
    return None if f is None else [max(v, 0.0) for v in f["viscous"]]


def merge_friction(model, fits, viscous=None):
    """Torque-mode friction into the model (joints not measured keep their values). A spring-drive fit's
    viscous term holds K x the set-point lag, so its joints take `viscous` (e.g. the sensor-side viscous of the
    rigid-body fit, clipped at 0) and the lag K / (fit viscous - that) is recorded with the fit."""
    for j, fit in fits.items():
        fv = fit["viscous"]
        if fit.get("drive") == "spring":
            fv = 0.0 if viscous is None else viscous[j - 1]
            k = fit.get("spring_stiffness_nm_rad")
            fit["setpoint_lag_s"] = (fit["viscous"] - max(fv, 0.0)) / k if k else None
        model.fc[j - 1], model.fv[j - 1] = max(fit["coulomb"], 0.0), max(fv, 0.0)
        model.v_smooth[j - 1] = fit["v_smooth"]
    record = model.meta.setdefault("friction_identification", {})
    record.update({str(j): fit for j, fit in fits.items()})
    return model


# ---------------------------------------------------------------- synthetic data

def simulate_log(traj, path, torque_fn, lag=0.004, noise_q=2e-5, noise_tau=0.15, offsets=None, seed=0,
                 settle=1.0, dt=0.005):
    """Write an fri_excite-format CSV of `traj` as the robot would produce it: measured q = trajectory
    delayed by `lag` + noise, measured torque = sign x (torque_fn(Q, Qd, Qdd) + offsets) + noise."""
    from kuka_infra.fri.log import CycleLog, joint_cols

    rng = np.random.default_rng(seed)
    names = ["IDLE", "MONITORING_WAIT", "MONITORING_READY", "COMMANDING_WAIT", "COMMANDING_ACTIVE"]
    phases = ["monitor", "approach", "settle", "play", "stopped", "done", "refused"]
    log = CycleLog(["t", "fri_time", "session", "phase", "traj_t", "rate"] + joint_cols("q", "qcmd", "qipo", "tau", "ext",
                                                                                        "taucmd"),
                   labels={"session": names, "phase": phases})
    T = ex.duration(traj)
    t_cmd = np.r_[np.zeros(int(settle / dt)), np.arange(0, T + dt / 2, dt)]
    phase = np.r_[np.full(int(settle / dt), 2), np.full(len(t_cmd) - int(settle / dt), 3)]
    Qc = ex.evaluate(traj, t_cmd)[0]
    Q, Qd, Qdd = ex.evaluate(traj, np.maximum(t_cmd - lag, 0.0))
    tau = torque_fn(Q, Qd, Qdd) + (0.0 if offsets is None else offsets)
    tau_msr = MEASURED_TORQUE_SIGN * tau + rng.normal(0, noise_tau, tau.shape)
    Qm = Q + rng.normal(0, noise_q, Q.shape)
    for k in range(len(t_cmd)):
        log.add(np.concatenate([[k * dt, 1.42e9 + k * dt, 4, phase[k], t_cmd[k], 1.0], Qm[k], Qc[k], Qc[0],
                                tau_msr[k], np.zeros(7), np.zeros(7)]))
    log.save_csv(path)
    return path


def perturbed_model(seed=1, mass=0.15, com=0.01, inertia=0.3, friction=True):
    """A plausible 'true' robot: URDF + tool with random mass/COM/inertia errors (kept physical) and
    sensor-side friction."""
    rng = np.random.default_rng(seed)
    links = dyn.urdf_links()
    m_t, c_t = dyn.load_tool()
    pi = []
    for k, (m, c, Ic) in enumerate(links):
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        e = np.linalg.eigvalsh(Ic) * (1 + inertia * rng.uniform(-1, 1, 3))
        e = np.sort(e)
        e[2] = min(e[2], 0.98 * (e[0] + e[1]))  # triangle inequality
        pi.append(dyn.link_params(m * (1 + mass * rng.uniform(-1, 1)), c + com * rng.normal(size=3), R @ np.diag(e) @ R.T))
    pi = np.concatenate(pi)
    pi[60:] += dyn.tool_params(m_t, c_t)
    fc = rng.uniform(0.1, 0.5, 7) if friction else None
    fv = rng.uniform(0.05, 0.4, 7) if friction else None
    return dyn.RigidBodyModel(pi, fc=fc, fv=fv, meta={"source": f"synthetic truth seed {seed}", "includes_tool": True})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("identify")
    a.add_argument("logs", nargs="+", type=Path)
    a.add_argument("--validate", nargs="*", type=Path, default=[])
    a.add_argument("--tool", choices=("lumped", "known"), default="lumped")
    a.add_argument("--payload", type=Path, default=dyn.TOOL_PAYLOAD)
    a.add_argument("--physical", choices=("auto", "lmi", "cholesky", "none"), default="auto")
    a.add_argument("--filter-hz", type=float, default=FILTER_HZ)
    a.add_argument("--decimate", type=int, default=DECIMATE)
    a.add_argument("--plots", type=Path)
    a.add_argument("--out", type=Path, default=Path("iiwa_model.json"))
    f = sub.add_parser("friction")
    f.add_argument("logs", nargs="+", type=Path)
    f.add_argument("--model", type=Path, help="model JSON to add the friction to (else the URDF placeholder)")
    f.add_argument("--out", type=Path)
    b = sub.add_parser("breakaway", help="fri_friction --drive pc ramps: breakaway torque vs standing time")
    b.add_argument("logs", nargs="+", type=Path)
    s = sub.add_parser("synthetic")
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.cmd == "breakaway":
        for log in args.logs:
            for r in breakaway_table(read_log(log)):
                stood = "-" if r["standing_s"] is None else f"{r['standing_s']:.1f}"
                print(f"J{r['joint']} {'+' if r['sign'] > 0 else '-'} {r['drive']:6s} at {r['q_deg']:7.2f} deg: breakaway "
                      f"{r['breakaway_nm']:+.2f} Nm (moved 0.02 deg at {r['moved_nm']:+.2f}), stood {stood} s")
        return
    if args.cmd == "identify":
        res = identify(args.logs, args.validate, args.tool, args.payload, args.physical, args.filter_hz,
                       args.decimate, args.plots)
        res["model"].save(args.out)
        print(f"model: {args.out}")
    elif args.cmd == "friction":
        model = dyn.RigidBodyModel.load(args.model) if args.model else dyn.RigidBodyModel.placeholder()
        fits = {}
        for log in args.logs:
            fits.update(friction_fit(read_log(log)))
        merge_friction(model, fits, sensor_viscous(model))
        for j, fit in fits.items():
            lag = fit.get("setpoint_lag_s")
            print(f"J{j}: coulomb {fit['coulomb']:.3f} Nm, viscous {fit['viscous']:.3f} Nm s/rad"
                  + (f" (set-point lag {1000 * lag:.1f} ms)" if lag is not None else "")
                  + f", rms {fit['rms_nm']:.3f} Nm, breakaway {fit['breakaway_nm']}, {fit['rows']} rows")
        out = args.out or args.model or Path("iiwa_model.json")
        model.save(out)
        print(f"model: {out}")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        truth = perturbed_model(args.seed)
        trajs = [ex.load(p) for p in sorted(paths.data("dynamics").glob("excite_t1_s*.json"))]
        if len(trajs) < 2:
            raise SystemExit("needs two excite_t1_s*.json next to this file (excitation.py)")
        logs = [simulate_log(tr, args.out_dir / f"synthetic_{k}.csv", truth.inverse_dynamics, seed=k)
                for k, tr in enumerate(trajs[:2])]
        res = identify([logs[0]], [logs[1]], plots=args.out_dir)
        err = np.array(res["pi_base"]) - base_parameters()["K"] @ truth.pi
        print("base parameter error / std:", np.round(err / np.array(res["pi_base_std"]), 1).tolist())


if __name__ == "__main__":
    main()
