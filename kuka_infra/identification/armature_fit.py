#!/usr/bin/env python3
"""Offline coupled armature/damping identification from fri_delay CSV logs.

Fit all seven encoder positions in torque-edge windows, with nominal cabinet K,
zero torque transport delay and a constant rigid-link mass matrix at each stage's
qcmd anchor. For H=M+diag(a), propagate the 14-state system exactly by matrix
exponentials: each row's torque acts AFTER its measured state (ZOH). Each edge
has independent initial position/velocity and piecewise constant force terms,
eliminated by linear least squares (variable projection). During sliding the
force is constant; at reversals it may change. Near rest an independent force
per observation interval represents static reactions of passive joints. Encoder
increment signs define those intervals; no logged qd or differentiated positions
enter the residual. A simpler single-force-per-edge check is also reported.

Requires numpy, scipy, matplotlib and kuka_infra.model.dynamics. Run:
  python -m kuka_infra.identification.armature_fit LOG.csv [LOG2.csv ...] --model kuka_infra/data/dynamics/iiwa_model.json \
      --out delay/armature_out/real
Creates/replaces OUT.json and OUT_*.png. --pre-ms and --post-ms set edge windows;
--rest-speed sets the near-rest threshold [rad/s] (default 0.0005), and
--stiffness-check adds a diagnostic fit with seven free stiffness scales.
Torque waves alone are used: position-path lag/velocity feedforward are not
identified. Split-fit spreads are descriptive sensitivity, NOT confidence
intervals; passive-only joint estimates in a partial log may be unidentifiable.
"""

import sys

# Honour the requested write boundary, including adjacent imported modules.
sys.dont_write_bytecode = True

import argparse
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

# These tiny dense systems are faster with one BLAS worker, including CLI use.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from scipy.linalg import expm, svd
from scipy.optimize import least_squares

from kuka_infra.identification.delay_fit import CYCLE_S, K_SPRING, edge_groups
from kuka_infra.model.dynamics import RigidBodyModel


@dataclass
class Stage:
    source: str
    index: int
    occurrence: int
    joint: int  # one based, as in the CSV
    wave: str
    t: np.ndarray
    q: np.ndarray
    target: np.ndarray
    overlay: np.ndarray
    level: np.ndarray


@dataclass
class Window:
    source: str
    stage: int
    joint: int
    wave: str
    edge: int  # zero based within the original stage, BEFORE exclusions
    edge_time: float
    t: np.ndarray  # relative to window start, measured fri_time differences
    q: np.ndarray  # relative to the stage's anchor
    force: np.ndarray  # known changes; its constant component is a nuisance
    mass: np.ndarray
    anchor: np.ndarray
    relative_edge: float


def read_stages(paths):
    """Read ALL q/qcmd/taucmd channels; keep restarts and fragments separate."""
    stages, notes = [], []
    required = {"fri_time", "session", "phase", "stage_index", "joint", "wave", "level"}
    required |= {f"{p}{j}" for p in ("q", "qcmd", "taucmd") for j in range(1, 8)}
    for path in map(Path, paths):
        data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8"))
        missing = required - set(data.dtype.names or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        start, occurrence = 0, 0
        while start < len(data):
            if data["phase"][start] != "run":
                start += 1
                continue
            keys = ("stage_index", "joint", "wave", "session")
            key = tuple(data[k][start] for k in keys)
            end = start + 1
            while end < len(data) and data["phase"][end] == "run" and all(
                data[k][end] == v for k, v in zip(keys, key, strict=True)
            ):
                end += 1
            part, start = data[start:end], end
            occurrence += 1
            index, joint, wave, session = key
            if int(joint) != joint or not 1 <= joint <= 7 or wave not in ("torque", "position"):
                raise ValueError(f"{path}: invalid run joint/wave {joint}, {wave}")
            if int(index) != index:
                raise ValueError(f"{path}: invalid stage_index {index}")
            if session != "COMMANDING_ACTIVE":
                notes.append(f"{path.name}: ignored stage {index} in {session}")
                continue
            t = part["fri_time"].astype(float)
            t -= t[0]
            values = [np.column_stack([part[f"{p}{j}"] for j in range(1, 8)]).astype(float)
                      for p in ("q", "qcmd", "taucmd")]
            level = part["level"].astype(float)
            if not all(np.all(np.isfinite(x)) for x in (t, level, *values)):
                raise ValueError(f"{path}: nonfinite data in stage {index}")
            if np.any(np.diff(t) <= 0):
                raise ValueError(f"{path}: fri_time must increase strictly within stage {index}")
            if len(t) < 10:
                notes.append(f"{path.name}: ignored {len(t)}-row stage {index} fragment")
                continue
            stages.append(Stage(str(path.resolve()), int(index), occurrence, int(joint), str(wave),
                                t, *values, level))
    if not stages:
        raise ValueError("No usable COMMANDING_ACTIVE run stages")
    return stages, notes


def make_windows(stages, model, pre_s=0.020, post_s=0.120):
    """Keep packet gaps, except when a changed command could be hidden in one."""
    if pre_s < 0 or post_s < 0.040:
        raise ValueError("Require pre_s >= 0 and post_s >= 0.040")
    if np.any(model.armature != 0):
        raise ValueError("The link model contains nonzero armature; refusing to count it twice")
    windows, rejected, anchors = [], [], []
    for s in stages:
        if s.wave != "torque":
            continue
        anchor = np.median(s.target, axis=0)
        if np.max(np.abs(s.target - anchor)) > 1e-6:
            raise ValueError(f"{s.source}: torque stage {s.index} has a moving qcmd anchor")
        anchors.append(anchor)
        mass = model.mass_matrix(anchor)
        np.linalg.cholesky(mass)
        groups = edge_groups(s)
        for e, group in enumerate(groups):
            row = group[0]
            edge_t = s.t[row]
            rows = np.flatnonzero((s.t >= edge_t - pre_s - 1e-6) & (s.t <= edge_t + post_s + 1e-6))
            reason = None
            if s.t[0] > edge_t - pre_s + 1e-6 or s.t[-1] < edge_t + post_s - 1e-6:
                reason = "incomplete window at stage boundary"
            elif len(rows) < 10:
                reason = "fewer than 10 observations"
            elif e + 1 < len(groups) and s.t[groups[e + 1][0]] <= edge_t + post_s:
                reason = "next edge overlaps window"
            else:
                # A lost packet on a ramp means an unobserved input, not just an
                # irregular observation. Do not invent that command's timestamp.
                check = np.arange(max(1, rows[0]), rows[-1] + 1)
                gaps = np.diff(s.t)[check - 1] > 1.5 * CYCLE_S
                changes = np.abs(np.diff(s.level)[check - 1]) > 1e-8
                if np.any(gaps & changes):
                    reason = "command changes across a packet gap"
            if reason:
                rejected.append(dict(source=s.source, stage=s.occurrence, joint=s.joint,
                                     edge=e, time_s=float(edge_t), reason=reason))
                continue
            force = s.overlay[rows] - s.overlay[rows[0]]
            windows.append(Window(s.source, s.occurrence, s.joint, s.wave, e, float(edge_t),
                                  s.t[rows] - s.t[rows[0]], s.q[rows] - anchor, force,
                                  mass, anchor, float(edge_t - s.t[rows[0]])))
    if not windows:
        raise ValueError("No usable torque-edge windows")
    if np.max(np.ptp(anchors, axis=0)) > np.deg2rad(1.0):
        raise ValueError("Torque anchors differ by >1 degree: fit these poses separately")
    return windows, rejected


def state_matrix(mass, armature, damping, stiffness):
    n = len(armature)
    h = mass + np.diag(armature)
    a = np.zeros((2 * n, 2 * n))
    a[:n, n:] = np.eye(n)
    a[n:, :n] = -np.linalg.solve(h, np.diag(stiffness))
    a[n:, n:] = -np.linalg.solve(h, np.diag(damping))
    return a


def friction_boundaries(q, t, threshold=0.0005):
    """Piecewise constant force changes at slip reversals and near rest.

    Only encoder increment signs are used, never acceleration or logged qd.
    During sustained sliding a joint has one constant force. Near rest, an
    independent force per observation interval represents the unknown static
    reaction; a constant Coulomb force cannot model a stuck passive joint.
    """
    velocity = np.diff(q, axis=0) / np.diff(t)[:, None]
    sign = np.where(np.abs(velocity) > threshold, np.sign(velocity), 0)
    return [(j, r) for r in range(1, len(sign)) for j in range(q.shape[1])
            if sign[r, j] == 0 or sign[r - 1, j] == 0 or sign[r, j] != sign[r - 1, j]]


class ProjectedModel:
    """Batched exact propagation, followed by independent per-edge projection."""

    def __init__(self, windows, stiffness=K_SPRING, friction_mode="segmented", rest_speed=0.0005):
        if friction_mode not in ("constant", "segmented"):
            raise ValueError(f"Unknown friction mode {friction_mode}")
        if not np.isfinite(rest_speed) or rest_speed <= 0:
            raise ValueError("rest_speed must be finite and positive")
        self.windows = windows
        self.k = np.asarray(stiffness, dtype=float)
        self.n = len(self.k)
        self.groups = []
        # Group identical observation/plant patterns so all edge inputs share
        # one propagator and one small nuisance least-squares factorization.
        grouped = {}
        for i, w in enumerate(windows):
            boundaries = tuple(friction_boundaries(w.q, w.t, rest_speed)) if friction_mode == "segmented" else ()
            key = (w.mass.tobytes(), w.t.tobytes(), boundaries)
            grouped.setdefault(key, []).append(i)
        for key, indices in grouped.items():
            w = windows[indices[0]]
            self.groups.append((indices, w.t, w.mass, key[2],
                                np.stack([windows[i].q for i in indices], axis=-1),
                                np.stack([windows[i].force for i in indices], axis=-1)))

    def evaluate(self, armature, damping, stiffness_scale=None, predictions=False):
        n = self.n
        k = self.k if stiffness_scale is None else self.k * stiffness_scale
        residuals = [None] * len(self.windows)
        predicted = [None] * len(self.windows)
        if predictions:
            self.linear_diagnostics = [None] * len(self.windows)
        systems, transitions = {}, {}
        for indices, t, mass, boundaries, y, force in self.groups:
            key = mass.tobytes()
            if key not in systems:
                systems[key] = state_matrix(mass, armature, damping, k)
            a = systems[key]
            phi = np.eye(2 * n)
            force_basis = np.zeros((2 * n, n + len(boundaries)))
            force_map = np.column_stack((np.eye(n), np.zeros((n, len(boundaries)))))
            changes = {}
            for c, (joint, row) in enumerate(boundaries):
                changes.setdefault(row, []).append((joint, n + c))
            state = np.zeros((2 * n, len(indices)))
            cols, known = [], []
            for r in range(len(t)):
                # Force is parameterized by its equilibrium displacement for
                # conditioning: constant c corresponds to diag(k)*x_eq.
                cols.append(np.column_stack((phi[:n], force_basis[:n])))
                known.append(state[:n].copy())
                if r + 1 == len(t):
                    break
                dt = float(t[r + 1] - t[r])
                cache_key = (key, dt)
                if cache_key not in transitions:
                    e = expm(a * dt)
                    b = (np.eye(2 * n)[:, :n] - e[:, :n]) / k
                    transitions[cache_key] = e, b
                e, b = transitions[cache_key]
                for joint, column in changes.get(r, []):
                    force_map[joint, column] = 1
                state = e @ state + b @ force[r]
                phi = e @ phi
                force_basis = e @ force_basis + (b * k) @ force_map
            design = np.concatenate(cols)
            known = np.stack(known)
            target = (y - known).reshape(-1, len(indices))
            scale = np.linalg.norm(design, axis=0)
            scale = np.maximum(scale, 1e-30)
            # Project in observation space rather than forming potentially huge,
            # nonunique force coefficients for stuck coordinates. Rank truncation
            # removes redundant nuisance columns, not measured samples.
            u, singular, _ = svd(design / scale, full_matrices=False, check_finite=False)
            u = u[:, singular > singular[0] * 1e-8]
            pred = known + (u @ (u.T @ target)).reshape(y.shape)
            for j, index in enumerate(indices):
                residuals[index] = (pred[:, :, j] - y[:, :, j]).ravel()
                if predictions:
                    predicted[index] = pred[:, :, j]
                    self.linear_diagnostics[index] = dict(columns=design.shape[1], rank=u.shape[1],
                                                         residual_dimensions=design.shape[0] - u.shape[1])
        residual = np.concatenate(residuals)
        return (residual, predicted) if predictions else residual


def fit(windows, stiffness=K_SPRING, initial=None, stiffness_check=False, max_nfev=100,
        friction_mode="segmented", rest_speed=0.0005):
    """Fit shared a>=0 and D>=0, profiling initial states and force segments."""
    if not windows:
        raise ValueError("Cannot fit an empty collection of windows")
    started = time.perf_counter()
    k = np.asarray(stiffness, dtype=float)
    n = len(k)
    mass = np.mean([w.mass for w in windows], axis=0)
    if initial is None:
        a0 = np.full(n, 0.2)
        initial = np.r_[a0, 2 * np.sqrt(k * (np.diag(mass) + a0))]
    initial = np.asarray(initial, dtype=float)[:2 * n]
    scale = np.r_[np.maximum(np.diag(mass), 0.1), 2 * np.sqrt(k * (np.diag(mass) + 0.2))]
    lower, upper = np.zeros(2 * n), np.full(2 * n, np.inf)
    if stiffness_check:
        initial = np.r_[initial, np.ones(n)]
        scale = np.r_[scale, np.ones(n)]
        lower, upper = np.r_[lower, np.full(n, 0.5)], np.r_[upper, np.full(n, 1.5)]
    projected = ProjectedModel(windows, k, friction_mode, rest_speed)

    def residual(p):
        # Scaling to milliradians affects convergence tolerances, not weights.
        return 1e3 * projected.evaluate(p[:n], p[n:2 * n], p[2 * n:] if stiffness_check else None)

    result = least_squares(residual, initial, bounds=(lower, upper), x_scale=scale,
                           ftol=2e-8, xtol=2e-7, gtol=1e-8, diff_step=1e-4, max_nfev=max_nfev)
    scales = result.x[2 * n:] if stiffness_check else np.ones(n)
    r, pred = projected.evaluate(result.x[:n], result.x[n:2 * n], scales, predictions=True)
    singular = np.linalg.svd(result.jac * scale, compute_uv=False)
    return dict(armature_kg_m2=result.x[:n].tolist(), damping_nm_s_rad=result.x[n:2 * n].tolist(),
                stiffness_scale=scales.tolist(), success=bool(result.success), message=result.message,
                stiffness_at_bounds=((scales < 0.50001) | (scales > 1.49999)).tolist(),
                friction_mode=friction_mode, rest_speed_rad_s=rest_speed,
                elapsed_s=time.perf_counter() - started,
                residual_dimensions_after_projection=sum(d["residual_dimensions"]
                                                         for d in projected.linear_diagnostics),
                nfev=int(result.nfev), optimality=float(result.optimality),
                scaled_jacobian_singular_values=singular.tolist(),
                scaled_jacobian_condition=float(singular[0] / max(singular[-1], 1e-30)),
                armature_at_zero=(result.x[:n] < 1e-6).tolist(),
                edges=len(windows), excited_joints=sorted({w.joint for w in windows}),
                rms_urad=float(1e6 * np.sqrt(np.mean(r ** 2)))), pred


def residual_summary(windows, predictions):
    by_wave, by_excited = {}, {}
    for w, p in zip(windows, predictions, strict=True):
        r = p - w.q
        by_wave.setdefault(w.wave, []).append(r)
        by_excited.setdefault(str(w.joint), []).append(r)

    def summarize(parts):
        r = np.concatenate(parts)
        return dict(samples=len(r), per_joint_urad=(1e6 * np.sqrt(np.mean(r ** 2, axis=0))).tolist(),
                    all_joints_urad=float(1e6 * np.sqrt(np.mean(r ** 2))))

    all_rows = [p - w.q for w, p in zip(windows, predictions, strict=True)]
    return dict(**summarize(all_rows), per_wave={k: summarize(v) for k, v in by_wave.items()},
                per_excited_joint={k: summarize(v) for k, v in by_excited.items()},
                excited_joint_urad=[float(1e6 * np.sqrt(np.mean(np.concatenate(
                    [p[:, j] - w.q[:, j] for w, p in zip(windows, predictions, strict=True)
                     if w.joint == j + 1]) ** 2))) if any(w.joint == j + 1 for w in windows) else None
                    for j in range(len(windows[0].anchor))])


def one_dof_comparison(windows, rest_speed=0.0005):
    results = {}
    for kind in ("locked_Mjj", "free_inverse_Minv_jj"):
        rows = []
        for j in range(7):
            selected = []
            for w in windows:
                if w.joint != j + 1:
                    continue
                base = w.mass[j, j] if kind == "locked_Mjj" else 1 / np.linalg.inv(w.mass)[j, j]
                selected.append(replace(w, mass=np.array([[base]]), q=w.q[:, j:j + 1],
                                        force=w.force[:, j:j + 1], anchor=w.anchor[j:j + 1]))
            if not selected:
                rows.append(None)
                continue
            fitted, _ = fit(selected, K_SPRING[j:j + 1], rest_speed=rest_speed)
            fitted["base_inertia_kg_m2"] = float(np.mean([w.mass[0, 0] for w in selected]))
            rows.append(fitted)
        results[kind] = rows
    return results


def split_refits(windows, full, rest_speed=0.0005):
    initial = full["armature_kg_m2"] + full["damping_nm_s_rad"]
    groups = {"odd_edges": [w for w in windows if w.edge % 2 == 0],
              "even_edges": [w for w in windows if w.edge % 2 == 1]}
    groups.update({f"log:{source}": [w for w in windows if w.source == source]
                   for source in sorted({w.source for w in windows})})
    fits = {}
    for name, selected in groups.items():
        if not selected:
            continue
        print(f"Refit {name}: {len(selected)} edges", flush=True)
        result, _ = fit(selected, initial=initial, rest_speed=rest_speed)
        result["unexcited_joints"] = sorted(set(range(1, 8)) - set(result["excited_joints"]))
        fits[name] = result
    # The full envelope is deliberately retained even for weak partial-log
    # fits; also provide an envelope restricted to directly excited joints.
    envelope, direct = {}, {}
    for key in ("armature_kg_m2", "damping_nm_s_rad"):
        delta = np.array([np.abs(np.array(v[key]) - full[key]) for v in fits.values()])
        envelope[key] = np.max(delta, axis=0).tolist()
        mask = np.array([[j + 1 in v["excited_joints"] for j in range(7)] for v in fits.values()])
        direct[key] = np.max(np.where(mask, delta, 0), axis=0).tolist()
    return dict(definition="Maximum absolute deviation of odd/even and per-log refits from full fit; "
                "descriptive sensitivity, not a confidence interval. Passive-only partial-log values "
                "are weakly identified. Direct-excitation envelope excludes those values.",
                max_deviation=envelope, directly_excited_max_deviation=direct, refits=fits)


def save_plots(prefix, windows, predictions):
    os.environ["MPLCONFIGDIR"] = str(prefix.parent.resolve() / ".matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for joint in range(1, 8):
        candidates = [i for i, w in enumerate(windows) if w.joint == joint]
        if not candidates:
            continue
        chosen = [candidates[i] for i in np.unique(np.linspace(0, len(candidates) - 1, 3).astype(int))]
        fig, axes = plt.subplots(7, len(chosen), figsize=(4.2 * len(chosen), 12), squeeze=False,
                                 sharex="col", constrained_layout=True)
        for col, i in enumerate(chosen):
            w, p = windows[i], predictions[i]
            ts = 1000 * (w.t - w.relative_edge)
            for j in range(7):
                ax = axes[j, col]
                baseline = w.q[0, j]
                ax.plot(ts, 1e3 * (w.q[:, j] - baseline), ".-", ms=3, lw=0.8, label="measured")
                ax.plot(ts, 1e3 * (p[:, j] - baseline), "--", lw=1.2, label="coupled fit")
                ax.axvline(0, color="0.65", lw=0.6)
                ax.grid(alpha=0.2)
                if col == 0:
                    ax.set_ylabel(f"J{j + 1} [mrad]")
                if j == 0:
                    ax.set_title(f"{Path(w.source).stem[-6:]} / edge {w.edge + 1}")
                if j == 6:
                    ax.set_xlabel("Time from command edge [ms]")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"J{joint} torque excitation; all seven observed joints\n"
                     "Independent initial state and piecewise constant friction forces")
        fig.savefig(f"{prefix}_j{joint}_torque.png", dpi=140)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pre-ms", type=float, default=20.0)
    parser.add_argument("--post-ms", type=float, default=120.0)
    parser.add_argument("--stiffness-check", action="store_true")
    parser.add_argument("--rest-speed", type=float, default=0.0005, help="near-rest encoder speed [rad/s]")
    args = parser.parse_args()
    start = time.perf_counter()
    stages, notes = read_stages(args.logs)
    model = RigidBodyModel.load(args.model)
    windows, rejected = make_windows(stages, model, args.pre_ms / 1000, args.post_ms / 1000)
    print(f"Coupled fit: {len(windows)} torque edges, all 7 measured joints", flush=True)
    full, predictions = fit(windows, rest_speed=args.rest_speed)
    print(f"Primary fit: RMS {full['rms_urad']:.2f} urad, {full['nfev']} evaluations, "
          f"{full['elapsed_s']:.1f} s", flush=True)
    report = dict(**full, inputs=[str(p.resolve()) for p in args.logs], model=str(args.model.resolve()),
                  method=dict(pre_ms=args.pre_ms, post_ms=args.post_ms, stiffness_nm_rad=K_SPRING.tolist(),
                              torque_delay_ms=0, waves_used=["torque"], integration="exact ZOH matrix exponential",
                              nonlinear="shared diagonal armature and damping",
                              nuisance="independent initial q, qd and piecewise constant force per edge; "
                              "one force during each slip segment, free interval forces near rest",
                              rest_speed_rad_s=args.rest_speed,
                              friction_partition="encoder increments / actual fri_time interval; "
                              "partition fixed before optimization",
                              weighting="equal weight per observed angle sample"),
                  rejected_edges=rejected, notes=notes)
    report["edge_windows"] = [dict(source=w.source, stage=w.stage, joint=w.joint, wave=w.wave,
                                   edge=w.edge, edge_time_in_stage_s=w.edge_time, samples=len(w.t),
                                   begin_from_edge_s=-w.relative_edge,
                                   end_from_edge_s=float(w.t[-1] - w.relative_edge)) for w in windows]
    anchors = np.unique(np.stack([w.anchor for w in windows]), axis=0)
    anchor = anchors.mean(axis=0)
    report["anchor_pose_rad"] = anchor.tolist()
    report["anchor_pose_deg"] = np.degrees(anchor).tolist()
    report["stage_anchors_rad"] = anchors.tolist()
    report["mass_matrix_at_reference_anchor"] = model.mass_matrix(anchor).tolist()
    report["damping_ratios"] = (np.array(full["damping_nm_s_rad"]) / (2 * np.sqrt(K_SPRING *
        (model.mass_matrix(anchor).diagonal() + full["armature_kg_m2"])))).tolist()
    report["uncertainties"] = split_refits(windows, full, args.rest_speed)
    report["residual_rms"] = residual_summary(windows, predictions)
    print("Fitting 1-DOF comparisons", flush=True)
    report["one_dof_comparison"] = one_dof_comparison(windows, args.rest_speed)
    report["constant_force_check"], _ = fit(windows, friction_mode="constant")
    if args.stiffness_check:
        report["stiffness_check"], _ = fit(windows, initial=full["armature_kg_m2"] +
                                          full["damping_nm_s_rad"], stiffness_check=True, rest_speed=args.rest_speed)
        if any(report["stiffness_check"]["stiffness_at_bounds"]):
            notes.append("Free-stiffness diagnostic reaches a bound; do not use it to replace nominal K.")
    report["notes"].append("Position waves excluded; their set-point lag and velocity feedforward are not fitted.")
    report["notes"].append("Friction segmentation is conditioned on measured motion. Near-rest force freedom "
                           "can absorb model error; residuals are conditional fits, not open-loop replay validation.")
    for name, result in report["uncertainties"]["refits"].items():
        if result["unexcited_joints"]:
            notes.append(f"{name}: J{result['unexcited_joints']} were not directly excited; "
                         "their fitted values are excluded from the direct-excitation uncertainty envelope.")
        if not result["success"]:
            notes.append(f"{name}: optimizer did not converge: {result['message']}")
    notes.append("Per-joint RMS pools all excitation stages; excited_joint_urad restricts each joint to its own waves.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_plots(args.out, windows, predictions)
    report["elapsed_s"] = time.perf_counter() - start
    Path(f"{args.out}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    uncertainty = report["uncertainties"]["directly_excited_max_deviation"]["armature_kg_m2"]
    print("Joint  armature +/- direct-split spread [kg m^2]    D [Nm s/rad]    RMS [urad]")
    for j in range(7):
        print(f"J{j + 1}     {full['armature_kg_m2'][j]:9.5f} +/- {uncertainty[j]:8.5f}"
              f"              {full['damping_nm_s_rad'][j]:8.3f}         "
              f"{report['residual_rms']['per_joint_urad'][j]:7.2f}")
    print(f"{args.out}.json; {len(windows)} edges; elapsed {report['elapsed_s']:.1f} s")
    if not full["success"]:
        print(f"WARNING: optimizer did not converge: {full['message']}")


if __name__ == "__main__":
    main()
