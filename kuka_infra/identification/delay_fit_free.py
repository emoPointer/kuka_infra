#!/usr/bin/env python3
"""Command delays from fri_delay logs when the joint does not come to rest between edges (the real robot).

delay_fit.py fits the first excursion from rest. On the real iiwa the joints still creep when the
next edge comes, a position edge first moves J1/J2 the wrong way (about 25 % of the step, 40 ms) and J5-J7
overshoot, so few edges pass its checks. Here every edge is fitted from 20 ms before its first command row to
100 ms after, with the joint's state at the window start free, on a linear model of the tested joint:

    I qdd + D qd + K q = F + B d/dt qcmd(t - d),   tau_f dF/dt = tau_ovl(t - d) + K qcmd(t - d) + c + f s - F

ZOH commands, each row's command acting from its fri_time + d, through a first-order lag tau_f (0 = none: a
pure 2nd-order joint fits the real torque edges' slow S-shaped start only with d = 0, the lag separates them);
s = the edge's direction (a Coulomb-like offset); K = the cabinet spring (known); B may be negative (the
wrong-way start). The response is the exact 0.25 ms semi-implicit recurrence of [q, qd, F] (matrix powers via
eigenvalues), superposed over a ramp's sub-steps. Given d, I, D and tau_f, the start states, c, f and B enter
linearly and are solved by least squares (variable projection); I, D, tau_f come from a coarse grid refined by
least squares. d is profiled on a grid; per-stage profiles add up per joint/wave.

  python -m kuka_infra.identification.delay_fit_free LOG.csv [...] --out delay/fit_out/NAME
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from kuka_infra.identification.delay_fit import CYCLE_S, INTEGRATION_S, K_SPRING, edge_groups, read_stages

PRE_S, POST_S = 0.020, 0.100


def propagator(inertia, damping, k, lag, n):
    """Row q of M^n for the state [q, qd, F] (the semi-implicit step with an exact first-order force lag),
    n substeps (fractional allowed): ([M^n]_qq, [M^n]_qqd, [M^n]_qF)."""
    h = INTEGRATION_S
    keep = np.exp(-h / lag) if lag > 0 else 0.0
    m = np.array([[1 - h * h * k / inertia, h * (1 - h * damping / inertia), h * h * keep / inertia],
                  [-h * k / inertia, 1 - h * damping / inertia, h * keep / inertia],
                  [0.0, 0.0, keep]])
    m[2, 2] += 1e-9 * (m[2, 2] == 0)  # keep the eigenvectors well defined
    eigen, vectors = np.linalg.eig(m.astype(complex))
    if np.linalg.cond(vectors) > 1e8:  # (near-)repeated eigenvalues: nudge apart
        m[2, 2] *= 1 - 1e-6
        eigen, vectors = np.linalg.eig(m.astype(complex))
    inverse = np.linalg.inv(vectors)
    powers = eigen ** np.asarray(n, dtype=float)[..., None]  # (..., 3)
    row = np.einsum("k,...k,kj->...j", vectors[0], powers, inverse).real
    return row[..., 0], row[..., 1], row[..., 2]


class StageData:
    """Fit windows of one stage: per edge the sample times/positions, the commands before it, its sub-steps."""

    def __init__(self, stage, edges=None):
        self.stage, self.k = stage, K_SPRING[stage.joint - 1]
        t = stage.t
        groups = [g for g in edge_groups(stage)
                  if t[g[0]] - PRE_S >= t[0] and t[g[0]] - t[g[0] - 1] <= 1.5 * CYCLE_S]
        self.groups = groups if edges is None else [groups[i] for i in edges]
        self.windows = []
        for g in self.groups:
            row = g[0]
            rows = np.flatnonzero((t >= t[row] - PRE_S - 1e-6) & (t <= t[row] + POST_S + 1e-6))
            q_ref = stage.q[row]
            steps = np.array([(t[r] - t[row], stage.overlay[r] - stage.overlay[r - 1],
                               stage.target[r] - stage.target[r - 1]) for r in g])
            before = stage.overlay[row - 1] + self.k * (stage.target[row - 1] - q_ref)
            direction = np.sign(stage.level[g[-1]] - stage.level[row - 1])
            self.windows.append((t[rows] - t[row] + PRE_S, stage.q[rows] - q_ref, steps, before, direction))
        self.position = stage.wave == "position"

    def design(self, delay, inertia, damping, lag):
        """y - known part, and the linear columns: per edge (q_start, qd_start), then c, f (and B)."""
        h, k = INTEGRATION_S, self.k
        n_edges = len(self.windows)
        blocks, targets = [], []
        for e, (ts, y, steps, before, direction) in enumerate(self.windows):
            # the force before the edge has acted long enough: F = its steady value at the window start
            m_qq, m_qv, _ = propagator(inertia, damping, k, lag, ts / h)
            known = (1 - m_qq) / k * before
            n_sub = np.maximum(ts[:, None] - PRE_S - steps[:, 0] - delay, 0) / h
            s_qq, s_qv, s_qf = propagator(inertia, damping, k, lag, n_sub)
            known = known + np.sum(((1 - s_qq) / k - s_qf) * (steps[:, 1] + k * steps[:, 2]), axis=1)
            cols = np.zeros((len(ts), 2 * n_edges + 2 + self.position))
            cols[:, 2 * e] = m_qq
            cols[:, 2 * e + 1] = m_qv
            cols[:, 2 * n_edges] = (1 - m_qq) / k
            cols[:, 2 * n_edges + 1] = (1 - m_qq) / k * direction
            if self.position:  # velocity kick B dqcmd / I when each sub-step takes effect
                cols[:, -1] = np.sum(s_qv / inertia * steps[:, 2], axis=1)
            blocks.append(cols)
            targets.append(y - known)
        return np.vstack(blocks), np.concatenate(targets)

    def residual(self, delay, p):
        a, b = self.design(delay, *self.physical(p))
        scale = np.linalg.norm(a, axis=0) + 1e-30
        x = np.linalg.lstsq(a / scale, b, rcond=None)[0] / scale
        return b - a @ x, x

    def physical(self, p):
        inertia = np.exp(p[0])
        return inertia, p[1] * 2 * np.sqrt(self.k * inertia), (p[2] if len(p) > 2 else 0.0)


def fit_stage(data, delays, lag=True):
    lower, upper = np.array([np.log(0.005), 0.05, 0.0]), np.array([np.log(20.0), 12.0, 0.05])
    lags = (0.0, 0.004, 0.012) if lag else (0.0,)
    grid = [(np.log(i), z, tau) for i in np.geomspace(0.01, 5, 8) for z in (0.3, 0.8, 1.5, 3, 6) for tau in lags]
    p = np.array(min(grid, key=lambda g: np.sum(data.residual(delays[0], np.array(g))[0] ** 2)))
    if not lag:
        lower[2], upper[2] = 0.0, 1e-12
    rows = []
    for d in delays:
        result = least_squares(lambda v, d=d: data.residual(d, v)[0], np.clip(p, lower, upper - 1e-13),
                               bounds=(lower, upper), x_scale=[1.0, 1.0, 0.005], max_nfev=200)
        p = result.x
        r, x = data.residual(d, p)
        rows.append((float(np.sum(r ** 2)), len(r), p.copy(), x))
    return rows


def summarize(datas, delays, lag=True):
    profiles = [fit_stage(data, delays, lag) for data in datas]
    sse = np.sum([[r[0] for r in prof] for prof in profiles], axis=0)
    count = sum(prof[0][1] for prof in profiles)
    rms = np.sqrt(sse / count)
    best = int(np.argmin(rms))
    inside = np.flatnonzero(rms <= 1.05 * rms[best])
    out = dict(delay_ms=1000 * delays[best], profile_interval_ms=[1000 * delays[inside[0]], 1000 * delays[inside[-1]]],
               rms_urad=1e6 * rms[best], profile_ms=(1000 * delays).tolist(), profile_rms_urad=(1e6 * rms).tolist(),
               stages=[])
    for data, prof in zip(datas, profiles):
        sse_stage = np.array([r[0] for r in prof])
        inertia, damping, tau = data.physical(prof[best][2])
        x = prof[best][3]
        n = len(data.windows)
        out["stages"].append(dict(source=Path(data.stage.source).name, occurrence=data.stage.occurrence, edges=n,
                                  own_delay_ms=1000 * delays[int(np.argmin(sse_stage))], I=inertia, D=damping,
                                  lag_ms=1000 * tau, rms_urad=1e6 * np.sqrt(prof[best][0] / prof[best][1]),
                                  D_over_critical=float(prof[best][2][1]), c=float(x[2 * n]), f=float(x[2 * n + 1]),
                                  B=float(x[-1]) if data.position else 0.0))
    return out


def fit_logs(paths, max_delay_ms=20.0, grid_ms=0.25, split=True, lag=True):
    delays = np.arange(0, max_delay_ms + 1e-9, grid_ms) / 1000
    stages, notes = read_stages(paths)
    grouped = {}
    for stage in stages:
        data = StageData(stage)
        if len(data.windows) < 4:
            notes.append(f"{Path(stage.source).name}: J{stage.joint} {stage.wave} #{stage.occurrence}: "
                         f"{len(data.windows)} edges, skipped")
            continue
        grouped.setdefault((stage.joint, stage.wave), []).append(stage)
    fits = []
    for (joint, wave), group in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1] == "position")):
        result = summarize([StageData(s) for s in group], delays, lag)
        if split:  # odd / even edges fitted separately: a repeatability check
            halves = []
            for parity in (0, 1):
                datas = [StageData(s, list(range(parity, len(StageData(s).windows), 2))) for s in group]
                halves.append(summarize(datas, delays, lag)["delay_ms"])
            result["odd_even_delay_ms"] = halves
        fits.append(dict(joint=joint, wave=wave, **result))
        print(f"J{joint} {wave:8s} {result['delay_ms']:5.2f} ms [{result['profile_interval_ms'][0]:.2f}, "
              f"{result['profile_interval_ms'][1]:.2f}]  odd/even {result.get('odd_even_delay_ms')}  "
              f"rms {result['rms_urad']:.1f} urad  " + "  ".join(
                  f"I {s['I']:.3f} D/Dc {s['D_over_critical']:.2f} lag {s['lag_ms']:.1f} ms B {s['B']:+.1f}"
                  for s in result["stages"]),
              flush=True)
    torque = [f["delay_ms"] for f in fits if f["wave"] == "torque"]
    position = [f["delay_ms"] for f in fits if f["wave"] == "position"]
    summary = dict(median_torque_delay_ms=float(np.median(torque)) if torque else None,
                   median_position_delay_ms=float(np.median(position)) if position else None,
                   torque_delay_ms_per_joint={f["joint"]: f["delay_ms"] for f in fits if f["wave"] == "torque"},
                   position_delay_ms_per_joint={f["joint"]: f["delay_ms"] for f in fits if f["wave"] == "position"})
    return dict(inputs=[str(Path(p).resolve()) for p in paths], fits=fits, summary=summary, notes=notes,
                method=dict(pre_s=PRE_S, post_s=POST_S, grid_ms=grid_ms, max_delay_ms=max_delay_ms))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-delay-ms", type=float, default=20.0)
    ap.add_argument("--grid-ms", type=float, default=0.25)
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--no-lag", action="store_true", help="pure 2nd-order joint (tau_f = 0)")
    args = ap.parse_args()
    report = fit_logs(args.logs, args.max_delay_ms, args.grid_ms, not args.no_split, not args.no_lag)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.json").write_text(json.dumps(report, indent=1) + "\n")
    for key, value in report["summary"].items():
        print(f"{key} = {value}")
    for note in report["notes"]:
        print(note)


if __name__ == "__main__":
    main()
