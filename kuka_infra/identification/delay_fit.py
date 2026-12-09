#!/usr/bin/env python3
"""Fit command-to-motion transport delays from fri_delay CSVs, entirely offline.

Usage (numpy/scipy; matplotlib is optional):
    python -m kuka_infra.identification.delay_fit LOG.csv [LOG2.csv ...] \
        --out delay/fit_out/NAME
Creates NAME.json and NAME_j<joint>_<wave>.png; existing named outputs are replaced.
--no-plots disables plots. --window-ms (80), --max-delay-ms (25), and --grid-ms
(0.25) control the excursion window and delay search. No FRI modules are imported.

Method
------
Use fri_time, including irregular observation times, with a row's command taking
effect at fri_time + d. There is no subtraction of a cycle or of a ZOH half-cycle.
Each stage has independent nuisance parameters. Fit position, not differentiated
encoder data, on the first monotonic excursion following each observed edge.
The preceding 35 ms must be stationary. End the fit BEFORE a stop/reversal: static
friction supports an unknown load on the plateaus, so fitting them as viscous or
smooth Coulomb friction biases both dynamics and delay. Edges hidden in packet
gaps are excluded; missing samples away from edges retain their actual timestamps.
Commands are ZOH. A ramped edge (fri_delay --ramp-ms: one-cycle changes in one
direction on consecutive rows) is one edge whose sub-steps are superposed in the
linear sliding model; sliding is assumed to start with the first sub-step. After
the last sub-step, require the command levels to be
constant to 2% of the edge's equivalent torque; smaller feedforward variations
are approximated by the edge values and reported. This is a local step model,
not a full-stage replay or a multibody identification.

On a sliding excursion of sign s the model is
    I*qdd + D*qd + K*(q - qcmd) = tau_overlay + c - Fc*s.
Position edges additionally give a velocity impulse B*delta(qcmd)/I per sub-step. B is fitted
independently of D: TorquePlant uses relative damping D_cab*(qd_cmd - qd), whereas
absolute damping would have B=0. Omitting this term misidentifies position delay.
For each 0.25 ms delay candidate, bounded least squares fits I, D, Fc, c (and B
for position), then repeats with K free. We use the exact matrix powers of the
0.25 ms semi-implicit Euler sliding dynamics, evaluated at the observation times.
This is algebraically the substep simulation, with a fractional-step extension
between substeps; it avoids Python integration loops. The first substep uses
zero Coulomb force at rest, as sign(0)=0. No mock parameters or known delays are
used. Stiction strength is not identified, because stopped samples are excluded.

The mock itself uses 1 ms semi-implicit steps and Karnopp stopping. A fine-step
model is not exactly that discrete plant: expect sub-millisecond delay bias and
some effective-parameter bias. In particular, the supplied mock's torque fits
can lie at the lower edge of the requested +/-0.5 ms tolerance. The uncertainty
is a descriptive 5%-RMS profile width (at least half a grid cell), enlarged by
between-stage variation, NOT a statistical CI or a bound on model mismatch.
K-free position fits can be scale-unidentifiable (I,D,Fc,c,K,B can scale together
under a pure position input); their Jacobian condition/boundary flags must be
read with the numbers. K-free delay sensitivity is reported separately.

Torque-sensor cross-check: -tau + K*(q-q0) removes the spring's measured-position
contribution. Clean changes give an interval between the last unchanged sample
and the first changed sample, plus its midpoint. At 5 ms sampling this does not
justify a sub-millisecond sensor onset, and sensor latency need not equal motion
latency on hardware. No simulator configuration is modified. MOTOR_DELAY_S uses
nearest 1 ms, ties upward; the scalar SPRING_LAG_S is the median position delay,
with all per-joint position estimates also retained.
"""
import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

K_SPRING = np.array([1000., 1000., 1000., 500., 500., 500., 500.])
INTEGRATION_S = 0.00025
CYCLE_S = 0.005
MAX_SUBSTEPS = 8  # longest ramped edge, in cycles


@dataclass
class Stage:
    source: str
    index: int
    occurrence: int
    joint: int
    wave: str
    t: np.ndarray
    q: np.ndarray
    target: np.ndarray
    overlay: np.ndarray
    sensor: np.ndarray
    level: np.ndarray


@dataclass
class Edge:
    row: int
    rows: np.ndarray
    q0: float
    samples: np.ndarray
    command_drift_nm: float


def read_stages(paths):
    """Keep contiguous runs separate, including restarts with reused stage_index."""
    stages, notes = [], []
    required = {"fri_time", "session", "phase", "stage_index", "joint", "wave", "level"}
    for filename in paths:
        path = Path(filename)
        data = np.atleast_1d(np.genfromtxt(path, names=True, delimiter=",", dtype=None, encoding="utf-8"))
        names = set(data.dtype.names or ())
        missing = required - names
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        start, occurrence = 0, 0
        while start < len(data):
            if data["phase"][start] != "run":
                start += 1
                continue
            key = tuple(data[k][start] for k in ("stage_index", "joint", "wave", "session"))
            end = start + 1
            while end < len(data) and data["phase"][end] == "run" and all(
                    data[k][end] == v for k, v in zip(("stage_index", "joint", "wave", "session"), key, strict=True)):
                end += 1
            part = data[start:end]
            start = end
            stage_i, joint, wave, _ = key
            occurrence += 1
            if len(part) < 10:
                notes.append(f"{path}: ignored {len(part)}-row stage {stage_i} J{joint} {wave} fragment")
                continue
            if int(joint) != joint or not 1 <= joint <= 7 or wave not in ("torque", "position"):
                raise ValueError(f"{path}: invalid run joint/wave: {joint}, {wave}")
            if int(stage_i) != stage_i:
                raise ValueError(f"{path}: noninteger stage_index {stage_i}")
            joint = int(joint)
            cols = ["fri_time", "level"] + [f"{p}{joint}" for p in ("q", "qcmd", "taucmd", "tau")]
            if set(cols) - names:
                raise ValueError(f"{path}: missing columns {sorted(set(cols) - names)}")
            if not all(np.all(np.isfinite(part[c])) for c in cols):
                raise ValueError(f"{path}: nonfinite data in stage {stage_i}, J{joint} {wave}")
            t = part["fri_time"].astype(float)
            t -= t[0]
            if np.any(np.diff(t) <= 0):
                raise ValueError(f"{path}: fri_time must increase strictly within stage {stage_i}")
            stages.append(Stage(str(path.resolve()), int(stage_i), occurrence, joint, str(wave), t,
                                *[part[f"{p}{joint}"].astype(float) for p in ("q", "qcmd", "taucmd", "tau")],
                                part["level"].astype(float)))
    if not stages:
        raise ValueError("No usable phase == 'run' stages in the input logs")
    return stages, notes


def edge_groups(stage):
    """Level changes in one direction on consecutive rows (a ramped edge) form one edge: lists of rows."""
    groups = []
    for row in np.flatnonzero(np.diff(stage.level) != 0) + 1:
        sign = np.sign(stage.level[row] - stage.level[row - 1])
        if (groups and row - groups[-1][-1] == 1 and stage.t[row] - stage.t[row - 1] <= 1.5 * CYCLE_S
                and sign == np.sign(stage.level[row - 1] - stage.level[row - 2])):
            groups[-1].append(int(row))
        else:
            groups.append([int(row)])
    return groups


def prepare_edges(stage, window_s=0.080):
    """Return resting-to-sliding excursions, with explicit reasons for exclusions."""
    t, q = stage.t, stage.q
    k = K_SPRING[stage.joint - 1]
    groups = edge_groups(stage)
    edges, rejected = [], []
    for number, group in enumerate(groups):
        row, last = group[0], group[-1]
        reason = None
        if t[row] - t[row - 1] > 1.5 * CYCLE_S:
            reason = "command edge lies in a packet gap; its send time is unknown"
        elif len(group) > MAX_SUBSTEPS:
            reason = f"ramp longer than {MAX_SUBSTEPS} cycles"
        pre = np.flatnonzero((t >= t[row] - 0.035 - 1e-6) & (t <= t[row]))
        stop = min(t[row] + window_s, t[groups[number + 1][0]] if number + 1 < len(groups) else t[-1])
        after = np.flatnonzero((t >= t[row]) & (t <= stop + 1e-6))
        if len(pre) < 4 or len(after) < 4:
            reason = reason or "too few baseline/response samples"
        if reason:
            rejected.append({"time_s": float(t[row]), "reason": reason})
            continue
        q0 = float(np.median(q[pre]))
        swing = float(np.ptp(q[after]))
        pre_steps = np.diff(q[pre])
        noise = max(2e-7, float(np.median(np.abs(pre_steps - np.median(pre_steps)))) * 1.4826 / np.sqrt(2))
        if np.ptp(q[pre]) > max(6 * noise, 0.01 * swing) or abs(q[pre[-1]] - q[pre[0]]) > max(4 * noise, .005 * swing):
            reason = "joint is not stationary before the edge"
        direction = np.sign(stage.level[last] - stage.level[row - 1])
        dq = np.diff(q[after]) * direction
        tolerance = max(2e-7, swing * 1e-4, 2 * noise)
        moving = np.flatnonzero(dq > tolerance)
        if not len(moving) or swing < 10 * noise:
            reason = reason or "no resolved motion after the edge (possibly stiction)"
        if reason:
            rejected.append({"time_s": float(t[row]), "reason": reason})
            continue
        stopped = np.flatnonzero((np.arange(len(dq)) > moving[0]) & (dq <= tolerance))
        if len(stopped):
            # The first plateau sample can already include a partial sticking interval.
            after = after[:max(2, int(stopped[0]))]
        rows = np.flatnonzero((t >= t[row] - .015 - 1e-6) & (t <= t[after[-1]] + 1e-6))
        if np.count_nonzero(t[rows] > t[row]) < 3:
            rejected.append({"time_s": float(t[row]), "reason": "fewer than three moving response samples"})
            continue
        held = after[after >= last]
        if not len(held):
            rejected.append({"time_s": float(t[row]), "reason": "excursion ends during the ramp"})
            continue
        u, target = stage.overlay[last], stage.target[last]
        drift = float(np.max(np.abs(stage.overlay[held] - u) + k * np.abs(stage.target[held] - target)))
        jump = abs(stage.overlay[last] - stage.overlay[row - 1]) + k * abs(stage.target[last] - stage.target[row - 1])
        if jump <= 0 or drift > .02 * jump:
            rejected.append({"time_s": float(t[row]), "reason": "commands are not a locally held step"})
            continue
        steps = np.zeros((MAX_SUBSTEPS, 3))  # per sub-step: time after the edge row, overlay change, target change
        for i, r in enumerate(group):
            steps[i] = t[r] - t[row], stage.overlay[r] - stage.overlay[r - 1], stage.target[r] - stage.target[r - 1]
        samples = np.column_stack((t[rows] - t[row], q[rows] - q0,
                                   np.full(len(rows), u), np.full(len(rows), target - q0),
                                   np.full(len(rows), direction), np.tile(steps.ravel(), (len(rows), 1))))
        edges.append(Edge(int(row), rows, q0, samples, drift))
    if len(edges) < 3:
        raise ValueError(f"{stage.source}: stage {stage.index} J{stage.joint} {stage.wave}: "
                         f"only {len(edges)} usable edges; need at least 3. Exclusions: {rejected}")
    return edges, rejected, len(groups)


def physical_parameters(p, nominal_k, wave, free_k=False, overlay_reference=0.):
    # Normalize by stiffness so a position-only scale ambiguity does not move the poles.
    scale = 1 / p[-1] if free_k else 1.
    k = nominal_k * scale
    inertia = np.exp(p[0]) * scale
    critical = 2 * np.sqrt(k * inertia)
    return dict(I=float(inertia), D=float(p[1] * critical), Fc=float(p[2] * scale),
                c=float((p[3] + overlay_reference) * scale - overlay_reference), K=float(k),
                B=float(p[4] * critical) if wave == "position" else 0.)


def predict(p, samples, delay_s, nominal_k, wave, free_k=False):
    """Exact sliding recurrence, q[n+1]=q[n]+h*v[n+1], at fractional substeps; ramp sub-steps superposed."""
    pars = physical_parameters(p, nominal_k, wave, free_k, float(np.median(samples[:, 2])))
    inertia, damping, fc, bias, k, b = (pars[name] for name in ("I", "D", "Fc", "c", "K", "B"))
    t, _, overlay, target, direction = samples[:, :5].T
    steps = samples[:, 5:].reshape(len(samples), -1, 3)
    step_t, d_overlay, d_target = steps[..., 0], steps[..., 1], steps[..., 2]
    h = INTEGRATION_S
    trace = 2 - h * damping / inertia - h * h * k / inertia
    determinant = 1 - h * damping / inertia
    root = np.sqrt(complex(trace * trace - 4 * determinant))
    l1, l2 = (trace + root) / 2, (trace - root) / 2
    m00 = 1 - h * h * k / inertia

    def response(n):
        if abs(root) < 1e-8:
            eigen = trace / 2
            impulse = n * eigen ** (n - 1)
            return eigen ** n + (m00 - eigen) * impulse, impulse
        pow1, pow2 = l1 ** n, l2 ** n
        return (((m00 - l2) * pow1 + (l1 - m00) * pow2) / (l1 - l2)).real, ((pow1 - pow2) / (l1 - l2)).real

    n = np.maximum(t - delay_s, 0) / h
    decay, impulse = response(n)
    sub_decay, sub_impulse = response(np.maximum(t[:, None] - step_t - delay_s, 0) / h)
    # the force before the edge (held by stiction until the first sub-step), then each sub-step's change
    before = overlay - d_overlay.sum(1) + k * (target - d_target.sum(1)) + bias - fc * direction
    displacement = ((1 - decay) / k * before + h * impulse / inertia * h * fc * direction
                    + np.sum((1 - sub_decay) / k * (d_overlay + k * d_target)
                             + h * sub_impulse / inertia * b * d_target, axis=1))
    return np.where(n > 0, displacement, 0.)


def fit_profile(samples, nominal_k, wave, delays, free_k=False, seeds=None):
    position = wave == "position"
    p = np.array([np.log(.3), 1., .6, float(np.median(-samples[:, 2] - nominal_k * samples[:, 3]))]
                 + ([1.] if position else []) + ([1.] if free_k else []))
    lower = np.array([np.log(.01), .05, 0., -200.] + ([0.] if position else []) + ([1 / 3] if free_k else []))
    upper = np.array([np.log(20.), 3., 50., 200.] + ([5.] if position else []) + ([1 / .3] if free_k else []))
    params, residuals, success, conditions, bound_hits = [], [], [], [], []
    for i, delay in enumerate(delays):
        if seeds is not None:
            p = np.r_[seeds[i], 1.]
        p = np.clip(p, lower + 1e-8, upper - 1e-8)
        result = least_squares(lambda v, d=delay: 1000 * (predict(v, samples, d, nominal_k, wave, free_k)
                                               - samples[:, 1]), p, bounds=(lower, upper),
                               x_scale="jac", max_nfev=120, ftol=1e-8, xtol=1e-8, gtol=1e-8)
        p = result.x
        params.append(p.copy())
        residuals.append(result.fun / 1000)
        success.append(bool(result.success))
        singular = np.linalg.svd(result.jac, compute_uv=False)
        conditions.append(float(singular[0] / max(singular[-1], 1e-15)))
        bound_hits.append(bool(np.any((p - lower) / (upper - lower) < 1e-5)
                               or np.any((upper - p) / (upper - lower) < 1e-5)))
    residuals = np.asarray(residuals)
    return dict(params=np.asarray(params), sse=np.sum(residuals ** 2, axis=1), residuals=residuals,
                success=success, jacobian_condition=conditions, parameter_at_bound=bound_hits)


def sensor_onsets(stage):
    """Bracket clean sensor steps at the actual observation timestamps; never interpolate a sharp edge."""
    k = K_SPRING[stage.joint - 1]
    signal = -stage.sensor + k * (stage.q - stage.q[0])
    intervals = []
    for group in edge_groups(stage):
        row, last = group[0], group[-1]
        if stage.t[row] - stage.t[row - 1] > 1.5 * CYCLE_S:
            continue
        pre = np.flatnonzero((stage.t >= stage.t[row] - .025 - 1e-6) & (stage.t <= stage.t[row]))
        post = np.flatnonzero((stage.t >= stage.t[row]) & (stage.t <= stage.t[last] + .035 + 1e-6))
        if len(pre) < 3 or len(post) < 4:
            continue
        jump = stage.overlay[last] - stage.overlay[row - 1] + k * (stage.target[last] - stage.target[row - 1])
        if abs(jump) < 1e-6:
            continue
        # a ramp: the onset of its first sub-step (half of that sub-step's share of the whole edge)
        share = (stage.overlay[row] - stage.overlay[row - 1] + k * (stage.target[row] - stage.target[row - 1])) / jump
        baseline = float(np.median(signal[pre]))
        change = (signal[post] - baseline) / jump
        changed = np.flatnonzero(change > (.2 if len(group) == 1 else .5 * share))
        if not len(changed) or changed[0] == 0:
            continue
        first = int(changed[0])
        settled = stage.t[post] >= stage.t[last] + (0. if len(group) == 1 else .01)
        if (np.std(signal[pre]) > .05 * abs(jump) or (len(group) == 1 and change[first] < .7)
                or not np.any(settled[first:]) or np.max(np.abs(change[first:][settled[first:]] - 1)) > .2):
            continue
        low, high = (stage.t[post[first - 1:first + 1]] - stage.t[row]) * 1000
        intervals.append(dict(edge_time_s=float(stage.t[row]), lower_ms=float(low), upper_ms=float(high),
                              delay_ms=float((low + high) / 2)))
    return intervals


def profile_interval(delays_ms, rms, best):
    threshold = max(1.05 * rms[best], np.hypot(rms[best], 1e-7))
    left = right = best
    while left > 0 and rms[left - 1] <= threshold:
        left -= 1
    while right + 1 < len(rms) and rms[right + 1] <= threshold:
        right += 1
    half_grid = (delays_ms[1] - delays_ms[0]) / 2
    return [max(0., float(delays_ms[left] - half_grid)),
            min(float(delays_ms[-1]), float(delays_ms[right] + half_grid))]


def combine_stages(fitted, delays):
    joint, wave = fitted[0]["stage"].joint, fitted[0]["stage"].wave
    nominal_k = K_SPRING[joint - 1]
    count = sum(len(f["samples"]) for f in fitted)
    rms = np.sqrt(sum(f["fixed"]["sse"] for f in fitted) / count)
    free_rms = np.sqrt(sum(f["free"]["sse"] for f in fitted) / count)
    best, free_best = int(np.argmin(rms)), int(np.argmin(free_rms))
    ms = delays * 1000
    interval = profile_interval(ms, rms, best)
    fixed_params, free_params, stages, sensor = [], [], [], []
    warnings = []
    for f in fitted:
        stage = f["stage"]
        fixed, free = f["fixed"], f["free"]
        local_best = int(np.argmin(fixed["sse"]))
        params = physical_parameters(fixed["params"][best], nominal_k, wave)
        k_params = physical_parameters(free["params"][free_best], nominal_k, wave, True,
                                       float(np.median(f["samples"][:, 2])))
        fixed_params.append(params)
        free_params.append(k_params)
        sensor.extend(f["sensor"])
        if not fixed["success"][best]:
            raise RuntimeError(f"Stage {stage.index}, J{joint} {wave}: least squares did not converge")
        if not free["success"][free_best]:
            warnings.append("K-free optimizer did not converge; inspect its profile")
        if fixed["parameter_at_bound"][best]:
            warnings.append("A fixed-K parameter reached its bound")
        if free["jacobian_condition"][free_best] > 1e6:
            warnings.append("K-free parameters are poorly identifiable; do not interpret their scale as calibrated")
        if free["parameter_at_bound"][free_best]:
            warnings.append("A K-free parameter reached its bound")
        stages.append(dict(source=stage.source, stage_index=stage.index, occurrence=stage.occurrence,
                           delay_ms=float(ms[local_best]), parameters_at_shared_delay=params,
                           k_free_parameters_at_shared_delay=k_params, number_of_edges=len(f["edges"]),
                           observed_edges=f["observed_edges"], excluded_edges=f["rejected"],
                           fit_samples=len(f["samples"]),
                           packet_gaps=int(np.sum(np.diff(stage.t) > 1.5 * CYCLE_S)),
                           max_command_drift_nm=max(e.command_drift_nm for e in f["edges"]),
                           rms_residual_rad=float(np.sqrt(fixed["sse"][best] / len(f["samples"]))),
                           sensor_onsets=f["sensor"], fit_seconds=f["seconds"]))
    uncertainty = max(ms[best] - interval[0], interval[1] - ms[best],
                      max(abs(s["delay_ms"] - ms[best]) for s in stages))
    if best in (0, len(delays) - 1):
        warnings.append("Best delay is on the search boundary; the profile interval is truncated")
    if wave == "position":
        warnings.append("Pure position excitation may not identify the absolute scale of a K-free model")
    median_params = {key: float(np.median([p[key] for p in fixed_params])) for key in fixed_params[0]}
    free_summary = {key: float(np.median([p[key] for p in free_params])) for key in free_params[0]}
    free_summary.update(delay_ms=float(ms[free_best]), rms_residual_rad=float(free_rms[free_best]),
                        jacobian_condition=max(f["free"]["jacobian_condition"][free_best] for f in fitted),
                        parameter_at_bound=any(f["free"]["parameter_at_bound"][free_best] for f in fitted),
                        converged=all(f["free"]["success"][free_best] for f in fitted))
    result = dict(joint=joint, wave=wave, delay_ms=float(ms[best]), uncertainty_ms=float(uncertainty),
                  profile_interval_ms=interval, **median_params, k_free=free_summary,
                  k_free_delay_shift_ms=float(ms[free_best] - ms[best]), rms_residual_rad=float(rms[best]),
                  number_of_edges=sum(len(f["edges"]) for f in fitted), number_of_stages=len(fitted),
                  sensor_onset_delay_ms=float(np.median([s["delay_ms"] for s in sensor])) if sensor else None,
                  sensor_onset_clean_edges=len(sensor),
                  sensor_onset_interval_ms=[float(np.median([s[k] for s in sensor]))
                                            for k in ("lower_ms", "upper_ms")] if sensor else None,
                  profile=dict(delay_ms=ms.tolist(), rms_rad=rms.tolist(), k_free_rms_rad=free_rms.tolist()),
                  stages=stages, warnings=sorted(set(warnings)))
    return result, best


def make_plot(prefix, result, fitted, best):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
    profile = result["profile"]
    axes[0].plot(profile["delay_ms"], np.array(profile["rms_rad"]) * 1e6, label="K fixed")
    axes[0].plot(profile["delay_ms"], np.array(profile["k_free_rms_rad"]) * 1e6, label="K free")
    axes[0].axvline(result["delay_ms"], color="black", lw=.8)
    axes[0].axvspan(*result["profile_interval_ms"], color="grey", alpha=.2)
    axes[0].set(xlabel="Transport delay (ms)", ylabel="Position RMS (µrad)", title="Profiled residual")
    axes[0].set_yscale("log")
    axes[0].legend()
    f = fitted[0]
    stage = f["stage"]
    selected = [f["edges"][0], f["edges"][len(f["edges"]) // 2]]
    delay = result["delay_ms"] / 1000
    for ax, edge in zip(axes[1:], selected, strict=True):
        te = stage.t[edge.row]
        context = (stage.t >= te - .02) & (stage.t <= te + .1)
        ax.plot((stage.t[context] - te) * 1000, (stage.q[context] - edge.q0) * 1000,
                ".", color=".65", label="Measured (context)")
        ax.plot(edge.samples[:, 0] * 1000, edge.samples[:, 1] * 1000, ".", label="Measured (fit)")
        ts = np.linspace(edge.samples[0, 0], edge.samples[-1, 0], 500)
        samples = np.tile(edge.samples[0], (len(ts), 1))
        samples[:, 0] = ts
        pred = predict(f["fixed"]["params"][best], samples, delay, K_SPRING[stage.joint - 1], stage.wave)
        ax.plot(ts * 1000, pred * 1000, label="Simulated excursion")
        ax.axvline(0, color=".4", ls=":", lw=.8)
        ax.axvline(delay * 1000, color="black", ls="--", lw=.8)
        ax.set(xlabel="Time from sent edge (ms)", ylabel="q - initial q (mrad)", title=f"Edge at stage t={te:.3f} s")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"J{stage.joint} {stage.wave}: {result['delay_ms']:.2f} ms; grey samples excluded from local fit")
    filename = Path(f"{prefix}_j{stage.joint}_{stage.wave}.png")
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    return str(filename)


def fit_logs(paths, out=None, plots=True, window_ms=80., max_delay_ms=25., grid_ms=.25):
    """Fit all contiguous stages; return the JSON-compatible report, optionally writing artifacts."""
    if not (np.all(np.isfinite([window_ms, max_delay_ms, grid_ms]))
            and window_ms > 0 and max_delay_ms > 0 and 0 < grid_ms <= max_delay_ms):
        raise ValueError("window_ms, max_delay_ms, and grid_ms must be positive, with grid <= maximum")
    steps = int(round(max_delay_ms / grid_ms))
    if not np.isclose(steps * grid_ms, max_delay_ms):
        raise ValueError("max_delay_ms must be an integer multiple of grid_ms")
    started = time.perf_counter()
    delays = np.arange(steps + 1) * grid_ms / 1000
    stages, notes = read_stages(paths)
    grouped = {}
    for stage in stages:
        tick = time.perf_counter()
        edges, rejected, observed = prepare_edges(stage, window_ms / 1000)
        samples = np.concatenate([e.samples for e in edges])
        fixed = fit_profile(samples, K_SPRING[stage.joint - 1], stage.wave, delays)
        free = fit_profile(samples, K_SPRING[stage.joint - 1], stage.wave, delays, True, fixed["params"])
        fitted = dict(stage=stage, edges=edges, samples=samples, fixed=fixed, free=free,
                      rejected=rejected, observed_edges=observed, sensor=sensor_onsets(stage),
                      seconds=time.perf_counter() - tick)
        grouped.setdefault((stage.joint, stage.wave), []).append(fitted)
    results, best_indices = [], []
    keys = sorted(grouped, key=lambda key: (key[0], key[1] == "position"))
    for key in keys:
        result, best = combine_stages(grouped[key], delays)
        results.append(result)
        best_indices.append(best)
    torque = {r["joint"]: r["delay_ms"] for r in results if r["wave"] == "torque"}
    position = {r["joint"]: r["delay_ms"] for r in results if r["wave"] == "position"}
    med_t = float(np.median(list(torque.values()))) if torque else None
    med_p = float(np.median(list(position.values()))) if position else None
    report = dict(inputs=[str(Path(p).resolve()) for p in paths], fits=results,
                  summary=dict(median_torque_delay_ms=med_t, median_position_delay_ms=med_p,
                               MOTOR_DELAY_S=[float(np.floor(torque[j] + .5 + 1e-9) / 1000)
                                              if j in torque else None for j in range(1, 8)],
                               SPRING_LAG_S=med_p / 1000 if med_p is not None else None,
                               SPRING_LAG_S_per_joint=[position[j] / 1000 if j in position else None
                                                      for j in range(1, 8)]),
                  method=dict(model="first sliding excursion, semi-implicit step response with relative-damping impulse",
                              integration_step_s=INTEGRATION_S, window_ms=window_ms, max_delay_ms=max_delay_ms,
                              grid_ms=grid_ms, delay_reference="row fri_time to command effect; no cycle subtraction",
                              uncertainty="5%-RMS profile width + half-cell; enlarged by between-stage spread; excludes model bias",
                              parameters="SI units; stage-independent fits, medians at the shared delay if multiple stages",
                              sensor="20% threshold, clean step required; midpoint of observed onset bracket",
                              limitations=["local SISO approximation; no hardware validation",
                                           "static friction strength and sticking portions are not fitted",
                                           "small within-excursion command drift is approximated as constant",
                                           "K-free position parameter scales may be unidentifiable",
                                           "1 ms mock integration can bias fine-step fits by about 0.5 ms"]),
                  input_notes=notes, fit_seconds=time.perf_counter() - started, plots=[])
    if out is not None:
        prefix = Path(out)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        if plots:
            os.environ.setdefault("MPLCONFIGDIR", str(prefix.parent / ".mplconfig"))
            try:
                import matplotlib
            except ImportError as exc:
                report["input_notes"].append(f"Plots unavailable: {exc}")
            else:
                matplotlib.use("Agg")
                for key, result, best in zip(keys, results, best_indices, strict=True):
                    report["plots"].append(make_plot(prefix, result, grouped[key], best))
        report["total_seconds"] = time.perf_counter() - started
        Path(f"{prefix}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="output prefix, e.g. delay/fit_out/NAME")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--window-ms", type=float, default=80.)
    parser.add_argument("--max-delay-ms", type=float, default=25.)
    parser.add_argument("--grid-ms", type=float, default=.25)
    args = parser.parse_args()
    try:
        report = fit_logs(args.logs, args.out, not args.no_plots, args.window_ms, args.max_delay_ms, args.grid_ms)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"delay_fit: {exc}\n")
    print("joint wave       delay +/- profile ms    RMS µrad  edges  sensor midpoint [bracket] ms")
    for fit in report["fits"]:
        sensor = "unresolved"
        if fit["sensor_onset_delay_ms"] is not None:
            lo, hi = fit["sensor_onset_interval_ms"]
            sensor = f"{fit['sensor_onset_delay_ms']:.2f} [{lo:.2f}, {hi:.2f}]"
        print(f"J{fit['joint']}    {fit['wave']:8s}  {fit['delay_ms']:5.2f} +/- {fit['uncertainty_ms']:5.2f}"
              f"        {fit['rms_residual_rad'] * 1e6:8.2f}   {fit['number_of_edges']:3d}    {sensor}")
    for key, value in report["summary"].items():
        print(f"{key} = {value}")
    print(f"Fit: {report['fit_seconds']:.2f} s; with output: {report['total_seconds']:.2f} s")
    print(f"JSON: {args.out}.json; plots: {len(report['plots'])}")
    if any(f["warnings"] for f in report["fits"]):
        print("Parameter-identifiability/boundary warnings are recorded per fit in the JSON.")
    for note in report["input_notes"]:
        if note.startswith("Plots unavailable"):
            print(note)


if __name__ == "__main__":
    main()
