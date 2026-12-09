"""Offline rotor-inertia identification tests (identification/armature_fit.py); synthetic logs in a temporary
directory, on the identified model (data/dynamics/iiwa_model.json).

    pytest -q tests/test_armature_fit.py

The synthetic CSV uses independent RK4 integration (0.25 ms), Coulomb friction,
both wave types, four cycles, 20 ms ramps, a large cabinet epoch and lost rows.
No FRI/hardware modules are imported. Requires numpy, scipy and pytest.
"""

import csv
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from kuka_infra import paths
from kuka_infra.identification import armature_fit as af

pytestmark = pytest.mark.skipif(sys.version_info < (3, 10), reason="offline tool, Python >= 3.10")


POSE = np.deg2rad([20, 28, -20, -103, 16, 59, -9])
TRUE_A = np.array([0.35, 0.42, 0.25, 0.18, 0.08, 0.06, 0.04])
COULOMB = np.array([0.24, 0.37, 0.32, 0.57, 0.17, 0.31, 0.39])


@pytest.fixture(scope="module")
def model():
    return af.RigidBodyModel.load(paths.data("dynamics", "iiwa_model.json"))


@pytest.fixture(scope="module")
def scratch():
    directory = Path(tempfile.mkdtemp(prefix="kuka_armature_fit_"))
    yield directory
    shutil.rmtree(directory)


def synthetic_csv(path, model):
    """Generate the logger's schedule without importing its hardware client."""
    mass = model.mass_matrix(POSE)
    damping = 2 * np.sqrt(af.K_SPRING * (mass.diagonal() + TRUE_A)) * np.array(
        [0.85, 0.95, 0.8, 1.0, 0.85, 0.9, 0.8])
    inv = np.linalg.inv(mass + np.diag(TRUE_A))
    amp = np.array([8, 8, 5, 5, 3, 3, 3])
    tool = np.array([0.1, 5, -0.2, -2, 0.2, 0.5, -0.1])
    bias = np.array([0.1, -0.12, 0.08, -0.15, 0.03, -0.04, 0.05])
    columns = ["t", "fri_time", "session", "phase", "stage_index", "joint", "wave", "level"]
    columns += [f"{p}{j}" for p in ("q", "qcmd", "qd", "taucmd", "tau", "ext") for j in range(1, 8)]
    state = np.zeros(14)
    elapsed = 0.0
    rng_noise = np.random.default_rng(293)
    h = 0.00025

    def rhs(x, force):
        # Nonlinear Coulomb, including sign changes within an observation cycle.
        return np.r_[x[7:], inv @ (force + bias - af.K_SPRING * x[:7] -
                                  damping * x[7:] - COULOMB * np.sign(x[7:]))]

    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for stage_index in range(14):
            j, wave = stage_index // 2, ("torque" if stage_index % 2 == 0 else "position")
            rng = np.random.default_rng(stage_index)
            durations = rng.uniform(0.75, 1.25, 8) * 0.4
            boundaries = np.cumsum(durations)
            total = 0.5 + boundaries[-1] + 1.0
            level = 0.0
            for r in range(int(np.ceil(total / 0.005))):
                t_stage = (r + 1) * 0.005
                phase_t = t_stage - 0.5
                half = np.searchsorted(boundaries, phase_t, side="right")
                wanted = (1.0 if half % 2 == 0 else -1.0) if 0 <= phase_t < boundaries[-1] else 0.0
                level += np.clip(wanted - level, -0.5, 0.5)
                overlay, target = tool.copy(), POSE.copy()
                if wave == "torque":
                    overlay[j] += amp[j] * level
                else:
                    target[j] += np.deg2rad(0.15) * level
                # Missing observations on unchanged plateaus: 10 and 15 ms gaps.
                # Inputs are still physically sent on every simulated cycle.
                if stage_index != 0 or r not in (110, 115, 116):
                    q = POSE + state[:7] + rng_noise.normal(0, 0.1e-6, 7)
                    writer.writerow([elapsed + 123.0, 1420073000.0 + elapsed, "COMMANDING_ACTIVE", "run",
                                     stage_index, j + 1, wave, level, *q, *target,
                                     *np.full(7, 12345.0), *overlay, *np.zeros(14)])
                force = overlay - tool + af.K_SPRING * (target - POSE)
                for _ in range(20):
                    k1 = rhs(state, force)
                    k2 = rhs(state + h * k1 / 2, force)
                    k3 = rhs(state + h * k2 / 2, force)
                    k4 = rhs(state + h * k3, force)
                    state += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
                elapsed += 0.005
    return damping


@pytest.fixture(scope="module")
def synthetic(scratch, model):
    path = scratch / "synthetic.csv"
    damping = synthetic_csv(path, model)
    stages, notes = af.read_stages([path])
    windows, rejected = af.make_windows(stages, model)
    return path, stages, windows, damping, notes, rejected


def test_coupled_coulomb_recovery(synthetic):
    path, stages, windows, damping, notes, rejected = synthetic
    assert len(stages) == 14
    assert {s.wave for s in stages} == {"torque", "position"}
    assert any(np.max(np.diff(s.t)) > 0.014 for s in stages)
    assert len(windows) >= 55
    fitted, predictions = af.fit(windows)
    a = np.array(fitted["armature_kg_m2"])
    d = np.array(fitted["damping_nm_s_rad"])
    diagnostics = dict(known_armature=TRUE_A.tolist(), fitted=fitted, known_damping=damping.tolist(),
                       armature_error=(a - TRUE_A).tolist(), damping_relative_error=(d / damping - 1).tolist(),
                       notes=notes, rejected=rejected)
    assert fitted["success"]
    assert np.all(np.abs(a - TRUE_A) <= np.maximum(0.1 * TRUE_A, 0.01)), diagnostics
    assert np.all(np.abs(d / damping - 1) <= 0.15), diagnostics
    assert all(p.shape == w.q.shape for p, w in zip(predictions, windows, strict=True))


def test_exact_zoh_and_free_initial_states(model):
    """Independent ODE oracle detects a one-row command shift or missing coupling."""
    mass = model.mass_matrix(POSE)
    k = af.K_SPRING
    damping = 1.5 * np.sqrt(k * (mass.diagonal() + TRUE_A))
    inv = np.linalg.inv(mass + np.diag(TRUE_A))
    t = np.array([0, .005, .01, .02, .025, .03, .035, .04, .045, .05, .065, .07, .08, .09, .10, .12])
    force = np.zeros((len(t), 7))
    force[3:5, 0] = 4
    force[5:, 0] = 8
    force[8:, 2] = -3
    rng = np.random.default_rng(12)
    state = rng.normal(0, .001, 14)
    constant = rng.normal(0, .2, 7)
    q = [state[:7].copy()]
    for i, dt in enumerate(np.diff(t)):
        def rhs(_, x):
            return np.r_[x[7:], inv @ (force[i] + constant - k * x[:7] - damping * x[7:])]
        state = solve_ivp(rhs, (0, dt), state, method="DOP853", atol=1e-13, rtol=1e-12).y[:, -1]
        q.append(state[:7].copy())
    w = af.Window("oracle", 1, 1, "torque", 0, 0.02, t, np.array(q), force, mass, POSE, .02)
    residual = af.ProjectedModel([w], friction_mode="constant").evaluate(TRUE_A, damping)
    np.testing.assert_allclose(residual, 0, atol=2e-12)
    np.testing.assert_allclose(af.ProjectedModel([w]).evaluate(TRUE_A, damping), 0, atol=2e-12)
    wrong_mass = replace(w, mass=np.diag(mass.diagonal()))
    assert np.linalg.norm(af.ProjectedModel([wrong_mass], friction_mode="constant").evaluate(TRUE_A, damping)) > 1e-5
    shifted = replace(w, force=np.vstack((force[1:], force[-1])))
    assert np.linalg.norm(af.ProjectedModel([shifted], friction_mode="constant").evaluate(TRUE_A, damping)) > 1e-5


def test_gap_at_edge_excluded_but_plateau_gap_kept(synthetic, model):
    s = synthetic[1][0]
    baseline, _ = af.make_windows([s], model)
    edge = af.edge_groups(s)[2]
    keep = np.ones(len(s.t), dtype=bool)
    keep[edge[0] - 1] = False
    changed = replace(s, **{key: getattr(s, key)[keep] for key in ("t", "q", "target", "overlay", "level")})
    windows, rejected = af.make_windows([changed], model)
    assert len(windows) < len(baseline)
    assert any("packet gap" in r["reason"] for r in rejected)
    assert any(np.max(np.diff(w.t)) > .0075 for w in baseline)


def test_input_contracts(synthetic, scratch, model):
    path = scratch / "bad.csv"
    path.write_text("fri_time,phase\n0,run\n")
    with pytest.raises(ValueError, match="missing columns"):
        af.read_stages([path])
    s = synthetic[1][0]
    bad = replace(s, target=s.target.copy())
    bad.target[4, 2] += .01
    with pytest.raises(ValueError, match="moving qcmd"):
        af.make_windows([bad], model)
    altered = af.RigidBodyModel(model.pi, armature=np.ones(7))
    with pytest.raises(ValueError, match="count it twice"):
        af.make_windows([s], altered)


def test_residual_reports_all_joints_and_waves(synthetic):
    windows = synthetic[2][:2]
    error = 1e-6 * np.arange(1, 8)
    report = af.residual_summary(windows, [w.q + error for w in windows])
    np.testing.assert_allclose(report["per_joint_urad"], np.arange(1, 8))
    assert "torque" in report["per_wave"]
    assert report["excited_joint_urad"][1] is None
