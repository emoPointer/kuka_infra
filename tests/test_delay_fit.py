"""Offline delay-fit regressions (identification/delay_fit.py) on mock fri_delay logs with known delays; never
connects to a robot. The 7 ms / 4 ms log comes from test_delay's harness (20 ms ramps, as on the robot), an
independent 3 ms / 9 ms one with instant edges. Logs, JSON and plots go to a temporary directory.

    pytest -q tests/test_delay_fit.py
"""
import csv
import json
import os
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kuka_infra.identification import delay_fit as fit

pytestmark = pytest.mark.skipif(sys.version_info < (3, 10), reason="offline tool, Python >= 3.10")


OUT = Path(tempfile.gettempdir()) / ("kuka_infra_delay_fit_%d" % os.getpid())
ORIGINAL = OUT / "mock_delay_t7ms_p4ms.csv"


@pytest.fixture(scope="module", autouse=True)
def original_log():
    """The 7 ms / 4 ms mock log of fri_delay's full schedule (test_delay.setup, default ramps)."""
    import test_delay as generator
    OUT.mkdir(parents=True, exist_ok=True)
    old_time = generator.delay.time
    try:
        harness = generator.setup()
        generator.run(harness)
        assert harness.client.phase == "done"
        harness.client.log.save_csv(ORIGINAL)
    finally:
        generator.delay.time = old_time
    yield ORIGINAL
    shutil.rmtree(str(OUT), ignore_errors=True)


@pytest.fixture(scope="module", params=[(7., 4.), (3., 9.)], ids=["mock_7_4", "mock_3_9"])
def fitted(request):
    torque_ms, position_ms = request.param
    OUT.mkdir(parents=True, exist_ok=True)
    from kuka_infra.testing import mock_robot as mock  # Installs fake pyfri before any FRI client import.
    import test_delay as generator

    assert generator.mock is mock
    old_time = generator.delay.time
    try:
        # instant edges (--ramp-ms 0): this fit assumes the excursion starts from rest with the first sub-step,
        # which stiction breaks on the light joints when a 20 ms ramp starts small (real logs: delay_fit_free.py)
        harness = generator.setup(ramp_ms=0.0)
        harness.plant.torque_delay = torque_ms / 1000
        harness.plant.position_delay = position_ms / 1000
        generator.run(harness)
        assert harness.client.phase == "done"
        assert harness.client.stage_i == 14
        path = OUT / f"mock_delay_t{torque_ms:g}ms_p{position_ms:g}ms_step.csv"
        harness.client.log.save_csv(path)
    finally:
        generator.delay.time = old_time
    prefix = OUT / f"mock_t{torque_ms:g}_p{position_ms:g}"
    report = fit.fit_logs([path], out=prefix)
    return report, torque_ms, position_ms, prefix


@pytest.mark.parametrize("joint", range(1, 8))
@pytest.mark.parametrize("wave", ["torque", "position"])
def test_recovers_every_joint(fitted, joint, wave):
    report, torque_ms, position_ms, _ = fitted
    result = next(r for r in report["fits"] if (r["joint"], r["wave"]) == (joint, wave))
    expected = torque_ms if wave == "torque" else position_ms
    assert result["delay_ms"] == pytest.approx(expected, abs=.5)
    assert result["number_of_edges"] >= 3
    assert result["number_of_stages"] == 1
    assert result["I"] > 0 and result["D"] > 0 and result["Fc"] >= 0
    assert np.isfinite(result["rms_residual_rad"])
    assert result["rms_residual_rad"] < 2e-5
    assert result["uncertainty_ms"] >= .125 - 1e-10
    assert len(result["profile"]["delay_ms"]) == 101
    assert result["k_free"]["converged"]
    assert np.isfinite(result["k_free"]["K"])
    assert result["sensor_onset_clean_edges"] >= 3
    low, high = result["sensor_onset_interval_ms"]
    assert low - .002 <= expected <= high + .002
    assert result["sensor_onset_delay_ms"] == pytest.approx((low + high) / 2, abs=.002)


def test_artifacts_and_simulator_summary(fitted):
    report, torque_ms, position_ms, prefix = fitted
    assert len(report["fits"]) == 14
    assert report["summary"]["MOTOR_DELAY_S"] == pytest.approx([torque_ms / 1000] * 7)
    assert report["summary"]["SPRING_LAG_S"] == pytest.approx(position_ms / 1000, abs=.0005)
    assert report["fit_seconds"] > 0
    written = json.loads(Path(f"{prefix}.json").read_text())
    assert written == report
    if report["plots"]:
        assert len(report["plots"]) == 14
        for path in report["plots"]:
            assert Path(path).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    else:
        assert any("Plots unavailable" in note for note in report["input_notes"])


@pytest.fixture(scope="module")
def original_rows():
    with ORIGINAL.open(newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_rows(name, fieldnames, rows):
    target = OUT / "test_inputs" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return target


def test_packet_gaps_use_fri_time_and_multiple_files(original_rows):
    columns, rows = original_rows
    joint_rows = [dict(row) for row in rows if row["phase"] == "run" and row["joint"] == "1"
                  and row["stage_index"] in ("0", "1")]
    protected = set()
    for i in range(1, len(joint_rows)):
        if joint_rows[i]["level"] != joint_rows[i - 1]["level"]:
            protected.update((i - 1, i))
    # Lose 5 ms samples in pairs, including response samples, but preserve known command edges.
    sparse = [row for i, row in enumerate(joint_rows) if i in protected or i % 29 not in (10, 11)]
    for i, row in enumerate(sparse):
        row["t"] = str(-i * 123)  # Neither the host clock nor logged filtered qd may set the fit time axis.
        for j in range(1, 8):
            row[f"qd{j}"] = "999"
    paths = [write_rows(f"gaps_j1_{wave}.csv", columns, [r for r in sparse if r["wave"] == wave])
             for wave in ("torque", "position")]
    stages, _ = fit.read_stages(paths)
    assert any(np.max(np.diff(stage.t)) > .014 for stage in stages)
    result = fit.fit_logs(paths, out=OUT / "packet_gaps", plots=False)
    assert len(result["fits"]) == 2
    for r in result["fits"]:
        assert r["delay_ms"] == pytest.approx(7. if r["wave"] == "torque" else 4., abs=.5)
        assert r["stages"][0]["packet_gaps"] > 0
    assert result["summary"]["MOTOR_DELAY_S"][1:] == [None] * 6


def test_missing_command_edge_is_excluded():
    stages, notes = fit.read_stages([ORIGINAL])
    assert len(stages) == 14
    assert any("1-row" in note for note in notes)
    stage = stages[0]
    edges, _, count = fit.prepare_edges(stage)
    lost = edges[2].row
    keep = np.arange(len(stage.t)) != lost
    gap = replace(stage, **{name: getattr(stage, name)[keep]
                            for name in ("t", "q", "target", "overlay", "sensor", "level")})
    after, rejected, observed = fit.prepare_edges(gap)
    assert observed == count
    assert len(after) == len(edges) - 1
    assert any("command edge lies in a packet gap" in item["reason"] for item in rejected)


def test_restart_is_not_merged_and_bad_timestamps_are_rejected(original_rows):
    columns, rows = original_rows
    part = [dict(row) for row in rows if row["phase"] == "run" and row["stage_index"] == "0"]
    separator = dict(part[-1], phase="hold")
    restart = write_rows("repeated_stage.csv", columns, part + [separator] + part)
    stages, _ = fit.read_stages([restart])
    assert len(stages) == 2
    assert stages[0].index == stages[1].index == 0
    assert stages[0].occurrence != stages[1].occurrence
    part[10]["fri_time"] = part[9]["fri_time"]
    invalid = write_rows("nonmonotonic.csv", columns, part)
    with pytest.raises(ValueError, match="fri_time must increase strictly"):
        fit.read_stages([invalid])


def test_sensor_noise_does_not_produce_an_onset():
    stages, _ = fit.read_stages([ORIGINAL])
    stage = stages[0]
    noisy = replace(stage, sensor=stage.sensor + np.random.default_rng(42).normal(0, 50, len(stage.t)))
    assert fit.sensor_onsets(noisy) == []


def test_moving_baseline_is_not_mistaken_for_sensor_noise():
    stages, _ = fit.read_stages([ORIGINAL])
    stage = stages[0]
    drifting = replace(stage, q=stage.q + .01 * stage.t)
    with pytest.raises(ValueError, match="joint is not stationary before the edge"):
        fit.prepare_edges(drifting)


@pytest.mark.parametrize("parts", [1, 4])
@pytest.mark.parametrize("wave", ["torque", "position"])
def test_analytic_response_matches_substep_integration(wave, parts):
    # An independent time-stepping implementation checks causality and the closed-form propagator,
    # for a step (parts=1) and a ramp of one-cycle sub-steps (fri_delay --ramp-ms 20: parts=4).
    h, delay = fit.INTEGRATION_S, .007
    p = np.array([np.log(.6), 1.1, .7, .2] + ([.8] if wave == "position" else []))
    pars = fit.physical_parameters(p, 1000., wave)
    ts = np.arange(-20, 201) * h
    dr, u = (.003, 0.) if wave == "position" else (0., 5.)
    steps = np.zeros((fit.MAX_SUBSTEPS, 3))
    for i in range(parts):
        steps[i] = i * fit.CYCLE_S, u / parts, dr / parts
    samples = np.column_stack((ts, np.zeros(len(ts)), np.full(len(ts), u), np.full(len(ts), dr),
                               np.ones(len(ts)), np.tile(steps.ravel(), (len(ts), 1))))
    predicted = fit.predict(p, samples, delay, 1000., wave)
    q = v = 0.
    numerical = []
    for t in ts:
        if t > delay + 1e-12:
            first = abs(t - delay - h) < 1e-12
            active = steps[:parts][t > delay + steps[:parts, 0] + 1e-12]
            force = active[:, 1].sum() + 1000 * (active[:, 2].sum() - q) - pars["D"] * v + pars["c"]
            force -= 0. if first else pars["Fc"]
            for start, _, d_target in active:
                if abs(t - delay - start - h) < 1e-12:
                    force += pars["B"] * d_target / h
            v += h * force / pars["I"]
            q += h * v
        numerical.append(q)
    np.testing.assert_allclose(predicted, numerical, atol=1e-12)
    assert np.all(predicted[ts <= delay] == 0)
