"""Excitation trajectories (identification/excitation.py): Fourier evaluation and end conditions, the floor geometry is move's, the
batched checks agree with the single-sample ones, check() catches violations, optimize() returns a
trajectory that passes the dense check.

    pytest -q tests/test_excitation.py
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from kuka_infra import paths  # noqa: E402
from kuka_infra.testing import fake_pyfri as fake_pyfri  # noqa: E402

fake_pyfri.install()
from kuka_infra.identification import excitation as ex  # noqa: E402
from kuka_infra.fri import move  # noqa: E402
from kuka_infra.model import dynamics as dyn  # noqa: E402
from kuka_infra.fri import guard as wg  # noqa: E402



def random_traj(seed, L=5, period=20.0, amp=0.2):
    rng = np.random.default_rng(seed)
    x = ex.initial_guess(rng, L, np.radians([0, 35, 0, -80, 0, 50, 0]), amp)
    return ex.make(*ex.unpack(x, L), period, periods=2)


def test_floor_geometry_is_fri_moves():
    a, b = ex.floor_guard(), move.floor_guard()
    assert [(n, f) for n, f, _ in a.bodies] == [(n, f) for n, f, _ in b.bodies]
    assert all(np.array_equal(p, r) for (_, _, p), (_, _, r) in zip(a.bodies, b.bodies))
    assert (a.x, a.y, a.r_max, a.z_min, a.finger_floor, a.band_floor) == (b.x, b.y, b.r_max, b.z_min, b.finger_floor,
                                                                          b.band_floor)
    np.testing.assert_array_equal(a.tcp, b.tcp)
    Q = np.radians([0, 35, 0, -80, 0, 50, 0]) + np.random.default_rng(0).normal(0, 0.5, (50, 7))
    rots, origins, _ = dyn.batch_frames(Q)
    batched = ex._floor_heights(a, rots, origins)
    single = [move.floor_margin(b, q)[1] for q in Q]
    np.testing.assert_allclose(batched, single, atol=1e-12)


def test_evaluate_derivatives_and_end_conditions():
    tr = random_traj(1)
    t = np.linspace(0.3, 19.7, 50)
    h = 1e-5
    q, qd, qdd = ex.evaluate(tr, t)
    np.testing.assert_allclose(qd, (ex.evaluate(tr, t + h)[0] - ex.evaluate(tr, t - h)[0]) / (2 * h), atol=1e-7)
    np.testing.assert_allclose(qdd, (ex.evaluate(tr, t + h)[1] - ex.evaluate(tr, t - h)[1]) / (2 * h), atol=1e-6)
    for t0 in (0.0, 20.0, 40.0):  # every period end: at rest, same pose
        q0, qd0, qdd0 = ex.evaluate(tr, t0)
        np.testing.assert_allclose(qd0, 0, atol=1e-12)
        np.testing.assert_allclose(qdd0, 0, atol=1e-12)
        np.testing.assert_allclose(q0, ex.evaluate(tr, 0.0)[0], atol=1e-12)
    np.testing.assert_allclose(ex.evaluate(tr, 45.0)[0], ex.evaluate(tr, 0.0)[0])  # rests after the end


def test_point_velocities_match_finite_differences():
    tr = random_traj(2)
    t = np.linspace(1, 19, 20)
    h = 1e-6
    q, qd, _ = ex.evaluate(tr, t)
    v = ex._point_velocities(*dyn.batch_frames(q), qd)
    for name in ex.SPEED_POINTS:
        p1 = ex._point_velocities(*dyn.batch_frames(ex.evaluate(tr, t + h)[0]), qd)[name][0]
        p0 = ex._point_velocities(*dyn.batch_frames(ex.evaluate(tr, t - h)[0]), qd)[name][0]
        np.testing.assert_allclose(v[name][1], (p1 - p0) / (2 * h), atol=1e-6)


def test_check_catches_violations():
    tr = ex.load(paths.data("dynamics", "excite_t1_s0.json"))
    assert ex.check(tr, cond=False)["ok"]
    fast = dict(tr, a=(np.array(tr["a"]) * 1.5).tolist(), b=(np.array(tr["b"]) * 1.5).tolist())
    reasons = " ".join(ex.check(fast, cond=False)["reasons"])
    assert "data-sheet speed" in reasons and "m/s" in reasons
    low = dict(tr, q0=(np.array(tr["q0"]) + np.radians([0, 35, 0, 30, 0, 0, 0])).tolist())
    assert "floor" in " ".join(ex.check(low, cond=False)["reasons"])


def test_optimize_returns_a_checked_trajectory(tmp_path):
    pytest.importorskip("scipy")
    # 8 iterations: in the 2026-10-30 workspace 4 leave seed 3 at cond 3e4 (720 after 8, 59 after 12)
    tr = ex.optimize("t1", 20.0, 4, seed=3, iterations=8, n_samples=40, verbose=False)
    assert tr["checks"]["ok"], tr["checks"]["reasons"]
    assert tr["checks"]["cond"] < 5e3
    ex.save(tr, tmp_path / "t.json")
    tr2 = ex.load(tmp_path / "t.json")
    np.testing.assert_allclose(ex.evaluate(tr2, 3.3)[0], ex.evaluate(tr, 3.3)[0])
    with pytest.raises(ValueError):
        (tmp_path / "bad.json").write_text('{"format": "other"}')
        ex.load(tmp_path / "bad.json")


def test_saved_trajectories_respect_the_t1_limits():
    for path in sorted(paths.data("dynamics").glob("excite_t1_s*.json")):
        c = ex.check(ex.load(path), cond=False)
        assert c["ok"], (path.name, c["reasons"])
        assert max(c["cart_speed_max"].values()) <= ex.PROFILES["t1"]["cart_speed"]
        assert c["floor_min_m"] >= ex.LIMITS["floor_clearance"]
        assert min(c["limit_margin_deg"]) >= ex.LIMITS["limit_margin_deg"]
        q = ex.evaluate(ex.load(path), np.arange(0, 20, 0.005))[0]
        assert np.all(np.abs(q) < wg.Q_LIMIT - np.radians(10))
