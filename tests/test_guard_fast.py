"""fri/guard_fast.py's FastWorkspaceGuard must give WorkspaceGuard's results exactly (to 1e-12), only faster.

      pytest -q tests/test_guard_fast.py
"""
import os
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from kuka_infra.fri import guard as wg  # noqa: E402
from kuka_infra.fri.guard_fast import FastWorkspaceGuard  # noqa: E402

VARIANTS = [dict(), dict(tool=False), dict(x=(-5.0, 5.0), y=(-5.0, 5.0), r_max=None, finger_floor=None),
            dict(x=(0.433, 0.680), r_max=None, finger_floor=None, band_floor=0.01)]
HOME = np.radians([0, 30, 0, -90, 0, 60, 0])


def states(n, seed):
    rng = np.random.default_rng(seed)
    near = HOME + rng.normal(0, 0.4, (n // 2, 7))  # around the workspace, inside and outside
    wide = rng.uniform(-wg.Q_LIMIT, wg.Q_LIMIT, (n - n // 2, 7))
    return np.vstack([near, wide]), rng.normal(0, 0.5, (n, 7))


@pytest.mark.parametrize("kw", VARIANTS)
def test_checks_are_identical(kw):
    slow, fast = wg.WorkspaceGuard(**kw), FastWorkspaceGuard(**kw)
    for q, qd in zip(*states(300, 0)):
        a, b = slow._checks(q, qd), fast._checks(q, qd)
        assert [c[0] for c in a] == [c[0] for c in b]
        for ca, cb in zip(a, b):
            assert ca[1] == pytest.approx(cb[1], abs=1e-12) and ca[2] == cb[2]
            assert ca[3] == pytest.approx(cb[3], abs=1e-12)
            np.testing.assert_allclose(ca[4], cb[4], atol=1e-12)
            np.testing.assert_array_equal(ca[5], cb[5])


@pytest.mark.parametrize("kw", VARIANTS[:2])
def test_update_reset_retreat_and_paths_agree(kw):
    Q, Qd = states(200, 1)
    for q, qd in zip(Q, Qd):
        slow, fast = wg.WorkspaceGuard(**kw), FastWorkspaceGuard(**kw)
        a, b = slow.update(q, qd), fast.update(q, qd)
        assert a.frozen == b.frozen and a.reason == b.reason
        np.testing.assert_allclose(a.tau_wall, b.tau_wall, atol=1e-10)
        assert slow.reset(q) == fast.reset(q)
        np.testing.assert_allclose(slow.retreat_step(q, 0.005), fast.retreat_step(q, 0.005), atol=1e-12)
    path = HOME + np.linspace(0, 1, 50)[:, None] * np.radians([20, 30, 0, 20, 0, 20, 0])
    ra, rb = wg.WorkspaceGuard(**kw).check_path(path, 0.02), FastWorkspaceGuard(**kw).check_path(path, 0.02)
    assert ra[:3] == rb[:3]


def test_faster():
    slow, fast = wg.WorkspaceGuard(), FastWorkspaceGuard()
    q, qd = HOME + 0.1, np.full(7, 0.1)
    timings = []
    for g in (slow, fast):
        g.update(q, qd)
        t = time.perf_counter()
        for _ in range(300):
            g.update(q, qd)
        timings.append((time.perf_counter() - t) / 300)
    print(f"guard.update: {timings[0] * 1e3:.3f} ms -> {timings[1] * 1e3:.3f} ms")
    assert timings[1] < 0.7 * timings[0]
