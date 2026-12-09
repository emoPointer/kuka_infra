"""Mock tests for fri_excite (fake pyfri, fake clock, PositionPlant): approach planned while monitoring,
settle, time-scaled play, stop + resume, refusals, the per-cycle log, and the callback timing.

    pytest -q tests/test_excite.py
"""
import json
import os
import types

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from kuka_infra import paths  # noqa: E402
from kuka_infra.testing import mock_robot as mock  # noqa: E402  (installs fake_pyfri if pyfri is missing)
from kuka_infra.identification import excitation as ex  # noqa: E402
from kuka_infra.identification import excite  # noqa: E402
from kuka_infra.fri import move  # noqa: E402
from kuka_infra.model import dynamics as dyn  # noqa: E402

fri = mock.fri
TRAJ = paths.data("dynamics", "excite_t1_s0.json")
THETA = (lambda r: r["mass_kg"] * np.r_[1.0, r["com_flange_m"]])(json.loads(paths.data("dynamics", "tool_payload.json").read_text()))
HOME = np.radians([0, 30, 0, -90, 0, 60, 0])


def args(**kw):
    a = dict(profile="t1", settle=1.0, ramp=1.0, stop_nm=8.0, stop_nm_wrist=4.0, track_deg=2.0, floor_stop=0.02,
             limit_stop_deg=3.0, speed_deg=10.0, tcp_speed=0.1, clearance=0.02, limit_margin_deg=5.0, lift=0.15,
             pullback=0.10)
    a.update(kw)
    return types.SimpleNamespace(**a)


def short(traj, periods=1):
    t = dict(traj)
    t["periods"] = periods
    return t


def setup(traj, q0=HOME, mode=None, model=None, lag=0.01):
    clock = mock.Clock()
    mock.patch_time(clock, move, excite)
    client = excite.ExciteClient(args(), traj, THETA)
    state = mock.FakeState(q0, mode=mode)
    plant = mock.PositionPlant(model=model, theta=THETA, lag=lag)
    return mock.Harness(client, state, plant, clock)


def planned(c):
    return c.planner is None and (c.ready is not None or c.refusal)


def assert_fast(h):
    """Commanding callbacks well under 1 ms; monitor() may use move's 1 ms planning budget (BUDGET_S)
    while monitoring, where a late reply does not stop the application."""
    for name, (n, median, p999, worst) in h.timing().items():
        print(f"{name}: {n} calls, median {median:.3f} ms, 99.9 % {p999:.3f} ms, max {worst:.3f} ms")
        limit = 1.0 + (0.5 if name == "monitor" else 0.0)
        assert median < 0.5 and p999 < limit and worst < 3.0, (name, median, p999, worst)


@pytest.fixture(scope="module")
def traj():
    return ex.load(TRAJ)


def test_trajectory_files_pass_their_checks(traj):
    for path in sorted(paths.data("dynamics").glob("excite_t1_s*.json")):
        c = ex.check(ex.load(path), cond=False)
        assert c["ok"], (path, c["reasons"])
        assert c["end_speed"] < 1e-12 and c["end_acc"] < 1e-9
    assert excite.check_trajectory(traj, args()) is None


def test_plan_from_inside_the_limit_margin_never_comes_closer(traj):
    # hand-guided start (2026-10-30 on the robot): J5 at 167.4 deg, J7 at -170.6 deg, inside the 5 deg margin
    q0 = np.radians([-80.3, 43.8, 32.7, -79.2, 167.4, -48.5, -170.6])
    guard = move.floor_guard()
    segments = move.finish(move.plan(q0, ex.evaluate(traj, 0.0)[0], args(), guard))
    assert np.allclose(segments[0][0], q0) and np.allclose(segments[-1][1], ex.evaluate(traj, 0.0)[0])
    # a goal further towards J5's limit than the start is refused
    with pytest.raises(ValueError, match="J5"):
        move.finish(move.plan(q0, q0 + np.radians([0, 0, 0, 0, 1.0, 0, 0]), args(), guard))


def test_plays_the_whole_trajectory(traj):
    tr = short(traj)
    h = setup(tr, model=dyn.RigidBodyModel.placeholder())
    n = h.monitor(10.0, planned)
    assert n and h.client.ready is not None, h.client.status()
    h.activate()
    Q = h.run(200.0, until=lambda c: c.phase == "done")
    assert h.client.phase == "done", h.client.status()
    log = h.client.log.array()
    phase = log[:, 3].astype(int)
    play = phase == excite.PHASES.index("play")
    # the commanded play rows are the trajectory at the logged trajectory times
    q_ref = ex.evaluate(tr, log[play, 4])[0]
    np.testing.assert_allclose(log[play, 13:20], q_ref, atol=1e-6)
    # smooth ramp in: commanded joint acceleration bounded, no jump at play start
    qcmd = log[play, 13:20]
    acc = np.diff(qcmd, 2, axis=0) / 0.005 ** 2
    assert np.degrees(np.abs(acc)).max() < 1.5 * ex.PROFILES["t1"]["acc_deg"] + 30
    assert np.degrees(np.abs(Q[-1] - ex.evaluate(tr, 0.0)[0])).max() < 0.05  # ends at rest at the start pose
    assert_fast(h)


def test_stop_on_push_then_resume_where_it_stopped(traj):
    tr = short(traj)
    h = setup(tr)
    h.monitor(10.0, planned)
    h.activate()
    h.run(200.0, until=lambda c: c.phase == "play" and c.traj_t > 5.0)
    h.plant.push = np.array([0, 9.0, 0, 0, 0, 0, 0])
    h.run(0.05)
    assert h.client.phase == "stopped"
    t_stop = h.client.traj_t
    q_stop = h.state.q.copy()
    h.run(0.5)
    assert np.degrees(np.abs(h.state.q - q_stop)).max() < 0.05, "holds where it stopped"
    h.plant.push[:] = 0
    h.release()
    assert np.allclose(h.client.goal, ex.evaluate(tr, t_stop)[0])
    assert h.monitor(10.0, planned) and h.client.ready is not None
    h.activate()
    h.run(200.0, until=lambda c: c.phase == "done")
    assert h.client.phase == "done"
    log = h.client.log.array()
    play_t = log[log[:, 3] == excite.PHASES.index("play"), 4]
    assert np.all(np.diff(play_t) >= -1e-12), "trajectory time never runs backwards"
    assert play_t[play_t > 0].min() < 0.1 and abs(play_t[np.searchsorted(play_t, t_stop)] - t_stop) < 0.01


def test_done_then_new_activation_holds_the_current_pose(traj):
    tr = short(traj)
    h = setup(tr)
    h.monitor(10.0, planned)
    h.activate()
    h.run(200.0, until=lambda c: c.phase == "done")
    h.release()
    h.state.q = h.state.q + np.radians([5, -3, 0, 2, 0, 0, 0])  # Sunrise repositioned the arm meanwhile
    q_now = h.state.q.copy()
    h.activate()
    h.run(0.5)
    assert np.degrees(np.abs(h.state.q - q_now)).max() < 0.01


def test_refuses_the_torque_driver(traj):
    h = setup(short(traj), mode=fri.EClientCommandMode.TORQUE)
    h.monitor(10.0, planned)
    q0 = h.state.q.copy()
    h.activate()
    h.run(1.0)
    assert h.client.refused and np.allclose(h.state.q, q0)


def test_check_trajectory_refusals(traj):
    wild = dict(traj, a=(np.array(traj["a"]) * 2).tolist(), b=(np.array(traj["b"]) * 2).tolist())
    assert "speed" in excite.check_trajectory(wild, args())
    assert "profile" in excite.check_trajectory(dict(traj, profile="aut"), args())


def test_log_csv_feeds_the_identification(traj, tmp_path):
    """Mock robot with a known model -> client CSV -> dyn_identify recovers the base parameters."""
    di = pytest.importorskip("kuka_infra.identification.dynamics_fit")
    truth = di.perturbed_model(3, friction=False)
    h = setup(short(traj), model=truth, lag=0.004)
    h.monitor(10.0, planned)
    h.activate()
    h.run(200.0, until=lambda c: c.phase == "done")
    path = tmp_path / "excite.csv"
    rows = h.client.log.save_csv(path)
    cols = di.read_log(path)
    assert len(cols["t"]) == rows and set(cols["phase"]) >= {"monitor", "approach", "settle", "play", "done"}
    res = di.identify([path], physical="none", verbose=False)
    base = di.base_parameters()
    true_b = base["K"] @ truth.pi
    est = np.array(res["pi_base"])
    # noise-free plant: the base parameters come back up to filtering/differentiation error
    rel = np.linalg.norm(est - true_b) / np.linalg.norm(true_b)
    assert rel < 0.02, rel
    assert max(res["rms_train_base_nm"]) < 0.05
