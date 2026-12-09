"""Mock tests for fri_friction on a decoupled torque-driver plant with known friction (mock.
TorquePlant): range planning while monitoring, breakaway ramps, velocity sweeps, freeze rules, the log, the
friction fit in identification/dynamics_fit.py, and the callback timing.

    pytest -q tests/test_friction.py
"""
import os
import types

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from kuka_infra.testing import mock_robot as mock  # noqa: E402
from kuka_infra.identification import friction as fri_friction  # noqa: E402
from kuka_infra.model import dynamics as dyn  # noqa: E402
from test_excite import THETA, assert_fast  # noqa: E402

fri = mock.fri
HOME = np.radians([0, 30, 0, -90, 0, 60, 0])
# J7 as measured on the real joint (friction_j7.csv 2026-10-30): inertia 0.19, sliding 0.42 Nm, 1.9 Nm to
# break loose after standing (4-5x: stick-slip below a few deg/s)
TRUE = dict(inertia=[0.8, 0.8, 0.3, 0.3, 0.08, 0.08, 0.19], fc=[1.5, 1.6, 1.2, 1.1, 0.9, 0.8, 0.42],
            fs=[1.8, 1.9, 1.4, 1.3, 1.1, 1.0, 1.9], fv=[0.6, 0.6, 0.4, 0.4, 0.2, 0.2, 0.4],
            g_amp=[0, 0.8, 0.3, 0.6, 0.1, 0.2, 0.05], g_phase=[0, 0.3, 1.0, -0.5, 0.2, 0.7, 0.0])
SUBSTEP_LAG = 0.002  # the plant's mean spring lag with q_cmd = q measured: 0..4 ms over the 5 substeps


def args(**kw):
    a = dict(joint=7, speeds_deg=[1.0, 2.0, 4.0], cycles=1, range_deg=15.0, min_span_deg=10.0, accel_deg=10.0,
             drive="spring", clearance=0.05, limit_margin_deg=10.0, bandwidth_hz=3.0, damping=2.0, ff_scale=0.0, no_breakaway=False,
             ramp_rate=fri_friction.RAMP_RATE, tau_max=fri_friction.TAU_MAX, spring_lead_ms=0.0, settle=0.5, relax=1.0, bias_nm=0.1,
             hold_seconds=1.0, hands_off_nm=1.5, max_vel_deg=None, held_deg=1.0, stop_nm=5.0)
    a.update(kw)
    return types.SimpleNamespace(**a)


def setup(q0=HOME, **kw):
    clock = mock.Clock()
    mock.patch_time(clock, fri_friction)
    client = fri_friction.FrictionClient(args(**kw), THETA, dyn.RigidBodyModel.placeholder())
    state = mock.FakeState(q0, mode=fri.EClientCommandMode.TORQUE, control=fri.EControlMode.JOINT_IMP_CONTROL_MODE)
    return mock.Harness(client, state, mock.TorquePlant(theta=THETA, **TRUE), clock)


def planned(c):
    return c.planner is None and (c.ready is not None or c.refusal)


def run_all(h, seconds=400.0):
    assert h.monitor(10.0, planned) and h.client.ready is not None, h.client.status()
    h.activate()
    return h.run(seconds, until=lambda c: c.phase in ("done", "freeze"))


@pytest.mark.parametrize("drive,lead_ms", [("pc", 0.0), ("pc", 2.0), ("spring", 0.0)])
def test_sweeps_recover_the_friction(tmp_path, drive, lead_ms):
    di = pytest.importorskip("kuka_infra.identification.dynamics_fit")
    h = setup(drive=drive, spring_lead_ms=lead_ms)
    Q = run_all(h)
    c = h.client
    assert c.phase == "done", c.phase
    lo, hi = c.ready[6]["lo"], c.ready[6]["hi"]
    assert Q[:, 6].min() > lo - np.radians(1.0) and Q[:, 6].max() < hi + np.radians(1.0)
    assert np.degrees(np.abs(Q[:, :6] - HOME[:6])).max() < 0.2, "held joints stay on the spring"
    # breakaway = stiction minus the gravity error at the start pose, both directions
    g0 = TRUE["g_amp"][6] * np.sin(HOME[6] + TRUE["g_phase"][6])
    # spring: the plant puts each cycle's set-point step into one substep, so its damping on the commanded
    # velocity adds D x (ramp / K) x substeps (~0.1 Nm on J7) to the spring's push
    kick = h.plant.D[6] * c.args.ramp_rate[6] / mock.K_SPRING[6] * h.plant.substeps if drive == "spring" else 0.0
    assert c.breakaway[(6, 1.0)] == pytest.approx(TRUE["fs"][6] - g0 - kick, abs=0.06)
    assert c.breakaway[(6, -1.0)] == pytest.approx(-TRUE["fs"][6] - g0 + kick, abs=0.06)
    path = tmp_path / "friction.csv"
    c.log.save_csv(path)
    fit = di.friction_fit(di.read_log(path))[7]
    print(drive, lead_ms, {k: fit[k] for k in ("coulomb", "viscous", "rms_nm", "rows", "breakaway_nm")})
    assert fit["drive"] == drive
    assert fit["coulomb"] == pytest.approx(TRUE["fc"][6], rel=0.08)
    # pc: the spring lag of q_cmd = q acts as viscous friction, K x lag, and a lead cancels it; spring: the
    # same lag of the spring the plant applies behind the logged K (q_cmd - q)
    lag = SUBSTEP_LAG - lead_ms * 1e-3
    assert fit["viscous"] == pytest.approx(TRUE["fv"][6] + mock.K_SPRING[6] * lag, abs=0.12)
    assert fit["breakaway_nm"]["positive"] == pytest.approx(c.breakaway[(6, 1.0)])
    assert fit["breakaway_nm"]["negative"] == pytest.approx(c.breakaway[(6, -1.0)])
    assert_fast(h)


@pytest.mark.parametrize("drive", ["pc", "spring"])
def test_big_joint_with_gravity_error(tmp_path, drive):
    di = pytest.importorskip("kuka_infra.identification.dynamics_fit")
    h = setup(joint=2, speeds_deg=[1.0, 3.0], range_deg=10.0, spring_lead_ms=2.0, drive=drive)
    run_all(h)
    assert h.client.phase == "done"
    path = tmp_path / "friction_j2.csv"
    h.client.log.save_csv(path)
    fit = di.friction_fit(di.read_log(path))[2]
    assert fit["coulomb"] == pytest.approx(TRUE["fc"][1], rel=0.1)
    # the position-dependent term absorbs the cabinet's gravity error along the sweep
    assert fit["rms_nm"] < 0.15


def test_refuses_the_position_driver():
    h = setup()
    h.state.mode = fri.EClientCommandMode.POSITION
    h.plant = mock.PositionPlant(theta=THETA)
    h.monitor(10.0, planned)
    q0 = h.state.q.copy()
    h.activate()
    h.run(1.0)
    assert h.client.refused and np.allclose(h.state.q, q0)


@pytest.mark.parametrize("drive", ["pc", "spring"])
def test_freezes_on_a_push_and_redoes_the_stage(drive):
    h = setup(speeds_deg=[2.0], drive=drive)
    h.monitor(10.0, planned)
    h.activate()
    h.run(60.0, until=lambda c: c.phase == "run" and c.stages[c.stage_i][1] == "sweep" and c.legs >= 1)
    h.plant.push = np.array([0, 0, 0, 8.0, 0, 0, 0])  # someone leans on the elbow
    h.run(0.3)
    assert h.client.phase == "freeze"
    stage = h.client.stage_i
    q_freeze = h.state.q.copy()
    h.run(0.5)
    assert np.degrees(np.abs(h.state.q - q_freeze)).max() < 0.6  # the spring holds against the push
    data = h.client.log.array()
    col = {name: i for i, name in enumerate(fri_friction.COLUMNS)}
    qcmd = data[:, [col[f"qcmd{k}"] for k in range(1, 8)]]
    active = np.flatnonzero(data[:, col["phase"]] != fri_friction.PHASES.index("wait"))
    assert np.degrees(np.abs(np.diff(qcmd[active], axis=0))).max() < 0.05  # no set-point jump at the freeze
    h.plant.push[:] = 0
    h.release()
    assert h.monitor(10.0, planned) and h.client.ready is not None
    h.activate()
    h.run(200.0, until=lambda c: c.phase in ("done", "freeze"))
    assert h.client.phase == "done" and h.client.stage_i == len(h.client.stages) and stage < len(h.client.stages)


def test_refuses_where_the_floor_blocks_the_sweep():
    # wrist bent down close to the table: J6 cannot sweep 10 deg while keeping 50 mm clearance
    q = np.radians([0, 80, 0, -30, 0, 60, 0])
    h = setup(q0=q, joint=6)
    h.monitor(10.0, planned)
    assert h.client.refusal and "sweep" in h.client.refusal, h.client.status()
    h.activate()
    q0 = h.state.q.copy()
    h.run(2.0)
    assert h.client.phase == "hold" and np.degrees(np.abs(h.state.q - q0)).max() < 0.05


@pytest.mark.parametrize("drive,push", [("pc", 3.0), ("spring", 6.0)])
def test_a_hand_on_the_tested_joint_freezes(drive, push):
    # pc: 3 Nm spins the flange past --max-vel-deg; spring: the spring holds 3 Nm (0.34 deg), 6 Nm is more
    # than 1.25 x the 4 Nm limit
    h = setup(speeds_deg=[2.0], drive=drive)
    h.monitor(10.0, planned)
    h.activate()
    h.run(60.0, until=lambda c: c.phase == "run" and c.stages[c.stage_i][1] == "sweep")
    h.plant.push = np.array([0, 0, 0, 0, 0, 0, push])
    h.run(1.0, until=lambda c: c.phase == "freeze")
    assert h.client.phase == "freeze"


@pytest.mark.parametrize("drive", ["pc", "all"])
def test_breakaway_ramps_only(tmp_path, drive):
    """--no-sweep --ramps 2 --relax 0.5,2: ramp pairs per joint (all: PC torque, spring, PC torque on a spring
    bias), each after its standing time, no velocity loop; dyn_identify breakaway lists them with the plant's
    stiction."""
    di = pytest.importorskip("kuka_infra.identification.dynamics_fit")
    h = setup(joint=None, joints=[6, 7], drive=drive, no_sweep=True, ramps=2, relax=[0.5, 2.0])
    run_all(h)
    c = h.client
    assert c.phase == "done", (c.phase, c.status())
    n = 4 if drive == "pc" else 12
    assert [k for _, k, _ in c.stages] == (["ramp"] * n + ["return"]) * 2
    assert sorted(set(c.relax_at.values())) == [0.5, 2.0]
    path = tmp_path / "breakaway.csv"
    c.log.save_csv(path)
    rows = di.breakaway_table(di.read_log(path))
    drives = ["pc"] if drive == "pc" else fri_friction.DRIVES
    assert [(r["joint"], r["sign"], r["drive"]) for r in rows] == [
        (j, s, d) for j in (6, 7) for _ in range(2) for d in drives for s in (1, -1)]
    for r in rows:
        i = r["joint"] - 1
        g0 = TRUE["g_amp"][i] * np.sin(np.radians(r["q_deg"]) + TRUE["g_phase"][i])
        # spring: the plant's damping kick on the moving set point (test_sweeps_recover_the_friction)
        kick = h.plant.D[i] * c.args.ramp_rate[i] / mock.K_SPRING[i] * h.plant.substeps if r["drive"] == "spring" else 0
        assert r["breakaway_nm"] == pytest.approx(r["sign"] * (TRUE["fs"][i] - kick) - g0, abs=0.1), r
        assert abs(r["moved_nm"]) <= abs(r["breakaway_nm"]) + 1e-9
    stood = [r["standing_s"] for r in rows if r["joint"] == 7 and r["drive"] == "pc"]
    assert stood[2] > stood[1] + 1.0, stood  # the second pair stood 2 s instead of 0.5 s
    assert_fast(h)


@pytest.mark.parametrize("drive", ["pc", "spring"])
def test_several_joints_in_one_session(tmp_path, drive):
    """--joints 1..6 from the pose the arm stood at after the first OSC run: every joint's breakaway and sweeps,
    each joint brought back before the next, held joints never see a set-point jump."""
    di = pytest.importorskip("kuka_infra.identification.dynamics_fit")
    q0 = np.radians([14.2, 31.0, -19.7, -91.0, 15.8, 54.3, -6.25])
    h = setup(q0=q0, joint=None, joints=[1, 2, 3, 4, 5, 6], speeds_deg=[1.0, 2.0, 4.0, 8.0], range_deg=6.0,
              stop_nm=8.0, drive=drive)
    Q = run_all(h, seconds=900.0)
    c = h.client
    assert c.phase == "done", (c.phase, c.status())
    assert sorted(c.ready) == [0, 1, 2, 3, 4, 5] and len(c.breakaway) == 12
    data = c.log.array()
    cols = {name: i for i, name in enumerate(fri_friction.COLUMNS)}
    qcmd = data[:, [cols[f"qcmd{k}"] for k in range(1, 8)]]
    active = data[:, cols["phase"]] != fri_friction.PHASES.index("wait")
    joint = data[:, cols["joint"]].astype(int)
    rows = np.flatnonzero(active)
    jumps = np.degrees(np.abs(np.diff(qcmd[rows], axis=0)))
    for k in range(7):
        others = joint[rows[1:]] != k + 1
        assert jumps[others, k].max() < 0.02, (k + 1, jumps[others, k].max())  # held: never a jump
        if drive == "spring" and (~others).any():  # tested: the reference's steps (8 deg/s x 5 ms), no more
            assert jumps[~others, k].max() < 0.045, (k + 1, jumps[~others, k].max())
    assert np.degrees(np.abs(Q[-1] - q0)).max() < 0.5  # every joint was brought back
    path = tmp_path / "friction_j123456.csv"
    c.log.save_csv(path)
    fits = di.friction_fit(di.read_log(path))
    for j in range(1, 7):
        assert fits[j]["coulomb"] == pytest.approx(TRUE["fc"][j - 1], rel=0.15), (j, fits[j]["coulomb"])
    seconds = (data[-1, cols["fri_time"]] - data[rows[0], cols["fri_time"]])
    print(f"6 joints, {drive}: {seconds:.0f} s, coulomb {[round(fits[j]['coulomb'], 2) for j in range(1, 7)]}, "
          f"breakaway {[fits[j]['breakaway_nm'] for j in range(1, 7)]}")
    assert_fast(h)
