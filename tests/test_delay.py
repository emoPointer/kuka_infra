"""Mock tests for fri_delay on the decoupled torque-driver plant (mock.TorquePlant) with known
transport delays: the full schedule, the deflections, the freeze rules, the refusal near a joint limit and
the callback timing.

    pytest -q tests/test_delay.py
"""
import os
import types

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402

from kuka_infra.testing import mock_robot as mock  # noqa: E402  (installs the fake pyfri first)
from kuka_infra.identification import delay  # noqa: E402
from test_excite import THETA, assert_fast  # noqa: E402
from test_friction import HOME, TRUE  # noqa: E402

fri = mock.fri
TORQUE_DELAY, POSITION_DELAY = 0.007, 0.004


def args(**kw):
    a = dict(joints=list(range(1, 8)), waves=["torque", "position"], amp_nm=delay.AMP_NM, step_deg=0.15,
             ramp_ms=20.0, half_period=0.4, cycles=5, seed=0, lead_in=0.5, settle=1.0, hold_seconds=1.0,
             hands_off_nm=1.5, held_deg=0.5, tested_deg=2.0, max_vel_deg=30.0, stop_nm=10.0, limit_margin_deg=5.0)
    a.update(kw)
    return types.SimpleNamespace(**a)


def setup(q0=HOME, **kw):
    clock = mock.Clock()
    mock.patch_time(clock, delay)
    client = delay.DelayClient(args(**kw), THETA)
    state = mock.FakeState(q0, mode=fri.EClientCommandMode.TORQUE, control=fri.EControlMode.JOINT_IMP_CONTROL_MODE)
    plant = mock.TorquePlant(theta=THETA, torque_delay=TORQUE_DELAY, position_delay=POSITION_DELAY, **TRUE)
    return mock.Harness(client, state, plant, clock)


def run(h, seconds=200.0):
    h.monitor(0.2)
    h.activate()
    return h.run(seconds, until=lambda c: c.phase in ("done", "freeze", "refused"))


def test_full_schedule_completes():
    h = setup()
    Q = run(h)
    c = h.client
    assert c.phase == "done", c.phase
    assert c.stage_i == 14
    data = c.log.array()
    cols = {name: i for i, name in enumerate(delay.COLUMNS)}
    for j in range(7):
        for wave, amp in (("torque", delay.AMP_NM[j] / mock.K_SPRING[j]), ("position", np.radians(0.15))):
            rows = (data[:, cols["joint"]] == j + 1) & (data[:, cols["wave"]] == delay.WAVES.index(wave))
            q = data[rows, cols[f"q{j + 1}"]]
            swing = q.max() - q.min()
            # the joint follows the wave: a good part of 2 x amp (friction takes the rest), far below the limits
            assert 0.3 * 2 * amp < swing < 1.2 * 2 * amp, (j + 1, wave, np.degrees(swing))
    assert np.degrees(np.abs(Q - HOME).max()) < 1.0
    assert_fast(h)


def test_push_on_held_joint_freezes():
    h = setup()

    def push(harness):
        if harness.client.phase == "run" and harness.client.stage_i == 2:
            harness.plant.push[1] = 12.0

    h.extra = push
    run(h)
    assert h.client.phase == "freeze"


def test_refuses_near_a_limit():
    q0 = HOME.copy()
    q0[6] = delay.Q_LIMIT[6] - np.radians(2)
    h = setup(q0=q0)
    run(h, seconds=5.0)
    assert h.client.phase == "refused"
    assert np.degrees(np.abs(h.state.q - q0).max()) < 0.05


def test_waits_for_hands_off():
    h = setup()
    h.plant.push[0] = 3.0
    h.monitor(0.2)
    h.activate()
    h.run(3.0)
    assert h.client.phase == "hold"
    h.plant.push[0] = 0.0
    h.run(2.0)
    assert h.client.phase == "run"


def test_anchor_fixed_and_edges_ramped():
    """First real run: re-anchoring at the stage start under a static load stepped q_cmd 0.13 deg in one cycle."""
    h = setup()
    h.plant.push[1] = 1.0  # below the hands-off gate: a static deflection like the real tool-model residual
    run(h)
    assert h.client.phase == "done", h.client.phase
    data = h.client.log.array()
    cols = {name: i for i, name in enumerate(delay.COLUMNS)}
    qcmd = data[:, [cols[f"qcmd{k}"] for k in range(1, 8)]]
    active = np.isin(data[:, cols["phase"]], [delay.PHASES.index(p) for p in ("hold", "run", "done")])
    rows = np.flatnonzero(active)
    anchor = qcmd[rows[0]]
    for k in rows:
        held = np.arange(7) != data[k, cols["joint"]] - 1
        assert np.abs(qcmd[k, held] - anchor[held]).max() < 1e-6, k  # the activation pose, never re-taken
    step = np.abs(np.diff(qcmd[rows], axis=0)).max()
    assert step <= 0.5 * np.radians(0.15) + 1e-9, np.degrees(step)  # 2 x step over 4 cycles


def test_reaction_spike_on_held_joint_does_not_freeze():
    """Real J3 position edge: J1 read +-11 Nm for ~30 ms, the sign flipping every cycle or two."""
    h = setup()
    spike = [-0.8, -1.6, 5.5, 8.4, -3.5, -11.4, -2.3, 6.4]
    seen = []

    def push(harness):
        c = harness.client
        if c.phase == "run" and c.stage_i == 5 and c.level > 0.9:
            seen.append(None)
        harness.plant.push[0] = spike[len(seen) - 1] if 0 < len(seen) <= len(spike) else 0.0

    h.extra = push
    run(h)
    assert len(seen) > len(spike)
    assert h.client.phase == "done", h.client.phase
