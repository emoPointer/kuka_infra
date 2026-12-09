"""Fake robot for offline tests of the FRI clients (no FRI, numpy only, Python 3.8): fake pyfri state / command
objects, a fake clock, simple plants, and a harness that walks a client through the FRI session states and times
every callback with the real clock.

  PositionPlant  DrakeFRIPositionDriver: the arm follows the commanded position (first-order lag); the
                 measured torque is minus the drive torque of a RigidBodyModel (sensor sign, see
                 model/dynamics.py) + offsets + noise; external torque = tool weight + a push
  TorquePlant    DrakeFRITorqueDriver, decoupled joints: cabinet spring K (q_cmd - q) and damping, the
                 overlay torque, a gravity-compensation error per joint, Coulomb (with stiction) and
                 viscous friction on the motor side, inertia + armature; integrated at 1 kHz
"""
import time as real_time
import types

import numpy as np

from kuka_infra.testing import fake_pyfri as fake_pyfri

fri = fake_pyfri.install()
K_SPRING = np.array([1000, 1000, 1000, 500, 500, 500, 500.0])  # DrakeFRITorqueDriver joint impedance


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def patch_time(clock, *modules):
    """Make the modules' time.monotonic() the fake clock (perf_counter stays real for the budgets)."""
    fake = types.SimpleNamespace(monotonic=clock, perf_counter=real_time.perf_counter, time=clock,
                                 strftime=real_time.strftime, sleep=lambda s: None)
    for m in modules:
        m.time = fake


class FakeState:
    def __init__(self, q, mode=None, overlay=None, control=None, dt=0.005):
        self.q = np.array(q, dtype=float)
        self.qd = np.zeros(7)
        self.q_ipo = self.q.copy()
        self.tau_msr, self.ext, self.tau_cab = np.zeros(7), np.zeros(7), np.zeros(7)
        self.mode = fri.EClientCommandMode.POSITION if mode is None else mode
        self.overlay = fri.EOverlayType.JOINT if overlay is None else overlay
        self.control = fri.EControlMode.POSITION_CONTROL_MODE if control is None else control
        self.session = fri.ESessionState.MONITORING_READY
        self.dt, self.fri_time = dt, 1.42e9

    def getMeasuredJointPosition(self):
        return self.q.astype(np.float32)  # pyfri returns float32

    def getIpoJointPosition(self):
        # as the real cabinet (2026-10-30): no IPO data in monitoring mode, the C++ FRIException reaches
        # Python as RuntimeError
        if self.session not in (fri.ESessionState.COMMANDING_WAIT, fri.ESessionState.COMMANDING_ACTIVE):
            raise RuntimeError("FRIException: IPO joint position not available in monitoring mode.")
        return self.q_ipo.astype(np.float32)

    def getMeasuredTorque(self):
        return self.tau_msr.astype(np.float32)

    def getExternalTorque(self):
        return self.ext.astype(np.float32)

    def getCommandedTorque(self):
        return self.tau_cab.astype(np.float32)

    def getCommandedJointPosition(self):
        return self.q_ipo.astype(np.float32)

    def getSampleTime(self):
        return self.dt

    def getSessionState(self):
        return self.session

    def getConnectionQuality(self):
        return fri.EConnectionQuality.EXCELLENT

    def getClientCommandMode(self):
        return self.mode

    def getOverlayType(self):
        return self.overlay

    def getControlMode(self):
        return self.control

    def getOperationMode(self):
        return fri.EOperationMode.TEST_MODE_1

    def getTimestampSec(self):
        return int(self.fri_time)

    def getTimestampNanoSec(self):
        return int(round((self.fri_time - int(self.fri_time)) * 1e9))


class FakeCommand:
    def __init__(self):
        self.q = None
        self.tau = np.zeros(7)
        self.wrench = np.zeros(6)

    def setJointPosition(self, q):
        q = np.asarray(q, dtype=float)
        assert q.shape == (7,) and np.all(np.isfinite(q)), q
        self.q = q

    def setTorque(self, tau):
        tau = np.asarray(tau, dtype=float)
        assert tau.shape == (7,) and np.all(np.isfinite(tau)), tau
        self.tau = tau

    def setWrench(self, w):
        self.wrench = np.asarray(w, dtype=float)


def attach(client, state):
    """Give a client (an LBRClient subclass instance) the fake state and command objects."""
    command = FakeCommand()
    client.robotState = lambda: state
    client.robotCommand = lambda: command
    return command


class PositionPlant:
    def __init__(self, model=None, theta=None, lag=0.01, offsets=None, noise=0.0, seed=0):
        self.model, self.theta, self.lag = model, theta, lag
        self.offsets = np.zeros(7) if offsets is None else np.asarray(offsets, dtype=float)
        self.noise, self.rng = noise, np.random.default_rng(seed)
        self.push = np.zeros(7)

    def step(self, state, command, dt):
        from kuka_infra.model.payload import regressor

        q_prev, qd_prev = state.q.copy(), state.qd.copy()
        if command.q is not None and state.session == fri.ESessionState.COMMANDING_ACTIVE:
            state.q = state.q + min(1.0, dt / self.lag) * (command.q - state.q)
        state.qd = (state.q - q_prev) / dt
        qdd = (state.qd - qd_prev) / dt
        if self.model is not None:
            drive = self.model.inverse_dynamics(state.q, state.qd, qdd, friction=False)[0]
            state.tau_msr = -drive + self.offsets + self.rng.normal(0, self.noise, 7) if self.noise else -drive + self.offsets
        tool = regressor(state.q) @ self.theta if self.theta is not None else np.zeros(7)
        state.ext = tool + self.push
        state.fri_time += dt


class TorquePlant:
    """Decoupled joints on the cabinet's joint impedance. Gravity compensation error per joint:
    g_err = amp sin(q + phase) (what the cabinet's model misses), Coulomb fc with stiction fs >= fc,
    viscous fv, all acting on the motor side (the measured torque sees only spring + overlay + g_err).
    theta: the tool (model/payload.py parameters), whose weight the cabinet does not compensate; the external
    torque reports it (plus any push), as on the real cabinet with "No tool attached"."""

    def __init__(self, inertia, fc, fs, fv, g_amp=None, g_phase=None, damping_ratio=1.0, substeps=5, theta=None,
                 torque_delay=0.0, position_delay=0.0):
        self.I = np.asarray(inertia, dtype=float)
        # transport delays of the overlay torque and of the commanded position [s], applied per substep
        self.torque_delay, self.position_delay = torque_delay, position_delay
        self.history = []  # (time, q_cmd, tau) as the client sent them
        self.fc, self.fs, self.fv = (np.asarray(v, dtype=float) for v in (fc, fs, fv))
        self.g_amp = np.zeros(7) if g_amp is None else np.asarray(g_amp, dtype=float)
        self.g_phase = np.zeros(7) if g_phase is None else np.asarray(g_phase, dtype=float)
        self.D = 2 * damping_ratio * np.sqrt(K_SPRING * self.I)
        self.substeps = substeps
        self.theta = theta
        self.push = np.zeros(7)
        self.q_cmd_prev = None

    def step(self, state, command, dt):
        active = state.session == fri.ESessionState.COMMANDING_ACTIVE and command.q is not None
        if not active:  # outside commanding the cabinet holds the arm (position hold / brakes)
            from kuka_infra.model.payload import regressor

            state.qd[:] = 0.0
            state.q_ipo = state.q.copy()
            self.q_cmd_prev = None
            self.history = []
            state.ext = self.push + (regressor(state.q) @ self.theta if self.theta is not None else 0.0)
            state.fri_time += dt
            return
        self.history.append((state.fri_time, np.asarray(command.q, dtype=float).copy(),
                             np.asarray(command.tau, dtype=float).copy()))
        del self.history[:-64]
        from kuka_infra.model.payload import regressor

        h = dt / self.substeps
        tool = regressor(state.q) @ self.theta if self.theta is not None else np.zeros(7)
        for s in range(self.substeps):
            now = state.fri_time + s * h
            q_cmd = self._sent(now - self.position_delay)[1]
            tau_ovl = self._sent(now - self.torque_delay)[2]
            qd_cmd = (q_cmd - self.q_cmd_prev) / h if self.q_cmd_prev is not None else np.zeros(7)
            self.q_cmd_prev = q_cmd.copy()
            drive = K_SPRING * (q_cmd - state.q) + self.D * (qd_cmd - state.qd) + tau_ovl
            load = drive + self.g_amp * np.sin(state.q + self.g_phase) + self.push + tool
            sticking = (np.abs(state.qd) < 1e-4) & (np.abs(load) <= self.fs)
            acc = (load - self.fc * np.sign(state.qd) - self.fv * state.qd) / self.I
            qd_new = state.qd + h * acc
            # Karnopp: a sticking joint stays put; a sliding one that would reverse stops instead
            stop = sticking | ((np.sign(qd_new) != np.sign(state.qd)) & (state.qd != 0) & (np.abs(load) <= self.fs))
            state.qd = np.where(stop, 0.0, qd_new)
            state.q = state.q + h * state.qd
        state.tau_msr = -(K_SPRING * (q_cmd - state.q) + tau_ovl)  # sensor sign: minus the drive torque
        state.ext = self.push + tool
        state.fri_time += dt

    def _sent(self, t):
        """The last command sent at or before time t (the first one before that)."""
        for record in reversed(self.history):
            if record[0] <= t + 1e-9:
                return record
        return self.history[0]


class Harness:
    """Runs a client through MONITORING_READY -> COMMANDING_WAIT -> COMMANDING_ACTIVE with a plant;
    every callback is timed with the real clock (cost[name] in seconds)."""

    def __init__(self, client, state, plant, clock, extra=None):
        self.client, self.state, self.plant, self.clock = client, state, plant, clock
        self.command = attach(client, state)
        self.extra = extra  # called after every cycle with the harness (scenario hooks)
        self.cost = {"monitor": [], "waitForCommand": [], "command": []}

    def _timed(self, name):
        t = real_time.perf_counter()
        getattr(self.client, name)()
        self.cost[name].append(real_time.perf_counter() - t)

    def _cycle(self, name):
        self.clock.t += self.state.dt
        self._timed(name)
        self.plant.step(self.state, self.command, self.state.dt)
        if self.extra:
            self.extra(self)

    def monitor(self, seconds, until=None):
        """Monitoring cycles for `seconds` or until until(client) is true; returns the cycles used."""
        self.state.session = fri.ESessionState.MONITORING_READY
        for k in range(int(round(seconds / self.state.dt))):
            self._cycle("monitor")
            if until is not None and until(self.client):
                return k + 1
        return None

    def activate(self, wait_cycles=2):
        self.client.onStateChange(fri.ESessionState.MONITORING_READY, fri.ESessionState.COMMANDING_WAIT)
        self.state.session = fri.ESessionState.COMMANDING_WAIT
        for _ in range(wait_cycles):
            self._cycle("waitForCommand")
        self.client.onStateChange(fri.ESessionState.COMMANDING_WAIT, fri.ESessionState.COMMANDING_ACTIVE)
        self.state.session = fri.ESessionState.COMMANDING_ACTIVE

    def run(self, seconds, until=None):
        """Commanding cycles; returns the measured joints (N, 7)."""
        Q = []
        for _ in range(int(round(seconds / self.state.dt))):
            self._cycle("command")
            Q.append(self.state.q.copy())
            if until is not None and until(self.client):
                break
        return np.array(Q)

    def release(self):
        self.client.onStateChange(fri.ESessionState.COMMANDING_ACTIVE, fri.ESessionState.MONITORING_READY)
        self.state.session = fri.ESessionState.MONITORING_READY

    def timing(self):
        """{callback: (calls, median ms, 99.9 % ms, max ms)}"""
        out = {}
        for name, v in self.cost.items():
            if v:
                v = np.array(v) * 1000
                out[name] = (len(v), float(np.median(v)), float(np.percentile(v, 99.9)), float(v.max()))
        return out


class ScriptedTargets:
    """Target source for ImpClient tests (TargetReceiver's interface): set() a target; with stream=True every
    poll() refreshes its arrival time (a sender streaming at the cycle rate), stream=False lets it age."""

    def __init__(self, clock):
        from kuka_infra.fri.targets import POSE, Target

        self._Target, self._POSE = Target, POSE
        self.clock, self.latest, self.stream, self.seq = clock, None, True, 0

    def set(self, position=None, quat=(1.0, 0.0, 0.0, 0.0), flags=None, gripper=(0.0, 0.0, 0.0), posture=(0.0,) * 7):
        self.seq += 1
        flags = (self._POSE if position is not None else 0) if flags is None else flags
        self.latest = self._Target(self.seq, flags, 0.0, tuple(position if position is not None else (0, 0, 0)),
                                   tuple(quat), tuple(gripper), tuple(posture), self.clock())

    def poll(self):
        if self.stream and self.latest is not None:
            self.latest = self.latest._replace(t_arrival=self.clock())
        return False

    def age(self, now=None):
        return None if self.latest is None else (self.clock() if now is None else now) - self.latest.t_arrival
