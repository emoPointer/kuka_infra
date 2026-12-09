"""FRI client state over UDP, latest wins (standard library only, Python 3.8): the counterpart of fri/targets.py.

fri_imp publishes one datagram per FRI cycle (200 Hz, also while monitoring) to a fixed address on the
robot PC; a policy or teleoperation process reads the newest with StateReceiver.poll(), which never blocks and
drains whatever arrived. Nobody listening costs nothing: the datagrams are dropped, the FRI cycle never waits.
Staleness is the time since the newest state ARRIVED (receiver's monotonic clock).

Packet (little endian, 536 bytes): magic b"KST1", seq u32, session u32 (pyfri ESessionState value), phase u32
(index into PHASES), target_seq u32 (newest target received, 0 none), freezes u32, t_send f64 (time.time()),
fri_time f64 (cabinet clock [s]), q, qd (filtered), q_cmd, tau_ext (external torque incl. the tool's weight)
7 f64 each [rad, rad/s, rad, Nm], setpoint position 3 f64 [m] and rotation 9 f64 (row major; NaN before the
first handover), gripper 12 f64 (status age [s], ok, errors, then robotiq_2f.Status act gto sta obj flt kflt
pos_request pos current; NaN without a gripper or before its first poll), target_age f64 [s] (NaN: none),
guard margin f64 [m], reason 64 bytes (the last freeze reason, UTF-8, truncated).

  publisher = StatePublisher("127.0.0.1", 30211); publisher.publish(...)       # FRI client, every cycle
  receiver = StateReceiver("127.0.0.1", 30211); receiver.poll(); receiver.latest  # policy process
"""
import math
import socket
import struct
import time
from collections import namedtuple

MAGIC = b"KST1"
PACKET = struct.Struct("<4sIIIII2d7d7d7d7d3d9d12d2d64s")
PHASES = ["wait", "hold", "retreat", "handover", "run", "freeze", "refused"]
GRIPPER_FIELDS = ("age", "ok", "errors", "act", "gto", "sta", "obj", "flt", "kflt", "pos_request", "pos", "current")
MAX_DRAIN = 512  # datagrams per poll: 2.5 s of states, more than a reader ever falls behind

State = namedtuple("State", "seq session phase target_seq freezes t_send fri_time q qd q_cmd tau_ext setpoint_p "
                            "setpoint_R gripper target_age margin reason t_arrival")


def pack(seq, session, phase, target_seq, freezes, fri_time, q, qd, q_cmd, tau_ext, setpoint_p=None,
         setpoint_R=None, gripper=None, target_age=None, margin=None, reason="", t_send=None):
    """setpoint_R: 9 values, row major; gripper: 12 values (GRIPPER_FIELDS)."""
    nan = float("nan")
    return PACKET.pack(MAGIC, seq & 0xFFFFFFFF, int(session), PHASES.index(phase), int(target_seq), int(freezes),
                       time.time() if t_send is None else t_send, fri_time, *q, *qd, *q_cmd, *tau_ext,
                       *(setpoint_p if setpoint_p is not None else (nan,) * 3),
                       *(setpoint_R if setpoint_R is not None else (nan,) * 9),
                       *(gripper if gripper is not None else (nan,) * len(GRIPPER_FIELDS)),
                       nan if target_age is None else target_age, nan if margin is None else margin,
                       reason.encode("utf-8", "replace")[:64])


def unpack(data, t_arrival):
    """State from a datagram (tuples of floats, gripper None if absent), or None if it is not one."""
    if len(data) != PACKET.size or data[:4] != MAGIC:
        return None
    v = PACKET.unpack(data)
    gripper = v[48:60]
    return State(seq=v[1], session=v[2], phase=PHASES[v[3]] if v[3] < len(PHASES) else "?", target_seq=v[4],
                 freezes=v[5], t_send=v[6], fri_time=v[7], q=v[8:15], qd=v[15:22], q_cmd=v[22:29],
                 tau_ext=v[29:36], setpoint_p=v[36:39], setpoint_R=v[39:48],
                 gripper=None if math.isnan(gripper[0]) else gripper, target_age=v[60], margin=v[61],
                 reason=v[62].rstrip(b"\0").decode("utf-8", "replace"), t_arrival=t_arrival)


class StatePublisher:
    """Non-blocking sender for the FRI callback: a full or missing receiver drops the state, never waits."""

    def __init__(self, host="127.0.0.1", port=30211):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.seq = self.dropped = 0

    def publish(self, **fields):
        self.seq += 1
        try:
            self.sock.sendto(pack(self.seq, **fields), self.addr)
        except OSError:  # buffer full, or an ICMP error from an earlier send: drop this state
            self.dropped += 1

    def close(self):
        self.sock.close()


class StateReceiver:
    """Non-blocking UDP receiver; poll(), then .latest (or None) and age(). One receiver per port."""

    def __init__(self, host="127.0.0.1", port=30211, clock=time.monotonic):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.clock = clock
        self.latest = None
        self.received = self.rejected = 0

    def poll(self):
        """Drain pending datagrams (at most MAX_DRAIN); returns True if a newer state arrived."""
        newer = False
        now = self.clock()
        for _ in range(MAX_DRAIN):
            try:
                data = self.sock.recv(2048)
            except (BlockingIOError, InterruptedError):
                break
            state = unpack(data, now)
            if state is None:
                self.rejected += 1
                continue
            self.received += 1
            if self.latest is None or state.seq > self.latest.seq or state.seq + 1000 < self.latest.seq:
                self.latest, newer = state, True  # a publisher restart (seq back near 1) is accepted
        return newer

    def age(self, now=None):
        return None if self.latest is None else (self.clock() if now is None else now) - self.latest.t_arrival

    def close(self):
        self.sock.close()
