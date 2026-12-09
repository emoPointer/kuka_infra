"""TCP pose targets over UDP, latest wins (standard library only, Python 3.8).

An external process (policy, teleoperation, script; same PC or another one) sends TCP pose targets; the FRI
client polls without ever blocking: every cycle it drains whatever datagrams arrived and keeps the newest
(highest sequence number), so a burst or a slow sender never queues up stale targets. Staleness is the time
since that target ARRIVED (the receiver's monotonic clock: the sender's clock may be on another machine);
the sender's wall-clock time stamp travels along for latency logs.

Packet (little endian, 160 bytes): magic b"OSC1", seq u32, flags u32, pad u32, t_send f64 (sender's
time.time()), position xyz f64 [m, iiwa_link_0], quaternion wxyz f64 (TCP orientation), gripper position /
speed / force f64 (0..255, robotiq_2f units), posture 7 f64 [rad].
Flags: POSE (position + quaternion valid), GRIPPER, RESET (ask to leave a freeze), POSTURE.

  sender = TargetSender("127.0.0.1", 30210); sender.send(p, quat, gripper=(255, 128, 64))
"""
import socket
import struct
import time
from collections import namedtuple

MAGIC = b"OSC1"
PACKET = struct.Struct("<4sIIId3d4d3d7d")
POSE, GRIPPER, RESET, POSTURE = 1, 2, 4, 8
MAX_DRAIN = 64  # datagrams per poll: bounds the time a flood can take from one cycle

Target = namedtuple("Target", "seq flags t_send position quat gripper posture t_arrival")


def pack(seq, position=None, quat=None, gripper=None, reset=False, posture=None, t_send=None):
    flags = (POSE if position is not None else 0) | (GRIPPER if gripper is not None else 0) \
        | (RESET if reset else 0) | (POSTURE if posture is not None else 0)
    return PACKET.pack(MAGIC, seq & 0xFFFFFFFF, flags, 0, time.time() if t_send is None else t_send,
                       *(position if position is not None else (0.0, 0.0, 0.0)),
                       *(quat if quat is not None else (1.0, 0.0, 0.0, 0.0)),
                       *(gripper if gripper is not None else (0.0, 0.0, 0.0)),
                       *(posture if posture is not None else (0.0,) * 7))


def unpack(data, t_arrival):
    """Target from a datagram, or None if it is not one."""
    if len(data) != PACKET.size or data[:4] != MAGIC:
        return None
    v = PACKET.unpack(data)
    return Target(seq=v[1], flags=v[2], t_send=v[4], position=v[5:8], quat=v[8:12], gripper=v[12:15],
                  posture=v[15:22], t_arrival=t_arrival)


class TargetSender:
    def __init__(self, host="127.0.0.1", port=30210):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0

    def send(self, position=None, quat=None, gripper=None, reset=False, posture=None):
        self.seq += 1
        self.sock.sendto(pack(self.seq, position, quat, gripper, reset, posture), self.addr)
        return self.seq

    def close(self):
        self.sock.close()


class TargetReceiver:
    """Non-blocking UDP receiver; poll() once per cycle, then .latest (or None) and age()."""

    def __init__(self, host="127.0.0.1", port=30210, clock=time.monotonic):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.clock = clock
        self.latest = None
        self.received = self.rejected = 0

    def poll(self):
        """Drain pending datagrams (at most MAX_DRAIN); returns True if a newer target arrived."""
        newer = False
        now = self.clock()
        for _ in range(MAX_DRAIN):
            try:
                data = self.sock.recv(512)
            except (BlockingIOError, InterruptedError):
                break
            target = unpack(data, now)
            if target is None:
                self.rejected += 1
                continue
            self.received += 1
            if self.latest is None or target.seq > self.latest.seq or target.seq + 1000 < self.latest.seq:
                self.latest, newer = target, True  # a sender restart (seq back near 1) is accepted
        return newer

    def age(self, now=None):
        return None if self.latest is None else (self.clock() if now is None else now) - self.latest.t_arrival

    def close(self):
        self.sock.close()
