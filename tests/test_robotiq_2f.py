"""The gripper driver (gripper/robotiq_2f.py): CRC and frames against the 2F-85 manual's Modbus RTU example, status
decoding, the blocking driver on a fake serial port, and GripperProcess end to end through a pty
(termios port in a spawned process, fake gripper on the other end).

    pytest -q tests/test_robotiq_2f.py
"""
import os
import threading
import time

import pytest

from kuka_infra.gripper import robotiq_2f as rq  # noqa: E402

H = bytes.fromhex
# Robotiq 2F-85/140 manual, Modbus RTU example (slave 9): request -> response
MANUAL = {
    "reset": ("09 10 03 E8 00 03 06 00 00 00 00 00 00 73 30", "09 10 03 E8 00 03 01 30"),
    "activate": ("09 10 03 E8 00 03 06 01 00 00 00 00 00 72 E1", "09 10 03 E8 00 03 01 30"),
    "close": ("09 10 03 E8 00 03 06 09 00 00 FF FF FF 42 29", "09 10 03 E8 00 03 01 30"),
    "open": ("09 10 03 E8 00 03 06 09 00 00 00 FF FF 72 19", "09 10 03 E8 00 03 01 30"),
}
STATUS_1 = ("09 03 07 D0 00 01 85 CF", ["09 03 02 11 00 55 D5", "09 03 02 31 00 4C 15"])
STATUS_3 = ("09 03 07 D0 00 03 04 0E", ["09 03 06 39 00 00 FF 0E 0A F7 8B", "09 03 06 B9 00 00 FF BD 00 1D 7C",
                                        "09 03 06 39 00 00 00 BB 10 30 E0", "09 03 06 F9 00 00 00 0D 00 56 4C"])


def test_crc_and_frames_match_the_manual():
    for request, reply in MANUAL.values():
        assert rq.with_crc(H(request)[:-2]) == H(request)
        assert rq.with_crc(H(reply)[:-2]) == H(reply)
    assert rq.read_request(rq.STATUS_REG, 1) == H(STATUS_1[0])
    assert rq.read_request(rq.STATUS_REG, 3) == H(STATUS_3[0])
    assert rq.write_request(rq.command_registers(act=0, gto=0)) == H(MANUAL["reset"][0])
    assert rq.write_request(rq.command_registers(act=1, gto=0)) == H(MANUAL["activate"][0])
    assert rq.write_request(rq.command_registers(pos=255, speed=255, force=255)) == H(MANUAL["close"][0])
    assert rq.write_request(rq.command_registers(pos=0, speed=255, force=255)) == H(MANUAL["open"][0])
    for frame in STATUS_1[1] + STATUS_3[1]:
        assert rq.crc16(H(frame)[:-2]) == int.from_bytes(H(frame)[-2:], "little")


def test_status_decoding_matches_the_manual():
    moving, gripped, opening, opened = (rq.parse_status(H(f)[3:9]) for f in STATUS_3[1])
    assert moving.activated and moving.moving and moving.pos == 0x0E and moving.current == 0x0A
    assert gripped.obj == 2 and gripped.object_detected and not gripped.moving and gripped.pos == 0xBD
    assert opening.moving and opening.pos_request == 0 and opening.pos == 0xBB
    assert opened.obj == 3 and not opened.object_detected and opened.pos == 0x0D and opened.flt == 0
    # one-register reads (activation in progress / complete): only the gripper status byte
    assert H(STATUS_1[1][0])[3] >> 4 & 3 == 1 and H(STATUS_1[1][1])[3] >> 4 & 3 == 3
    assert "no fault" in opened.describe()


class FakeGripper:
    """Register-level 2F-85: answers FC03/FC04 status reads and FC16 command writes."""

    def __init__(self, slave=9):
        self.slave, self.cmd, self.pos, self.sta, self.writes = slave, bytes(6), 0, 0, []

    def status_bytes(self):
        act, gto, pos_req = self.cmd[0] & 1, self.cmd[0] >> 3 & 1, self.cmd[3]
        obj = 3 if gto and self.pos == pos_req else 0
        return bytes([act | gto << 3 | self.sta << 4 | obj << 6, 0, 0, pos_req, self.pos, 3])

    def step(self):
        """Advance the simulated motion: activation completes, fingers reach the request."""
        if self.cmd[0] & 1:
            self.sta = 3
        if self.cmd[0] >> 3 & 1:
            self.pos = self.cmd[3]

    def handle(self, request):
        assert rq.crc16(request[:-2]) == int.from_bytes(request[-2:], "little")
        slave, function = request[0], request[1]
        if function in (3, 4):
            addr, count = int.from_bytes(request[2:4], "big"), int.from_bytes(request[4:6], "big")
            if addr != rq.STATUS_REG or count != 3:
                return rq.with_crc([slave, function | 0x80, 2])
            self.step()
            return rq.with_crc(bytes([slave, function, 6]) + self.status_bytes())
        if function == 0x10:
            self.cmd = request[7:13]
            self.writes.append(self.cmd)
            if not self.cmd[0] & 1:
                self.sta = 0
            return rq.with_crc(request[:6])
        return rq.with_crc([slave, function | 0x80, 1])


class FakeSerial:
    def __init__(self, gripper):
        self.gripper, self.out = gripper, b""

    def reset_input_buffer(self):
        self.out = b""

    def write(self, data):
        self.out = self.gripper.handle(bytes(data))

    def read(self, n):
        data, self.out = self.out[:n], self.out[n:]
        return data


def test_blocking_driver_on_a_fake_gripper():
    fake = FakeGripper()
    gripper = rq.Robotiq2F(serial_port=FakeSerial(fake))
    assert not gripper.status().activated
    assert gripper.activate(timeout=1.0).activated
    assert fake.writes[:2] == [H(MANUAL["reset"][0])[7:13], H(MANUAL["activate"][0])[7:13]]
    status = gripper.move(200, speed=50, force=20, timeout=1.0)
    assert status.pos == 200 and status.obj == 3 and fake.writes[-1] == bytes([9, 0, 0, 200, 50, 20])
    assert gripper.open(timeout=1.0).pos == 0


def test_bad_replies_raise():
    with pytest.raises(rq.ModbusError, match="CRC"):
        rq.check_response(H("09 03 06 F9 00 00 00 0D 00 56 4D"), 9, 3, 11)
    with pytest.raises(rq.ModbusError, match="exception code 2"):
        rq.check_response(rq.with_crc([9, 0x83, 2]), 9, 3, 11)
    with pytest.raises(rq.ModbusError, match="expected 11 bytes"):
        rq.check_response(b"", 9, 3, 11)


def test_opening_and_tip_maps():
    assert rq.opening_mm(rq.COUNT_OPEN) == pytest.approx(85) and rq.opening_mm(rq.COUNT_CLOSED) == 0
    assert rq.tip_from_flange_m(0) == rq.TIP_OPEN_M and rq.tip_from_flange_m(255) == rq.TIP_CLOSED_M


def _serve_pty(master, fake, stop):
    buf = b""
    while not stop.is_set():
        try:
            buf += os.read(master, 64)
        except BlockingIOError:
            time.sleep(0.001)
            continue
        except OSError:
            return
        for length in (8, 15):  # FC03 read request / FC16 write of 3 registers
            if len(buf) >= length and rq.crc16(buf[:length - 2]) == int.from_bytes(buf[length - 2:length], "little"):
                os.write(master, fake.handle(buf[:length]))
                buf = buf[length:]
                break


def test_gripper_process_through_a_pty():
    master, slave = os.openpty()
    os.set_blocking(master, False)
    fake, stop = FakeGripper(), threading.Event()
    server = threading.Thread(target=_serve_pty, args=(master, fake, stop), daemon=True)
    server.start()
    proc = rq.GripperProcess(port=os.ttyname(slave), period=0.01).start()
    try:
        t_end = time.monotonic() + 10
        while proc.status() is None and time.monotonic() < t_end:
            time.sleep(0.01)
        age, ok, errors, status = proc.status()
        assert ok and errors == 0 and age < 0.5 and not status.activated
        t = time.perf_counter()
        for _ in range(1000):
            proc.status()
        assert (time.perf_counter() - t) / 1000 < 1e-4, "status() must be cheap enough for the FRI loop"
        proc.activate()
        while not proc.status()[3].activated and time.monotonic() < t_end:
            time.sleep(0.01)
        proc.move(180, speed=40, force=30)
        while proc.status()[3].pos != 180 and time.monotonic() < t_end:
            time.sleep(0.01)
        assert proc.status()[3].pos == 180 and fake.writes[-1] == bytes([9, 0, 0, 180, 40, 30])
        assert fake.writes[0][0] == 0 and fake.writes[1][0] == 1, "activation = reset, then rACT"
    finally:
        proc.stop()
        stop.set()
        os.close(slave)
        os.close(master)
