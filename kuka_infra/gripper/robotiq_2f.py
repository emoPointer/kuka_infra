#!/usr/bin/env python3
"""Robotiq 2F-85 gripper over Modbus RTU, without ROS.

The gripper hangs on a UGREEN CM393 USB to RS-232/485/422 adapter (Exar XR21B1411, in-kernel
xr_serial), /dev/serial/by-id/usb-Exar_Corp._XR21B1411_*-if00-port0 (-> /dev/ttyUSB0); 115200 8N1, slave 9
(as robotiq_ws/src/robotiq/robotiq_control cmodel_base.ComModbusRtu). The adapter starts in RS-232 and
xr_serial puts it back on every open, so open_port() switches it to RS-485 (xr_set_rs485).
Registers (2F-85 manual 4.x):
  command  0x03E8.. FC16, 3 registers = 6 bytes: action (rACT bit 0, rGTO bit 3, rATR bit 4),
           reserved, reserved, position request rPR (0 open .. 255 closed), speed rSP, force rFR
  status   0x07D0.. FC03 (FC04 reads the same), 3 registers = 6 bytes: gripper status (gACT bit 0,
           gGTO bit 3, gSTA bits 4-5, gOBJ bits 6-7), reserved, fault (gFLT low nibble, kFLT high),
           position request echo, position gPO, motor current gCU (x 10 mA)
Activation = rACT 0 then 1: the fingers close and open fully once to calibrate the stroke.

Serial: pyserial when installed, otherwise a termios port (Linux), so this also runs in
the FRI environment without pyserial.

Next to the 5 ms FRI loop use GripperProcess: the Modbus I/O runs in a separate process (own GIL,
pinned away from the FRI core), the latest status and the latest command are exchanged through
shared memory with a sequence counter, so status() / move() never block or take a lock.

CLI:  robotiq_2f status                                      (read only)
      robotiq_2f activate|open|close|move POS [--speed --force]
Everything except status MOVES THE FINGERS and asks for confirmation (or --yes).
"""
import argparse
import ctypes
import fcntl
import glob
import multiprocessing as mp
import os
import select
import sys
import termios
import time
from collections import namedtuple

SLAVE, BAUD = 9, 115200
CMD_REG, STATUS_REG = 0x03E8, 0x07D0
DEFAULT_PORT = "/dev/serial/by-id/usb-Exar_Corp._XR21B1411_*-if00-port0"
FAULTS = {0x00: "no fault", 0x05: "action delayed: activation must finish first",
          0x07: "activation bit must be set before an action", 0x08: "over temperature, let it cool down",
          0x09: "no communication for at least 1 s", 0x0A: "under minimum voltage",
          0x0B: "automatic release in progress", 0x0C: "internal fault", 0x0D: "activation fault",
          0x0E: "overcurrent", 0x0F: "automatic release completed"}
OBJECT = {0: "moving", 1: "stopped on an object while opening", 2: "stopped on an object while closing",
          3: "at the requested position (no object)"}
# Fingertip distance from the flange along its z axis (docs/kuka_real_robot.md, measured open, CAD closed);
# the counts are typical after activation, calibrate them on the gripper (open / close, read status).
TIP_OPEN_M, TIP_CLOSED_M = 0.1595, 0.1735
COUNT_OPEN, COUNT_CLOSED = 13, 227


class ModbusError(RuntimeError):
    pass


class Status(namedtuple("Status", "act gto sta obj flt kflt pos_request pos current")):
    """Decoded 2F-85 status registers."""

    @property
    def activated(self):
        return self.act == 1 and self.sta == 3

    @property
    def moving(self):
        return self.gto == 1 and self.obj == 0

    @property
    def object_detected(self):
        return self.obj in (1, 2)

    def describe(self):
        fault = FAULTS.get(self.flt, f"fault 0x{self.flt:02X}") + (f", controller fault {self.kflt}" if self.kflt else "")
        state = {0: "reset", 1: "activating", 3: "activated"}.get(self.sta, f"gSTA {self.sta}")
        motion = f"go, {OBJECT[self.obj]}" if self.gto else "no go"  # gOBJ only means something with gGTO = 1
        return (f"{state} (gACT {self.act}), {motion}, position {self.pos} "
                f"(request {self.pos_request}, ~{opening_mm(self.pos):.0f} mm open), current {self.current * 10} mA, {fault}")


def crc16(data):
    """Modbus RTU CRC-16 (polynomial 0xA001 reflected, initial 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def with_crc(body):
    body = bytes(body)
    return body + crc16(body).to_bytes(2, "little")


def read_request(addr=STATUS_REG, count=3, slave=SLAVE, function=0x03):
    return with_crc([slave, function, addr >> 8, addr & 0xFF, count >> 8, count & 0xFF])


def write_request(registers, addr=CMD_REG, slave=SLAVE):
    data = b"".join(int(r).to_bytes(2, "big") for r in registers)
    return with_crc(bytes([slave, 0x10, addr >> 8, addr & 0xFF, 0, len(registers), len(data)]) + data)


def command_registers(act=1, gto=1, atr=0, pos=0, speed=0, force=0):
    """The 3 command registers; positions, speeds and forces are clipped to 0..255."""
    clip = lambda v: max(0, min(255, int(round(v))))  # noqa: E731
    action = (act & 1) | (gto & 1) << 3 | (atr & 1) << 4
    return [action << 8, clip(pos), clip(speed) << 8 | clip(force)]


def parse_status(data):
    """Status from the 6 data bytes of the 3 status registers."""
    if len(data) != 6:
        raise ValueError(f"expected 6 status bytes, got {len(data)}")
    s = data[0]
    return Status(act=s & 1, gto=s >> 3 & 1, sta=s >> 4 & 3, obj=s >> 6 & 3, flt=data[2] & 0x0F,
                  kflt=data[2] >> 4, pos_request=data[3], pos=data[4], current=data[5])


def check_response(reply, slave, function, length):
    """Validate a reply frame (address, function, CRC, Modbus exception); returns it."""
    if len(reply) >= 5 and reply[1] == function | 0x80 and crc16(reply[:3]) == int.from_bytes(reply[3:5], "little"):
        raise ModbusError(f"Modbus exception code {reply[2]} for function 0x{function:02X}")
    if len(reply) != length:
        raise ModbusError(f"expected {length} bytes, got {len(reply)}: {reply.hex(' ')}")
    if crc16(reply[:-2]) != int.from_bytes(reply[-2:], "little"):
        raise ModbusError(f"bad CRC: {reply.hex(' ')}")
    if reply[0] != slave or reply[1] != function:
        raise ModbusError(f"unexpected reply header: {reply.hex(' ')}")
    return reply


def opening_mm(pos, open_count=COUNT_OPEN, closed_count=COUNT_CLOSED, stroke_mm=85.0):
    """Approximate finger opening [mm] from the position count (linear between the calibrated ends)."""
    return stroke_mm * min(1.0, max(0.0, (closed_count - pos) / (closed_count - open_count)))


def tip_from_flange_m(pos, open_count=COUNT_OPEN, closed_count=COUNT_CLOSED):
    """Approximate fingertip distance from the flange [m]: linear between open and closed (the 2F-85
    linkage makes it slightly curved; the guard should use the larger of this and a CAD table)."""
    s = min(1.0, max(0.0, (pos - open_count) / (closed_count - open_count)))
    return TIP_OPEN_M + s * (TIP_CLOSED_M - TIP_OPEN_M)


class PosixSerial:
    """Minimal raw 8N1 serial port on termios (used when pyserial is not installed)."""

    def __init__(self, port, baud=BAUD, timeout=0.1):
        self.timeout = timeout
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attr = termios.tcgetattr(self.fd)
        attr[0] &= ~(termios.IGNBRK | termios.BRKINT | termios.PARMRK | termios.ISTRIP | termios.INLCR
                     | termios.IGNCR | termios.ICRNL | termios.IXON | termios.IXOFF | termios.IXANY)
        attr[1] &= ~termios.OPOST
        attr[2] &= ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.CRTSCTS)
        attr[2] |= termios.CS8 | termios.CREAD | termios.CLOCAL
        attr[3] &= ~(termios.ECHO | termios.ECHONL | termios.ICANON | termios.ISIG | termios.IEXTEN)
        speed = getattr(termios, f"B{baud}")
        attr[4] = attr[5] = speed
        attr[6][termios.VMIN], attr[6][termios.VTIME] = 0, 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attr)
        termios.tcflush(self.fd, termios.TCIOFLUSH)

    def write(self, data):
        view = memoryview(data)
        while view:
            select.select([], [self.fd], [], self.timeout)
            view = view[os.write(self.fd, view):]
        termios.tcdrain(self.fd)

    def read(self, n):
        out, t_end = b"", time.monotonic() + self.timeout
        while len(out) < n:
            left = t_end - time.monotonic()
            if left <= 0 or not select.select([self.fd], [], [], left)[0]:
                break
            out += os.read(self.fd, n - len(out))
        return out

    def reset_input_buffer(self):
        termios.tcflush(self.fd, termios.TCIFLUSH)

    def close(self):
        os.close(self.fd)


# UGREEN CM393: GPIO0/GPIO1 of the XR21B1411 select the board's transceiver (RS-485: GPIO0 low, GPIO1 high)
# and in RS-485 mode the chip switches the transceiver direction itself. These are the register writes of the
# vendor's XR_USB_SERIAL_SET_RSMODE RS485_HALF (utek_gpio_mode_select_util with xr_usb_serial_common, which
# logged flow 0x8, gpio_mode 0xb, gpio_status 0x16 when it drove the gripper on 2026-05-19); xr_serial
# rewrites flow control and the GPIO mode on every termios change, so they go after opening.
XR21B1411 = ("04e2", "1411")
XR_RS485 = [(0xc00, 0x0),   # UART off
            (0xc0d, 0x2B),  # GPIO direction: GPIO0, GPIO1, DTR, RTS out
            (0xc06, 0x8),   # flow control: none, half duplex (receiver off while sending)
            (0xc0c, 0xB),   # GPIO mode: RS-485 direction on RTS, active high
            (0xc0f, 0x1),   # GPIO0 low
            (0xc0e, 0x2),   # GPIO1 high
            (0xc00, 0x3)]   # UART on


class _UsbCtrl(ctypes.Structure):  # struct usbdevfs_ctrltransfer
    _fields_ = [("bRequestType", ctypes.c_uint8), ("bRequest", ctypes.c_uint8), ("wValue", ctypes.c_uint16),
                ("wIndex", ctypes.c_uint16), ("wLength", ctypes.c_uint16), ("timeout", ctypes.c_uint32),
                ("data", ctypes.c_void_p)]


USBDEVFS_CONTROL = 0xC0000000 | ctypes.sizeof(_UsbCtrl) << 16 | ord("U") << 8  # _IOWR('U', 0, ...)


def xr_set_rs485(tty):
    """Switch the XR21B1411 behind `tty` to RS-485 half duplex with vendor requests on its usbfs node
    (needs write access to /dev/bus/usb/BBB/DDD, no root otherwise). False if `tty` is another device."""
    usb = os.path.dirname(os.path.dirname(os.path.realpath(f"/sys/class/tty/{os.path.basename(os.path.realpath(tty))}/device")))
    try:
        ids = tuple(open(os.path.join(usb, name)).read().strip() for name in ("idVendor", "idProduct"))
        node = "/dev/bus/usb/%03d/%03d" % tuple(int(open(os.path.join(usb, name)).read()) for name in ("busnum", "devnum"))
    except (OSError, ValueError):
        return False
    if ids != XR21B1411:
        return False
    try:
        fd = os.open(node, os.O_RDWR)
    except PermissionError as exc:
        raise PermissionError(f"{node}: no write access, needed to switch the adapter to RS-485 "
                              "(udev rule in docs/kuka_real_robot.md)") from exc
    try:
        for reg, value in XR_RS485:
            fcntl.ioctl(fd, USBDEVFS_CONTROL, _UsbCtrl(0x40, 0x00, value, reg, 0, 1000, None))
        buf, got = ctypes.create_string_buffer(2), []
        for reg in (0xc06, 0xc0c):
            n = fcntl.ioctl(fd, USBDEVFS_CONTROL, _UsbCtrl(0xC0, 0x01, 0, reg, 2, 1000, ctypes.cast(buf, ctypes.c_void_p)))
            got.append(int.from_bytes(buf.raw[:n], "little"))
    finally:
        os.close(fd)
    if got != [0x8, 0xB]:
        raise OSError(f"{tty}: RS-485 mode not taken (flow 0x{got[0]:x}, GPIO mode 0x{got[1]:x})")
    return True


def open_port(port=DEFAULT_PORT, baud=BAUD, timeout=0.1):
    matches = sorted(glob.glob(port)) if any(c in port for c in "*?[") else [port]
    if len(matches) != 1:
        raise SystemExit(f"expected one serial port for {port}, found {matches}")
    try:
        import serial
        opened = serial.Serial(matches[0], baud, bytesize=8, parity="N", stopbits=1, timeout=timeout)
    except ImportError:
        opened = PosixSerial(matches[0], baud, timeout)
    xr_set_rs485(matches[0])
    return opened


class Robotiq2F:
    """Blocking driver: every call is one Modbus transaction (a few ms). Not for the FRI process."""

    def __init__(self, port=None, slave=SLAVE, read_function=0x03, serial_port=None):
        self.port = serial_port if serial_port is not None else open_port(port or DEFAULT_PORT)
        self.slave, self.read_function = slave, read_function

    def _transact(self, request, length, function):
        self.port.reset_input_buffer()
        self.port.write(request)
        return check_response(self.port.read(length), self.slave, function, length)

    def status(self):
        reply = self._transact(read_request(STATUS_REG, 3, self.slave, self.read_function), 11, self.read_function)
        return parse_status(reply[3:9])

    def write(self, registers):
        self._transact(write_request(registers, CMD_REG, self.slave), 8, 0x10)

    def command(self, act=1, gto=1, atr=0, pos=0, speed=0, force=0):
        self.write(command_registers(act, gto, atr, pos, speed, force))

    def activate(self, timeout=10.0):
        """Reset, then activate (THE FINGERS MOVE: full close and open); waits for gSTA = 3."""
        self.command(act=0, gto=0)
        time.sleep(0.05)
        self.command(act=1, gto=0)
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            status = self.status()
            if status.activated:
                return status
            time.sleep(0.05)
        raise TimeoutError(f"activation not finished after {timeout} s: {self.status().describe()}")

    def move(self, pos, speed=128, force=64, wait=True, timeout=10.0):
        self.command(act=1, gto=1, pos=pos, speed=speed, force=force)
        if not wait:
            return None
        time.sleep(0.05)  # gOBJ needs a cycle to leave the previous "at position"
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            status = self.status()
            if status.flt or (status.pos_request == min(255, max(0, int(pos))) and not status.moving):
                return status
            time.sleep(0.02)
        raise TimeoutError(f"move not finished after {timeout} s: {self.status().describe()}")

    def open(self, **kw):
        return self.move(0, **kw)

    def close(self, **kw):
        return self.move(255, **kw)


# ---- separate-process server for use next to the FRI loop -------------------------------------
STATUS_FIELDS = ("seq", "t", "ok", "errors") + Status._fields
CMD_FIELDS = ("seq", "kind", "act", "gto", "atr", "pos", "speed", "force")  # kind 1 = registers, 2 = activate


def _seq_write(arr, values):
    seq = int(arr[0])
    arr[0] = seq + 1  # odd: being written
    for i, v in enumerate(values, start=1):
        arr[i] = v
    arr[0] = seq + 2


def _seq_read(arr, tries=5):
    for _ in range(tries):
        s1 = arr[0]
        values = arr[:]
        if int(s1) % 2 == 0 and arr[0] == s1:
            return values
    return None


def _serve(port, status_arr, cmd_arr, stop, cpus, period, read_function):
    if cpus:
        os.sched_setaffinity(0, cpus)
    gripper = Robotiq2F(port, read_function=read_function)
    applied, errors = 0, 0
    while not stop.value:
        t0 = time.monotonic()
        cmd = _seq_read(cmd_arr)
        try:
            if cmd and int(cmd[0]) != applied:
                kind, act, gto, atr, pos, speed, force = (int(v) for v in cmd[1:])
                if kind == 2:
                    gripper.command(act=0, gto=0)
                    time.sleep(0.05)
                    gripper.command(act=1, gto=0)
                else:
                    gripper.command(act, gto, atr, pos, speed, force)
                applied = int(cmd[0])
            status, ok = gripper.status(), 1
        except (ModbusError, OSError) as exc:
            errors, ok = errors + 1, 0
            print(f"gripper: {exc}", file=sys.stderr, flush=True)
            status = None
        old = _seq_read(status_arr)
        fields = list(status) if status else (old[4:] if old else [0] * len(Status._fields))
        _seq_write(status_arr, [time.monotonic(), ok, errors] + list(fields))
        time.sleep(max(0.0, period - (time.monotonic() - t0)))


class GripperProcess:
    """Gripper I/O in its own process; status() and the commands return at once (shared memory).

    status() gives (age_s, ok, errors, Status) of the newest poll, or None until the first one.
    Commands are latest-wins: a new one replaces one the process has not sent yet.
    """

    def __init__(self, port=None, cpus=None, period=0.02, read_function=0x03):
        ctx = mp.get_context("spawn")
        self._status = ctx.RawArray("d", len(STATUS_FIELDS))
        self._cmd = ctx.RawArray("d", len(CMD_FIELDS))
        self._stop = ctx.RawValue("b", 0)
        cpus = cpus if cpus is not None else set(range(os.cpu_count())) - {2, 3}  # CPU 2/3: FRI client (rt_core)
        self.proc = ctx.Process(target=_serve, daemon=True, name="robotiq_2f",
                                args=(port or DEFAULT_PORT, self._status, self._cmd, self._stop, cpus, period,
                                      read_function))

    def start(self):
        self.proc.start()
        return self

    def stop(self):
        self._stop.value = 1
        self.proc.join(1.0)
        if self.proc.is_alive():
            self.proc.terminate()

    def status(self):
        values = _seq_read(self._status)
        if not values or values[0] == 0:
            return None
        return time.monotonic() - values[1], bool(values[2]), int(values[3]), Status(*(int(v) for v in values[4:]))

    def _send(self, kind, act=1, gto=1, atr=0, pos=0, speed=0, force=0):
        _seq_write(self._cmd, [kind, act, gto, atr, pos, speed, force])

    def activate(self):
        """THE FINGERS MOVE (full close and open)."""
        self._send(2)

    def move(self, pos, speed=128, force=64):
        self._send(1, 1, 1, 0, pos, speed, force)

    def open(self, speed=128, force=64):
        self.move(0, speed, force)

    def close(self, speed=128, force=64):
        self.move(255, speed, force)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "activate", "open", "close", "move"])
    ap.add_argument("pos", nargs="?", type=int, help="move: 0 (open) .. 255 (closed)")
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--speed", type=int, default=128, help="0..255")
    ap.add_argument("--force", type=int, default=64, help="0..255")
    ap.add_argument("--read-function", type=lambda s: int(s, 0), default=0x03, help="0x03 or 0x04")
    ap.add_argument("--yes", action="store_true", help="do not ask before moving the fingers")
    args = ap.parse_args()
    gripper = Robotiq2F(args.port, read_function=args.read_function)
    print("status:", gripper.status().describe())
    if args.action == "status":
        return
    if args.action == "move" and args.pos is None:
        raise SystemExit("move needs a position 0..255")
    what = {"activate": "close fully and open again (activation)", "open": "open", "close": "close",
            "move": f"move to {args.pos}"}[args.action]
    print(f"WARNING: THE FINGERS WILL MOVE ({what}). Keep hands and objects out of the gripper.")
    if not args.yes and input("type yes to continue: ").strip().lower() != "yes":
        raise SystemExit("cancelled")
    if args.action == "activate":
        status = gripper.activate()
    else:
        pos = {"open": 0, "close": 255}.get(args.action, args.pos)
        status = gripper.move(pos, args.speed, args.force)
    print("status:", status.describe())


if __name__ == "__main__":
    main()
