#!/usr/bin/env python3
"""One terminal for a deploy_policy run: starts what it needs and stops it again (system python3, standard library).

Every service runs in its own session with its output in a log file (--out/services), never on a pipe:
  - Ctrl+C in the terminal, deploy_policy's stop of an episode, reaches only deploy_policy;
  - a stalled or closed terminal cannot block fri_imp's 5 ms loop, whose prints go to the file.
fri_imp's and fri_move's messages are copied to the terminal, without their status lines (2 per second).
The policy server stays up after a client: it serves any task, because every request carries its instruction (the
client's --task), and the next client connects without loading the model again. fri_imp is stopped at the end of a run
unless the operator keeps it for the next one. A service that already runs is reused and left running. fri_imp stays
the only owner of the arm: nothing here sends targets.

    kuka_services status       what runs
    kuka_services serve        load the policy server now (a client would start it otherwise)
    kuka_services stop-fri     stop a kept fri_imp (stop the smartPAD program first)
    kuka_services stop         stop fri_imp and the policy server
"""
import argparse
import glob
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from kuka_infra import paths

ROOT = paths.ROOT
FRI_BIN = paths.FRI_ENV / "bin"  # fri_imp, fri_move (and fake_kuka) of the Python 3.8 + pyfri environment
GPU = os.environ.get("KUKA_GPU", "1")  # GPU of the policy servers (on the robot PC GPU 0 drives the display)
FLUXVLA = ROOT / "FluxVLA"
SERVER_PYTHON = ROOT / "envs" / "fluxvla-kuka" / "bin" / "python"
SERVER_SCRIPT = "kuka_policy_server.py"
PORT_FILE = Path("/tmp/kuka_policy.port")
MEDIUM_CONFIG = "configs/pi05/pi05_paligemma_kuka_medium_lora_finetune.py"  # relative to FLUXVLA
MEDIUM_CKPT = "work_dirs/pi05_kuka_lora_medium_v4_20261106/checkpoints/step-040000-*-bf16.safetensors"
MEDIUM_TASKS = ("square", "mug_hang", "color_sort", "cup_stack", "tee_place")  # what MEDIUM_CKPT was trained on
FRI_TIMEOUT_S = 4 * 3600  # fri_imp ends itself this long after its first packet (its default of 1 h cuts a long run)
FRI_STOP_S = 300.0  # fri_imp writes its CSV logs when it stops: ~1 min per hour of run
STATUS_LINE = re.compile(r"(IDLE|MONITORING_|COMMANDING_)")


def stay_off_fri_core():
    """This process and what it starts (ffmpeg, the policy server) leave fri_imp's core alone; fri_imp and fri_move
    pin themselves to it (rt_core.warm_core sets its own affinity, whatever it inherits)."""
    from kuka_infra.fri.rt import CLIENT_CPU, parse_cpus

    try:
        with open("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list" % CLIENT_CPU) as f:
            cpus = os.sched_getaffinity(0) - set(parse_cpus(f.read().strip()))
        if cpus:
            os.sched_setaffinity(0, cpus)
    except OSError:
        pass


def own_command(name):
    """A console script of kuka_infra in the environment of this Python (fake_kuka, fake_policy_server)."""
    return Path(sys.executable).parent / name


def find_process(script):
    """(pid, argv) of this user's oldest python process running `script`, else None. From /proc and argv[1] only: a
    pattern search would also match any command line that merely mentions the script."""
    pids = sorted(int(entry) for entry in os.listdir("/proc") if entry.isdigit())
    for pid in pids:
        try:
            if pid == os.getpid() or os.stat("/proc/%d" % pid).st_uid != os.getuid():
                continue
            with open("/proc/%d/cmdline" % pid, "rb") as f:
                argv = f.read().decode(errors="replace").split("\0")
        except OSError:
            continue
        if len(argv) > 1 and os.path.basename(argv[1]) == script:
            return pid, argv
    return None


def option(argv, name):
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else None


def same_policy(argv, cwd, ckpt, port_file):
    """Does a running policy server (argv, working directory) serve this checkpoint on this port file?"""
    served, port = option(argv, "--ckpt"), option(argv, "--port-file")
    if served is None or port is None:
        return False
    return (os.path.realpath(os.path.join(cwd, served)) == os.path.realpath(str(ckpt))
            and os.path.realpath(port) == os.path.realpath(str(port_file)))


class Service:
    """A process in its own session, output in a log file, optionally echoed to the terminal."""

    def __init__(self, name, cmd, log_dir, cwd=None, env=None, echo=False, stop_s=30.0):
        self.name, self.stop_s = name, stop_s
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / ("%s_%s.log" % (name, time.strftime("%Y%m%d_%H%M%S")))
        with open(str(self.log_path), "ab") as log:
            self.process = subprocess.Popen([str(c) for c in cmd], cwd=None if cwd is None else str(cwd), env=env,
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
        self.echo = threading.Thread(target=self._echo, daemon=True, name=name) if echo else None
        if self.echo is not None:
            self.echo.start()

    def _echo(self):
        with open(str(self.log_path), errors="replace") as log:
            while True:
                line = log.readline()
                if line:
                    if not STATUS_LINE.match(line):
                        print("[%s] %s" % (self.name, line.rstrip()), flush=True)
                elif self.process.poll() is not None:
                    return
                else:
                    time.sleep(0.2)

    def alive(self):
        return self.process.poll() is None

    def tail(self, lines=12):
        with open(str(self.log_path), errors="replace") as log:
            return "".join(log.readlines()[-lines:])

    def stop(self):
        """SIGINT, as Ctrl+C in its own terminal, then harder only if it does not finish."""
        if self.alive():
            os.kill(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(self.stop_s)
            except subprocess.TimeoutExpired:
                print("%s did not stop in %.0f s: terminating it" % (self.name, self.stop_s), flush=True)
                self.process.terminate()
                try:
                    self.process.wait(10.0)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        if self.echo is not None:
            self.echo.join(1.0)


class Services:
    """fri_imp and the policy server of one deploy_policy run. fake: fake_kuka + fake_policy_server (tests)."""

    def __init__(self, log_dir, port_file, config=MEDIUM_CONFIG, ckpt=MEDIUM_CKPT, fake=False):
        self.log_dir, self.port_file, self.config, self.fake = Path(log_dir), Path(port_file), config, fake
        self.ckpt = ckpt
        self.fri = self.server = None

    def _resolve_ckpt(self):
        matches = sorted(glob.glob(str(FLUXVLA / self.ckpt)))
        if len(matches) != 1:
            raise SystemExit("--ckpt %s: %d files under %s" % (self.ckpt, len(matches), FLUXVLA))
        if not (FLUXVLA / self.config).is_file():
            raise SystemExit("--config %s: not under %s" % (self.config, FLUXVLA))
        return matches[0]

    def start_policy(self):
        """Starts loading the policy (about a minute) and returns; wait_policy() waits for it."""
        script = "fake_policy_server" if self.fake else SERVER_SCRIPT
        ckpt = None if self.fake else self._resolve_ckpt()
        found = find_process(script)
        if found is not None:
            pid, argv = found
            if not self.fake and not same_policy(argv, os.readlink("/proc/%d/cwd" % pid), ckpt, self.port_file):
                raise SystemExit("a policy server with another checkpoint or port file runs (pid %d: --ckpt %s); "
                                 "stop it: kuka_services stop"
                                 % (pid, option(argv, "--ckpt")))
            print("policy server already runs (pid %d): connecting to it" % pid, flush=True)
            return
        if self.port_file.exists():  # from a server that is gone: the client would connect to a dead port
            self.port_file.unlink()
        if self.fake:
            cmd = [own_command(script), "--port-file", self.port_file]
            self.server = Service("policy_server", cmd, self.log_dir)
        else:
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=GPU)
            cmd = [SERVER_PYTHON, "scripts/" + script, "--weights-dtype", "bf16", "--port-file", self.port_file,
                   "--persist", "--config", self.config, "--ckpt", ckpt]
            self.server = Service("policy_server", cmd, self.log_dir, cwd=FLUXVLA, env=env)
        print("policy server loading in the background, it stays up after this run: %s, log %s"
              % (ckpt or "fake", self.server.log_path), flush=True)

    def activate_gripper(self, ask):
        """Activates the gripper if it is not (only a power cycle undoes that). False: the operator quit. Before
        fri_imp, which then owns the serial port; next to a running one deploy_policy's prepare() checks the status."""
        if self.fake or find_process("fri_imp") is not None:
            return True
        from kuka_infra.gripper.robotiq_2f import Robotiq2F

        gripper = Robotiq2F()
        try:
            status = gripper.status()
            if status.activated:
                print("gripper already activated", flush=True)
                return True
            print("gripper not activated: %s" % status.describe(), flush=True)
            if ask("Enter: activate (THE FINGERS close fully and open once; keep them clear), q: quit") == "q":
                return False
            print("gripper: %s" % gripper.activate().describe(), flush=True)
            return True
        finally:
            gripper.port.close()  # not gripper.close(): that closes the fingers

    def move_home(self, ask):
        """fri_move clab_home, while the operator holds Start. It keeps running at the target, so the operator ends it.
        False: the operator quit."""
        if find_process("fri_imp") is not None:
            print("fri_imp already runs: --home skipped (FRI port taken), the episode checks the home joints",
                  flush=True)
            return True
        move = Service("fri_move", [FRI_BIN / "fri_move", "clab_home"], self.log_dir, echo=True)
        try:
            answer = ask("Start DrakeFRITorqueDriver on the smartPAD and hold enabling switch + Start until REACHED.\n"
                         "Release Start, stop the program there, then Enter continues (q quits)")
        finally:
            move.stop()
        return answer != "q"

    def start_fri(self):
        script = "fake_kuka" if self.fake else "fri_imp"
        found = find_process(script)
        if found is not None:
            print("%s already runs (pid %d): reusing it, it stays up" % (script, found[0]), flush=True)
            return
        if self.fake:
            # the FRI environment's fake_kuka if there is one (pyfri there), else this environment's
            cmd = [FRI_BIN / script if (FRI_BIN / script).exists() else own_command(script), "--seconds", "3600"]
        else:
            cmd = [FRI_BIN / script, "--gripper", "--timeout", FRI_TIMEOUT_S]
        self.fri = Service("fri_imp", cmd, self.log_dir, echo=True, stop_s=FRI_STOP_S)
        print("fri_imp started, log %s" % self.fri.log_path, flush=True)

    def check(self):
        """SystemExit with the log's end if a service started here has died."""
        for service in (self.fri, self.server):
            if service is not None and not service.alive():
                raise SystemExit("%s exited (code %s), log %s:\n%s" % (service.name, service.process.returncode,
                                                                       service.log_path, service.tail()))

    def wait_policy(self, timeout=600.0):
        deadline = time.monotonic() + timeout
        while not self.port_file.exists():
            self.check()
            if time.monotonic() > deadline:
                raise SystemExit("policy server not ready after %.0f s, log %s" % (timeout, self.server.log_path))
            time.sleep(0.5)

    def close(self, ask):
        """Stop fri_imp if it was started here, unless the operator keeps it. The policy server stays up."""
        if self.fri is None or not self.fri.alive():
            return
        try:
            choice = ask("Stop the program on the smartPAD first. Enter: stop fri_imp; k: keep it for the next run", "\nk")
        except KeyboardInterrupt:
            choice = ""
        if choice == "k":
            print("kept fri_imp; kuka_services stop-fri ends it", flush=True)
            return
        print("stopping fri_imp", flush=True)
        self.fri.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "serve", "stop-fri", "stop"])
    ap.add_argument("--config", default=MEDIUM_CONFIG)
    ap.add_argument("--ckpt", default=MEDIUM_CKPT)
    args = ap.parse_args()
    if args.action == "serve":
        stay_off_fri_core()
        Services(paths.out_dir("deploy") / "services", PORT_FILE, args.config, args.ckpt).start_policy()
        return
    fri, servers = ("fri_imp", "fake_kuka"), (SERVER_SCRIPT, "fake_policy_server")
    for script in fri if args.action == "stop-fri" else fri + servers:
        found = find_process(script)
        if found is None:
            if not script.startswith("fake"):
                print("%s: not running" % script)
            continue
        print("%s: pid %d" % (script, found[0]))
        if args.action != "status":
            os.kill(found[0], signal.SIGINT)
            deadline = time.monotonic() + FRI_STOP_S
            while os.path.exists("/proc/%d" % found[0]) and time.monotonic() < deadline:
                time.sleep(0.2)
            print("  %s" % ("still running" if os.path.exists("/proc/%d" % found[0]) else "stopped"))


if __name__ == "__main__":
    main()
