#!/usr/bin/env python3
"""deploy_policy: run one real-robot policy (policies.py) on the cell from one terminal (system python3).

    deploy_policy --policy ssitr --task color_sort --dry-run     the policy runs on live images, the arm does not move
    deploy_policy --policy dp --task square --record [--home]

One terminal: deploy_policy starts what it needs (fri_imp, the policy server; services.py), the operator sets the
scene, Enter starts an episode, and keys end it: s success, f failure, q discard, h home (ends the episode and sends
the arm home at once with the gripper open, then asks s / f / q; at the start and verdict prompts it sends the arm
home and asks again). Ctrl+C holds the arm and asks for the verdict. The placement view (--view) shows the task's
regions on the live D455. --max-jump (default 0.20 m, mug_hang 0.60 m) ends an episode whose next chunk starts too
far from the TCP. Two opt-in flags: --reconnect survives a lost FRI session (fri_imp is started again once the
operator restarts DrakeFRITorqueDriver; counters and logs go on), --gentle-home goes home along S-curves
(robot.Kuka.go_home_gentle). Operation: docs/deploy.md.

Observation and action contract = the simulator evaluation of the CLab benchmark, the same for every policy:
  images  env = D455, wrist = D405, 1280x720 locked (rs_fixed.json), rectified to the sim pinhole (Rectifier), INTER_AREA
          to 320x180, RGB uint8 (cameras/stream.py); every server does its own resizing / cropping as in training
  state   (17) joints, TCP xyz, TCP rot6d (columns 0, 1 of R), gripper closure (pos - 13) / (227 - 13)
  action  (10) absolute TCP target xyz, rot6d, gripper (< 0 close), 20 Hz
Per policy family (calls and executed actions; policies.py lists every checkpoint):
  pi05*   one call per 25 steps, 25 of the 50 actions run; the *_scratch servers always run with --pad-fix
  dp*     one call per step (--replan 1): the server keeps its observation frames and a queue of 15 actions and
          denoises every 15th step; requests add world [0] and step k, so each episode starts a fresh history
  ssitr*  one call per 16 steps, all 16 predicted actions run; requests carry empty boxes (-1): the server finds them
          with GroundingDINO (2x, phrase k -> slot k, no confidence) and segments them with SAM2, as in the eval; its
          reply adds the boxes it used, logged per call (ep*.npz: env_boxes, wrist_boxes)
  gr00t*  one call per 16 steps, all 16 predicted actions run; plain request (env, wrist, state, task)
Inference is synchronous as in the sim (the clock stands still there): meanwhile the arm holds the last target.
Logs: --out/<policy>_<task>_<time>/ (summary.json, ep*.npz). Videos (--record): --record-dir/<policy>/<task>/
{success,failure}/ (default $KUKA_RECORD_ROOT, which must exist).
Tests without the arm: --fake-robot (fake_kuka instead of fri_imp, the real server) with --frames NPZ (replayed
images instead of the cameras) or --no-cameras.
"""
import argparse
import io
import itertools
import json
import sys
import time
import types
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

from kuka_infra import paths
from kuka_infra.deploy.policies import MEDIUM_TASKS, SPECS, PolicyServices
from kuka_infra.deploy.recorder import RECORD_DIR, EpisodeVideo, open_record_dir
from kuka_infra.deploy.robot import Kuka, RobotUnavailable
from kuka_infra.deploy.services import stay_off_fri_core
from kuka_infra.deploy.session import (CHUNK, INSTRUCTIONS, OUTCOMES, POLICY_DT, Keys, black_cameras, chunk_targets,
                                       policy_state, prepare, prepare_reconnect, reset_arm, save_episode, wait_for_state)

NO_BOXES = np.full((1, 7, 5), -1, np.float32)
MAX_JUMP = {"mug_hang": 0.60}  # default --max-jump per task, else MAX_JUMP_DEFAULT (the mug_hang demos lead the TCP)
MAX_JUMP_DEFAULT = 0.20
# the DSI-Policy (SSITR) servers (policies.py): one request contract (empty boxes, the server detects)
SSITR_POLICIES = ("ssitr", "ssitr_target", "ssitr_source", "ssitr_source_tt3")
DP_POLICIES = ("dp", "dp_source", "dp_greenaug_source")  # official Diffusion Policy servers (step mode, --replan 1)


class PolicyClient:
    """A policy server over multiprocessing.connection, npz both ways; returns (actions [T, 10], seconds, reply)."""

    def __init__(self, port_file, authkey, wait_s=900):
        deadline = time.monotonic() + wait_s
        while not port_file.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("no policy server port in %s after %d s" % (port_file, wait_s))
            time.sleep(1)
        self.address, self.authkey = ("127.0.0.1", int(port_file.read_text())), authkey.encode()
        self.conn = Client(self.address, authkey=self.authkey)

    def __call__(self, env, wrist, state, task, **extra):
        buf = io.BytesIO()
        np.savez(buf, env=env, wrist=wrist, state=state, task=np.array(task), **extra)
        if self.conn is None:
            self.conn = Client(self.address, authkey=self.authkey)
        try:
            self.conn.send_bytes(buf.getvalue())
            reply = np.load(io.BytesIO(self.conn.recv_bytes()))
        except KeyboardInterrupt:  # its late reply must not answer the next request
            self.close()
            raise
        if "error" in reply.files:
            raise RuntimeError("policy server: %s" % reply["error"])
        reply = {k: reply[k] for k in reply.files}
        return reply["actions"][0], float(reply["infer_s"]), reply

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None


def request_extra(policy, k, episode):
    if policy in DP_POLICIES:
        return dict(world=np.array([episode], np.int64), step=np.int64(k))
    if policy in SSITR_POLICIES:
        return dict(env_boxes=NO_BOXES, wrist_boxes=NO_BOXES)
    return {}


class FrameCameras:
    """--frames: images of a test npz (env, wrist [N, (T,) 180, 320, 3]) in turn, one per read (no cameras)."""

    def __init__(self, path):
        with np.load(str(path)) as f:
            self.env, self.wrist = f["env"], f["wrist"]
        if self.env.ndim == 5:
            self.env, self.wrist = self.env[:, -1], self.wrist[:, -1]
        self.i = 0

    def read(self, max_age=0.2):
        k = self.i % len(self.env)
        self.i += 1
        t = time.monotonic()
        return {"env": self.env[k], "wrist": self.wrist[k]}, {"env": t, "wrist": t}

    def read_raw(self, max_age=0.2):
        return self.read()[0]

    def close(self):
        pass


def run_episode(robot, cams, policy, instruction, args, log, keys, episode):
    """One closed-loop episode at 20 Hz; a policy call every --replan steps; time spent in a call is not made up
    afterwards (the sim's clock stands still during inference). Returns (end reason, verdict key or None)."""
    max_steps = int(round(args.max_seconds / POLICY_DT)) if args.max_seconds else None  # None: no limit
    targets = None
    t_next = time.monotonic()
    for k in (range(max_steps) if max_steps else itertools.count()):
        for key in iter(keys.poll, None):
            if key in OUTCOMES:
                return "operator: %s" % OUTCOMES[key], key
            if key == "h":
                return "operator: home (h)", "h"
        s = robot.state()
        if not s.running and not args.dry_run:
            return ("freeze: " + s.reason) if s.frozen else "fri_imp left RUN (phase %s)" % s.phase, None
        j = k % args.replan
        if j == 0:
            images, times = cams.read()
            state = policy_state(s)
            chunk, infer_s, reply = policy(images["env"][None], images["wrist"][None], state[None], instruction,
                                           **request_extra(args.policy, k, episode))
            if len(chunk) < args.replan:
                raise RuntimeError("the server returned %d actions, --replan is %d" % (len(chunk), args.replan))
            targets = chunk_targets(chunk[:args.replan])
            log["policy_k"].append(k)
            log["policy_state"].append(state)
            if args.replan == args.check_every or k % args.check_every in (0, args.check_every - 1):
                log["policy_img_k"].append(k)  # dp: the 2 frames of each denoising call only (20 Hz would be ~0.6 GB)
                log["policy_env"].append(images["env"])
                log["policy_wrist"].append(images["wrist"])
            log["chunk"].append(chunk[:args.replan])
            log["infer_s"].append(infer_s)
            log["image_age_s"].append([time.monotonic() - times["env"], time.monotonic() - times["wrist"]])
            for name in ("env_boxes", "wrist_boxes"):
                if name in reply:
                    log[name].append(reply[name][0])
            if k % args.check_every == 0:  # the first target of a new chunk (dp: every 15th step, when it denoised)
                jump = float(np.linalg.norm(targets[0][0] - s.tcp_p))
                if args.replan > 1 or k % (8 * args.check_every) == 0:
                    print("step %4d  infer %4.0f ms  first target %5.1f mm away  gripper %s" %
                          (k, infer_s * 1000, jump * 1000, "".join("c" if g < 0 else "o" for g in targets[2])),
                          flush=True)
                if jump > args.max_jump:
                    return "first target %.0f mm from the TCP (> --max-jump)" % (jump * 1000), None
            now = time.monotonic()
            if now - t_next > POLICY_DT / 2:  # inference made the step late: the schedule restarts here (a few ms of
                t_next = now                  # request overhead are made up by the next sleeps instead)
        p, R, g = targets[0][j], targets[1][j], targets[2][j]
        if not args.dry_run:
            robot.move(p, R)
            robot.gripper.command(g)
        log["t"].append(time.monotonic())
        log["phase"].append(s.phase)
        log["q"].append(s.q)
        log["tcp_p"].append(s.tcp_p)
        log["tcp_R"].append(s.tcp_R)
        log["closure"].append(s.gripper.closure)
        log["gripper_pos"].append(s.gripper.pos)
        log["target_p"].append(p)
        log["target_R"].append(R)
        log["gripper_cmd"].append(g)
        if k % args.video_every == 0:
            images, _ = cams.read()
            log["video"].append(np.concatenate([images["env"], images["wrist"]], 1))
        t_next += POLICY_DT
        late = time.monotonic() - t_next
        if late > 0:
            log["late_steps"].append(k)
        else:
            time.sleep(-late)
    return "max steps", None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, choices=sorted(SPECS))
    ap.add_argument("--task", required=True, choices=list(MEDIUM_TASKS))
    ap.add_argument("--instruction", help="default: the training instruction of --task")
    ap.add_argument("--authkey", default="clab-kuka")
    ap.add_argument("--replan", type=int, help="steps per policy call (default: the policy's eval setting)")
    ap.add_argument("--max-seconds", type=float, help="episode length limit (default: none, the operator ends it with s/f/q/h)")
    ap.add_argument("--episodes", type=int, help="stop after this many success + failure episodes (default: until q)")
    ap.add_argument("--home-tol-deg", type=float, default=2.0, help="largest joint offset from home at a start")
    ap.add_argument("--max-jump", type=float, help="end the episode if a chunk starts this far [m] (default %.2f, "
                    "mug_hang %.2f)" % (MAX_JUMP_DEFAULT, MAX_JUMP["mug_hang"]))
    ap.add_argument("--gripper-speed", type=int, default=128, help="0..255 (128: full stroke in ~1 s, as the sim)")
    ap.add_argument("--gripper-force", type=int, default=64, help="0..255")
    ap.add_argument("--video-every", type=int, default=2, help="keep the images of every n-th step")
    ap.add_argument("--dry-run", action="store_true", help="policy runs on live images and state; no targets sent")
    ap.add_argument("--no-cameras", action="store_true", help="black images (tests with --fake-robot only)")
    ap.add_argument("--frames", type=Path, help="replay this npz's images instead of the cameras (tests only)")
    ap.add_argument("--view", choices=["window", "web", "none"], default="window")
    ap.add_argument("--view-port", type=int, default=8091)
    ap.add_argument("--out", type=Path, default=paths.out_dir("deploy"))
    ap.add_argument("--record", action="store_true", help="save each episode's video (env left, wrist right) in "
                    "--record-dir/<policy>/<task>/success or failure")
    ap.add_argument("--record-dir", type=Path, default=RECORD_DIR, help="must exist (default $KUKA_RECORD_ROOT)")
    ap.add_argument("--record-fps", type=int, default=20)
    ap.add_argument("--home", action="store_true", help="first fri_move to the sim's home joints (Start held)")
    ap.add_argument("--no-services", action="store_true", help="start nothing: fri_imp and the server run elsewhere")
    ap.add_argument("--fake-robot", action="store_true", help="fake_kuka instead of fri_imp (tests; never next to "
                    "the real fri_imp), the real policy server")
    ap.add_argument("--reconnect", action="store_true", help="a lost FRI session (cabinet safety stop, program "
                    "stopped) does not end the run: the episode ends (verdict as usual), fri_imp is started again once "
                    "the old one has ended, the operator restarts DrakeFRITorqueDriver + Start, then the usual checks")
    ap.add_argument("--gentle-home", action="store_true", help="go home along S-curves from the setpoint at about half "
                    "the speed and a fifth of the acceleration (a lift from low starts slower still)")
    args = ap.parse_args()
    spec = SPECS[args.policy]
    args.replan = args.replan or spec.replan
    args.check_every = spec.check_every if args.replan == spec.replan else args.replan
    if not 1 <= args.replan <= {"pi05": CHUNK, "pi05_source": CHUNK, "pi05_target_scratch": CHUNK, "pi05_source_scratch": CHUNK, "dp": 1, "dp_source": 1, "ssitr": 16, "ssitr_target": 16, "ssitr_source": 16,
                         "gr00t_target": 16, "gr00t_source": 16, "gr00t_target_scratch": 16, "gr00t_source_scratch": 16, "ssitr_source_tt3": 16, "dp_greenaug_source": 1}[args.policy]:
        raise SystemExit("--replan %d does not fit the %s server" % (args.replan, args.policy))
    if args.replan != spec.replan:
        print("NOTE: --replan %d differs from the sim eval's %d" % (args.replan, spec.replan))
    stay_off_fri_core()
    if args.record and not args.dry_run:
        if not args.record_dir.is_dir():
            raise SystemExit("--record-dir %s does not exist (is the CLEARLAB disk mounted?)" % args.record_dir)
        (args.record_dir / args.policy).mkdir(exist_ok=True)
        video_dir = open_record_dir(args.record_dir / args.policy, args.task)
    else:
        video_dir = None
    if args.max_jump is None:
        args.max_jump = MAX_JUMP.get(args.task, MAX_JUMP_DEFAULT)
    instruction = args.instruction or INSTRUCTIONS[args.task]
    out = args.out / ("%s_%s_%s%s" % (args.policy, args.task, time.strftime("%Y%m%d_%H%M%S"),
                                      "_dry" if args.dry_run else ""))
    out.mkdir(parents=True)
    summary = {"policy": args.policy, "describe": spec.describe, "task": args.task, "instruction": instruction,
               "args": {k: str(v) for k, v in vars(args).items()}, "episodes": []}
    print("policy %s (%s)\ntask %r, replan %d, %s per episode, max jump %.2f m, out %s"
          % (args.policy, spec.describe, instruction, args.replan,
             "%.0f s" % args.max_seconds if args.max_seconds else "no time limit", args.max_jump, out))
    if args.record:
        video_dir = video_dir or out
        print("videos: %s" % (video_dir if args.dry_run else video_dir / "{success,failure}"), flush=True)
    services = None
    if not args.no_services:
        services = PolicyServices(args.out / "services", spec, fake_robot=args.fake_robot)
    robot = cams = policy = runner = video = None
    view = types.SimpleNamespace(status="")
    keys = Keys()
    keys.start()
    if not keys.tty:
        print("stdin is not a terminal: no keys, so no episode starts")
    try:
        if services is not None:
            services.start_policy()
            if not services.activate_gripper(keys.ask) or (args.home and not services.move_home(keys.ask)):
                return
            services.start_fri()
        robot = Kuka(gripper_speed=args.gripper_speed, gripper_force=args.gripper_force)
        if args.frames is not None:
            cams = FrameCameras(args.frames)
        elif args.no_cameras:
            cams = black_cameras()
        else:
            from kuka_infra.cameras.stream import Cameras
            cams = Cameras()
            if args.view != "none":
                from kuka_infra.deploy.placement_view import open_view
                runner = open_view(cams, args.task, args.view, args.view_port)
                runner.on_key = keys.push
                view = runner.view
        if args.record:
            cams.read_raw()
        if services is not None:
            services.wait_policy(timeout=900.0)
        policy = PolicyClient(spec.port_file, args.authkey)
        images, _ = cams.read()
        s = wait_for_state(robot, services)
        t = time.monotonic()
        for k in range(args.replan if args.policy in DP_POLICIES else 1):  # dp: one queue's worth, so it also denoised
            policy(images["env"][None], images["wrist"][None], policy_state(s)[None], instruction,
                   **request_extra(args.policy, k, -1))
        print("policy warm-up %.2f s" % (time.monotonic() - t))
        index = 0
        tally = {outcome: 0 for outcome in OUTCOMES.values()}
        while args.episodes is None or tally["success"] + tally["failure"] < args.episodes:
            view.status = "准备第 %d 段" % (index + 1)
            if args.reconnect:
                if prepare_reconnect(robot, args, keys, services) is None:
                    break
            else:
                if services is not None:
                    services.check()
                if prepare(robot, args, keys) is None:
                    break
            view.status = "第 %d 段：按范围摆放，按 Enter 开始（h 回 home，q 退出）" % (index + 1)
            answer = keys.ask("episode %d: set the scene, Enter starts (h home, q quits)" % (index + 1), "\nqh")
            while answer == "h":
                reset_arm(robot, args)
                answer = keys.ask("episode %d: set the scene, Enter starts (h home, q quits)" % (index + 1), "\nqh")
            if answer == "q":
                break
            log = {key: [] for key in ("t", "phase", "q", "tcp_p", "tcp_R", "closure", "gripper_pos", "target_p",
                                       "target_R", "gripper_cmd", "video", "policy_k", "policy_state", "policy_env",
                                       "policy_wrist", "policy_img_k", "chunk", "infer_s", "image_age_s", "late_steps", "env_boxes",
                                       "wrist_boxes")}
            t0 = time.time()
            if args.record:
                video = EpisodeVideo(cams.read_raw, video_dir, args.task, args.record_fps, t0)
                video.start()
            keys.flush()
            view.status = "第 %d 段运行中：s 成功，f 失败，q 丢弃，h 停下回 home" % (index + 1)
            print("running: s success, f failure, q discard, h stop and go home; Ctrl+C stops and holds", flush=True)
            try:
                reason, key = run_episode(robot, cams, policy, instruction, args, log, keys, index)
            except KeyboardInterrupt:
                reason, key = "operator stop (Ctrl+C)", None
            except RobotUnavailable as exc:
                if not args.reconnect:
                    raise
                reason, key = "FRI session lost (%s)" % exc, None
            if not args.dry_run:
                try:
                    robot.hold()
                except Exception as exc:
                    print("hold failed: %s" % exc)
            if video is not None:
                video.finish()
            print("episode %d ended: %s after %d steps (%d late)" % (index + 1, reason, len(log["t"]),
                                                                    len(log["late_steps"])))
            if key == "h":  # home first, the verdict after
                reset_arm(robot, args)
                key = None
            while key is None or key == "h":
                if key == "h":
                    reset_arm(robot, args)
                view.status = "第 %d 段结束：%s；按 s 成功，f 失败，q 丢弃，h 回 home" % (index + 1, reason)
                key = keys.wait("sfqh", "%s: s success, f failure, q discard, h home" % reason)
                if key is None:
                    break
            if key is None:
                break
            outcome = OUTCOMES[key]
            tally[outcome] += 1
            infer = np.array(log["infer_s"]) if log["infer_s"] else None
            record = {"episode": index, "start": time.strftime("%F %T", time.localtime(t0)), "end_reason": reason,
                      "outcome": outcome, "steps": len(log["t"]), "seconds": len(log["t"]) * POLICY_DT,
                      "success": {"s": True, "f": False}.get(key), "late_steps": len(log["late_steps"]),
                      "mean_infer_ms": None if infer is None else 1000 * float(infer.mean()),
                      "max_infer_ms": None if infer is None else 1000 * float(infer.max()),
                      "video_every": args.video_every, "policy": args.policy}
            if video is not None:
                if key == "q":
                    video.discard()
                else:
                    path = video.file(None if args.dry_run else outcome)
                    record["video"] = None if path is None else str(path)
                video = None
            judged = tally["success"] + tally["failure"]
            print("%s. So far: %d success, %d failure%s, %d discarded"
                  % (outcome, tally["success"], tally["failure"],
                     " (%.0f%%)" % (100.0 * tally["success"] / judged) if judged else "", tally["discarded"]), flush=True)
            if key != "q":
                save_episode(out, index, log, record)
            summary["episodes"].append(record)
            (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            view.status = "第 %d 段：%s，张开夹爪并回 home" % (index + 1, outcome)
            reset_arm(robot, args)
            index += 1
    except KeyboardInterrupt:
        print("stopped (Ctrl+C)", flush=True)
    finally:
        if video is not None:
            video.file(suffix="_unjudged")
        judged = [e["success"] for e in summary["episodes"] if e["success"] is not None]
        if judged:
            print("success %d/%d judged episodes" % (sum(judged), len(judged)))
        print("logs: %s" % out)
        if policy is not None:
            policy.close()
        if robot is not None:
            robot.close()
        if services is not None:
            services.close(keys.ask)
        if runner is not None:
            runner.close()
        if cams is not None:
            cams.close()


if __name__ == "__main__":
    sys.exit(main())
