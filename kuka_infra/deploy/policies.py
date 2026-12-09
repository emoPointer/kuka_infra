#!/usr/bin/env python3
"""The real-robot policies of the KUKA cell and their servers (system python3, standard library).

Each SPECS entry says how to start one policy server exactly as in the simulator evaluation (same script, arguments
and environment variables) and how deploy_policy calls it (steps per call, actions run per call). Weights, code copies
and environments live under $KUKA_ROOT/kuka_policies (each checkpoint folder has a PROVENANCE.md), the pi0.5 servers
under $KUKA_ROOT/FluxVLA.

    pi05                  FluxVLA pi0.5 LoRA, medium v4, step 40000 (bf16)                    25 of 50 actions per call
    pi05_source           pi0.5 full fine-tune, source-only, step 20000 (bf16)               25 of 50
    pi05_target_scratch   pi0.5 from scratch (PaliGemma + random action expert), target-only,  25 of 50, --pad-fix
                          step 80000
    pi05_source_scratch   the same, source-only, step 80000                                  25 of 50, --pad-fix
    dp                    official Diffusion Policy, 500 Gaussian demos/task + aug, single     step mode, 15 of 16
                          frame, epoch 120
    dp_source             official Diffusion Policy, source-only, 2 frames, epoch 139         step mode, 15 of 16
    dp_greenaug_source    Diffusion Policy + GreenAug (training only), source-only, epoch 139 step mode, 15 of 16
    gr00t_target / gr00t_source                 GR00T N1.7-3B target-only / source-only, step 40000   16 of 16
    gr00t_target_scratch / gr00t_source_scratch GR00T N1.7-3B from scratch, strict action padding mask, PyTorch
                                                action head, step 40000                               16 of 16
    ssitr                 DSI-Policy (seg slots), medium, epoch 60; GroundingDINO 2x + SAM2.1-small   16 of 16
    ssitr_target          DSI-Policy target-only, epoch 50                                        16 of 16
    ssitr_source          DSI-Policy video-adapt (TT saw Gaussian videos), source demos, seed 42, epoch 120
    ssitr_source_tt3      DSI-Policy source-only (TT and policy on sim source), seed 42, epoch 80; runs from its own
                          code copy code/SSITR_optB (option B track queries)

"source-only": 500 sim-source demos/task; "target-only": 500 Gaussian-domain demos/task (5 medium tasks).
Every server has its own script file name and port file, so status / stop / the client never confuse two of them
(find_process matches the script's file name). A server runs on GPU $KUKA_GPU in its own session, logs to
$KUKA_OUT/deploy/services/, and stays up after a client, so the next run does not reload the model; it serves any of
the 5 medium tasks (every request carries the instruction). Servers of different policies can stay loaded together.

    policy_services status            what runs (servers, fri_imp, GPU memory)
    policy_services serve dp          load a server now (the client starts it otherwise)
    policy_services stop ssitr        stop one server
    policy_services stop all          stop every server (fri_imp: kuka_services stop-fri)
"""
import argparse
import os
import signal
import subprocess
import time
from pathlib import Path

from kuka_infra import paths

from kuka_infra.deploy.services import (MEDIUM_CKPT, MEDIUM_CONFIG, PORT_FILE, SERVER_SCRIPT, Service, Services, find_process,
                           option, stay_off_fri_core, ROOT, GPU)
from kuka_infra.deploy.services import FLUXVLA, SERVER_PYTHON

K = ROOT / "kuka_policies"  # weights, policy code copies and their environments on the robot PC
MEDIUM_TASKS = ("square", "mug_hang", "color_sort", "cup_stack", "tee_place")


class Spec:
    def __init__(self, name, script, port_file, replan, check_every, need_gb, describe, cmd=None, cwd=None, env=None,
                 ckpt=None):
        self.name, self.script, self.port_file, self.replan = name, script, Path(port_file), replan
        self.check_every, self.need_gb, self.describe = check_every, need_gb, describe
        self.cmd, self.cwd, self.env, self.ckpt = cmd, cwd, env or {}, ckpt


def _specs():
    ssitr_code = K / "code" / "SSITR"
    s = K / "ssitr_segslots_ep60"
    dp_code = K / "code" / "diffusion_policy"
    dp_ckpt = K / "dp_g500_aug_to1_ep120" / "epoch=0120.ckpt"  # single frame, Gaussian-500 + aug
    dp_src_ckpt = K / "dp_src500_ep139" / "epoch=0139.ckpt"
    dp_ga_src_ckpt = K / "dp_greenaug_src500_ep139" / "epoch=0139.ckpt"
    pi05_src_ckpt = FLUXVLA / "work_dirs" / "pi05_kuka_full_ft_source_20261122" / "checkpoints" / "step-020000-epoch-00-loss=0.0106-bf16.safetensors"
    specs = {
        # 25 of each 50-step chunk, as the sim eval
        "pi05": Spec("pi05", SERVER_SCRIPT, PORT_FILE, 25, 25, 7.0, "pi0.5 LoRA medium v4 step 40000 (bf16)",
                     ckpt=K / "pi05" / "step-040000-epoch-002-loss=0.0069-bf16.safetensors"),
        # step mode (client --replan 1): the server keeps its frames and an action queue and denoises when it is empty;
        # the client sends world/step so a new episode starts a fresh history
        "dp": Spec("dp", "official_dp_server.py", "/tmp/kuka_policy_dp.port", 1, 15, 3.0,
                   "official Diffusion Policy, Gaussian-500 + aug, single-frame, epoch 120",
                   cmd=[K / "envs" / "dp" / "bin" / "python", K / "code" / "dp_official" / "official_dp_server.py",
                        "--ckpt", dp_ckpt, "--port-file", "/tmp/kuka_policy_dp.port",
                        "--n-action-steps", "15"],  # 15 of 16 per denoise on the robot (sim eval: 8)
                   cwd=dp_code, env={"PYTHONPATH": str(dp_code), "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "8"},
                   ckpt=dp_ckpt),
        # started like dp, from its own copy of the server script and its own port file
        "dp_source": Spec("dp_source", "official_dp_server_srconly.py", "/tmp/kuka_policy_dp_source.port", 1, 15, 3.0,
                          "official Diffusion Policy, SOURCE-ONLY (500 sim-source demos/task), 2 frames, epoch 139",
                          cmd=[K / "envs" / "dp" / "bin" / "python", K / "code" / "dp_official" / "official_dp_server_srconly.py",
                               "--ckpt", dp_src_ckpt, "--port-file", "/tmp/kuka_policy_dp_source.port",
                               "--n-action-steps", "15"],  # same as dp on the real robot (eval: 8)
                          cwd=dp_code, env={"PYTHONPATH": str(dp_code), "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "8"},
                          ckpt=dp_src_ckpt),
        # GreenAug is a training-time augmentation only: inference is plain DP (same server code), started like dp_source
        "dp_greenaug_source": Spec("dp_greenaug_source", "official_dp_server_greenaug_srconly.py",
                                   "/tmp/kuka_policy_dp_greenaug_source.port", 1, 15, 3.0,
                                   "official Diffusion Policy + GreenAug, SOURCE-ONLY (500 sim-source demos/task), 2 frames, "
                                   "epoch 139, sim eval 50.8 / 9.2 (sim source / sim target)",
                                   cmd=[K / "envs" / "dp" / "bin" / "python",
                                        K / "code" / "dp_official" / "official_dp_server_greenaug_srconly.py",
                                        "--ckpt", dp_ga_src_ckpt, "--port-file", "/tmp/kuka_policy_dp_greenaug_source.port",
                                        "--n-action-steps", "15"],  # same as dp / dp_source on the real robot (eval: 8)
                                   cwd=dp_code, env={"PYTHONPATH": str(dp_code), "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "8"},
                                   ckpt=dp_ga_src_ckpt),
        # same server, flags and client contract as pi05, from its own copy of the server script and its own port file
        "pi05_source": Spec("pi05_source", "kuka_policy_server_srconly.py", "/tmp/kuka_policy_pi05_source.port", 25, 25, 7.5,
                            "pi0.5 full fine-tune SOURCE-ONLY (500 sim-source demos/task), step 20000 (bf16)",
                            cmd=[SERVER_PYTHON, "scripts/kuka_policy_server_srconly.py", "--weights-dtype", "bf16",
                                 "--port-file", "/tmp/kuka_policy_pi05_source.port", "--persist",
                                 "--config", "configs/pi05/pi05_paligemma_kuka_medium_source_full_finetune.py",
                                 "--ckpt", pi05_src_ckpt],
                            cwd=FLUXVLA, ckpt=pi05_src_ckpt),
        # 16 of 16 predicted actions per call; the server detects with GroundingDINO (2x) and segments with SAM2
        "ssitr": Spec("ssitr", "kuka_ssitr_seg_server_deploy.py", "/tmp/kuka_policy_ssitr.port", 16, 16, 6.0,
                      "SSITR seg-slot medium epoch 60 (step 110280), GroundingDINO 2x + SAM2",
                      cmd=[K / "envs" / "ssitr" / "bin" / "python", s / "kuka_ssitr_seg_server_deploy.py",
                           "--run", s, "--ckpt", s / "weights.pt", "--port-file", "/tmp/kuka_policy_ssitr.port",
                           "--detector", K / "aux" / "gdino_ft_full_4gpu_ckpt_010000.pth", "--detector-scale", "2",
                           "--sam2", "small", "--sam2-checkpoint", K / "aux" / "sam2.1_hiera_small_kuka_full10k.pt",
                           "--sam2-single-mask"],
                      cwd=ssitr_code,
                      env={"PYTHONPATH": "%s:%s/Grounded_SAM_2:%s/kuka" % ((ssitr_code,) * 3),
                           "HF_HOME": str(K / "aux" / "hf_cache"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                           "OMP_NUM_THREADS": "8"},
                      ckpt=s / "weights.pt"),
    }
    # further DSI-Policy checkpoints, started exactly like ssitr from their own copy of the deploy script
    def dsi(name, folder, script, describe):
        d, port = K / folder, "/tmp/kuka_policy_%s.port" % name
        return Spec(name, script, port, 16, 16, 6.0, describe,
                    cmd=[K / "envs" / "ssitr" / "bin" / "python", d / script,
                         "--run", d, "--ckpt", d / "weights.pt", "--port-file", port,
                         "--detector", K / "aux" / "gdino_ft_full_4gpu_ckpt_010000.pth", "--detector-scale", "2",
                         "--sam2", "small", "--sam2-checkpoint", K / "aux" / "sam2.1_hiera_small_kuka_full10k.pt",
                         "--sam2-single-mask"],
                    cwd=ssitr_code,
                    env={"PYTHONPATH": "%s:%s/Grounded_SAM_2:%s/kuka" % ((ssitr_code,) * 3),
                         "HF_HOME": str(K / "aux" / "hf_cache"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                         "OMP_NUM_THREADS": "8"},
                    ckpt=d / "weights.pt")
    specs["ssitr_target"] = dsi("ssitr_target", "ssitr_segslots_simtarget_ep50", "kuka_ssitr_seg_server_deploy_simtarget.py",
                                "DSI-Policy SIM-TARGET ONLY (500 Gaussian demos/task), epoch 50 (step 84900), GroundingDINO 2x + SAM2")
    # GR00T N1.7-3B servers as in the sim eval (cwd = the Isaac-GR00T repo, HF offline, bf16, --persist); each
    # checkpoint folder carries its own statistics.json; 16 of the 16 predicted actions run per call
    def gr00t(name, folder, script, describe):
        d, port = K / folder, "/tmp/kuka_policy_%s.port" % name
        return Spec(name, script, port, 16, 16, 9.0, describe,
                    cmd=[K / "envs" / "gr00t" / "bin" / "python", K / "code" / "gr00t_kuka" / script,
                         "--ckpt", d, "--port-file", port, "--persist"],
                    cwd=K / "code" / "gr00t",
                    env={"HF_HOME": str(K / "gr00t_hf"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                         "GROOT_PATCH_MISTRAL": "1", "WANDB_MODE": "disabled", "OMP_NUM_THREADS": "8",
                         "NO_ALBUMENTATIONS_UPDATE": "1"},  # albumentations otherwise asks PyPI for updates at import
                    ckpt=d)
    specs["gr00t_target"] = gr00t("gr00t_target", "gr00t_target_step40000", "kuka_gr00t_server_target.py",
                                  "GR00T N1.7-3B TARGET-ONLY (500 Gaussian demos/task), step 40000, sim eval 53.2 / 81.8 (sim source / sim target)")
    specs["gr00t_source"] = gr00t("gr00t_source", "gr00t_source_step40000", "kuka_gr00t_server_source.py",
                                  "GR00T N1.7-3B SOURCE-ONLY (500 sim-source demos/task), step 40000, sim eval 57.4 / 43.6 (sim source / sim target)")
    # from scratch (no robot pre-training): config and processor carry strict_action_padding_mask; PyTorch action head
    specs["gr00t_target_scratch"] = gr00t("gr00t_target_scratch", "gr00t_target_scratch", "kuka_gr00t_server_target_scratch.py",
                                          "GR00T N1.7-3B FROM SCRATCH (no robot pre-training) TARGET-ONLY (500 Gaussian demos/task), "
                                          "step 40000, sim eval 3.2 / 76.0 (sim source / sim target)")
    specs["gr00t_source_scratch"] = gr00t("gr00t_source_scratch", "gr00t_source_scratch", "kuka_gr00t_server_source_scratch.py",
                                          "GR00T N1.7-3B FROM SCRATCH (no robot pre-training) SOURCE-ONLY (500 sim-source demos/task), "
                                          "step 40000, sim eval 55.0 / 11.2 (sim source / sim target)")
    specs["ssitr_source"] = dsi("ssitr_source", "ssitr_segslots_srconly_s42_ep120", "kuka_ssitr_seg_server_deploy_srconly.py",
                                "DSI-Policy SOURCE-ONLY (500 sim-source demos/task), seed 42, epoch 120 (step 200640), GroundingDINO 2x + SAM2")
    # pi0.5 from scratch: --pad-fix is required. The training loss covers only the 10 real action dims, so the random-init
    # action expert never learned the padded dims 10..31; the fix keeps them on x = t*noise in the Euler loop (otherwise
    # they drift and corrupt the real dims). The checkpoint is stored in bf16 already.
    ts = K / "pi05_target_scratch"
    ts_ckpt = ts / "checkpoints" / "step-080000-epoch-04-loss=0.0073.safetensors"
    specs["pi05_target_scratch"] = Spec(
        "pi05_target_scratch", "kuka_policy_server_target_scratch.py", "/tmp/kuka_policy_pi05_target_scratch.port", 25, 25, 8.0,
        "pi0.5 FROM SCRATCH (no robot pre-training) TARGET-ONLY (500 Gaussian demos/task), step 80000 (bf16, --pad-fix), "
        "sim eval 7.6 / 56.6 (sim source / sim target)",
        cmd=[SERVER_PYTHON, "scripts/kuka_policy_server_target_scratch.py", "--weights-dtype", "bf16",
             "--port-file", "/tmp/kuka_policy_pi05_target_scratch.port", "--persist", "--pad-fix",
             "--config", ts / "pi05_paligemma_kuka_medium_target_scratch80k.py", "--ckpt", ts_ckpt],
        cwd=FLUXVLA, ckpt=ts_ckpt)
    # the source-only twin of pi05_target_scratch (same server code and flags, --pad-fix required)
    ss = K / "pi05_source_scratch"
    ss_ckpt = ss / "checkpoints" / "step-080000-epoch-04-loss=0.0078.safetensors"
    specs["pi05_source_scratch"] = Spec(
        "pi05_source_scratch", "kuka_policy_server_source_scratch.py", "/tmp/kuka_policy_pi05_source_scratch.port", 25, 25, 8.0,
        "pi0.5 FROM SCRATCH (no robot pre-training) SOURCE-ONLY (500 sim-source demos/task), step 80000 (bf16, --pad-fix), "
        "sim eval 46.6 / 29.6 (sim source / sim target)",
        cmd=[SERVER_PYTHON, "scripts/kuka_policy_server_source_scratch.py", "--weights-dtype", "bf16",
             "--port-file", "/tmp/kuka_policy_pi05_source_scratch.port", "--persist", "--pad-fix",
             "--config", ss / "pi05_paligemma_kuka_medium_source_scratch80k.py", "--ckpt", ss_ckpt],
        cwd=FLUXVLA, ckpt=ss_ckpt)
    # option B track queries (TT with 128 queries = 32 in-box points + a fixed 12x8 grid; only the first 32 reach the
    # policy) need the query_fill_grid code of models/ssi_online_policy.py, which only the code copy code/SSITR_optB has
    optb_code = K / "code" / "SSITR_optB"
    st3 = K / "ssitr_segslots_srconly_tt3srconly_ep80"
    st3_port = "/tmp/kuka_policy_ssitr_source_tt3.port"
    specs["ssitr_source_tt3"] = Spec(
        "ssitr_source_tt3", "kuka_ssitr_seg_server_deploy_srconly_tt3.py", st3_port, 16, 16, 6.0,
        "DSI-Policy SOURCE-ONLY (TT and policy on sim source only; TT tt3_srconly_ep300_b128, option B), seed 42, "
        "epoch 80 (step 133760), GroundingDINO 2x + SAM2, sim eval 63.4 / 60.6 (sim source / sim target)",
        cmd=[K / "envs" / "ssitr" / "bin" / "python", st3 / "kuka_ssitr_seg_server_deploy_srconly_tt3.py",
             "--run", st3, "--ckpt", st3 / "weights.pt", "--port-file", st3_port,
             "--detector", K / "aux" / "gdino_ft_full_4gpu_ckpt_010000.pth", "--detector-scale", "2",
             "--sam2", "small", "--sam2-checkpoint", K / "aux" / "sam2.1_hiera_small_kuka_full10k.pt",
             "--sam2-single-mask"],
        cwd=optb_code,
        env={"PYTHONPATH": "%s:%s/Grounded_SAM_2:%s/kuka" % ((optb_code,) * 3),
             "HF_HOME": str(K / "aux" / "hf_cache"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
             "OMP_NUM_THREADS": "8"},
        ckpt=st3 / "weights.pt")
    return specs


SPECS = _specs()


def gpu_free_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", GPU],
                             stdout=subprocess.PIPE, universal_newlines=True, timeout=10).stdout
        return float(out.strip().splitlines()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class PolicyServices(Services):
    """fri_imp (kuka_services.Services) plus the server of one policy. fake_robot: fake_kuka instead of fri_imp, the
    real policy server (tests without the arm); fake: fake_kuka + fake_policy_server (pi05 contract only)."""

    def __init__(self, log_dir, spec, fake=False, fake_robot=False):
        super().__init__(log_dir, spec.port_file, MEDIUM_CONFIG, MEDIUM_CKPT, fake=fake)
        self.spec, self.fake_robot = spec, fake_robot

    def start_policy(self):
        spec = self.spec
        if spec.name == "pi05" or self.fake:
            return Services.start_policy(self)
        found = find_process(spec.script)
        if found is not None:
            pid, argv = found
            same = (option(argv, "--ckpt") and os.path.realpath(option(argv, "--ckpt")) == os.path.realpath(str(spec.ckpt))
                    and option(argv, "--port-file") == str(spec.port_file))
            if not same:
                raise SystemExit("a %s server with another checkpoint or port file runs (pid %d); stop it: "
                                 "policy_services stop %s" % (spec.name, pid, spec.name))
            print("%s server already runs (pid %d): connecting to it" % (spec.name, pid), flush=True)
            return
        free = gpu_free_gb()
        if free is not None and free < spec.need_gb:
            raise SystemExit("only %.1f GB free on GPU %s, the %s server needs ~%.0f GB: stop another server "
                             "(policy_services status / stop)" % (free, GPU, spec.name, spec.need_gb))
        if spec.port_file.exists():
            spec.port_file.unlink()
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=GPU, **spec.env)
        self.server = Service("policy_server_%s" % spec.name, spec.cmd, self.log_dir, cwd=spec.cwd, env=env)
        print("%s server loading in the background (%s), it stays up after this run, log %s"
              % (spec.name, spec.describe, self.server.log_path), flush=True)

    def activate_gripper(self, ask):
        if self.fake_robot:
            return True
        return Services.activate_gripper(self, ask)

    def move_home(self, ask):
        if self.fake_robot:
            return True
        return Services.move_home(self, ask)

    def start_fri(self):
        if not self.fake_robot:
            return Services.start_fri(self)
        if find_process("fri_imp") is not None:
            raise SystemExit("--fake-robot next to a running fri_imp: both bind the same UDP ports")
        self.fake = True
        try:
            Services.start_fri(self)
        finally:
            self.fake = False


def stop(script):
    found = find_process(script)
    if found is None:
        print("%s: not running" % script)
        return
    print("%s: pid %d, stopping" % (script, found[0]))
    os.kill(found[0], signal.SIGINT)
    deadline = time.monotonic() + 30
    while os.path.exists("/proc/%d" % found[0]) and time.monotonic() < deadline:
        time.sleep(0.2)
    if os.path.exists("/proc/%d" % found[0]):
        os.kill(found[0], signal.SIGTERM)
    print("  stopped")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "serve", "stop"])
    ap.add_argument("policy", nargs="?", choices=sorted(SPECS) + ["all"])
    args = ap.parse_args()
    if args.action == "status":
        for name, spec in sorted(SPECS.items()):
            found = find_process(spec.script)
            print("%-12s %-42s %s" % (name, spec.script, "pid %d" % found[0] if found else "not running"))
        for script in ("fri_imp", "fake_kuka"):
            found = find_process(script)
            if found or script == "fri_imp":
                print("%-12s %-42s %s" % ("arm", script, "pid %d" % found[0] if found else "not running"))
        free = gpu_free_gb()
        print("GPU %s free memory: %s" % (GPU, "%.1f GB" % free if free is not None else "unknown"))
        return
    if args.policy is None:
        raise SystemExit("name a policy: %s" % ", ".join(sorted(SPECS) + ["all"]))
    if args.action == "serve":
        if args.policy == "all":
            raise SystemExit("serve one policy at a time")
        stay_off_fri_core()
        PolicyServices(paths.out_dir("deploy") / "services", SPECS[args.policy]).start_policy()
        return
    for name in sorted(SPECS) if args.policy == "all" else [args.policy]:
        stop(SPECS[name].script)


if __name__ == "__main__":
    main()
