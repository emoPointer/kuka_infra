# Architecture

The system diagram and the control loop are in the [README](../README.md). This page maps the repository.

## Processes on the robot PC

| Process | Rate | Owns | Talks to |
|---|---|---|---|
| `fri_imp` (`fri/impedance.py`) | 200 Hz (FRI, 5 ms) | the arm, the gripper (`GripperProcess`) | cabinet over FRI (UDP 30200); targets in on UDP 30210, state out on UDP 30211 |
| `deploy_policy` (`deploy/run.py`) | 20 Hz steps | the cameras, the episode, the terminal | policy server (npz over `multiprocessing.connection`), `fri_imp` (UDP) |
| policy server | one call per 1-25 steps | the GPU model | `deploy_policy`; started and stopped by `deploy/services.py` / `policies.py` |

`fri_imp` is the only process that commands the arm; everything else sends it targets. The services
(`kuka_services`, `policy_services`) start `fri_imp` and the policy servers in their own sessions with log files, so
Ctrl+C in the operator's terminal and a stalled terminal never reach the 5 ms loop.

## Packages

| Path | Module | Job |
|---|---|---|
| `kuka_infra/fri/` | `impedance.py` | `fri_imp`: phases, freeze, logging, UDP I/O around the controller |
| | `impedance_core.py` | IK trajectory and spring set point per cycle (no I/O) |
| | `setpoint.py` | pose math and the rate-limited TCP setpoint |
| | `config.py` | controller configuration and its validation |
| | `guard.py`, `guard_fast.py` | workspace guard: kinematics, check points, walls, freeze, retreat |
| | `targets.py`, `state.py` | UDP target (OSC1) and state (KST1) protocols |
| | `move.py`, `teach.py`, `monitor.py`, `steps.py` | `fri_move`, `fri_teach`, `fri_monitor`, a scripted target schedule |
| | `rt.py`, `log.py` | CPU pinning and core warming; per-cycle logs |
| `kuka_infra/model/` | `dynamics.py`, `payload.py` | rigid-body model of arm and tool; tool payload fit |
| `kuka_infra/gripper/` | `robotiq_2f.py`, `sweep.py` | Robotiq 2F-85 Modbus RTU driver and CLI; finger sweep logger |
| `kuka_infra/cameras/` | `stream.py` | the two policy cameras: locked settings, rectification, 320x180 |
| | `view.py`, `lock.py`, `snapshot.py`, `record.py`, `align.py` | `rs_view`, `rs_lock`, `rs_snapshot`, `rs_capture`, `rs_align` |
| `kuka_infra/calibration/` | `record.py`, `camera_process.py`, `poses.py`, `solve.py`, `hand_eye.py` | hand-eye recording on the robot, tour poses, offline solve, shared math |
| | `charuco.py`, `board_clip.py`, `guard_points.py`, `pose_snapshot.py` | board, board clip, guard check points, joint snapshots |
| `kuka_infra/identification/` | `payload_capture.py`, `excite.py`, `friction.py`, `delay.py` | runs on the robot (`fri_payload_capture`, `fri_excite`, `fri_friction`, `fri_delay`) |
| | `excitation.py`, `dynamics_fit.py`, `delay_fit.py`, `delay_fit_free.py`, `armature_fit.py` | trajectory design and offline fits |
| `kuka_infra/deploy/` | `run.py`, `session.py` | `deploy_policy` and its episode machinery |
| | `robot.py` | `Kuka` / `Gripper` client of `fri_imp` (targets, state, homing) |
| | `services.py`, `policies.py` | `kuka_services`, `policy_services`; the policy table |
| | `recorder.py`, `placement_view.py`, `placement_overlay.py` | episode videos; task regions over the live D455 |
| `kuka_infra/testing/` | `fake_pyfri.py`, `mock_robot.py`, `fake_kuka.py`, `fake_policy_server.py` | stand-ins for tests and dry runs without hardware |
| `kuka_infra/data/` | | records: URDF and meshes, calibration, dynamics, camera settings, placement layouts ([README](../kuka_infra/data/README.md)) |
| `kuka_infra/paths.py` | | where data is found and outputs go (`KUKA_*` variables) |
| `java/` | | the Sunrise cabinet applications ([README](../java/README.md)) |
| `config/` | | udev rules, `env.sh.example` |
| `tests/` | | offline tests, `deploy_harness.py` (deploy_policy on fakes), `mujoco_reference.py` |

## Commands

| Command | Moves | Does |
|---|---|---|
| `fri_imp [--gripper]` | arm, fingers | the controller ([controller.md](controller.md)) |
| `fri_move NAME`, `fri_teach` | arm | checked joint moves; hand guiding |
| `fri_monitor`, `pose_snapshot` | no | read-only joints, TCP, guard margins |
| `deploy_policy --policy P --task T` | arm, fingers | run a policy ([operation.md](operation.md)) |
| `kuka_services`, `policy_services` | no | status / start / stop of `fri_imp` and the policy servers |
| `robotiq_2f status` / `activate|open|close|move` | fingers (not `status`) | gripper CLI |
| `rs_view`, `rs_lock`, `rs_snapshot`, `rs_capture`, `rs_align`, `placement_view` | no | cameras ([cameras_calibration.md](cameras_calibration.md)) |
| `hand_eye_record` | arm with `--tour` / `--teach` | calibration views |
| `fri_payload_capture`, `fri_excite`, `fri_friction`, `fri_delay`, `gripper_sweep` | arm or fingers (not `fri_payload_capture`) | identification runs ([identification.md](identification.md)) |
| `fake_kuka`, `fake_policy_server` | no | stand-ins for tests |

Offline tools run as modules: `uv run python -m kuka_infra.calibration.solve DATASET`,
`uv run python -m kuka_infra.identification.dynamics_fit identify ...`.

## Paths

`kuka_infra/paths.py` reads `KUKA_ROOT` (policy code and weights live in `$KUKA_ROOT/kuka_policies` and
`$KUKA_ROOT/FluxVLA`), `KUKA_FRI_ENV` (the environment whose `bin/` holds `fri_imp`; default the running one),
`KUKA_GPU` (policy servers, default 1), `KUKA_RECORD_ROOT` (episode videos) and `KUKA_OUT` (logs; default
`outputs/` in the checkout). `config/env.sh.example` sets them.
