# kuka_infra

Real-robot infrastructure of the CLab KUKA cell: a KUKA LBR iiwa 7 R800 with a Robotiq 2F-85 gripper, a RealSense
D405 wrist camera and a RealSense D455 environment camera. It holds the FRI joint-impedance controller and its
workspace guard, the gripper driver, the cameras, calibration, system identification, policy deployment, and the
data records they use (calibration, dynamics, camera settings). 中文入口：[README_zh.md](README_zh.md).

```
policy client (deploy_policy) --UDP 30210 targets--> fri_imp (200 Hz FRI client) --FRI 30200--> cabinet
              <--UDP 30211 state (KST1)-------------      DrakeFRITorqueDriver (joint impedance + torque overlay)
cameras (D455 env, D405 wrist) -> rectify -> 320x180      gripper: Robotiq 2F-85 over Modbus RTU (owned by fri_imp)
policy servers (pi05, dp, ssitr, gr00t, ...) <- npz over multiprocessing.connection
```

## Layout

| Path | Contents |
|---|---|
| `kuka_infra/fri/` | `fri_imp` controller (impedance.py, impedance_core.py, setpoint.py, config.py), workspace guard, UDP target/state protocols, `fri_move`, `fri_teach`, `fri_monitor`, real-time helpers |
| `kuka_infra/model/` | rigid-body dynamics of the arm and the tool payload model |
| `kuka_infra/gripper/` | Robotiq 2F-85 Modbus RTU driver (`robotiq_2f`), gripper sweep logger |
| `kuka_infra/cameras/` | RealSense streams with locked exposure and rectification, viewers, capture, alignment check |
| `kuka_infra/calibration/` | hand-eye record / poses / solve, ChArUco board, guard check points, board clip |
| `kuka_infra/identification/` | payload capture, excitation trajectories, dynamics, friction, delay and armature fits |
| `kuka_infra/deploy/` | `deploy_policy` client, the robot client (`Kuka`), services, policy table, recorder, placement view |
| `kuka_infra/testing/` | fake pyfri, mock robot plants, `fake_kuka`, `fake_policy_server` |
| `kuka_infra/data/` | authoritative records: URDF and meshes, calibration, dynamics, camera settings, placement layouts ([data/README.md](kuka_infra/data/README.md)) |
| `java/` | the two Sunrise cabinet applications ([java/README.md](java/README.md)) |
| `config/` | udev rules, `env.sh.example` |
| `docs/` | setup, operation, safety, controller and protocols, cameras and calibration, identification |
| `tests/` | offline tests (no robot, gripper, camera or GPU) |

## Install

Two Python 3.8 environments on the robot PC, each with its pinned packages; install without dependencies so nothing
is upgraded ([docs/setup.md](docs/setup.md)):

```bash
# FRI environment (pyfri 1.2.1 built for FRI 1.16, numpy 1.24, scipy): controller, motion, identification runs
$KUKA_FRI_ENV/bin/pip install --no-deps -e .
# client environment (numpy 1.17.4, OpenCV 4.2, pyrealsense2 2.55.1, pyserial): deployment, cameras, gripper CLI
$KUKA_ROOT/envs/client/bin/pip install --no-deps -e .
```

Offline work (fits, hand-eye solve, tests) uses any Python >= 3.8: `pip install -e ".[dev,identification,calibration]"`.

## Commands

| Command | Environment | Does |
|---|---|---|
| `fri_imp [--gripper]` | FRI | the controller: TCP targets via the cabinet's joint impedance ([docs/controller.md](docs/controller.md)) |
| `fri_move NAME` / `fri_teach` / `fri_monitor` | FRI | checked joint moves, hand guiding, read-only state |
| `deploy_policy --policy P --task T` | client | run a policy on the cell from one terminal ([docs/operation.md](docs/operation.md)) |
| `kuka_services`, `policy_services` | client | status / start / stop of fri_imp and the policy servers |
| `robotiq_2f status` | client | gripper status (other actions move the fingers) |
| `rs_view`, `rs_lock`, `rs_snapshot`, `rs_capture`, `rs_align`, `placement_view` | client | cameras ([docs/cameras_calibration.md](docs/cameras_calibration.md)) |
| `hand_eye_record`, `pose_snapshot` | FRI | calibration data on the robot |
| `fri_payload_capture`, `fri_excite`, `fri_friction`, `fri_delay`, `gripper_sweep` | FRI / client | identification runs ([docs/identification.md](docs/identification.md)) |
| `fake_kuka`, `fake_policy_server` | any | stand-ins for tests without the robot |

Offline tools run as modules, e.g. `python -m kuka_infra.calibration.solve DATASET`,
`python -m kuka_infra.identification.dynamics_fit identify ...`.

Paths come from environment variables (`kuka_infra/paths.py`, `config/env.sh.example`): `KUKA_ROOT` (policy code and
weights), `KUKA_FRI_ENV`, `KUKA_GPU`, `KUKA_RECORD_ROOT`, `KUKA_OUT` (logs; default `outputs/` in the checkout).

## Safety

Every command that moves the arm or the fingers says so and needs the cabinet application running with the operator
holding Start (T1) or the emergency stop in hand (AUT). Read [docs/safety.md](docs/safety.md) before running anything
on the robot.

## Tests

```bash
OPENBLAS_NUM_THREADS=1 python -m pytest -q
```

Offline only: fake pyfri, mock plants, MuJoCo as an independent reference (skipped without `mujoco`), fake services
in a pseudo-terminal (skipped next to a running `fri_imp`). The offline fit tests need Python >= 3.10.
