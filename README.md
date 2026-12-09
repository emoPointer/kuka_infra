# kuka_infra

Real-robot infrastructure of the CLab KUKA cell: a KUKA LBR iiwa 7 R800 with a Robotiq 2F-85 gripper, a RealSense
D405 wrist camera and a RealSense D455 environment camera. One package runs the arm, the gripper and the cameras,
calibrates and identifies the cell, and deploys learned policies on it. 中文入口：[README_zh.md](README_zh.md).

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340, "nodeSpacing": 50, "rankSpacing": 80}}}%%
flowchart TB
    CAMS["📷 RealSense D455 (environment)<br/>📷 RealSense D405 (wrist)"]
    POLICY["<b>Policy server</b> · GPU, own environment<br/>pi0.5 · DP · DSI-Policy · GR00T"]

    subgraph PC["Robot PC · one uv environment"]
        STREAM["<b>cameras/stream.py</b><br/>1280×720 · 30 fps · locked exposure<br/>rectify → 320×180 RGB"]
        DEPLOY["<b>deploy_policy</b><br/>episode loop · operator keys<br/>video recording"]
        IMP["<b>fri_imp</b> · 200 Hz FRI client<br/>target → setpoint → IK → q_cmd<br/>workspace guard · freeze"]
        GRIPDRV["<b>GripperProcess</b><br/>Robotiq Modbus driver"]
    end

    subgraph CELL["KUKA cell"]
        DRV["<b>Sunrise cabinet</b><br/>DrakeFRITorqueDriver<br/>joint spring + gravity compensation"]
        ARM["KUKA LBR iiwa 7 R800"]
        GRIPPER["Robotiq 2F-85"]
    end

    CAMS -- "USB 3" --> STREAM
    STREAM -- "policy frames" --> DEPLOY
    DEPLOY <-- "① frames + state + task ⟶<br/>⟵ ② action chunk<br/>npz · localhost socket" --> POLICY
    DEPLOY <-- "③ TCP target + gripper ⟶<br/>UDP 30210 · 20 Hz<br/>⟵ state · UDP 30211 · 200 Hz" --> IMP
    IMP <-- "④ q_cmd + torque ⟶<br/>⟵ measured joints<br/>FRI · UDP 30200 · 5 ms" --> DRV
    IMP -- "shared memory" --> GRIPDRV
    DRV -- "drives" --> ARM
    GRIPDRV -- "RS-485 Modbus RTU" --> GRIPPER
```

**How a policy drives the arm.** `deploy_policy` steps at 20 Hz. Every few steps (1 to 25, per policy) it sends
the two rectified camera frames and the robot state to the policy server and gets back a chunk of absolute TCP poses
and gripper commands (① ②); each step it streams the next target to `fri_imp` over UDP (③). `fri_imp`, the only
process that commands the arm, runs every 5 ms: it moves a rate-limited setpoint towards the newest target, solves
the inverse kinematics inside the workspace guard and sends the joint-spring set point plus the tool's weight to the
cabinet (④), whose joint impedance does the servoing. On anything unsafe `fri_imp` freezes the arm on that spring.

## Quick start

```bash
uv sync                                   # Python 3.11 + everything the tests need (dev group)
uv run pytest                             # offline tests: no robot, gripper, camera or GPU
uv sync --extra robot --extra fri         # on the robot PC (then pyfri: docs/setup.md)
uv run policy_services status             # read-only check of servers, fri_imp, GPU memory
uv run deploy_policy --policy pi05 --task square --dry-run
```

Read [docs/safety.md](docs/safety.md) before running anything that moves the arm or the fingers.

## Documentation

| Doc | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | repository layout, modules, commands, data records |
| [docs/setup.md](docs/setup.md) | robot PC, network, udev, uv environments, pyfri, migration steps |
| [docs/operation.md](docs/operation.md) | running a policy on the cell: prompts, keys, recordings, services |
| [docs/safety.md](docs/safety.md) | operator rules, workspace guard limits, freeze rules |
| [docs/controller.md](docs/controller.md) | `fri_imp`, the other FRI clients, UDP and policy-server protocols |
| [docs/cameras_calibration.md](docs/cameras_calibration.md) | camera settings, rectification, hand-eye calibration |
| [docs/identification.md](docs/identification.md) | payload, dynamics, friction, delay and rotor-inertia identification |
| [java/README.md](java/README.md) | the Sunrise applications on the cabinet |
| [kuka_infra/data/README.md](kuka_infra/data/README.md) | provenance of the data records and their copies in CLab |

## Licence

BSD-3-Clause, see [LICENSE](LICENSE). The Sunrise applications in `java/` come from
[RobotLocomotion/drake-iiwa-driver](https://github.com/RobotLocomotion/drake-iiwa-driver) and keep their BSD-3-Clause
licence, see [java/LICENSE](java/LICENSE).

## Citation

If you use kuka_infra, please cite it ([CITATION.cff](CITATION.cff)):

```bibtex
@software{kuka_infra2026,
  title  = {kuka\_infra: Real-Robot Infrastructure for the KUKA LBR iiwa 7 R800 + Robotiq 2F-85 Cell},
  author = {{The CLab Authors}},
  year   = {2026},
  url    = {https://github.com/emoPointer/kuka_infra}
}
```

