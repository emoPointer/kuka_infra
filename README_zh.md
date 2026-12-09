# kuka_infra（中文入口）

CLab KUKA 真机单元的基础代码：KUKA LBR iiwa 7 R800、Robotiq 2F-85 夹爪、腕部 RealSense D405、环境 RealSense D455。
同一个包负责控制手臂、夹爪和相机，做标定和系统辨识，并把训练好的策略部署到真机上。详细文档是英文的，见下面的表。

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

**策略怎样驱动手臂：** `deploy_policy` 以 20 Hz 步进。每隔几步（按策略 1 到 25 步）把两路去畸变后的相机画面和机器人状态
发给策略服务器，拿回一段绝对 TCP 位姿和夹爪指令（① ②）；每一步把下一个目标通过 UDP 发给 `fri_imp`（③）。
`fri_imp` 是唯一给手臂下指令的进程，每 5 ms 运行一次：设定点以限定的速度追最新目标，在工作空间保护内解逆运动学，
把关节弹簧的设定位置和工具重力补偿力矩发给控制柜（④），由控制柜的关节阻抗完成伺服。一旦有不安全的情况，
`fri_imp` 就让手臂冻结在这根弹簧上。

## 快速开始

```bash
uv sync                                   # Python 3.11 和测试需要的全部依赖（dev 组）
uv run pytest                             # 离线测试：不连机器人、夹爪、相机、GPU
uv sync --extra robot --extra fri         # 在机器人电脑上（pyfri 另行编译，见 docs/setup.md）
uv run policy_services status             # 只读：策略服务器、fri_imp、显存
uv run deploy_policy --policy pi05 --task square --dry-run
```

运行中的按键：`s` 成功，`f` 失败，`q` 丢弃，`h` 立即回 home，`Ctrl+C` 先保持再问；等待时 `Enter` 开始下一段，`q` 退出。

**安全：** 会动手臂或手指的命令都会先说明。运行前读 [docs/safety.md](docs/safety.md)：T1 下一人按住使能和 Start、
一人守急停；AUT 下所有人离开手臂可达范围并手持急停。暂停后再按 Start，控制柜会先把手臂开回程序起点，这一段不经过我们的保护层。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/architecture.md](docs/architecture.md) | 仓库结构、各模块、命令、数据记录 |
| [docs/setup.md](docs/setup.md) | 机器人电脑、网络、udev、uv 环境、pyfri、迁移步骤 |
| [docs/operation.md](docs/operation.md) | 在真机上跑策略：提示、按键、录像、服务启停 |
| [docs/safety.md](docs/safety.md) | 操作规则、工作空间边界、冻结条件 |
| [docs/controller.md](docs/controller.md) | `fri_imp` 和其他 FRI 客户端、UDP 和策略服务器协议 |
| [docs/cameras_calibration.md](docs/cameras_calibration.md) | 相机参数、去畸变、手眼标定 |
| [docs/identification.md](docs/identification.md) | 负载、动力学、摩擦、延迟、转子惯量辨识 |
| [java/README.md](java/README.md) | 控制柜上的 Sunrise 程序 |
| [kuka_infra/data/README.md](kuka_infra/data/README.md) | 数据记录的来源，以及 CLab 里的副本 |

## 许可

BSD-3-Clause，见 [LICENSE](LICENSE)。`java/` 下的 Sunrise 程序来自
[RobotLocomotion/drake-iiwa-driver](https://github.com/RobotLocomotion/drake-iiwa-driver)，保留其 BSD-3-Clause 许可，见
[java/LICENSE](java/LICENSE)。

## 引用

如果用到 kuka_infra，请按 [CITATION.cff](CITATION.cff) 引用，BibTeX 见 [README.md](README.md#citation)。

