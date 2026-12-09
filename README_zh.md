# kuka_infra（中文入口）

CLab KUKA 真机单元的基础代码：KUKA LBR iiwa 7 R800、Robotiq 2F-85 夹爪、腕部 RealSense D405、环境 RealSense D455。
包含 FRI 关节阻抗控制器和工作空间保护、夹爪驱动、相机、标定、系统辨识、策略部署，以及它们用到的数据记录
（标定、动力学、相机参数、摆放区域）。详细文档是英文的，见下表。

| 想做什么 | 看哪里 |
|---|---|
| 了解整体结构、命令列表、安装 | [README.md](README.md) |
| 配置机器人电脑（网络、udev、两个 Python 3.8 环境、环境变量） | [docs/setup.md](docs/setup.md)、[config/env.sh.example](config/env.sh.example) |
| 在真机上跑策略（按键、提示、录像、服务启停） | [docs/operation.md](docs/operation.md) |
| 安全规则、工作空间边界、冻结条件 | [docs/safety.md](docs/safety.md) |
| 控制器 `fri_imp` 的原理，UDP 目标/状态协议，策略服务器协议 | [docs/controller.md](docs/controller.md) |
| 相机锁定参数、去畸变、手眼标定 | [docs/cameras_calibration.md](docs/cameras_calibration.md) |
| 负载、动力学、摩擦、延迟辨识 | [docs/identification.md](docs/identification.md) |
| 控制柜上的两个 Sunrise 程序 | [java/README.md](java/README.md) |
| 数据记录的来源，以及 CLab 里有哪些副本 | [kuka_infra/data/README.md](kuka_infra/data/README.md) |

## 最常用的命令

```bash
source $KUKA_ROOT/env.sh                                          # 每个终端先执行
policy_services status                                            # 看策略服务器、fri_imp、显存（只读）
robotiq_2f status                                                 # 夹爪状态（只读，不动手指）
deploy_policy --policy ssitr --task color_sort --dry-run          # 只推理，不发目标
deploy_policy --policy pi05 --task square --record [--home]       # 正式运行并录像
policy_services stop all; kuka_services stop-fri                  # 收工（先停 smartPAD 上的程序）
OPENBLAS_NUM_THREADS=1 python -m pytest -q                        # 离线测试（不连机器人、夹爪、相机、GPU）
```

运行中的按键：`s` 成功，`f` 失败，`q` 丢弃，`h` 立即回 home，`Ctrl+C` 先保持再问；等待时 `Enter` 开始下一段，`q` 退出。

**安全：** 会动手臂或手指的命令都会先说明。运行前读 [docs/safety.md](docs/safety.md)：T1 下一人按住使能和 Start、
一人守急停；AUT 下所有人离开手臂可达范围并手持急停。暂停后再按 Start，控制柜会先把手臂开回程序起点，这一段不经过我们的保护层。
