# Cabinet applications

The two Sunrise applications the FRI clients talk to. Both come from
[RobotLocomotion/drake-iiwa-driver](https://github.com/RobotLocomotion/drake-iiwa-driver)
(`kuka-driver/DrakeFRI*Driver.java`, BSD 3-Clause) and are installed on the cabinet with Sunrise Workbench
(FRI 1.16 option package). The copy on the cabinet cannot be read back without Workbench; these files are the
source it was built from.

| Application | Control mode | FRI overlay | Used by |
|---|---|---|---|
| `DrakeFRITorqueDriver` | `JointImpedanceControlMode`, K = 1000, 1000, 1000, 500, 500, 500, 500 Nm/rad, damping 1.0 | joint, TORQUE | `fri_imp`, `fri_move`, `fri_teach`, `fri_friction`, `fri_delay`, `hand_eye_record --teach / --tour` |
| `DrakeFRIPositionDriver` | `PositionControlMode` | joint, POSITION | `fri_excite`; `fri_move` works on either |

Both run a `PositionHold` with the overlay, send period 5 ms, client `192.170.10.200:30200` (the robot PC's address
on the KONI interface, cabinet side `192.170.10.2`). The joint stiffness in `DrakeFRITorqueDriver` must match
`impedance.spring_k` in `kuka_infra/fri/config.py`.

Operating them (T1, enabling switch, Start) is described in [docs/operation.md](../docs/operation.md).

Monitoring-only tools (`fri_monitor`, `pose_snapshot`, `fri_payload_capture`, `hand_eye_record` without motion) work with
either application running.
