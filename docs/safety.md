# Safety

The cabinet's own safety (emergency stop, enabling switch, T1 speed limit, Sunrise safety configuration) always comes
first. kuka_infra adds a workspace guard and freeze rules in the FRI client; they reduce damage, they do not replace
the emergency stop.

## Operator rules

- **T1** (manual reduced speed): the arm moves only while the enabling switch and Start are held; releasing Start
  holds the arm and keeps the session. Two people: one holds enabling + Start, one holds the emergency stop.
- **AUT**: one press of Start runs the application. Everyone stays out of reach (> 1.2 m), emergency stop in hand.
- Pressing Start again after a pause drives the arm back to the application's start pose (about 0.1 m/s) **without**
  the guard. After the arm was moved, stop and restart the application instead, or make sure that path is clear.
- Never press the hand-guiding button on the media flange.
- Stop the smartPAD application before stopping `fri_imp` (the deployment client asks for it).
- Every command that moves the arm or the fingers says so; announce motion to everyone in the cell before running one.
  Read-only commands: `fri_monitor`, `pose_snapshot`, `robotiq_2f status`, `policy_services status`, `rs_lock`.

## Workspace guard (`kuka_infra/fri/guard.py`)

Checked every 5 ms in `fri_imp` (and `fri_teach`, `fri_move`, identification runs) on check points of the tool, the
fingers, the camera, the flange and links 2-7 (`data/dynamics/guard_points.npz`, built from the collision meshes by
`calibration/guard_points.py`). Frame: `iiwa_link_0`, TCP = closed fingertip pad centre, 0.155 m along the flange z.

| Limit | Value |
|---|---|
| TCP x | >= 0.400 m (the closest the TCP gets pointing down at the table) |
| TCP y | -0.611 .. 0.611 m |
| TCP reach | horizontal radius r <= 0.760 m (the D455 stands at x 0.853 m) |
| Body floor | tool body, camera, flange and links 2-7: z >= 0 (10 mm above the table top) |
| Finger floor | fingertips and TCP: z >= -0.010 m (the table top), then a 15 mm wall band |
| x/y wall band | 30 mm outside the box and the arc (k 1500 N/m, d 40 N s/m, at most 60 N) |
| Joint limits | Q_LIMIT 170, 120, 170, 120, 170, 120, 175 deg; commands stay 5 deg inside, freeze within 2 deg |

Inside the limits the guard adds nothing. In a band it pushes back with a virtual wall; beyond a limit, or when the
current speed could not stop in time, it freezes.

## Freeze (`fri_imp`)

Latched on: a guard freeze, a joint faster than 45, 45, 45, 60, 60, 75, 75 deg/s, the TCP faster than 0.24 m/s (Sunrise
stops at 0.25 m/s in T1), a joint within 2 deg of its limit, contact (spring torque at its cap for 0.5 s), an
infeasible stop, a non-finite value, and optionally |external torque - tool| above `ext_freeze_nm`. The last sent
spring set point ramps to the measured joints at the trigger (bounded speed and acceleration): the arm stays on the
cabinet's joint springs, it does not lock rigidly. Let go of the arm. A target with the RESET flag (the deployment
client asks `Enter: send RESET` before the next episode) waits for a quiet arm, holds, and starts a new handover.

At activation, an arm outside a boundary (or within 5 mm of one) first retreats inside at bounded speed.

## Rate limits

The setpoint follows targets at 0.10 m/s, 0.5 rad/s, 0.5 m/s^2, 2.5 rad/s^2; a target older than 0.25 s stops it.
The IK trajectory is limited to 25-40 deg/s per joint. The overlay torque is capped at a quarter of the datasheet
torque. `deploy_policy --max-jump` (0.20 m, mug_hang 0.60 m) ends an episode whose new chunk starts too far from the
TCP.

## Gripper and cameras

`robotiq_2f activate|open|close|move` moves the fingers and asks for confirmation; activation closes and opens the
fingers fully once. Keep hands out of the gripper. The cameras only stream; `calibration/camera_process.py` refuses
to open any model other than the cell's.
