# Controller and protocols

## fri_imp

`fri_imp` (`kuka_infra/fri/impedance.py`) is the only process that commands the arm during deployment. It runs as an
FRI client at 200 Hz against `DrakeFRITorqueDriver`: the cabinet holds the arm on a joint spring (K = 1000, 1000,
1000, 500, 500, 500, 500 Nm/rad, damping ratio 1) with its own gravity compensation of the bare links; `fri_imp` sends
the spring's set point `q_cmd` and an overlay torque that carries the tool's weight (`data/dynamics/tool_payload.json`).

Per cycle (`impedance_core.py`, `setpoint.py`): the newest target (UDP) moves a rate-limited TCP setpoint, clamped into
the workspace; an IK trajectory `q_des` is integrated towards the setpoint (damped least squares, null-space posture,
joint speed/acceleration and limit margins; never from measured joints); `q_cmd = q_des + lead * qd_des`, bounded so
the spring torque stays under its contact cap; the identified model (`data/dynamics/iiwa_model.json`) feeds forward
inertia and Coriolis terms. The guard runs every cycle.

Phases inside COMMANDING_ACTIVE: `hold` (until hands are off) -> `retreat` (only if outside) -> `handover` (1 s
minimum-jerk ramp of the setpoint clock) -> `run`; `freeze` is latched (docs/safety.md); `refused` if the cabinet
application is not the torque driver in joint impedance mode.

```bash
fri_imp --gripper                       # deployment: targets and gripper commands from deploy_policy
fri_imp --steps                         # scripted step schedule (fri/steps.py)
fri_imp --replay X_actions.csv          # a sim episode's 20 Hz targets (exported by CLab); fri_move to its q0 first
fri_imp --config overrides.json         # change fri/config.py DEFAULT entries (unknown keys are refused)
```

Logs (`$KUKA_OUT/imp/fri_imp_TIME.csv`, `*_imp.csv`, `*_config.json`) are written when it stops (about a minute per
hour of running). It exits when the session returns to IDLE or `--timeout` seconds after its first packet (default 1 h; the
deployment services start it with 4 h). The client pins itself to CPU 2 and keeps that
core's hyperthread sibling busy (`fri/rt.py`), and runs numpy single-threaded.

## Other FRI clients

| Command | Application | Does |
|---|---|---|
| `fri_move NAME` | either driver | checked joint-space move to a named pose (`clab_home` = the sim's home, `down`, `flange_up`): floor clearance along the whole path |
| `fri_teach` | torque driver | hand guiding of chosen joints with the tool weight fed forward; logs the flange path |
| `fri_monitor` | either | read-only joints, TCP and guard margins |

## UDP target protocol (`fri/targets.py`, port 30210)

Little endian, 160 bytes: magic `OSC1`, seq u32, flags u32, pad u32, t_send f64, position xyz f64 [m, iiwa_link_0],
quaternion wxyz f64, gripper position/speed/force f64 (0..255), posture 7 f64 [rad].
Flags: POSE 1, GRIPPER 2, RESET 4, POSTURE 8. The receiver drains the socket every cycle and keeps the highest
sequence number; staleness is measured from arrival.

## UDP state protocol (`fri/state.py`, port 30211)

Little endian, 536 bytes, one per FRI cycle (also while monitoring): magic `KST1`, seq, session (pyfri
ESessionState), phase index, newest target seq, freeze count (u32 each), t_send, fri_time (f64), q, qd, q_cmd,
tau_ext (7 f64 each), setpoint position (3 f64) and rotation (9 f64, row major), gripper (12 f64: status age, ok,
errors, act gto sta obj flt kflt pos_request pos current), target age, guard margin (f64), last freeze reason (64
bytes UTF-8).

## Robot client (`deploy/robot.py`)

`Kuka` sends targets and reads state over these two sockets; `Gripper` maps closure to counts:
closure = (pos - 13) / (227 - 13). `go_home` lifts to the home height and goes straight home at the setpoint speed;
`go_home_gentle` follows S-curves at about half the speeds.

## Policy server protocol

`multiprocessing.connection` on 127.0.0.1 (port in the server's `/tmp/kuka_policy*.port`), authkey `clab-kuka`.
Request: npz with `env`, `wrist` (1, 180, 320, 3 uint8 RGB), `state` (1, 17 float32: joints, TCP xyz, rot6d,
closure), `task` (instruction); DP adds `world` and `step`, DSI-Policy adds empty `env_boxes` / `wrist_boxes`.
Reply: npz with `actions` (T, 10: absolute TCP xyz, rot6d, gripper; < 0 closes), plus what the server adds.
