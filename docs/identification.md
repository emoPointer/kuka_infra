# System identification

Runs on the robot (they move the arm) record logs; fits run offline (`uv sync --extra offline`).
Results feed `data/dynamics/` and the controller configuration.

| Step | On the robot | Offline | Result |
|---|---|---|---|
| Tool payload | `fri_payload_capture` (static poses, monitoring only: you move the arm) | `uv run python -m kuka_infra.model.payload SAMPLES.csv` | `tool_payload.json` (mass, COM in the flange frame) |
| Excitation | `uv run python -m kuka_infra.identification.excitation --profile t1 --period 20 --seed 0 --out excite_t1_s0.json` checks floor, workspace and limits; `fri_excite excite_t1_s0.json` plays it on DrakeFRIPositionDriver | `uv run python -m kuka_infra.identification.dynamics_fit identify A.csv B.csv --validate C.csv --out iiwa_model.json` | `iiwa_model.json` (base parameters, physically consistent fit) |
| Joint friction | `fri_friction --joints 1,2,3,4,5,6,7` (torque driver; breakaway ramps and velocity sweeps) | `uv run python -m kuka_infra.identification.dynamics_fit friction ... --model iiwa_model.json` | friction terms in the model |
| Command delay | `fri_delay` (torque and position square waves per joint) | `uv run python -m kuka_infra.identification.delay_fit LOG.csv` (edges from rest) or `delay_fit_free` (free initial state) | motor delay and spring lag per joint |
| Rotor inertia | the `fri_delay` logs | `uv run python -m kuka_infra.identification.armature_fit LOG.csv --model iiwa_model.json` | armature per joint |
| Gripper | `gripper_sweep --out DIR/gripper.csv` next to `rs_capture` | CLab | finger timing |

The cabinet's measured torque has the opposite sign of the drive torque, and its external torque includes the tool's
weight (the cabinet compensates the bare links only): `model/dynamics.py` documents the conventions.
The shipped trajectories `data/dynamics/excite_t1_s0.json` and `excite_t1_s1.json` produced the current model.
