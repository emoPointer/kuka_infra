# Data records

Authoritative copies of the records the real-robot code uses. Code finds them with `kuka_infra.paths.data(...)`.
The JSON records are kept byte-identical to the files the robot ran with; their `source` / `note` fields name the
dataset or run that produced them.

| File | What | Made by |
|---|---|---|
| `robot/iiwa7_r800.urdf`, `robot/meshes/collision/*.stl` | LBR iiwa 7 R800 kinematics, inertials and collision meshes (lbr-stack `lbr_description`, Apache-2.0: `robot/LICENSE`) | upstream |
| `tool/*.stl` | coupling, 2F-85 body and finger links, D405 and its mount, spacers, screws | CAD |
| `tool/board_mount_clip.json` | ChArUco board clip on the flange (board pose guess, guard points) | `calibration/board_clip.py` |
| `calibration/wrist_d405.json` | D405 eye-in-hand: `iiwa_link_flange` from colour optical frame, intrinsics | `calibration/solve.py` |
| `calibration/env_d455.json` | D455 eye-to-hand: `iiwa_link_0` from colour optical frame, intrinsics | `calibration/solve.py` |
| `calibration/hand_eye/*_result.json` | full solver outputs of those two calibrations | `calibration/solve.py` |
| `calibration/rect_env_K.json` | K of the rectified 1280x720 D455 stream (for `rs_align`) | `calibration/solve.py` |
| `calibration/charuco_a4_7x7_25mm.{json,pdf}` | calibration board (print the PDF at 100 %) | `calibration/charuco.py` |
| `cameras/rs_fixed.json` | locked exposure, gain and white balance per camera model | `rs_lock` |
| `cameras/intrinsics/*.json` | factory intrinsics of the two cameras per stream size | `rs_view` |
| `dynamics/iiwa_model.json` | identified rigid-body model with friction (MODEL_FORMAT of `model/dynamics.py`) | `identification/dynamics_fit.py` |
| `dynamics/tool_payload.json` | tool mass and centre of mass in the flange frame | `model/payload.py` |
| `dynamics/excite_t1_s{0,1}.json` | excitation trajectories that produced the model | `identification/excitation.py` |
| `dynamics/guard_points.npz` | workspace guard check points per link / tool body | `calibration/guard_points.py` |
| `deploy/placement_layouts.json` | task placement regions (base frame) for the placement view | CLab (see below) |

## Copies in CLab

CLab (the simulation benchmark) keeps copies of some records. When one changes here, copy it there.

| Here | CLab copy | State |
|---|---|---|
| `calibration/wrist_d405.json`, `calibration/env_d455.json` | `src/clab/robots/kuka/assets/calibration/` (benchmark branch: `src/clab/cell/assets/calibration/`) | identical |
| `dynamics/guard_points.npz` | same folder | identical |
| `calibration/charuco_a4_7x7_25mm.pdf` | `src/clab/robots/kuka/assets/` (`src/clab/cell/assets/`) | identical |
| `calibration/charuco_a4_7x7_25mm.json` | same folder | identical; the benchmark branch differs only in its generator-path comment |
| `robot/iiwa7_r800.urdf` | `.../assets/lbr_iiwa7_r800/` | identical; the benchmark branch differs only in a comment |
| `dynamics/iiwa_model.json` + `tool_payload.json` | `.../calibration/dynamics.json` | derived by CLab's dynamics preparation, not a copy |

Two files go the other way: CLab owns the task regions. `deploy/placement_layouts.json` is CLab's
`docs/images/kuka_task_regions/layouts.json` (written by its task-region tool; the deployed copy has Chinese legend
titles, the benchmark branch English ones, geometry identical) and `deploy/placement_overlay.py` is CLab's drawing
code. `tests/test_robot_client.py` compares the layout geometry when `CLAB_ROOT` points to a CLab checkout.
