# Operation: running a policy on the cell

## Before

1. Cabinet on, smartPAD booted, emergency stop released. Select **DrakeFRITorqueDriver** (do not start it yet).
2. On the robot PC: `source $KUKA_ROOT/env.sh`. Check the record disk is mounted if you record
   (`ls $KUKA_RECORD_ROOT`; the client never creates it).
3. Cameras: one D405 and one D455 on USB 3; the clients lock exposure, gain and white balance at every start.
4. Clear the table except for the task's objects; set the scene with the placement view (`--view`, below).

## Run

```bash
deploy_policy --policy ssitr --task color_sort --dry-run        # the policy runs on live images, no targets sent
deploy_policy --policy pi05 --task square --record              # real run, one video per judged episode
deploy_policy --policy dp --task square --record --home         # first a checked joint move to the sim's home
deploy_policy --policy ssitr --task cup_stack --record --reconnect --gentle-home
```

Policies: `policy_services status` lists them (`kuka_infra/deploy/policies.py`). Tasks: `square`, `mug_hang`,
`color_sort`, `cup_stack`, `tee_place`. One terminal does everything: it activates the gripper (asks first), starts
`fri_imp --gripper` and the policy server if they are not running, and logs every service to
`$KUKA_OUT/deploy/services/`.

| Prompt | Do |
|---|---|
| `gripper not activated ... Enter: activate` | nothing in the gripper, Enter (the fingers close and open once) |
| `waiting for fri_imp: start DrakeFRITorqueDriver` | start the application on the smartPAD |
| `fri_imp waiting: ... hold Start` | T1: hold enabling + Start until `[fri_imp] RUN`; AUT: press Start once |
| `joints ... deg from home` / `Enter: move home` | path clear? Enter; q quits |
| `episode N: set the scene, Enter starts` | place the objects, Enter |
| `Enter: send RESET` | after a freeze: hands off, Enter |
| `Stop the program on the smartPAD first. Enter: stop fri_imp; k: keep it` | stop the smartPAD application, Enter; `k` keeps `fri_imp` for the next run |

## Keys

Single keys, no Enter; the terminal or the placement window may have the focus.

| When | Key | Effect |
|---|---|---|
| running | `s` / `f` | success / failure: the video goes to `success/` or `failure/` |
| running | `q` | discard: no video, no log, not counted |
| running | `h` | end the episode, open the gripper and go home now, then ask s / f / q |
| running | `Ctrl+C` | hold, then ask s / f / q |
| waiting | `Enter` / `q` | next episode / quit |

After a verdict the arm holds, the gripper opens and the arm goes home (lift to the home height, then a straight line
at 0.1 m/s); then the next episode waits for Enter. An episode also ends on `--max-seconds`, a freeze, `fri_imp`
leaving RUN, or a chunk that starts more than `--max-jump` from the TCP; the arm holds and the verdict keys apply.
Keys pressed before a question are dropped; arrow and function keys never count as a verdict.

`--reconnect`: a lost FRI session (safety stop, application stopped) does not end the run; the client waits, starts
`fri_imp` again once the application runs, and continues counting. `--gentle-home`: home along S-curves at about half
the speed.

## Outputs

- Logs: `$KUKA_OUT/deploy/<policy>_<task>_<time>/` with `summary.json` and one `ep*.npz` per judged episode (the
  320x180 frames the policy got, states, actions, timing).
- Videos (`--record`): `$KUKA_RECORD_ROOT/<policy>/<task>/{success,failure}/<task>_<time>.mp4`, D455 left and D405
  right, 1280x720 each, 20 fps, H.264, real time. Unjudged videos (Ctrl+C at the verdict) stay in the task folder with
  `_unjudged`. Dry runs write their videos into the log folder instead.

## Services

```bash
policy_services status                  # servers, fri_imp, GPU memory
policy_services serve dp                # load a server ahead of time
policy_services stop ssitr | stop all   # free the GPU
kuka_services stop-fri                  # stop a kept fri_imp (stop the smartPAD application first)
```

Servers stay loaded between runs and serve any task. Switching tasks: keep `fri_imp` with `k`, start the client with
the new `--task`.

## Without the robot

```bash
deploy_policy --policy pi05 --task square --fake-robot --no-cameras --view none   # fake_kuka instead of fri_imp
```

`--fake-robot` starts `fake_kuka` (fri_imp's own controller on a simulated arm and gripper) and the real policy
server; `--frames NPZ` replays recorded images. Never next to a real `fri_imp`: both use UDP 30210/30211.

## Troubleshooting

| Message | Cause |
|---|---|
| `--record-dir ... does not exist` | the record disk is not mounted |
| `fri_imp exited` (log tail printed) | usually the smartPAD application was stopped (session IDLE) |
| `a policy server with another checkpoint` | `policy_services stop NAME` first |
| `only N GB free on GPU` | stop another server |
| `no state from fri_imp on UDP 30211` | `fri_imp` not running or not publishing |
