# Robot PC setup

## Hardware

| Part | Details |
|---|---|
| Arm | KUKA LBR iiwa 7 R800, Sunrise.OS 1.16, FRI 1.16; cabinet applications in [java/](../java/README.md) |
| Gripper | Robotiq 2F-85 (own 24 V supply), RS-485 through a UGREEN CM393 USB adapter (Exar XR21B1411, USB 04e2:1411), Modbus RTU 115200 8N1, slave 9 |
| Wrist camera | RealSense D405 on the gripper |
| Environment camera | RealSense D455 opposite the robot (x 0.853 m), looking down at the table |
| Robot PC | Ubuntu 20.04, x86_64, an NVIDIA GPU for the policy servers (GPU 0 drives the display: servers use `KUKA_GPU`, default 1); `uv` and `ffmpeg` on the PATH |

Both cameras sit on a USB 3 port through a powered USB 3.1 hub; a USB 2 hub drops frames. Only one camera of each
model may be connected: the tools find the cameras by model, not by serial.

## Network

The interface wired to the cabinet carries two static addresses, no gateway, no default route:

| Address on the PC | Cabinet side | Used for |
|---|---|---|
| `192.170.10.200/24` | KONI `192.170.10.2` | FRI (UDP 30200): every FRI client |
| `172.31.1.127/24` | KLI `172.31.1.147` | Sunrise Workbench (installing the applications) |

Check: `ip route get 192.170.10.2` goes out on that interface; `ping -c 2 192.170.10.2` answers.
Local UDP ports: 30210 targets into `fri_imp`, 30211 state out of `fri_imp`; TCP 8091 for the web placement view.
Policy servers listen on 127.0.0.1 and write their port to `/tmp/kuka_policy*.port`.

## udev rules (root, once)

```bash
sudo cp config/udev/99-kuka-gripper-xr21b1411.rules config/udev/99-realsense-libusb.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --action=change --subsystem-match=usb --attr-match=idVendor=04e2
sudo udevadm trigger --action=change --subsystem-match=tty --property-match=ID_VENDOR_ID=04e2
```

The gripper needs write access to both its tty and its usbfs node: `robotiq_2f` switches the adapter from RS-232 to
RS-485 half duplex with vendor requests on usbfs every time it opens the port (the in-kernel `xr_serial` driver resets
it on open), so no vendor driver is needed. pyrealsense2 from pip uses libusb (RSUSB backend): no kernel patch.

## Python environment (uv)

kuka_infra is a uv project: `pyproject.toml` declares the roles, `uv.lock` pins every package, and `.python-version`
selects CPython 3.11, which uv downloads and manages itself (the system Python is not used or changed).
3.11 is the newest CPython with wheels of pyrealsense2 2.55.1, the SDK the cameras run with (firmware 5.16).

| Role | Command | Adds |
|---|---|---|
| robot PC | `uv sync --inexact --extra robot --extra fri` | opencv-python, pyrealsense2 2.55.1, pyserial, pillow; pyfri built separately (below) |
| offline (calibration solve, identification fits) | `uv sync --extra offline` | opencv-python, scipy, matplotlib, trimesh, shapely |
| development and tests | `uv sync` (default `dev` group) then `uv run pytest` | both extras, pytest, mujoco, ruff |

Every role has numpy. OpenCV is the single pip package `opencv-python` (>= 4.10, < 5) everywhere: `cv2.aruco` has
been part of the main package since 4.7, and the GUI build serves the camera windows. On the robot PC everything runs
in this one environment: `fri_imp` and the other FRI clients, `deploy_policy`, the services, the cameras, the gripper
CLI and the camera process of `hand_eye_record`. The policy servers keep their own environments under
`$KUKA_ROOT/kuka_policies/envs` and `$KUKA_ROOT/envs/fluxvla-kuka`; this project only starts them.

Commands run with `uv run COMMAND`, or directly from `.venv/bin` (put it on the PATH in `env.sh`). `uv run` never
removes packages; `uv sync` does unless given `--inexact`, so on the robot PC always sync with `--inexact` to keep
pyfri.

### pyfri (FRI 1.16 client)

pyfri ([lbr-stack/pyfri](https://github.com/lbr-stack/pyfri), not on PyPI) wraps KUKA's FRI client SDK with pybind11
and is compiled for one FRI version and one Python. Its `CMakeLists.txt` forces FRI 1.15 in the CMake cache, so the
`FORCE` must go for `FRI_CLIENT_VERSION=1.16` to take effect. Needs git, CMake >= 3.16 and a C++ compiler; the build
fetches the SDK branch `fri-1.16` of [lbr-stack/fri](https://github.com/lbr-stack/fri).

```bash
git clone https://github.com/lbr-stack/pyfri $KUKA_ROOT/src/pyfri && cd $KUKA_ROOT/src/pyfri
git checkout 302317a2e942699678bfa59315511d84a97a58c2          # the version the cell runs (pyfri 1.2.1)
git config submodule.pybind.url https://github.com/pybind/pybind11.git && git submodule update --init
sed -i 's/ CACHE STRING "\(.*\)" FORCE)/ CACHE STRING "\1")/' CMakeLists.txt
FRI_CLIENT_VERSION=1.16 uv build --wheel --python $KUKA_ROOT/kuka_infra/.venv/bin/python --out-dir $KUKA_ROOT/wheels
cd $KUKA_ROOT/kuka_infra && uv pip install --no-deps $KUKA_ROOT/wheels/pyfri-1.2.1-cp311-cp311-linux_x86_64.whl
uv run python -c "import pyfri; print(pyfri.FRI_CLIENT_VERSION)"    # 1.16
```

`import pyfri` loads only the compiled module, so `--no-deps` skips pyfri's tool dependencies (pygame, pyoptas,
pandas, matplotlib). Without pyfri, the FRI clients still import for tests: `kuka_infra.testing` installs a fake.

### Layout under `$KUKA_ROOT`

Copy `config/env.sh.example` to `$KUKA_ROOT/env.sh` and source it in every terminal.

| Path | Contents |
|---|---|
| `$KUKA_ROOT/kuka_infra/` | this repository and its `.venv` (`KUKA_FRI_ENV` points there) |
| `$KUKA_ROOT/wheels/` | the pyfri wheel |
| `$KUKA_ROOT/kuka_policies/` | policy weights, code copies and the policy servers' environments |
| `$KUKA_ROOT/FluxVLA/`, `$KUKA_ROOT/envs/fluxvla-kuka/` | the pi0.5 servers and their environment |

## Migrating the robot PC to the uv environment

Today the robot PC runs the same code from two Python 3.8 environments: a client environment (numpy 1.17.4,
opencv-contrib-python 4.2.0.34, pyrealsense2 2.55.1, pyserial 3.4) and an FRI environment (numpy 1.24.4, pyfri 1.2.1
for FRI 1.16). Nothing there requires Python 3.8: pyfri compiles for any CPython, and every other package has
CPython 3.11 wheels. Offline checks: the 320x180 policy frames (rectification + INTER_AREA) are bit-identical between
OpenCV 4.2 / numpy 1.17 and OpenCV 4.14 / numpy 2.4, and the controller's mock traces under Python 3.11 / numpy 2.4
match the Python 3.8 run to 1e-8 with identical events. What only the robot can show is real-time timing of the
5 ms loop on the new interpreter. Steps, with the operator present, old environments kept for rollback:

1. Clone kuka_infra to `$KUKA_ROOT/kuka_infra`; `uv sync --inexact --extra robot --extra fri` (keep uv's Python and
   cache inside `$KUKA_ROOT`: `UV_PYTHON_INSTALL_DIR`, `UV_CACHE_DIR` in `env.sh`). Build and install pyfri (above).
2. `uv run pytest` on the robot PC (includes the callback timing tests on its CPU).
3. Read-only hardware checks: `uv run robotiq_2f status`, `uv run rs_lock`, `uv run rs_view`, and `uv run fri_monitor`
   with DrakeFRITorqueDriver running (the session reaches MONITORING_READY at 200 Hz).
4. `uv run deploy_policy --policy P --task T --dry-run --no-services` beside the old stack's servers: compare the
   frames and actions it logs with the old client's on the same scene.
5. In T1, hold enabling + Start: `uv run fri_imp --gripper` holds the arm without a freeze or a cabinet stop (its log's
   `t` / `fri_time` columns give the cycle timing), `uv run fri_move clab_home`, then one `deploy_policy` episode.
6. Switch `env.sh` (`KUKA_FRI_ENV=$KUKA_ROOT/kuka_infra/.venv`, `.venv/bin` on the PATH). Remove the old environments
   once a full session has run.

## Checks (read only, nothing moves)

```bash
source $KUKA_ROOT/env.sh
uv run policy_services status          # servers, fri_imp, GPU memory
uv run robotiq_2f status               # gripper registers (a first 0x09 "no communication for 1 s" is normal)
uv run rs_lock                         # applies and prints the locked camera settings
uv run fri_monitor                     # joints, TCP, guard margins; needs a cabinet application running
uv run pytest                          # offline tests
```
