# Robot PC setup

## Hardware

| Part | Details |
|---|---|
| Arm | KUKA LBR iiwa 7 R800, Sunrise.OS 1.16, FRI 1.16; cabinet applications in [java/](../java/README.md) |
| Gripper | Robotiq 2F-85 (own 24 V supply), RS-485 through a UGREEN CM393 USB adapter (Exar XR21B1411, USB 04e2:1411), Modbus RTU 115200 8N1, slave 9 |
| Wrist camera | RealSense D405 on the gripper |
| Environment camera | RealSense D455 opposite the robot (x 0.853 m), looking down at the table |
| Robot PC | Ubuntu 20.04, Python 3.8, an NVIDIA GPU for the policy servers (GPU 0 drives the display: servers use `KUKA_GPU`, default 1) |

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

## Python environments

Everything lives under one root, `$KUKA_ROOT` (copy `config/env.sh.example` to `$KUKA_ROOT/env.sh` and source it in
every terminal):

| Path | Contents |
|---|---|
| `$KUKA_ROOT/kuka_infra/` | this repository |
| `$KUKA_ROOT/envs/fri/` (`$KUKA_FRI_ENV`) | Python 3.8: pyfri 1.2.1 built from source for FRI 1.16 ([lbr-stack/pyfri](https://github.com/lbr-stack/pyfri)), numpy 1.24.4, scipy 1.10.1, matplotlib; runs `fri_imp`, `fri_move`, `fri_teach`, `fri_monitor`, calibration and identification runs |
| `$KUKA_ROOT/envs/client/` | Python 3.8: numpy 1.17.4, opencv-contrib-python 4.2.0.34, pyrealsense2 2.55.1, pyserial 3.4, scipy, pillow, pytest; runs `deploy_policy`, the services, cameras, `robotiq_2f`; `python3` on the PATH |
| `$KUKA_ROOT/kuka_policies/` | policy weights, code copies and environments (`envs/dp`, `envs/ssitr`, `envs/gr00t`) |
| `$KUKA_ROOT/FluxVLA/` | the pi0.5 policy servers; their environment is `$KUKA_ROOT/envs/fluxvla-kuka` |
| `ffmpeg`, `ffprobe` | on the PATH, for the episode videos |

Install this package into both Python 3.8 environments with `pip install --no-deps -e .` (their pins stay as they
are; the extras in `pyproject.toml`, e.g. `calibration` with OpenCV >= 4.10, are for offline machines only).

| Runs on the robot PC in | Modules |
|---|---|
| client env (numpy 1.17.4, opencv-contrib-python 4.2.0.34, pyrealsense2 2.55.1, pyserial 3.4, scipy 1.10.1, pillow 10.4.0) | `deploy/*`, `cameras/*`, `gripper/*`, `calibration/camera_process.py` + `hand_eye.py`, `fri/targets.py`, `fri/state.py` |
| FRI env (numpy 1.24.4, scipy 1.10.1, pyfri 1.2.1; no OpenCV, no pyserial: the gripper uses its termios port) | `fri/*`, `model/*`, `identification/{payload_capture,excite,friction,delay}.py`, `calibration/{record,pose_snapshot}.py` |
| offline only (Python >= 3.8; OpenCV >= 4.10, scipy, matplotlib, trimesh, shapely, mujoco for tests) | `calibration/{solve,poses,charuco,board_clip,guard_points}.py`, `identification/{excitation,dynamics_fit,delay_fit,delay_fit_free,armature_fit}.py`, `model/payload.py` fits | The code stays compatible with Python 3.8 and numpy 1.17 where the client environment imports it (deploy,
cameras, gripper, fri protocols).

## Checks (read only, nothing moves)

```bash
source $KUKA_ROOT/env.sh
policy_services status                 # servers, fri_imp, GPU memory
robotiq_2f status                      # gripper registers (a first 0x09 "no communication for 1 s" is normal)
rs_lock                                # applies and prints the locked camera settings
$KUKA_FRI_ENV/bin/fri_monitor          # joints, TCP, guard margins; needs a cabinet application running
OPENBLAS_NUM_THREADS=1 python -m pytest -q   # offline tests
```
