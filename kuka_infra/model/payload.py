"""Tool payload (mass, centre of mass) from static FRI samples (numpy only, Python 3.8).

Sunrise runs with "No tool attached", so with the arm at rest the cabinet's external-torque
estimate is the weight of the tool: tau_ext = J_c^T (m g), the torque the environment applies,
positive along the joint axis (sign verified in the 2026-10-28 push tests). With the centre of
mass c in the iiwa_link_flange frame (p, R: flange position and rotation; a_i, o_i: joint axes
and origins; all in iiwa_link_0) it is linear in theta = [m, m cx, m cy, m cz]:
    tau_i = m a_i . ((p - o_i) x g)  -  a_i^T [g]x R (m c)
fit_external() solves it by least squares, optionally with a constant offset per joint.
The measured (sensor) torque gives an independent estimate: at rest it is the holding torque
of the links (URDF masses, gravity_torque()) and of the tool, plus a sensor offset b:
    tau_msr = s (tau_links - Y theta) + b
fit_measured() solves for s (1 if the URDF masses are right and the sign is as assumed),
theta and b. A negative mass or s means the opposite sign convention.

SUGGESTED_POSES: 15 static poses for fri_payload_capture, each a few joints away from
the previous; flange inside the workspace box, tool (2F-85 + D405, up to 207 mm below the
flange) at least 95 mm above z = 0.

Command line: python -m kuka_infra.model.payload SAMPLES.csv [--urdf PATH] prints every fit.
"""
import argparse
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from kuka_infra import paths
from kuka_infra.fri.guard import link_frames

G = np.array([0.0, 0.0, -9.81])
_GX = np.array([[0, -G[2], G[1]], [G[2], 0, -G[0]], [-G[1], G[0], 0]])
URDF = paths.data("robot", "iiwa7_r800.urdf")
SUGGESTED_POSES = [  # degrees, J1..J7
    [0, 30, 0, -90, 0, 60, 0], [0, 30, 0, -90, 0, 60, 90], [0, 30, 0, -90, 0, 60, 160],
    [0, 30, 0, -90, 0, 60, -90], [0, 30, 0, -90, 0, 20, 0], [0, 30, 0, -90, 0, 20, 90],
    [0, 30, 0, -90, 0, 95, 90], [0, 30, 0, -90, 0, 95, 0], [0, 30, 0, -90, 45, 60, 0],
    [0, 30, 0, -90, -45, 60, 0], [0, 40, 0, -75, 0, 65, 0], [0, 40, 0, -75, 0, 65, 90],
    [0, 10, 0, -95, 0, 75, 0], [-30, 30, 0, -90, 0, 30, 0], [30, 30, 0, -90, 0, 30, 0],
]


def regressor(q):
    """7x4 Y(q): tau_ext = Y theta, theta = [m, m cx, m cy, m cz] (kg, kg m; flange frame)."""
    rots, origins, axes = link_frames(q)
    p, R, A = origins[7], rots[7], np.asarray(axes)
    mass_column = np.sum(A * np.cross(p - np.asarray(origins[:7]), G), axis=1)  # one np.cross call for all joints
    return np.column_stack([mass_column, -(A @ _GX @ R)])


def load_links(urdf=None):
    """URDF masses [kg] and centres of mass [m, link frame] of iiwa_link_1..7."""
    urdf = urdf or URDF
    links = {link.get("name"): link for link in ET.parse(str(urdf)).getroot().iter("link")}
    out = []
    for k in range(1, 8):
        inertial = links[f"iiwa_link_{k}"].find("inertial")
        out.append((float(inertial.find("mass").get("value")),
                    np.array([float(v) for v in inertial.find("origin").get("xyz").split()])))
    return out


def gravity_torque(q, links):
    """Holding torque of the bare arm: what the joints apply to carry the links against gravity."""
    rots, origins, axes = link_frames(q)
    tau = np.zeros(7)
    for k, (m, c) in enumerate(links):  # iiwa_link_{k+1} is moved by joints 1..k+1
        com = origins[k] + rots[k] @ c
        for i in range(k + 1):
            tau[i] -= axes[i] @ np.cross(com - origins[i], m * G)
    return tau


def _lstsq(A, b):
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    r = b - A @ x
    cov = np.linalg.pinv(A.T @ A) * (r @ r) / max(len(b) - A.shape[1], 1)
    return x, np.sqrt(np.diag(cov)), r


def _payload(theta, sigma, r, n):
    m = theta[0]
    return {"mass_kg": m, "com_m": theta[1:4] / m, "mass_sigma_kg": sigma[0], "com_sigma_m": sigma[1:4] / abs(m),
            "rms_nm": float(np.sqrt(np.mean(r ** 2))), "residual_nm": r.reshape(n, 7)}


def fit_external(Q, ext, offsets=False):
    """Payload from the cabinet's external torque at rest; Q, ext: (n, 7)."""
    n = len(Q)
    A = np.vstack([regressor(q) for q in Q])
    if offsets:
        A = np.hstack([A, np.tile(np.eye(7), (n, 1))])
    x, sigma, r = _lstsq(A, np.asarray(ext, float).ravel())
    out = _payload(x[:4], sigma[:4], r, n)
    out["offsets_nm"] = x[4:] if offsets else np.zeros(7)
    return out


def fit_measured(Q, tau, links):
    """Payload, URDF gravity scale s and sensor offsets from the measured torque at rest."""
    n = len(Q)
    A = np.vstack([np.column_stack([gravity_torque(q, links), -regressor(q), np.eye(7)]) for q in Q])
    x, sigma, r = _lstsq(A, np.asarray(tau, float).ravel())
    s = x[0]
    out = _payload(x[1:5] / s, sigma[1:5] / abs(s), r, n)
    out.update(scale=s, scale_sigma=sigma[0], offsets_nm=x[5:])
    return out


def describe(fit, label):
    c, cs = fit["com_m"] * 1000, fit["com_sigma_m"] * 1000
    text = (f"{label}: mass {fit['mass_kg']:.3f} +- {fit['mass_sigma_kg']:.3f} kg, centre of mass (flange frame) "
            f"[{c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}] +- [{cs[0]:.1f}, {cs[1]:.1f}, {cs[2]:.1f}] mm, "
            f"residual rms {fit['rms_nm']:.3f} Nm")
    if "scale" in fit:
        text += f", URDF gravity scale {fit['scale']:.3f} +- {fit['scale_sigma']:.3f}"
    if np.any(fit["offsets_nm"]):
        text += "\n    offsets [Nm] " + " ".join(f"{v:+.2f}" for v in fit["offsets_nm"])
    return text


def read_samples(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = lambda name: np.array([[float(r[f"{name}{i}"]) for i in range(1, 8)] for r in rows])  # noqa: E731
    return cols("q"), cols("tau"), cols("ext")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples", type=Path)
    ap.add_argument("--urdf", type=Path, default=None)
    args = ap.parse_args()
    Q, tau, ext = read_samples(args.samples)
    print(f"{len(Q)} samples from {args.samples}")
    if len(Q) < 3:
        raise SystemExit("need at least 3 samples")
    print(describe(fit_external(Q, ext), "external torque"))
    if len(Q) >= 4:
        print(describe(fit_external(Q, ext, offsets=True), "external torque + offsets"))
        fit = fit_measured(Q, tau, load_links(args.urdf))
        print(describe(fit, "measured torque vs URDF gravity"))
        print("    per-sample residual max [Nm]:", " ".join(f"{v:.2f}" for v in np.abs(fit["residual_nm"]).max(1)))


if __name__ == "__main__":
    main()
