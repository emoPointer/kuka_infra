"""MuJoCo reference of the arm for the dynamics tests: an independent model of the same URDF (test only).

build_model() loads data/robot/iiwa7_r800.urdf into MuJoCo with the given link inertials (and an optional tool body
on iiwa_link_flange); perturbed_links() draws physically consistent inertial errors. test_dynamics.py checks
model.dynamics against it, test_dynamics_fit.py identifies it.
"""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from kuka_infra.model import dynamics as dyn
from kuka_infra.model.payload import URDF

mujoco = pytest.importorskip("mujoco")


def build_model(links=None, tool=None, armature=None, frictionloss=None, damping=None):
    """MuJoCo model of the arm + tool. links: [(mass, COM, inertia about COM)] for iiwa_link_1..7 (default
    URDF); tool: (mass, COM in the flange frame, inertia about COM) or None."""
    root = ET.parse(URDF).getroot()
    for link in root.iter("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    mj = ET.SubElement(root, "mujoco")
    ET.SubElement(mj, "compiler", meshdir=str(URDF.parent / "meshes/collision"), strippath="true",
                  discardvisual="true", fusestatic="false")
    if tool is not None:
        body = ET.SubElement(root, "link", name="tool")
        inertial = ET.SubElement(body, "inertial")
        ET.SubElement(inertial, "origin", xyz="0 0 0.05", rpy="0 0 0")
        ET.SubElement(inertial, "mass", value="1.0")
        ET.SubElement(inertial, "inertia", ixx="0.001", ixy="0", ixz="0", iyy="0.001", iyz="0", izz="0.001")
        joint = ET.SubElement(root, "joint", name="tool_fixed", type="fixed")
        ET.SubElement(joint, "parent", link="iiwa_link_flange")
        ET.SubElement(joint, "child", link="tool")
        ET.SubElement(joint, "origin", xyz="0 0 0", rpy="0 0 0")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = 0.001
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    bodies = [f"iiwa_link_{k}" for k in range(1, 8)] + (["tool"] if tool is not None else [])
    params = list(links or dyn.urdf_links()) + ([tool] if tool is not None else [])
    for name, (m, c, Ic) in zip(bodies, params):
        b = model.body(name).id
        w, V = np.linalg.eigh(np.asarray(Ic, dtype=float))
        if np.linalg.det(V) < 0:
            V[:, 0] = -V[:, 0]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, V.flatten())
        model.body_mass[b], model.body_ipos[b], model.body_inertia[b], model.body_iquat[b] = m, c, w, quat
        if hasattr(model, "body_sameframe"):  # compiled flag "inertia axes = body axes": no longer true
            model.body_sameframe[b] = 0
    model.dof_armature[:] = 0.0 if armature is None else armature
    model.dof_frictionloss[:] = 0.0 if frictionloss is None else frictionloss
    model.dof_damping[:] = 0.0 if damping is None else damping
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    return model


def perturbed_links(seed, mass=0.15, com=0.01, inertia=0.3):
    """URDF links with random mass / COM / inertia errors (kept physically consistent)."""
    rng = np.random.default_rng(seed)
    out = []
    for m, c, Ic in dyn.urdf_links():
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        e = np.sort(np.linalg.eigvalsh(Ic) * (1 + inertia * rng.uniform(-1, 1, 3)))
        e[2] = min(e[2], 0.98 * (e[0] + e[1]))
        out.append((m * (1 + mass * rng.uniform(-1, 1)), c + com * rng.normal(size=3), R @ np.diag(e) @ R.T))
    return out


def full_mass(model, data, M):
    """mj_fullM into M for both signatures: (m, d, dst) since MuJoCo 3.3, (m, dst, qM) before."""
    try:
        mujoco.mj_fullM(model, data, M)
    except TypeError:
        mujoco.mj_fullM(model, M, data.qM)
