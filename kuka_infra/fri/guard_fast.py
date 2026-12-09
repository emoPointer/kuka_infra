"""fri.guard.WorkspaceGuard with a vectorised _checks() (numpy only, Python 3.8).

Same boundaries, same results (tests/test_guard_fast.py compares update / reset / retreat_step /
check_path with the original on random states, inside and outside, to 1e-12), 2.5x faster: the original
builds one point Jacobian per body with np.cross (slow on small arrays), this one builds all of them in one
batched product. The OSC runs the guard every 5 ms cycle next to its own model and needs the time; once
reviewed this can replace WorkspaceGuard._checks in guard.py itself.
"""
import numpy as np

from kuka_infra.model.dynamics import cross
from kuka_infra.fri.guard import WorkspaceGuard, link_frames

_E = np.eye(3)


class FastWorkspaceGuard(WorkspaceGuard):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._frames = np.array([frame for _, frame, _ in self.bodies])
        # joints that move each body's points (point_jacobian: joints 1..frame+1, at most 7)
        self._mask = (np.arange(7)[None, :] < np.minimum(self._frames + 1, 7)[:, None]).astype(float)
        self._floors = [(self.finger_floor if name == "fingers" else (self.z_min, self.band_floor))
                        for name, _, _ in self.bodies]

    def _checks(self, q, qd):
        rots, origins, axes = link_frames(q)
        A, O = np.asarray(axes), np.asarray(origins[:7])
        tcp = origins[7] + rots[7] @ self.tcp
        lows = np.empty((len(self.bodies) + 1, 3))
        lows[0] = tcp
        for i, (_, frame, local) in enumerate(self.bodies):
            lows[i + 1] = local[np.argmin(local @ rots[frame][2])] @ rots[frame].T + origins[frame]
        mask = np.vstack([np.ones(7), self._mask])
        J = (cross(A[None, :, :], lows[:, None, :] - O[None, :, :]) * mask[:, :, None]).transpose(0, 2, 1)
        V = J @ qd  # (points, 3) velocities
        J_tcp, v_tcp = J[0], V[0]
        bxy = self.band_xy
        fz, fb = self.finger_floor
        out = []
        for label, margin, band, n in (("TCP x_min", tcp[0] - self.x[0], bxy, _E[0]),
                                       ("TCP x_max", self.x[1] - tcp[0], bxy, -_E[0]),
                                       ("TCP y_min", tcp[1] - self.y[0], bxy, _E[1]),
                                       ("TCP y_max", self.y[1] - tcp[1], bxy, -_E[1]),
                                       ("TCP floor", tcp[2] - fz, fb, _E[2])):
            if np.isfinite(margin):
                out.append((label, margin, band, max(0.0, -n @ v_tcp), J_tcp, n))
        if self.r_max is not None:
            r = np.hypot(tcp[0], tcp[1])
            n = -np.r_[tcp[:2], 0.0] / max(r, 1e-9)
            out.append(("TCP reach", self.r_max - r, bxy, max(0.0, -n @ v_tcp), J_tcp, n))
        for i, (name, _, _) in enumerate(self.bodies):
            floor, band = self._floors[i]
            out.append((f"{name} floor", lows[i + 1, 2] - floor, band, max(0.0, -V[i + 1, 2]), J[i + 1], _E[2]))
        return out
