"""Scripted TCP targets for the OSC sim-vs-real comparison (numpy only, Python 3.8).

fri_imp runs it with `--steps` (time from the first RUN cycle, on the cabinet's clock);
the simulations replay the same schedule from the logged start. From wherever the OSC starts:

  home      go to HOME_DEG's TCP pose (tool pointing down, fri_move "down") and hold; the null-space
            posture moves from the start joints to HOME_DEG over POSTURE_RAMP_S (minimum jerk): a posture
            jump of 20 deg on J1/J3 drove the null space to 37 deg/s in simulation
  steps     5 cm along base +x, +y, -y, +z and turns of 15 deg about base z, 10 deg about x and y, each out
            from home and back, holding HOLD_S after every jump of the target
  circle    two circles of CIRCLE_R in the horizontal plane at CIRCLE_SPEED, starting at home towards +y
  end       hold at home; Schedule.target returns done=True from here on

The target jumps; the OSC setpoint follows at its speed / acceleration limits (fri/config.py), so the moves take
~0.7 s (5 cm) and the rest of each hold is the settling.
"""
from collections import namedtuple

import numpy as np

from kuka_infra.fri.setpoint import rotation
from kuka_infra.fri.guard import TOOL_TCP, link_frames

HOME_DEG = (0.0, 30.0, 0.0, -90.0, 0.0, 60.0, 0.0)
GO_HOME_S = 5.0
POSTURE_RAMP_S = 4.0
HOLD_S = 3.5
STEPS = (  # name, position offset [m] (base frame), rotation vector [rad] (base frame, R = rot(v) R_home)
    ("x+5cm", (0.05, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ("y+5cm", (0.0, 0.05, 0.0), (0.0, 0.0, 0.0)),
    ("y-5cm", (0.0, -0.05, 0.0), (0.0, 0.0, 0.0)),
    ("z+5cm", (0.0, 0.0, 0.05), (0.0, 0.0, 0.0)),
    ("rz+15", (0.0, 0.0, 0.0), (0.0, 0.0, np.radians(15.0))),
    ("rx+10", (0.0, 0.0, 0.0), (np.radians(10.0), 0.0, 0.0)),
    ("ry+10", (0.0, 0.0, 0.0), (0.0, np.radians(10.0), 0.0)),
)
CIRCLE_R, CIRCLE_SPEED, CIRCLE_LOOPS = 0.04, 0.05, 2
END_S = 3.0

Segment = namedtuple("Segment", "name start end")


def home_pose():
    rots, origins, _ = link_frames(np.radians(HOME_DEG))
    return origins[7] + rots[7] @ np.asarray(TOOL_TCP), rots[7]


class Schedule:
    def __init__(self):
        self.p_home, self.R_home = home_pose()
        segments, t = [Segment("home", 0.0, GO_HOME_S)], GO_HOME_S
        for name, _, _ in STEPS:
            segments += [Segment(name, t, t + HOLD_S), Segment(name + " back", t + HOLD_S, t + 2 * HOLD_S)]
            t += 2 * HOLD_S
        circle_s = CIRCLE_LOOPS * 2 * np.pi * CIRCLE_R / CIRCLE_SPEED
        segments += [Segment("circle", t, t + circle_s), Segment("end", t + circle_s, t + circle_s + END_S)]
        self.segments = segments
        self.names = [s.name for s in segments]
        self.duration = segments[-1].end

    def index(self, t):
        for i, s in enumerate(self.segments):
            if t < s.end:
                return i
        return len(self.segments) - 1

    def target(self, t):
        """(position, R, segment index, done) at t seconds after the start."""
        i = self.index(t)
        seg = self.segments[i]
        p, R = self.p_home.copy(), self.R_home.copy()
        if seg.name in dict((n, None) for n, _, _ in STEPS):
            offset, turn = next((o, v) for n, o, v in STEPS if n == seg.name)
            p, R = p + np.asarray(offset), rotation(np.asarray(turn, dtype=float)) @ R
        elif seg.name == "circle":
            a = CIRCLE_SPEED / CIRCLE_R * (t - seg.start)
            p = p + CIRCLE_R * np.array([np.cos(a) - 1.0, np.sin(a), 0.0])
        return p, R, i, t >= self.duration

    @staticmethod
    def posture(t, q_start):
        """Null-space posture [rad] at t: q_start -> HOME_DEG over POSTURE_RAMP_S, minimum jerk."""
        s = min(max(t / POSTURE_RAMP_S, 0.0), 1.0)
        s = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
        q_start = np.asarray(q_start, dtype=float)
        return q_start + s * (np.radians(HOME_DEG) - q_start)
