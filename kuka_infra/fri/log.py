"""Per-cycle logging for the FRI clients (numpy only, Python 3.8).

Rows go into preallocated numpy blocks: one row copy per cycle (~1 us), no Python list of floats growing
for minutes (an hour of 200 Hz rows as lists is ~1 GB). Text columns (session state, phase) are stored as
integer codes and written as names; the CSV is written once, after the session (a few s per 100k rows).
"""
from pathlib import Path

import numpy as np


def joint_cols(*prefixes):
    """['q1', ..., 'q7', 'qcmd1', ...] for prefixes ('q', 'qcmd')."""
    return [f"{p}{i}" for p in prefixes for i in range(1, 8)]


class CycleLog:
    def __init__(self, columns, labels=None, fixed=("t", "fri_time"), chunk=20000):
        """columns: names; labels: {column: [name of code 0, name of code 1, ...]}; fixed: columns written
        with 6 decimals instead of 9 significant digits (absolute times)."""
        self.columns = list(columns)
        self.index = {name: i for i, name in enumerate(self.columns)}
        self.labels = dict(labels or {})
        self.fixed = set(fixed)
        self.chunk = chunk
        self.blocks = [np.empty((chunk, len(self.columns)))]
        self.n = 0

    def add(self, row):
        """Append one row (array-like of len(columns))."""
        if self.n == self.chunk:
            self.blocks.append(np.empty((self.chunk, len(self.columns))))
            self.n = 0
        self.blocks[-1][self.n] = row
        self.n += 1

    def __len__(self):
        return (len(self.blocks) - 1) * self.chunk + self.n

    def array(self):
        return np.vstack(self.blocks[:-1] + [self.blocks[-1][:self.n]])

    def save_csv(self, path):
        data = self.array()
        formats = ["%s" if c in self.labels else "%.6f" if c in self.fixed else "%.9g" for c in self.columns]
        line = ",".join(formats) + "\n"
        coded = [(self.index[c], names) for c, names in self.labels.items()]
        Path(path).parent.mkdir(parents=True, exist_ok=True)  # the --log folder may not exist yet
        with open(path, "w") as f:
            f.write(",".join(self.columns) + "\n")
            for row in data.tolist():
                for i, names in coded:
                    code = int(row[i])
                    row[i] = names[code] if 0 <= code < len(names) else str(code)
                f.write(line % tuple(row))
        return len(data)


def session_names():
    """Session state names indexed by their integer code (pyfri or fake_pyfri), for the session log column."""
    import pyfri as fri

    members = fri.ESessionState.__members__
    names = [""] * (max(int(v) for v in members.values()) + 1)
    for name, value in members.items():
        names[int(value)] = name
    return names
