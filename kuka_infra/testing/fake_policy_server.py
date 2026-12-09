#!/usr/bin/env python3
"""Stand-in for FluxVLA scripts/kuka_policy_server.py --persist, for tests with fake_kuka (numpy only): every action
of the chunk holds the TCP pose of the state, gripper open, after a 0.1 s inference. Prints each new instruction."""
import argparse
import io
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

INFER_S = 0.1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port-file", type=Path, required=True)
    ap.add_argument("--authkey", default="clab-kuka")
    args = ap.parse_args()
    last_task = None
    with Listener(("127.0.0.1", 0), authkey=args.authkey.encode()) as listener:
        args.port_file.write_text(str(listener.address[1]))
        while True:
            with listener.accept() as conn:
                while True:
                    try:
                        request = np.load(io.BytesIO(conn.recv_bytes()))
                    except (EOFError, OSError):
                        break
                    task = str(request["task"])
                    if task != last_task:
                        print("task: %s" % task, flush=True)
                        last_task = task
                    time.sleep(INFER_S)
                    hold = np.concatenate((request["state"][0, 7:16], [1.0])).astype(np.float32)
                    buf = io.BytesIO()
                    np.savez(buf, actions=np.tile(hold, (1, 50, 1)), infer_s=np.array(INFER_S))
                    try:
                        conn.send_bytes(buf.getvalue())
                    except OSError:
                        break


if __name__ == "__main__":
    main()
