"""Section 2 · measurement harness for stages 1-4.  FROZEN."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time

from lab.common import ROOT
from lab.s2 import executors
from lab.s2.iosrv import PORT, is_up
from lab.s2.workloads import WORKLOADS, w3_remote_call_async

TASKS = {"w1": 16, "w2": 16, "w3": 96}


class IOServer:
    """Starts lab/s2/iosrv.py in its own process for the duration of a measurement."""
    def __enter__(self):
        self.p = None
        if not is_up():
            self.p = subprocess.Popen([sys.executable, "-c", "from lab.s2.iosrv import serve; serve()"],
                                      cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(50):
                if is_up():
                    break
                time.sleep(0.1)
        return self

    def __exit__(self, *a):
        if self.p:
            self.p.terminate(); self.p.wait(timeout=5)


def _tasks(w: str, k: int | None = None):
    return [(i + 1,) for i in range(k or TASKS[w])]


async def _cpu_in_loop(fn, tasks, n):
    async def one(t):
        return fn(*t)          # CPU work inside a coroutine: nothing else can run meanwhile
    return await asyncio.gather(*(one(t) for t in tasks))


def time_one(w: str, mode: str, n: int, k: int | None = None) -> float:
    fn, tasks = WORKLOADS[w], _tasks(w, k)
    t0 = time.perf_counter()
    if mode == "async":
        if w == "w3":
            asyncio.run(executors.run_async(w3_remote_call_async, tasks, n))
        else:
            asyncio.run(_cpu_in_loop(fn, tasks, n))
    else:
        executors.RUNNERS[mode](fn, tasks, n)
    return time.perf_counter() - t0


def cores() -> int:
    return max(1, min(8, os.cpu_count() or 1))
