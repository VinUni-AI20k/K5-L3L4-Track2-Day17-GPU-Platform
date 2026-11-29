"""Section 2 · stage 5-6 · a real worker cluster on your laptop.  FROZEN.

N worker processes pull tasks from one queue. A new worker sleeps `cold_s` (your model's
cold start from Section 1) before it reports Ready, exactly like a pod that is Running but
not yet Ready. Each task is IO-bound: a little CPU, then a wait. A controller loop feeds a
seeded trace, observes the cluster, and asks a policy how many workers it wants.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import queue as pyqueue
import time

from lab.s2.policy import DECIDE_EVERY, MAX_WORKERS, MIN_WORKERS, Obs
from lab.s2.trace import trace

SERVICE_MS = 125        # one task occupies a worker this long  ->  capacity 8 tasks/s
CPU_MS = 15             # of which this much is real CPU work


def _burn(ms: float) -> None:
    end = time.process_time() + ms / 1000
    x = 1
    while time.process_time() < end:
        x = (x * 1103515245 + 12345) & 0xFFFF


def _worker(tasks, waits, ready_flag, stop, started, done, cpu_used, cold_s) -> None:
    time.sleep(cold_s)
    ready_flag.value = 1
    while not stop.is_set():
        try:
            enq_t = tasks.get(timeout=0.2)
        except pyqueue.Empty:
            continue
        with started.get_lock():
            started.value += 1
        waits.put(time.time() - enq_t)
        c0 = time.process_time()
        _burn(CPU_MS)
        time.sleep(max(0.0, (SERVICE_MS - CPU_MS) / 1000))
        with cpu_used.get_lock():
            cpu_used.value += time.process_time() - c0
        with done.get_lock():
            done.value += 1


def run_live(policy, seed: int, cold_s: float, seconds: int = 60, log=print) -> dict:
    ctx = mp.get_context("spawn")
    tasks, waits = ctx.Queue(), ctx.Queue()
    started, done, cpu_used = ctx.Value("i", 0), ctx.Value("i", 0), ctx.Value("d", 0.0)
    workers: list[tuple] = []

    def add():
        flag, stop = ctx.Value("i", 0), ctx.Event()
        p = ctx.Process(target=_worker, args=(tasks, waits, flag, stop, started, done, cpu_used, cold_s), daemon=True)
        p.start()
        workers.append((p, flag, stop))

    def remove():   # newest first: a starting worker is the cheapest to drop
        p, flag, stop = workers.pop()
        stop.set()

    for _ in range(MIN_WORKERS):
        add()
    arrivals = trace(seed, seconds)
    mem: dict = {}
    enq, timeline, all_waits = 0, [], []
    last_cpu, last_t = 0.0, time.time()
    t_start = time.time()
    for t in range(seconds):
        for _ in range(arrivals[t]):
            tasks.put(time.time()); enq += 1
        time.sleep(max(0.0, t_start + t + 1 - time.time()))
        while True:
            try:
                all_waits.append(waits.get_nowait())
            except pyqueue.Empty:
                break
        ready = sum(f.value for _, f, _ in workers)
        now = time.time()
        cpu = (cpu_used.value - last_cpu) / max(1e-6, (now - last_t) * max(1, ready))
        last_cpu, last_t = cpu_used.value, now
        waiting, running = enq - started.value, started.value - done.value
        if t % DECIDE_EVERY == 0:
            want = policy(Obs(t, waiting, running, ready, len(workers) - ready, min(1.0, cpu),
                              cold_s, 1000 / SERVICE_MS), mem)
            want = max(MIN_WORKERS, min(MAX_WORKERS, int(want)))
            while len(workers) < want:
                add()
            while len(workers) > want:
                remove()
        row = {"t": t, "arrivals": arrivals[t], "waiting": waiting, "ready": ready,
               "starting": len(workers) - ready, "cpu": round(cpu, 3)}
        timeline.append(row)
        log(f"  t={t:3d}s  in={arrivals[t]:3d}  waiting={waiting:4d}  "
            f"ready={ready:2d} starting={len(workers)-ready:2d}  cpu={cpu:5.1%}  "
            + "▮" * ready + "▯" * (len(workers) - ready))
    for _, _, stop in workers:
        stop.set()
    time.sleep(0.5)
    while True:
        try:
            all_waits.append(waits.get_nowait())
        except pyqueue.Empty:
            break
    all_waits.sort()
    p95 = all_waits[int(0.95 * (len(all_waits) - 1))] if all_waits else 0.0
    return {"seed": seed, "cold_s": cold_s, "seconds": seconds, "enqueued": enq, "served": len(all_waits),
            "unserved_at_end": enq - len(all_waits), "p95_wait_s": p95,
            "worker_seconds": sum(r["ready"] + r["starting"] for r in timeline), "timeline": timeline}
