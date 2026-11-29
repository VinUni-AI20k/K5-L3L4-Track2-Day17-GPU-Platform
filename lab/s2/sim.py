"""Section 2 · discrete-time replay of a policy (1 s steps, deterministic).  FROZEN.

The grader replays YOUR policy_queue on hidden trace seeds with this file, so it does not
depend on how fast your laptop is. The live version (cluster.py) uses real processes.
"""
from __future__ import annotations

import math
from collections import deque

from lab.s2.policy import DECIDE_EVERY, MAX_WORKERS, MIN_WORKERS, Obs
from lab.s2.trace import trace

CPU_PER_BUSY = 0.15     # an IO-bound worker that is 100 % busy uses ~15 % CPU
SLO_WAIT_S = 2.0
LATE_WEIGHT = 0.2       # 1 task-second of waiting beyond the SLO costs 0.2 worker-seconds


def replay(policy, seed: int, cold_s: float, capacity: float = 8.0, seconds: int = 90) -> dict:
    arrivals = trace(seed, seconds)
    q = deque()                 # [arrival_t, count]
    ready, starting = MIN_WORKERS, []   # starting: list of ready-at times
    mem: dict = {}
    waits, worker_s, changes, timeline = [], 0.0, 0, []
    t = 0
    while t < seconds or q:
        if t > seconds + 600:
            break
        starting_now = [s for s in starting if s > t]
        ready += len(starting) - len(starting_now)
        starting = starting_now
        if t < seconds:
            q.append([t, arrivals[t]])
        budget = ready * capacity
        served = 0.0
        while q and budget >= 1:
            take = min(q[0][1], int(budget))
            waits += [t - q[0][0]] * take
            q[0][1] -= take; budget -= take; served += take
            if q[0][1] == 0:
                q.popleft()
        waiting = sum(c for _, c in q)
        busy = served / (ready * capacity) if ready else 0.0
        cpu = busy * CPU_PER_BUSY
        if t % DECIDE_EVERY == 0:
            want = policy(Obs(t, waiting, int(served), ready, len(starting), cpu, cold_s, capacity), mem)
            want = max(MIN_WORKERS, min(MAX_WORKERS, int(want)))
            cur = ready + len(starting)
            if want > cur:
                starting += [t + cold_s] * (want - cur); changes += 1
            elif want < cur:
                drop = cur - want
                k = min(drop, len(starting)); starting = starting[: len(starting) - k]; drop -= k
                ready = max(MIN_WORKERS, ready - drop); changes += 1
        worker_s += ready + len(starting)
        timeline.append({"t": t, "arrivals": arrivals[t] if t < seconds else 0, "waiting": waiting,
                         "ready": ready, "starting": len(starting), "cpu": round(cpu, 3)})
        t += 1
    waits.sort()
    p95 = waits[int(0.95 * (len(waits) - 1))] if waits else 0.0
    over = sum(1 for w in waits if w > SLO_WAIT_S) / max(1, len(waits))
    late = sum(max(0.0, w - SLO_WAIT_S) for w in waits)
    return {"seed": seed, "cold_s": cold_s, "p95_wait_s": p95, "slo_violation_rate": over,
            "worker_seconds": worker_s, "late_task_seconds": late, "cost": worker_s + LATE_WEIGHT * late,
            "scale_changes": changes, "served": len(waits),
            "timeline": timeline}
