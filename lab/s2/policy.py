"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on queue backlog and estimated arrival rate, accounting for cold starts."""
    prev_t = mem.get("prev_t")
    prev_w = mem.get("prev_w", 0)
    dt = max(1.0, obs.t - prev_t) if prev_t is not None else float(DECIDE_EVERY)

    # Estimate arrival rate from served work plus net queue growth over the interval.
    queue_growth = max(0.0, (obs.waiting - prev_w) / dt) if prev_t is not None else 0.0
    est_rate = obs.running + queue_growth
    mem["prev_t"] = obs.t
    mem["prev_w"] = obs.waiting

    # Drain backlog within a decision interval while keeping ~15% headroom on active rate.
    target_util = 0.85
    drain_rate = obs.waiting / float(DECIDE_EVERY) if obs.waiting > 0 else 0.0
    required_cap = (est_rate / target_util) + drain_rate
    desired = max(MIN_WORKERS, math.ceil(required_cap / max(1e-6, obs.capacity)))

    current = obs.ready + obs.starting
    # Avoid cancelling cold-starting workers while backlog remains.
    if obs.waiting > 0 and desired < current:
        desired = current

    # Cooldown window prevents premature scale-down that would trigger another cold start.
    window = max(15.0, min(30.0, obs.cold_s))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
