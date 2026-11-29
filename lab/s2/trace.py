"""Seeded traffic traces for the autoscaler (requests per second, one value per second).  FROZEN."""
from __future__ import annotations

import math
import random


def trace(seed: int, seconds: int = 90) -> list[int]:
    """ramp -> burst -> plateau -> idle, with Poisson-ish noise. Shape varies by seed."""
    r = random.Random(seed)
    peak = r.randint(40, 70)
    burst_at = r.randint(25, 40)
    burst_len = r.randint(8, 15)
    out = []
    for t in range(seconds):
        if t < burst_at:
            base = 4 + (peak * 0.45) * t / burst_at
        elif t < burst_at + burst_len:
            base = peak
        elif t < seconds - 20:
            base = peak * 0.55
        else:
            base = 3
        lam = max(0.0, base)
        # Poisson sample (Knuth) for small lam, normal approx for large
        if lam < 30:
            L, k, p = math.exp(-lam), 0, 1.0
            while p > L:
                k += 1
                p *= r.random()
            out.append(k - 1)
        else:
            out.append(max(0, int(r.gauss(lam, math.sqrt(lam)))))
    return out
