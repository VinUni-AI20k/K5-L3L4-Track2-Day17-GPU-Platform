"""Section 2 · stage 5b runner: shard a parcel dataset across N processes.  FROZEN."""
from __future__ import annotations

import multiprocessing as mp
import random
import time

from lab.s2.workloads import w2_checksum

DEPOTS = ["HCM"] * 9 + ["HN"] * 5 + ["DN", "CT", "HP", "NT", "QN", "VT"]   # realistic skew


def parcels(seed: int = 7, n: int = 6000) -> list[str]:
    r = random.Random(seed)
    return [f"{r.choice(DEPOTS)}-{r.randint(1, 80):04d}-{i:07d}" for i in range(n)]


def _worker(rank: int, n: int, ids: list[str], out) -> None:
    import importlib
    shard = importlib.import_module("lab.s2.shard")
    t0 = time.perf_counter()
    mine = [p for p in ids if shard.shard_of(shard.shard_key(p), n) == rank]
    for p in mine:
        w2_checksum(len(p), blocks=1)
    out.put((rank, mine, time.perf_counter() - t0))


def run(n: int = 4) -> dict:
    ctx = mp.get_context("spawn")
    ids = parcels()
    out = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, n, ids, out)) for r in range(n)]
    t0 = time.perf_counter()
    for p in procs:
        p.start()
    got = [out.get() for _ in procs]
    for p in procs:
        p.join()
    wall = time.perf_counter() - t0
    seen: dict[str, int] = {}
    for _, mine, _ in got:
        for p in mine:
            seen[p] = seen.get(p, 0) + 1
    counts = {r: len(m) for r, m, _ in got}
    secs = {r: s for r, _, s in got}
    return {"n": n, "total": len(ids), "processed_once": sum(1 for v in seen.values() if v == 1),
            "duplicates": sum(1 for v in seen.values() if v > 1), "missing": len(ids) - len(seen),
            "per_worker": counts, "per_worker_s": secs, "wall_s": wall,
            "imbalance": max(counts.values()) / max(1, (len(ids) / n))}
