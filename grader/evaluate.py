"""Public self-check.  FROZEN.  Prints an ESTIMATE of the scripted (D) points.

The official run adds hidden trace seeds for the autoscaler, re-runs demo_spawn and shard on
a clean machine, and a TA scores the judged (J) points and a 2-minute oral on one of your numbers.
"""
from __future__ import annotations

import statistics
import subprocess
import sys

from grader.thresholds import infer_speedup_floor, train_speedup_floor
from lab.common import RESULTS, ROOT, SUBMISSION, read_json, write_json

PUBLIC_SEEDS = [11, 12, 13]


def _s1(pts):
    runs = {p.stem.removeprefix("bench_"): read_json(p) for p in (RESULTS / "s1").glob("bench_*.json")} \
        if (RESULTS / "s1").exists() else {}
    base = runs.get("baseline")
    pts["s1.baseline valid on a GPU"] = (3, 3 if base and base.get("valid") else 0)
    good = [r for t, r in runs.items() if t != "baseline" and r.get("valid") and r.get("infer", {}).get("agreement_ok")]
    pts["s1.≥3 optimised runs, predictions unchanged"] = (6, min(6, 2 * len(good)))
    if base and good and base.get("infer"):
        gpu = base["fingerprint"].get("gpu")
        bi = max(r["infer"]["img_s"] for r in good) / base["infer"]["img_s"]
        pts[f"s1.infer speed-up {bi:.2f}× (floor {infer_speedup_floor(gpu)}× for {gpu})"] = \
            (8, 8 if bi >= infer_speedup_floor(gpu) else round(8 * bi / infer_speedup_floor(gpu)))
        tr = [r for r in good if r.get("train")]
        if tr and base.get("train"):
            bt = max(r["train"]["img_s"] for r in tr) / base["train"]["img_s"]
            guard = all(r["train"]["loss_tail_mean"] <= 1.15 * base["train"]["loss_tail_mean"] for r in tr)
            pts[f"s1.train speed-up {bt:.2f}×, loss not worse"] = \
                (4, 4 if bt >= train_speedup_floor(gpu) and guard else (2 if guard else 0))
        cons = all(sum(r["infer"]["per_batch_ms"]) / 1000 <= sum(r["infer"]["batch_sizes"]) / r["infer"]["img_s"] * 1.02
                   for r in good)
        pts["s1.timings internally consistent"] = (2, 2 if cons else 0)
    s1 = RESULTS / "s1.json"
    pts["s1.results/s1.json exported from a real run"] = (2, 2 if s1.exists() and read_json(s1).get("valid") else 0)
    for f in ["STACK.md", "OPTIMISE.md"]:
        pts[f"s1.submission/s1/{f} present (TA reads it)"] = (0, 0) if not (SUBMISSION / "s1" / f).exists() else (0, 0)


def _s2(pts):
    m, pred = RESULTS / "s2" / "matrix.json", SUBMISSION / "s2" / "predictions.yaml"
    if m.exists() and pred.exists():
        mm = read_json(m)
        pts["s2.predictions saved before measuring"] = (3, 3 if mm["predictions_mtime"] <= mm["time"] else 0)
        ok = sum(v is not None for v in mm["seconds"].values())
        pts[f"s2.matrix: {ok}/12 cells ran"] = (6, round(6 * ok / 12))
    else:
        pts["s2.predictions + matrix"] = (9, 0)
    r = subprocess.run([sys.executable, "-m", "lab.s2.demo_spawn"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    pts["s2.demo_spawn runs under spawn"] = (3, 3 if r.returncode == 0 else 0)
    from lab.s2.distdata import run as shard_run
    sh = shard_run(4)
    pts["s2.shard: every parcel exactly once"] = (4, 4 if sh["missing"] == 0 and sh["duplicates"] == 0 else 0)
    pts[f"s2.shard: imbalance {sh['imbalance']:.2f}× (≤ 1.25)"] = (3, 3 if sh["imbalance"] <= 1.25 and sh["missing"] == 0 else 0)
    from lab.s2 import policy as P
    from lab.s2.sim import replay
    ref = read_json(ROOT / "grader" / "reference_costs.json")["costs"]
    try:
        score, lines = 0.0, []
        for key, rc in ref.items():
            seed, cold = (int(x) for x in key.split("/"))
            a, b = replay(P.policy_cpu, seed, float(cold)), replay(P.policy_queue, seed, float(cold))
            ratio = b["cost"] / rc
            score += 1.0 if ratio <= 1.25 and b["cost"] < a["cost"] else (0.5 if ratio <= 2.0 else 0.0)
            lines.append(f"{ratio:.2f}")
        pts[f"s2.queue policy cost vs reference on public seeds (×{', ×'.join(lines)}; ≤ ×1.25 = full)"] = \
            (8, round(8 * score / len(ref)))
    except NotImplementedError:
        pts["s2.queue policy implemented"] = (8, 0)
    sc = RESULTS / "s2" / "scale_w1_processes.json"
    if sc.exists():
        secs = {int(k): v for k, v in read_json(sc)["seconds"].items()}
        ns = sorted(secs)
        eff = [secs[ns[0]] * ns[0] / secs[n] / n for n in ns]
        pts["s2.w1 scaling curve measured (efficiency shape checked by TA)"] = (3, 3 if len(ns) >= 3 else 1)
    else:
        pts["s2.w1 scaling curve measured"] = (3, 0)


def _s3(pts):
    from lab.s3.check import evaluate
    res = evaluate()
    n = sum(ok for _, ok, _ in res)
    pts[f"s3.consistency checks {n}/{len(res)}"] = (12, round(12 * n / max(1, len(res))))


def _frozen_ok() -> list[str]:
    import hashlib
    bad = []
    for line in (ROOT / "FROZEN.sha256").read_text().splitlines():
        h, f = line.split(maxsplit=1)
        if hashlib.sha256((ROOT / f.strip()).read_bytes()).hexdigest() != h:
            bad.append(f.strip())
    return bad


def main() -> None:
    pts: dict[str, tuple[int, int]] = {}
    bad = _frozen_ok()
    if bad:
        print("FROZEN files changed — the official run scores this submission 0:", ", ".join(bad))
    for f in (_s1, _s2, _s3):
        try:
            f(pts)
        except Exception as e:  # noqa: BLE001
            pts[f"{f.__name__} crashed: {type(e).__name__}: {e}"] = (0, 0)
    from run import BAD, BOLD, DIM, OK, bar
    print(BOLD("\nPublic self-check · scripted points only (estimate)"))
    tot = got = 0
    for k, (mx, g) in pts.items():
        if mx == 0:
            continue
        tot += mx; got += g
        mark = OK("✓") if g == mx else (BAD("✗") if g == 0 else "◐")
        print(f"  {mark} {g:2d}/{mx:<2d} {k}")
    print(f"\n  {bar(got, tot)} {got}/{tot} scripted   " + DIM("+ 33 judged by TA (RUBRIC.md) + up to 10 bonus"))
    write_json(RESULTS / "score_public.json", {k: {"max": m, "got": g} for k, (m, g) in pts.items()} | {"total": [got, tot]})
