"""Section 3 · design checker.  FROZEN.

Checks that your numbers hold together. It does NOT judge whether the design is good —
a TA does that (see RUBRIC.md). A design can pass every check here and still be weak.
"""
from __future__ import annotations

import math

import yaml

from lab.common import RESULTS, SUBMISSION, read_json

S3 = SUBMISSION / "s3"


def _close(a, b, rel=0.02) -> bool:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-9)


def _walk(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, obj


def evaluate() -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []
    add = lambda name, ok, note="": out.append((name, bool(ok), note))
    dy = S3 / "design.yaml"
    if not dy.exists():
        add("design.yaml exists", False, "copy templates/s3/design.yaml to submission/s3/")
        return out
    d = yaml.safe_load(dy.read_text(encoding="utf-8")) or {}
    add("design.yaml exists", True)
    designs = [p for p in S3.glob("DESIGN*") if p.is_file()]
    add("a DESIGN file in any format", designs, ", ".join(p.name for p in designs) or "DESIGN.md / .pdf / .png / .pptx …")

    app, load = d.get("app") or {}, d.get("load") or {}
    add("app named and described", app.get("name") and app.get("one_line"))
    lam = float(load.get("peak_rps") or 0)
    add("peak load, SLO and the reason for them", lam > 0 and load.get("slo_p95_ms") and load.get("assumption_why"))

    tiers = d.get("tiers") or []
    add("at least 2 tiers", len(tiers) >= 2, f"{len(tiers)} tier(s)")
    for t in tiers:
        n = t.get("name") or "?"
        try:
            lt = lam * float(t.get("load_share", 1))
            need = math.ceil(lt / (float(t["per_replica_rps"]) * float(t["target_util"])))
            add(f"[{n}] replicas_peak = ceil(λ·share / (X·ρ))", int(t.get("replicas_peak", -1)) == need,
                f"you wrote {t.get('replicas_peak')}, formula gives {need}")
            add(f"[{n}] in_flight = λ·W (Little)", _close(t.get("in_flight"), lt * float(t["latency_s"]), 0.10),
                f"you wrote {t.get('in_flight')}, λW = {lt * float(t['latency_s']):.2f}")
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            add(f"[{n}] numeric fields filled", False, "per_replica_rps, target_util, latency_s must be > 0")
        add(f"[{n}] scale signal chosen", t.get("scale_signal"))
        g = t.get("gpu") or {}
        if str(g.get("type", "none")).lower() not in ("none", "", "cpu"):
            add(f"[{n}] GPU per replica is a whole number", isinstance(g.get("per_replica"), int) and g["per_replica"] >= 1)

    ev = d.get("evidence") or {}
    s1p, s2p = RESULTS / "s1.json", RESULTS / "s2.json"
    if s1p.exists():
        s1 = read_json(s1p)
        e1 = ev.get("from_s1") or {}
        add("evidence matches results/s1.json", _close(e1.get("X_gpu_img_s"), s1["X_gpu_img_s"])
            and _close(e1.get("T_cold_s"), s1["T_cold_s"]), "copy X_gpu_img_s and T_cold_s exactly")
    else:
        add("evidence matches results/s1.json", False, "run `python run.py s1 export --tag <best>` first")
    if s2p.exists():
        s2 = read_json(s2p)
        e2 = ev.get("from_s2") or {}
        q = (s2.get("autoscale_queue_sim") or {}).get("p95_wait_s")
        add("evidence matches results/s2.json", q is not None and _close(e2.get("queue_policy_p95_wait_s"), q),
            "copy queue_policy_p95_wait_s from results/s2.json")
    else:
        add("evidence matches results/s2.json", False, "run `python run.py s2 export` first")

    cost = d.get("cost") or {}
    add("cost filled", all(float(cost.get(k) or 0) > 0 for k in ("gpu_hour_usd", "usd_per_1k_requests"))
        or all(str((t.get("gpu") or {}).get("type", "none")).lower() in ("none", "cpu") for t in tiers),
        "GPU-hour price and cost per 1,000 requests")
    fm = [f for f in (d.get("failure_modes") or []) if f.get("what") and f.get("detect") and f.get("respond")]
    add("≥ 3 failure modes with detect + respond", len(fm) >= 3, f"{len(fm)} complete")

    docs = []
    for p in sorted((S3 / "manifests").glob("*.y*ml")) if (S3 / "manifests").exists() else []:
        try:
            docs += [x for x in yaml.safe_load_all(p.read_text(encoding="utf-8")) if x]
        except yaml.YAMLError as e:
            add(f"manifest {p.name} parses", False, str(e).splitlines()[0])
    add("2–4 manifests", 2 <= len(docs) <= 6, f"{len(docs)} document(s)")
    gpu_vals = [v for k, v in (kv for doc in docs for kv in _walk(doc)) if k.endswith("nvidia.com/gpu")]
    add("every nvidia.com/gpu is a whole number", all(isinstance(v, int) or (isinstance(v, str) and v.isdigit()) for v in gpu_vals),
        f"found {gpu_vals}" if gpu_vals else "no GPU requested (fine if your design says why)")
    serving = [doc for doc in docs if doc.get("kind") in ("Deployment", "InferenceService", "StatefulSet", "LeaderWorkerSet")]
    add("a serving manifest has a readinessProbe", any("readinessProbe" in k for doc in serving for k, _ in _walk(doc)))
    return out


def main() -> None:
    from run import BAD, BOLD, DIM, OK   # reuse colours
    res = evaluate()
    print(BOLD("\nSection 3 · consistency checks (the TA judges the design itself)"))
    for name, ok, note in res:
        print(f"  {OK('✓') if ok else BAD('✗')} {name}" + (DIM(f"   — {note}") if note and not ok else ""))
    n = sum(ok for _, ok, _ in res)
    print(f"\n  {n}/{len(res)} checks pass")
