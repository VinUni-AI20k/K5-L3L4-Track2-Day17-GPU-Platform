"""LAB 17 · one entry point.   python run.py --help

  check env|local          pre-class checks (GPU notebook / laptop)
  s1 data|profile|bench|report|export
  s2 spawn|matrix|scale|shard|autoscale|export
  s3 check
  status                   where am I?
  grade                    public self-check (not the official score)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from lab.common import FIXTURES, RESULTS, ROOT, SUBMISSION, fingerprint, now, read_json, sha256_file, write_json

USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
if os.name == "nt":
    os.system("")   # enable ANSI on Windows 10+ terminals


def c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if USE_COLOR else s


OK, BAD, DIM, BOLD = (lambda s: c("32", s)), (lambda s: c("31", s)), (lambda s: c("2", s)), (lambda s: c("1", s))


def bar(v: float, vmax: float, width: int = 28) -> str:
    n = 0 if vmax <= 0 else max(0, min(width, round(width * v / vmax)))
    return "█" * n + DIM("·" * (width - n))


def table(rows: list[list], head: list[str]) -> None:
    w = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    print("  " + "  ".join(BOLD(str(h).ljust(w[i])) for i, h in enumerate(head)))
    for r in rows:
        print("  " + "  ".join(str(x).ljust(w[i]) for i, x in enumerate(r)))


# ---------------------------------------------------------------- check
def cmd_check(a):
    if a.what == "env":
        fp = fingerprint()
        write_json(RESULTS / "env.json", fp)
        gpu = fp.get("gpu") or (fp.get("nvidia_smi") or {}).get("name")
        print(BOLD("GPU environment"))
        for k in ["os", "python", "torch", "torch_cuda", "torch_hip", "cudnn", "capability"]:
            print(f"  {k:12s} {fp.get(k)}")
        if fp.get("nvidia_smi"):
            print(f"  {'driver':12s} {fp['nvidia_smi']['driver']}   ({fp['nvidia_smi']['name']}, {fp['nvidia_smi']['memory']})")
        print(("  " + OK("✓ GPU visible to PyTorch: " + str(gpu))) if fp.get("cuda_available")
              else ("  " + BAD("✗ PyTorch sees no CUDA/ROCm GPU.") + " Colab: Runtime → Change runtime type → GPU."))
        print(DIM("  saved results/env.json — you will explain this stack in submission/s1/STACK.md"))
    else:
        print(BOLD("Laptop environment"))
        ok = sys.version_info >= (3, 11)
        print(f"  python {sys.version.split()[0]:10s} " + (OK("✓") if ok else BAD("✗ need ≥ 3.11")))
        r = subprocess.run([sys.executable, "-m", "lab.s2.spawncheck"], cwd=ROOT,
                           capture_output=True, text=True, timeout=60)
        spawn_ok = r.stdout.strip() == "285"
        print("  spawn pool     " + (OK("✓") if spawn_ok else BAD("✗ " + r.stderr.strip()[-200:])))
        from lab.s2.measure import IOServer
        from lab.s2.workloads import w3_remote_call
        try:
            with IOServer():
                w3_remote_call(1, latency_ms=5)
            io_ok = True
        except Exception as e:  # noqa: BLE001
            io_ok = False
            print("  " + BAD(f"✗ local IO server: {e}  (try another port: set LAB_PORT=29171)"))
        if io_ok:
            print("  local IO server " + OK("✓"))
        write_json(RESULTS / "local.json", fingerprint() | {"spawn_ok": spawn_ok, "io_ok": io_ok, "py_ok": ok})


# ---------------------------------------------------------------- s1
def cmd_s1(a):
    if a.what == "data":
        from lab.s1.prepare_data import main
        return main()
    from lab.s1 import bench as B
    if a.what == "profile":
        return B.profile(a.tag, dev=a.dev)
    if a.what == "bench":
        return B.bench(a.tag, dev=a.dev, only=a.only)
    runs = {p.stem.removeprefix("bench_"): read_json(p) for p in sorted((RESULTS / "s1").glob("bench_*.json"))}
    if a.what == "report":
        if not runs:
            return print("no runs yet: python run.py s1 bench --tag baseline")
        base = runs.get("baseline")
        mx = max(r.get("infer", {}).get("img_s", 0) for r in runs.values())
        mt = max(r.get("train", {}).get("img_s", 0) for r in runs.values())
        print(BOLD("\nTRAIN img/s"))
        for tag, r in runs.items():
            v = r.get("train", {}).get("img_s", 0)
            sp = f"{v / base['train']['img_s']:.2f}×" if base and base.get("train") else ""
            print(f"  {tag:14s} {bar(v, mt)} {v:8.0f}  {sp}")
        print(BOLD("\nINFER img/s"))
        for tag, r in runs.items():
            i = r.get("infer", {})
            v = i.get("img_s", 0)
            sp = f"{v / base['infer']['img_s']:.2f}×" if base and base.get("infer") else ""
            flag = "" if i.get("agreement_ok", True) else BAD("  ✗ predictions changed")
            print(f"  {tag:14s} {bar(v, mx)} {v:8.0f}  {sp}  p95 {i.get('p95_ms', 0):6.2f} ms  "
                  f"cold {i.get('cold_start_s', 0):5.1f}s{flag}")
        bad = [t for t, r in runs.items() if not r.get("valid")]
        if bad:
            print(BAD(f"\n  runs not on a GPU (dev only, not graded): {', '.join(bad)}"))
        return
    if a.what == "export":
        r = runs.get(a.tag) or sys.exit(f"no run with tag {a.tag}")
        i = r["infer"]
        out = {"source": f"bench_{a.tag}.json", "gpu": r["fingerprint"].get("gpu"), "valid": r["valid"],
               "X_gpu_img_s": i["img_s"], "batch": i["batch"], "p50_ms": i["p50_ms"], "p95_ms": i["p95_ms"],
               "T_cold_s": i["cold_start_s"], "time": now()}
        write_json(RESULTS / "s1.json", out)
        print(json.dumps(out, indent=2))


# ---------------------------------------------------------------- s2
def _cold_s() -> tuple[float, str]:
    p = RESULTS / "s1.json"
    if p.exists():
        return float(read_json(p)["T_cold_s"]), "results/s1.json"
    return float(read_json(FIXTURES / "s1_example.json")["T_cold_s"]), "fixtures/s1_example.json (fallback)"


def cmd_s2(a):
    from lab.s2 import measure as M
    if a.what == "spawn":
        r = subprocess.run([sys.executable, "-m", "lab.s2.demo_spawn"], cwd=ROOT, capture_output=True, text=True, timeout=60)
        print(r.stdout[-1500:]); print(BAD(r.stderr[-1500:]) if r.returncode else OK("✓ demo_spawn ran cleanly"))
        return
    if a.what == "matrix":
        pred = SUBMISSION / "s2" / "predictions.yaml"
        if not pred.exists():
            sys.exit("Write submission/s2/predictions.yaml FIRST (template in templates/s2/). Predict, then measure.")
        n = a.n or M.cores()
        modes = ["sequential", "threads", "processes", "async"]
        res = {}
        with M.IOServer():
            for w in ["w1", "w2", "w3"]:
                for m in modes:
                    try:
                        res[f"{w}/{m}"] = M.time_one(w, m, n)
                    except Exception as e:  # noqa: BLE001
                        res[f"{w}/{m}"] = None
                        print(BAD(f"  {w}/{m}: {type(e).__name__}: {str(e)[:120]}"))
        print(BOLD(f"\nspeed-up vs sequential, n={n} workers (higher is better)"))
        for w in ["w1", "w2", "w3"]:
            seq = res[f"{w}/sequential"]
            for m in modes:
                v = res[f"{w}/{m}"]
                s = (seq / v) if (seq and v) else 0
                print(f"  {w} {m:11s} {bar(s, n)} " + (f"{s:5.2f}×  ({v:.2f}s)" if v else BAD("failed")))
            print()
        write_json(RESULTS / "s2" / "matrix.json", {"n": n, "seconds": res, "time": now(), "fingerprint": fingerprint(),
                                                    "predictions_sha": sha256_file(pred)[:16],
                                                    "predictions_mtime": pred.stat().st_mtime})
        return
    if a.what == "scale":
        ns = [int(x) for x in a.ns.split(",")]
        with M.IOServer():
            secs = {n: M.time_one(a.w, a.mode, n) for n in ns}
        base = secs[ns[0]] * ns[0] if ns[0] != 1 else secs[1]
        print(BOLD(f"\n{a.w} · {a.mode} · speed-up S(n) and efficiency S(n)/n"))
        for n in ns:
            s = base / secs[n]
            print(f"  n={n:2d} {bar(s, max(ns))} S={s:5.2f}  eff={s / n:4.0%}  ({secs[n]:.2f}s)")
        write_json(RESULTS / "s2" / f"scale_{a.w}_{a.mode}.json", {"w": a.w, "mode": a.mode, "seconds": secs,
                                                                  "time": now(), "fingerprint": fingerprint()})
        return
    if a.what == "shard":
        from lab.s2.distdata import run
        r = run(a.n or 4)
        print(BOLD(f"\n{r['total']} parcels over {r['n']} processes"))
        for k in sorted(r["per_worker"]):
            print(f"  rank {k}  {bar(r['per_worker'][k], r['total'] / r['n'] * 2)} {r['per_worker'][k]:5d}")
        good = r["duplicates"] == 0 and r["missing"] == 0
        print(f"\n  processed once {r['processed_once']}   duplicates {r['duplicates']}   missing {r['missing']}   "
              f"imbalance {r['imbalance']:.2f}× (1.00 = perfect)   " + (OK("✓ correct") if good else BAD("✗ wrong")))
        write_json(RESULTS / "s2" / "shard.json", r | {"time": now()})
        return
    if a.what == "autoscale":
        from lab.s2 import policy as P
        cold, src = _cold_s()
        pol = P.POLICIES[a.policy]
        seed = a.seed if a.seed is not None else 1000 + (__import__("lab.common").common.student_seed() % 1000)
        print(DIM(f"cold start {cold:.1f}s from {src} · trace seed {seed}"))
        if a.live:
            from lab.s2.cluster import run_live
            r = run_live(pol, seed, cold, seconds=a.seconds)
        else:
            from lab.s2.sim import replay
            r = replay(pol, seed, cold)
            mx = max(x["waiting"] for x in r["timeline"]) or 1
            for row in r["timeline"][::3]:
                print(f"  t={row['t']:3d} waiting {bar(row['waiting'], mx, 24)} {row['waiting']:5d}  "
                      + "▮" * row["ready"] + DIM("▯" * row["starting"]) + f"  cpu {row['cpu']:.0%}")
        print(BOLD(f"\n  policy={a.policy}  p95 wait {r['p95_wait_s']:.1f}s  worker-seconds {r['worker_seconds']:.0f}"))
        write_json(RESULTS / "s2" / f"autoscale_{a.policy}_{'live' if a.live else 'sim'}.json", r | {"time": now()})
        return
    if a.what == "export":
        out = {"time": now()}
        for f in ["matrix", "scale_w1_processes", "shard", "autoscale_cpu_sim", "autoscale_queue_sim",
                  "autoscale_cpu_live", "autoscale_queue_live"]:
            p = RESULTS / "s2" / f"{f}.json"
            if p.exists():
                d = read_json(p); d.pop("timeline", None); out[f] = d
        write_json(RESULTS / "s2.json", out)
        print(OK("✓ results/s2.json"), ", ".join(k for k in out if k != "time"))


# ---------------------------------------------------------------- s3 / status / grade
def cmd_s3(a):
    from lab.s3.check import main
    main()


def cmd_status(a):
    def has(p): return (ROOT / p).exists()
    rows = [
        ("pre", "env.json (GPU notebook)", has("results/env.json")),
        ("pre", "local.json (laptop)", has("results/local.json")),
        ("s1", "baseline measured", has("results/s1/bench_baseline.json")),
        ("s1", "profile captured", any((RESULTS / "s1").glob("profile_*_summary.json")) if (RESULTS / "s1").exists() else False),
        ("s1", "≥ 3 optimised runs", len(list((RESULTS / "s1").glob("bench_*.json"))) >= 4 if (RESULTS / "s1").exists() else False),
        ("s1", "STACK.md + OPTIMISE.md", has("submission/s1/STACK.md") and has("submission/s1/OPTIMISE.md")),
        ("s1", "results/s1.json exported", has("results/s1.json")),
        ("s2", "predictions written first", has("submission/s2/predictions.yaml")),
        ("s2", "matrix measured", has("results/s2/matrix.json")),
        ("s2", "shard correct", has("results/s2/shard.json") and read_json(RESULTS / "s2/shard.json").get("missing") == 0
         and read_json(RESULTS / "s2/shard.json").get("duplicates") == 0),
        ("s2", "queue policy replayed", has("results/s2/autoscale_queue_sim.json")),
        ("s2", "results/s2.json exported", has("results/s2.json")),
        ("s3", "design.yaml", has("submission/s3/design.yaml")),
        ("s3", "DESIGN (any format)", any((SUBMISSION / "s3").glob("DESIGN*")) if (SUBMISSION / "s3").exists() else False),
    ]
    print(BOLD("\nLAB 17 · progress"))
    cur = None
    for sec, label, done in rows:
        if sec != cur:
            print(DIM(f"  ── {sec} ──")); cur = sec
        print(f"   {OK('●') if done else DIM('○')} {label}")
    n = sum(d for *_, d in rows)
    print(f"\n  {bar(n, len(rows))} {n}/{len(rows)}")


def cmd_grade(a):
    from grader.evaluate import main
    main()


def main():
    ap = argparse.ArgumentParser(prog="run.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check"); p.add_argument("what", choices=["env", "local"]); p.set_defaults(f=cmd_check)
    p = sub.add_parser("s1"); p.add_argument("what", choices=["data", "profile", "bench", "report", "export"])
    p.add_argument("--tag", default="baseline"); p.add_argument("--dev", action="store_true")
    p.add_argument("--only", choices=["train", "infer"]); p.set_defaults(f=cmd_s1)
    p = sub.add_parser("s2"); p.add_argument("what", choices=["spawn", "matrix", "scale", "shard", "autoscale", "export"])
    p.add_argument("--n", type=int); p.add_argument("--ns", default="1,2,4,8"); p.add_argument("--w", default="w1")
    p.add_argument("--mode", default="processes"); p.add_argument("--policy", default="cpu", choices=["cpu", "queue"])
    p.add_argument("--live", action="store_true"); p.add_argument("--seed", type=int); p.add_argument("--seconds", type=int, default=60)
    p.set_defaults(f=cmd_s2)
    p = sub.add_parser("s3"); p.add_argument("what", choices=["check"]); p.set_defaults(f=cmd_s3)
    sub.add_parser("status").set_defaults(f=cmd_status)
    sub.add_parser("grade").set_defaults(f=cmd_grade)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
