"""Section 1 · frozen benchmark.  FROZEN — do not edit (checked by FROZEN.sha256).

Measures YOUR pipeline (lab/s1/pipeline.py) the same way for everyone:
  * train   one epoch, wall time with device sync, per-step losses
  * infer   pass 1 = cold (prepare + first batch, incl. any compile), pass 2 = timed
            per-batch latency with sync before every clock read, end-to-end img/s
  * guard   predictions must agree with a frozen fp32 reference on the same weights
Raw timings are stored so results can be checked for internal consistency.
"""
from __future__ import annotations

import importlib
import random
import statistics
import time

import numpy as np

from lab.common import DATA, RESULTS, ROOT, fingerprint, now, sha256_file, write_json

AGREEMENT_MIN = 0.98


def _torch():
    import torch
    return torch


def pick_device(dev: bool):
    torch = _torch()
    if torch.cuda.is_available():          # NVIDIA CUDA or AMD ROCm (HIP reports as cuda)
        return torch.device("cuda"), True
    if not dev:
        raise SystemExit("Section 1 needs a GPU (Colab/Kaggle/local). Use --dev only to smoke-test code on CPU/MPS; "
                         "results are marked invalid.")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps"), False
    return torch.device("cpu"), False


def sync(device):
    torch = _torch()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def seed_all(s=17):
    torch = _torch()
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def _pipeline():
    import lab.s1.pipeline as p
    return importlib.reload(p)


def _snapshot(p):
    keys = ["IMAGE_SIZE", "BATCH_SIZE", "INFER_BATCH", "NUM_WORKERS"]
    return {k: getattr(p, k, None) for k in keys} | {"pipeline_sha": sha256_file(ROOT / "lab/s1/pipeline.py")[:16]}


# ---------- frozen fp32 reference (independent of the student's code) ----------
def _reference_preds(state, device, n_limit=None):
    torch = _torch()
    import torchvision
    import torchvision.transforms as T
    from PIL import Image
    d = np.load(DATA / "cifar10k.npz")
    x, n = d["x_test"], len(d["y_test"])
    tf = T.Compose([T.ToTensor(), T.Normalize((0.491, 0.482, 0.447), (0.247, 0.243, 0.262))])
    m = torchvision.models.resnet18(num_classes=10)
    m.load_state_dict(state); m.to(device).eval()
    preds = []
    with torch.no_grad():
        for i in range(0, n, 256):
            xb = torch.stack([tf(Image.fromarray(im).resize((64, 64), Image.BILINEAR)) for im in x[i:i + 256]])
            preds.append(m(xb.to(device)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def run_train(tag: str, dev: bool) -> dict:
    torch = _torch()
    p = _pipeline()
    device, valid = pick_device(dev)
    seed_all()
    model = p.build_model().to(device)
    opt = p.make_optimizer(model)
    loader = p.train_loader()
    sync(device); t0 = time.perf_counter()
    losses = p.train_one_epoch(model, opt, loader, device)
    sync(device); wall = time.perf_counter() - t0
    n = len(loader.dataset)
    tail = losses[int(len(losses) * 0.8):] or losses
    state = {k: v.detach().float().cpu() for k, v in getattr(model, "_orig_mod", model).state_dict().items()}
    torch.save(state, RESULTS / "s1" / f"ckpt_{tag}.pt")
    return {"epoch_s": wall, "img_s": n / wall, "n_images": n, "steps": len(losses),
            "loss_tail_mean": float(np.mean(tail)), "losses": [round(float(l), 4) for l in losses],
            "valid_device": valid, "device": str(device)}


def run_infer(tag: str, dev: bool) -> dict:
    torch = _torch()
    p = _pipeline()
    device, valid = pick_device(dev)
    state = torch.load(RESULTS / "s1" / f"ckpt_{tag}.pt", map_location="cpu", weights_only=True)
    loader = p.infer_loader()

    # pass 1: cold start = load weights + prepare (+compile) + first batch
    sync(device); t0 = time.perf_counter()
    model = p.build_model(); model.load_state_dict(state)
    model = p.prepare_for_inference(model, device)
    it = iter(loader)
    x, _ = next(it)
    _ = p.infer_step(model, x.to(device, non_blocking=True))
    sync(device); cold = time.perf_counter() - t0
    for x, _ in it:
        p.infer_step(model, x.to(device, non_blocking=True))
    sync(device)

    # pass 2: timed
    lat_ms, sizes, preds = [], [], []
    sync(device); t_all = time.perf_counter()
    for x, _ in loader:
        xd = x.to(device, non_blocking=True)
        sync(device); t1 = time.perf_counter()
        logits = p.infer_step(model, xd)
        sync(device); lat_ms.append((time.perf_counter() - t1) * 1000); sizes.append(len(x))
        preds.append(logits.float().argmax(1).cpu())
    sync(device); total = time.perf_counter() - t_all
    preds = torch.cat(preds).numpy()
    ref = _reference_preds(state, device)
    agree = float((preds == ref).mean()) if len(preds) == len(ref) else 0.0
    q = statistics.quantiles(lat_ms, n=20) if len(lat_ms) >= 20 else [max(lat_ms)] * 19
    return {"cold_start_s": cold, "img_s": sum(sizes) / total, "batch": int(statistics.mode(sizes)),
            "p50_ms": statistics.median(lat_ms), "p95_ms": q[18], "per_batch_ms": [round(v, 3) for v in lat_ms],
            "batch_sizes": sizes, "agreement": agree, "agreement_ok": agree >= AGREEMENT_MIN,
            "valid_device": valid, "device": str(device)}


def bench(tag: str, dev: bool = False, only: str | None = None) -> dict:
    (RESULTS / "s1").mkdir(parents=True, exist_ok=True)
    p = _pipeline()
    out = {"tag": tag, "time": now(), "fingerprint": fingerprint(), "config": _snapshot(p)}
    if only in (None, "train"):
        print(f"[s1] train · tag={tag}")
        out["train"] = run_train(tag, dev)
        print(f"     {out['train']['img_s']:.0f} img/s · epoch {out['train']['epoch_s']:.1f}s")
    if only in (None, "infer"):
        print(f"[s1] infer · tag={tag}")
        out["infer"] = run_infer(tag, dev)
        i = out["infer"]
        print(f"     {i['img_s']:.0f} img/s · p50 {i['p50_ms']:.2f} ms · p95 {i['p95_ms']:.2f} ms · "
              f"cold {i['cold_start_s']:.1f}s · agreement {i['agreement']:.3f}")
    out["valid"] = all(out.get(k, {}).get("valid_device", True) for k in ("train", "infer"))
    write_json(RESULTS / "s1" / f"bench_{tag}.json", out)
    return out


def profile(tag: str, dev: bool = False, steps: int = 40) -> None:
    """Evidence, not answers: where does a training step spend its time?"""
    torch = _torch()
    from torch.profiler import ProfilerActivity, profile as tprof, schedule
    p = _pipeline()
    device, _ = pick_device(dev)
    seed_all()
    model = p.build_model().to(device); opt = p.make_optimizer(model)
    dl = p.train_loader()

    def batches():
        while True:
            yield from dl
    loader = batches()
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    wait_s, comp_s = [], []
    import torch.nn.functional as F
    with tprof(activities=acts, schedule=schedule(wait=2, warmup=3, active=steps - 5)) as prof:
        for _ in range(steps):
            t0 = time.perf_counter(); x, y = next(loader); t1 = time.perf_counter()
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y); opt.zero_grad(); loss.backward(); opt.step()
            sync(device); t2 = time.perf_counter()
            wait_s.append(t1 - t0); comp_s.append(t2 - t1); prof.step()
    trace = RESULTS / "s1" / f"trace_{tag}.json"
    prof.export_chrome_trace(str(trace))
    key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
    print(prof.key_averages().table(sort_by=key, row_limit=12))
    w, c = statistics.median(wait_s[5:]), statistics.median(comp_s[5:])
    bar = lambda v, tot: "█" * max(1, round(30 * v / tot))
    print(f"\nper step (median):  waiting for data {w*1000:7.1f} ms  {bar(w, w+c)}")
    print(f"                    move+compute     {c*1000:7.1f} ms  {bar(c, w+c)}")
    print(f"trace: {trace}  (open in chrome://tracing or https://ui.perfetto.dev)")
    print("note: this profiler loop uses the baseline step (fp32), it shows WHERE time goes, not your fixes.")
    write_json(RESULTS / "s1" / f"profile_{tag}_summary.json",
               {"tag": tag, "data_wait_ms": w * 1000, "compute_ms": c * 1000, "time": now(), "device": str(device)})
