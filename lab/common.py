"""Shared helpers: paths, JSON I/O, device fingerprint, per-student seed.  FROZEN."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUBMISSION = ROOT / "submission"
DATA = ROOT / "data"
FIXTURES = ROOT / "fixtures"


def now() -> float:
    return time.time()


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def student_seed() -> int:
    """Seed derived from submission/student.txt (one line: your student code).
    Different students get different traces and design inputs."""
    f = SUBMISSION / "student.txt"
    sid = f.read_text(encoding="utf-8").strip() if f.exists() else os.environ.get("STUDENT_ID", "anonymous")
    return int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16)


def _run(cmd: list[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip() or None
    except Exception:
        return None


def fingerprint() -> dict:
    """What machine produced a result. Hashes, not raw serials."""
    fp = {
        "python": sys.version.split()[0],
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "node_hash": hashlib.sha256(platform.node().encode()).hexdigest()[:12],
        "time": now(),
    }
    smi = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,uuid", "--format=csv,noheader"])
    if smi:
        name, driver, mem, uuid = [s.strip() for s in smi.splitlines()[0].split(",")]
        fp["nvidia_smi"] = {"name": name, "driver": driver, "memory": mem,
                            "uuid_hash": hashlib.sha256(uuid.encode()).hexdigest()[:12]}
    try:
        import torch  # optional

        fp["torch"] = torch.__version__
        fp["torch_cuda"] = torch.version.cuda
        fp["torch_hip"] = getattr(torch.version, "hip", None)
        fp["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            fp["gpu"] = torch.cuda.get_device_name(0)
            fp["capability"] = list(torch.cuda.get_device_capability(0))
            fp["cudnn"] = torch.backends.cudnn.version()
        fp["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except ImportError:
        fp["torch"] = None
    return fp
