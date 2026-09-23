"""Hardware detection + benchmark → the worker's capability vector.

In this sandbox there is no GPU, so workers are assigned a *simulated device
profile* (RTX 4090 / 3090 / 3060 / M3 Max) whose tflops/vram figures are the
real published numbers for that card. A CPU matmul benchmark still runs for
real. On a machine with CUDA, `detect` parses nvidia-smi and reports the
genuine device (the llama.cpp backend would then execute actual workloads —
see the adapter seam in the README).
"""
from __future__ import annotations

import platform
import random
import re
import shutil
import subprocess
import time

from ..common.models import HARDWARE_PROFILES


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    return re.sub(r".*model name\s*:\s*", "", line).strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _cpu_benchmark_gflops(iterations: int = 2, n: int = 96) -> float:
    """Pure-python matmul; returns best-of-N effective GFLOPS. Informational."""
    rng = random.Random(7)
    a = [[rng.random() for _ in range(n)] for _ in range(n)]
    b = [[rng.random() for _ in range(n)] for _ in range(n)]
    best = 0.0
    flops = 2 * n * n * n
    for _ in range(iterations):
        t0 = time.perf_counter()
        for i in range(n):
            ai = a[i]
            for k in range(n):
                ak = ai[k]
                bk = b[k]
                for j in range(n):
                    ai[j] += ak * bk[j]  # in-place row update (cache-friendlier)
        dt = time.perf_counter() - t0
        best = max(best, flops / dt / 1e9)
    return round(best, 2)


def _detect_real_gpu() -> dict | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip().splitlines()
        if not out:
            return None
        name, mib = out[0].split(",")[0], float(out[0].split(",")[1])
        return {"label": name, "vram_gb": round(mib / 1024, 1), "kind": "gpu",
                "tflops": 0.0, "net_mbps": 0, "real": True}
    except Exception:
        return None


def detect(profile: str | None) -> dict:
    """Build the capability vector advertised to the coordinator."""
    cpu_gflops = _cpu_benchmark_gflops()
    real = _detect_real_gpu()
    if real:
        cap = {**real, "tflops": real["tflops"] or 1.0, "net_mbps": real["net_mbps"] or 300}
    elif profile in HARDWARE_PROFILES:
        cap = dict(HARDWARE_PROFILES[profile])
    else:
        cap = dict(HARDWARE_PROFILES["cpu"])
    cap.update({
        "cpu_model": _cpu_model(),
        "cpu_gflops_measured": cpu_gflops,
        "real": bool(real),
        "cores": platform.machine() and __import__("os").cpu_count(),
    })
    return cap
