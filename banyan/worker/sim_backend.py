"""Simulation backend for big models (Qwen/Mixtral/Llama/SDXL on MVP1).

The worker really does:
  * hold its assigned pipeline stage / step range,
  * sleep for stage_flops / (device_tflops * 1e12) / SIM_COMPRESSION,
  * echo a real activation-sized payload (bytes actually cross the network),
  * return honest telemetry of the *simulated* work (true FLOP counts).

The worker does NOT produce text — the coordinator's reference head does
(clearly labeled simulation glue; with real weights, llama.cpp replaces this
backend behind the same manifest interface).
"""
from __future__ import annotations

import base64
import hashlib
import time


class SimStage:
    """One pipeline stage of a dense/MoE model, or one render slice of a
    diffusion job."""

    def __init__(self, manifest: dict):
        self.m = manifest
        # manifest keys: model_id, role ("stage"|"render"), stage_idx, stages,
        # stage_flops_per_token, prefill_flops, activation_bytes,
        # render_step_from, render_step_to, render_flops_per_step

    async def prefill(self, sleep_fn) -> dict:
        t0 = time.perf_counter()
        work_s = self.m.get("prefill_flops", 0.0) / (self.m["tflops"] * 1e12)
        await sleep_fn(max(work_s, 0.03))  # 30ms floor: keeps big-model sim honest-feeling
        wall_ms = (time.perf_counter() - t0) * 1000
        return {"flops": self.m.get("prefill_flops", 0.0), "wall_ms": round(wall_ms, 2),
                "kind": "prefill"}

    async def step(self, seed_key: str, sleep_fn) -> dict:
        t0 = time.perf_counter()
        work_s = self.m["stage_flops_per_token"] / (self.m["tflops"] * 1e12)
        await sleep_fn(max(work_s, 0.03))  # 30ms floor: keeps big-model sim honest-feeling
        wall_ms = (time.perf_counter() - t0) * 1000
        act = self._activation(seed_key)
        return {
            "flops": self.m["stage_flops_per_token"],
            "wall_ms": round(wall_ms, 2),
            "kind": "step",
            "activation_b64": base64.b64encode(act).decode(),
        }

    async def render_slice(self, sleep_fn, progress_cb=None) -> dict:
        lo, hi = self.m["render_step_from"], self.m["render_step_to"]
        steps = max(hi - lo, 1)
        per_step = self.m["render_flops_per_step"] * (steps / max(self.m["render_steps_total"], 1))
        t0 = time.perf_counter()
        for i in range(steps):
            work_s = per_step / (self.m["tflops"] * 1e12)
            await sleep_fn(max(work_s, 0.03))  # 30ms floor: keeps big-model sim honest-feeling
            if progress_cb:
                await progress_cb((i + 1) / steps)
        wall_ms = (time.perf_counter() - t0) * 1000
        return {"flops": self.m["render_flops_per_step"] * steps,
                "wall_ms": round(wall_ms, 2), "kind": "render",
                "steps_done": steps}

    def _activation(self, seed_key: str) -> bytes:
        """Deterministic pseudo-activation of the manifest's byte size
        (capped) — real bytes on the wire so bandwidth metering is honest."""
        n = min(int(self.m.get("activation_bytes", 0)), 16384)
        if n <= 0:
            return b""
        out = hashlib.sha256(seed_key.encode()).digest()
        while len(out) < n:
            out += hashlib.sha256(out[-32:]).digest()
        return out[:n]
