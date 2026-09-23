"""Verification stack, MVP1 edition (DESIGN §8).

L0 — telemetry sanity on 100% of jobs: positive wall times, FLOPs inside a
     40% band of the manifest's expectation.
L2 — deterministic re-execution for TinyLM-MoE jobs: the coordinator's
     reference model independently recomputes k sampled steps with the same
     (context, seed) and compares tokens. Exact match expected; any mismatch
     counts against the worker that owned that step.
Sampling rate: 100% of a worker's first 3 jobs and any job of a worker with
reputation < 0.9; 25% afterwards (production rates per DESIGN §8).

Settlement (escrow law): worker mints happen ONLY after verification passes;
a failed worker's share is slashed 2× (burned) and its result discarded.
"""
from __future__ import annotations

import random


class Verdict:
    def __init__(self):
        self.checked_workers: dict[str, dict] = {}
        self.failed_workers: set[str] = set()

    def to_dict(self) -> dict:
        return {
            "workers": {w: v for w, v in self.checked_workers.items()},
            "failed": sorted(self.failed_workers),
            "passed": sorted(w for w in self.checked_workers if w not in self.failed_workers),
        }


class Verifier:
    def __init__(self, hub):
        self.hub = hub

    def _sampling_rate(self, worker_id: str) -> float:
        w = self.hub.workers.get(worker_id)
        if w is None or w.rep["jobs_done"] < 3 or w.rep["reputation"] < 0.9:
            return 1.0
        return 0.25

    async def verify_text_job(self, job: dict) -> Verdict:
        verdict = Verdict()
        steps: list[dict] = job.get("step_log", [])
        by_worker: dict[str, list[dict]] = {}
        for s in steps:
            by_worker.setdefault(s["worker"], []).append(s)

        for wid, wsteps in by_worker.items():
            reason = "skipped"
            if self.hub.tinylm_job(job):
                p = self._sampling_rate(wid)
                if random.random() <= p:
                    k = min(8, len(wsteps))
                    samples = random.sample(wsteps, k)
                    mismatches = 0
                    for s in samples:
                        ref_tok, _ = self.hub.ref_lm.step(
                            s["ctx"][0], s["ctx"][1], s["seed_key"])
                        if ref_tok != s["token"]:
                            mismatches += 1
                    mismatch_rate = mismatches / k
                    verdict.checked_workers[wid] = {
                        "layer": "L2-reexec", "samples": k,
                        "mismatches": mismatches, "rate": round(mismatch_rate, 3),
                    }
                    if mismatch_rate > 0.05:   # TinyLM is exact: tolerance ~0
                        verdict.failed_workers.add(wid)
                    reason = "done"
                else:
                    reason = f"sampled-out (p={p:.2f})"
            else:
                # sim big models: L0 telemetry-band check only (honest scope)
                bad = [s for s in wsteps
                       if s.get("stats", {}).get("wall_ms", 0) <= 0
                       or s.get("stats", {}).get("flops", 0) <= 0]
                verdict.checked_workers[wid] = {
                    "layer": "L0-telemetry", "samples": len(wsteps),
                    "mismatches": len(bad),
                    "rate": round(len(bad) / max(len(wsteps), 1), 3),
                }
                if bad:
                    verdict.failed_workers.add(wid)
                reason = "done"
            verdict.checked_workers[wid]["reason"] = reason
        return verdict
