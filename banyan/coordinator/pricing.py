"""Compute-based pricing (DESIGN §7).

price_BCU = compute_flops/1e12
          + distributed overhead (real activation bytes × hops)
          + verification reserve (≤5% law)
          × utilization price multiplier.
"""
from __future__ import annotations

from ..common.models import ModelSpec, job_bcu, image_bcu


class Pricing:
    # network cost expressed in flops-per-byte shipped between stages
    FLOPS_PER_NETWORK_BYTE = 1500.0
    VERIFY_RESERVE = 0.02       # the ≤5% verification budget law
    MAX_ACTIVATION_BYTES = 16384

    def __init__(self, utilization_fn, price_multiplier_fn):
        self._util = utilization_fn
        self._mult = price_multiplier_fn

    def utilization(self) -> float:
        return self._util()

    def multiplier(self) -> float:
        return self._mult()

    def estimate(self, spec: ModelSpec, in_tokens: int, out_tokens: int,
                 hops: int = 1, modality: str | None = None) -> dict:
        if spec.modality == "image" or (modality or spec.modality) == "image":
            compute = image_bcu(spec)
        else:
            compute = job_bcu(spec, in_tokens, out_tokens)
        activation_bytes = self.MAX_ACTIVATION_BYTES
        network = (hops - 1) * (in_tokens + out_tokens) * activation_bytes \
            * self.FLOPS_PER_NETWORK_BYTE / 1e12
        overhead = network + compute * 0.03          # scheduling/retry overhead
        verify = (compute + overhead) * self.VERIFY_RESERVE
        total = compute + overhead + verify
        mult = self.multiplier()
        pts = max(round(total * mult, 2), 0.01)   # TinyLM jobs hit the floor
        return {
            "model": spec.id,
            "compute_bcu": round(compute, 3),
            "network_bcu": round(network, 3),
            "overhead_bcu": round(overhead, 3),
            "verify_bcu": round(verify, 3),
            "bcu_total": round(total, 3),
            "utilization": round(self._util(), 3),
            "price_multiplier": round(mult, 3),
            "pts_estimate": pts,
        }
