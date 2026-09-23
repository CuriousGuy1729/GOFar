"""Model registry with real-world specs and the FLOP tables that drive pricing.

BCU (Banyan Compute Unit) = 10**12 FLOP-equivalents of verified work.
LLM FLOPs ~ 2 * active_params * tokens (standard approximation, incl. prefill).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class ModelSpec:
    id: str
    name: str
    arch: str            # "moe_toymodel" | "dense" | "moe" | "diffusion"
    modality: str        # "text" | "image" | "video"
    params_b: float      # total parameters (billions)
    active_params_b: float
    quant: str
    vram_gb: float       # VRAM needed to host (whole model)
    license: str
    context: int
    backend: str = "sim"          # "tinylm" (really executed) | "sim" | "llamacpp"
    experts: int = 0              # for MoE routing
    flops_per_image: float = 0.0  # image models: FLOPs at default settings
    available: bool = True        # False => roadmap (MVP5), UI-locked
    hidden: int = 4096            # hidden size (activation bytes = hidden*2)
    blurb: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


REGISTRY: dict[str, ModelSpec] = {
    "tinylm-moe": ModelSpec(
        id="tinylm-moe",
        name="TinyLM-MoE 4×n-gram",
        arch="moe_toymodel",
        modality="text",
        params_b=0.000001,
        active_params_b=0.000001,
        quant="int8-counts",
        vram_gb=0.01,
        license="MIT (built-in reference model)",
        context=2,
        backend="tinylm",
        experts=4,
        blurb="The ONLY model that is really executed in MVP1: a 4-expert "
              "n-gram mixture, sharded across workers, routed per token, "
              "verified by exact re-execution. The reference implementation "
              "of the whole protocol.",
    ),
    "qwen3-32b-q4": ModelSpec(
        id="qwen3-32b-q4",
        name="Qwen3 32B (Q4_K_M)",
        arch="dense",
        modality="text",
        params_b=32.0,
        active_params_b=32.0,
        quant="Q4_K_M",
        vram_gb=19.5,
        license="Apache-2.0",
        context=32768,
        hidden=8192,
        blurb="Dense 32B. Fits a single 24 GB GPU; a laptop pool must cluster.",
    ),
    "mixtral-8x7b-q4": ModelSpec(
        id="mixtral-8x7b-q4",
        name="Mixtral 8x7B (Q4)",
        arch="moe",
        modality="text",
        params_b=46.7,
        active_params_b=12.9,
        quant="Q4_0",
        vram_gb=26.0,
        license="Apache-2.0",
        context=32768,
        hidden=4096,
        experts=8,
        blurb="Sparse MoE: ~13B active params per token — cheap tokens, "
              "47B knowledge. The WAN-friendly architecture.",
    ),
    "llama-3.3-70b-q4": ModelSpec(
        id="llama-3.3-70b-q4",
        name="Llama 3.3 70B (Q4_K_M)",
        arch="dense",
        modality="text",
        params_b=70.0,
        active_params_b=70.0,
        quant="Q4_K_M",
        vram_gb=40.0,
        license="Llama 3.3 Community",
        context=32768,
        hidden=8192,
        blurb="The 300-GB-style showcase: never fits one consumer GPU — "
              "the scheduler MUST assemble a multi-worker pipeline.",
    ),
    "sdxl": ModelSpec(
        id="sdxl",
        name="Stable Diffusion XL (img2img-off)",
        arch="diffusion",
        modality="image",
        params_b=6.9,
        active_params_b=6.9,
        quant="fp16",
        vram_gb=10.0,
        license="CreativeML Open RAIL++-M",
        context=77,
        flops_per_image=2.5e14,  # ~30 steps @ 1024x1024, order of magnitude
        blurb="Image generation, 30 denoising steps @ 1024px. Steps can be "
              "split across workers (data-parallel render).",
    ),
    "svd-5s": ModelSpec(
        id="svd-5s",
        name="Stable Video Diffusion — 5s clip",
        arch="diffusion",
        modality="video",
        params_b=9.4,
        active_params_b=9.4,
        quant="fp16",
        vram_gb=24.0,
        license="Stability AI Community",
        context=0,
        flops_per_image=4.0e16,
        available=False,  # MVP5
        blurb="ROADMAP (MVP5): ~40,000 BCUs per 5-second clip. Locked.",
    ),
}


def get(model_id: str) -> ModelSpec:
    return REGISTRY[model_id]


def text_flops(spec: ModelSpec, in_tokens: int, out_tokens: int) -> float:
    """FLOPs for a text generation (prefill + decode), standard 2*N*F approx."""
    return 2.0 * spec.active_params_b * 1e9 * (in_tokens + out_tokens)


def job_bcu(spec: ModelSpec, in_tokens: int, out_tokens: int) -> float:
    return text_flops(spec, in_tokens, out_tokens) / 1e12


def image_bcu(spec: ModelSpec) -> float:
    return spec.flops_per_image / 1e12


# ---- simulated hardware profiles (used when no real GPU exists) -----------
# tflops = *effective* FP16 throughput at realistic MFU, per DESIGN §5.3.
HARDWARE_PROFILES: dict[str, dict] = {
    "rtx4090": {"label": "NVIDIA RTX 4090", "vram_gb": 24, "tflops": 62.0, "net_mbps": 940, "kind": "gpu"},
    "rtx3090": {"label": "NVIDIA RTX 3090", "vram_gb": 24, "tflops": 35.0, "net_mbps": 700, "kind": "gpu"},
    "rtx3060": {"label": "NVIDIA RTX 3060", "vram_gb": 12, "tflops": 16.0, "net_mbps": 300, "kind": "gpu"},
    "m3max":   {"label": "Apple M3 Max (36GB)", "vram_gb": 36, "tflops": 12.0, "net_mbps": 500, "kind": "mps"},
    "cpu":     {"label": "CPU-only", "vram_gb": 0, "tflops": 0.05, "net_mbps": 100, "kind": "cpu"},
}


def price_examples(model_id: str) -> dict:
    """Indicative per-request prices for UI cards (base multiplier)."""
    spec = get(model_id)
    if spec.modality == "text":
        return {
            "short": round(job_bcu(spec, 30, 120), 1),
            "long": round(job_bcu(spec, 400, 1500), 1),
        }
    if spec.modality == "image":
        return {"per_image": round(image_bcu(spec), 1)}
    return {}
