# 🌳 BANYAN — many roots, one mind

**A decentralized AI network where people share idle GPU/CPU/VRAM, get verified for useful
compute, earn points, and spend those points on AI.**

> Full architecture & economics: **[DESIGN.md](DESIGN.md)**. This repo contains the **MVP 1**
> implementation — the entire protocol loop, running live on ordinary machines.

---

## 🚀 Run it in GitHub Codespaces (zero setup)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/CuriousGuy1729/GOFar?quickstart=1)

1. Click the badge (or **Code → Codespaces → Create codespace** on the repo). The
   devcontainer installs deps and prepares the corpus automatically (~30 s).
2. Run the VS Code task **▶ "🌳 Start Banyan network"** (Ctrl/Cmd+Shift+P → *Tasks: Run Task*),
   or in any terminal:
   ```bash
   python scripts/boot_demo.py
   ```
3. Port **8080** is forwarded automatically and opens the Studio in your browser.
   Port **9001** (worker plane) is forwarded silently — workers inside the codespace
   connect via `localhost:9001`; to join a worker from *your own laptop*, forward it
   over SSH: `ssh -L 9001:localhost:9001 <codespace-name>` and point
   `banyand --coord localhost:9001` at it.

Other useful tasks: **🧪 Run unit tests**, **＋ Start one extra worker (cheat mode)** —
or hit F5 to debug the coordinator / a worker with breakpoints.

---

## Run it locally

```bash
pip install -r requirements.txt        # fastapi + uvicorn only
python scripts/boot_demo.py            # boots coordinator + 4 workers
# open http://localhost:8080
```

What boots:

| Piece | What it is |
|---|---|
| Coordinator | HTTP API + web UI on `:8080`, worker plane (TCP JSON-lines) on `:9001` |
| `rtx4090-01` | worker owned by the `demo` account — **its earnings flow into your balance** |
| `rtx3090-02`, `rtx3060-03`, `m3max-04` | independent worker processes (separate OS processes, real TCP) |

Then, in the Studio: pick **TinyLM-MoE** (really executed) or a big model
(timing-simulated), type a prompt, hit **Generate**, and watch tokens route through the pool.

## The three demos (do these in order)

1. **Collective inference** — run `Llama 3.3 70B Q4`: it needs **40 GB VRAM**, no single
   worker qualifies, the scheduler assembles a 2-stage pipeline (4090 + 3090) and streams
   tokens through both stages, activation bytes crossing the wire per token. Then run an
   **image** — the 30 denoising steps are split data-parallel across two workers.
2. **Fault tolerance** — hit **Generate** on a long 70B job and click **kill** on a worker
   mid-decode: the stage's manifest is re-shipped to a replacement, the cluster rewires, and
   the job completes. (Soft-kills are even cooler: the worker loses its socket, reconnects,
   and resumes with its assignment intact.)
3. **Verification catches fraud** — click **＋ add CHEATER**, run a **TinyLM-MoE** job, and
   watch the L2 layer re-execute sampled steps against the reference model: the cheater
   scores 8/8 mismatches, gets **slashed** (points burned, reputation 1.0 → 0.7), and the
   user is **refunded in full** — the network absorbs fraud, users never pay for unverified
   output.

## What is real vs simulated (honesty box)

| Real in this repo | Simulated |
|---|---|
| Worker daemons as **separate processes** over real TCP | GPU math of big models (timing derived from true FLOP tables ÷ device tflops, wall-clock compressed 40×) |
| Model **sharding**: TinyLM-MoE weights split 4 ways, shipped to workers per job | Big-model *text* (comes from a reference n-gram head — labeled glue) |
| **MoE routing**: every token's context hashes to exactly one expert worker | Image/video pixels (SVG placeholder) |
| **Pipeline stages** with real activation-sized payloads per step | Hardware (profiles use real published 4090/3090/3060/M3 specs; a real GPU is auto-detected if present) |
| **Metering**: kernel-honest FLOP accounting → BCU | — |
| **Verification**: L0 telemetry bands + **L2 exact re-execution** (deterministic seeds) | L1 fingerprints (TOPLOC-style), TEE, zkML — roadmap, see DESIGN §8 |
| **Ledger**: append-only, hash-chained, tamper-evident JSONL; escrow → burn/mint/slash | Blockchain anchoring (MVP5); points are non-transferable by design |
| **Pricing engine**: FLOP tables + network overhead + verify reserve × utilization multiplier | — |
| **Failover**: re-ship shard/manifest, cluster rewire, soft-reconnect resume | — |

**TinyLM-MoE is the reference implementation**: a real model (4-expert n-gram mixture trained
on the project's own design doc) executed genuinely across worker processes — shard
distribution, per-token expert routing, activation traffic, deterministic verification, and
fraud detection all actually happen. It exists so the protocol can be *proven* on any machine,
no GPU required.

## Architecture (MVP1)

```
                 web UI / API  (:8080)                worker plane (:9001, TCP JSON-lines)
                        │                                      │
                 COORDINATOR ──── scheduler ── pricing ── verifier ── ledger (hash chain)
                        │                                      │
      ┌─────────────────┼──────────────┬───────────────────┬──┴──────────┐
      ▼                 ▼              ▼                   ▼             ▼
 rtx4090-01        rtx3090-02      rtx3060-03          m3max-04     cheater-99 (opt)
 expert #0         expert #1       expert #2/#3        expert #3    fake results →
 (TinyLM shard)    (TinyLM shard)  (or pipeline stage) (or stage)   slashed by L2
```

- **Job flow**: estimate → escrow → assemble cluster (VRAM/throughput gates) → ship
  shards/manifests → prefill → decode (token-by-token routing / stage pipeline) →
  verify (L0 always, L2 sampled) → settle (burn user, mint workers × governor × reputation)
  → release workers.
- **Economy knobs** (live in the header): utilization `U`, price multiplier `1+max(0,U−0.8)×2`,
  emission governor `0.7 / 1.0 / 1.25` by band, burn/mint ratio from the ledger.

## Unit tests

```bash
python -m tests.test_core      # 10 tests: sharding↔reference equivalence, ledger tamper
                               # detection, pricing bands, cheater catch, determinism
```

## Plugging in a real GPU (the adapter seam)

Big models currently use `banyan/worker/sim_backend.py` (`SimStage`). To run real weights:

1. Implement the same manifest interface over llama.cpp / vLLM:
   `load(manifest) → prefill(n_tokens) → step(seed) → {flops, wall_ms, activation}`.
2. Report the real device in `banyan/worker/hardware.py` (nvidia-smi is already parsed).
3. Register the model in `banyan/common/models.py` with `backend="llamacpp"` — the
   scheduler, metering, pricing, verification escrow, and ledger work unchanged.

That is the entire MVP1 → MVP2 path: swap simulated FLOPs for real kernels, then scale the
worker pool.

## Repo map

```
.devcontainer/  one-click Codespaces (deps, corpus, port forwarding, auto-open UI)
banyan/
  common/     protocol.py (wire format, sim constants) · models.py (registry + FLOP tables)
  worker/     daemon.py (banyand) · hardware.py · tiny_lm.py · sim_backend.py
  coordinator/ hub.py (state + plane) · scheduler.py (assembly + orchestration)
               pricing.py · verifier.py · ledger.py · server.py (HTTP + SSE)
web/index.html  single-file UI (studio, pool, ledger — live SSE)
scripts/boot_demo.py · scripts/prepare.py · tests/test_core.py · corpus/extra.txt
.vscode/        tasks (start network / tests / cheater) + debug configs (F5)
```

## Roadmap

MVP 2 (heterogeneous scheduling, LAN cells, KV-cache handoff) → MVP 3 (points dashboard,
reputation) → MVP 4 (permissionless onboarding, TOPLOC fingerprints, federation) →
MVP 5 (marketplace, video, training pilots). Details and exit criteria in **DESIGN.md §14**.

---

*Points are non-transferable by design: the only way to mint them is verified compute, the
only way to burn them is AI usage. No coins, no exchanges — just compute, honestly measured.*
