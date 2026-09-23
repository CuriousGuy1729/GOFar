# BANYAN — Many Roots, One Mind

**A decentralized AI network where people share idle GPU/CPU/VRAM, get verified for useful
compute, earn Banyan Points, and spend those points on AI — text, image, video, audio.**

> **Naming note:** "Banyan" is a working title. A banyan looks like a forest but is one
> organism — hundreds of prop roots holding up a single giant canopy. That is exactly the
> architecture: thousands of ordinary machines holding up AI models no single machine could run.
>
> **Token note (important):** Per project decision, the native unit — **Banyan Points (BPT)** —
> is an **internal, non-transferable points system**, not a tradable cryptocurrency and not
> affiliated with any existing token. Points are a meter of *useful, verified compute* on this
> network. Section 8 explains why this is a feature, not a limitation.

---

## 0. TL;DR

| Question | Answer |
|---|---|
| What is it? | A network that pools idle consumer GPUs to run AI models — including models too big for any one machine — and pays contributors in points they can spend on AI. |
| What do contributors get? | Banyan Points (BPT), earned **strictly in proportion to verified useful computation**, not time online. |
| What do users do? | Pick a model → type a prompt → hit Generate. The distributed-systems complexity is invisible. Points are deducted based on the compute the request actually required. |
| What's the unit of account? | **1 BCU (Banyan Compute Unit) = 10¹² FLOP-equivalents of verified, quality-normalized work.** Everything (earnings and prices) is denominated in BCUs. |
| Is there a coin? | No. Points live in an append-only, signed, auditable ledger run by the network. Non-transferable. No speculation, no liquidity events — the only thing a point is good for is AI compute. That is deliberate. |
| MVP? | 2–5 GPUs, one open model, a central coordinator, pipeline-parallel inference, and a compute meter — buildable in weeks with off-the-shelf parts (llama.cpp RPC / vLLM / Petals-style sharding). |

**Central thesis:** *Instead of paying for AI with money, contribute compute and earn the
right to use AI.*

---

## 1. The core loop

```
        USER CONTRIBUTES COMPUTE
                 │  (idle GPU/CPU/VRAM, user-set limits)
                 ▼
          VERIFIED COMPUTE
                 │  (spot-checks + fingerprint verification + reputation)
                 ▼
           EARNS POINTS  ────────  Banyan Points (BPT)
                 │                 1,000 BCU verified ≈ 1,000 BPT × quality/reputation weight
                 ▼
           TOKEN BALANCE  ─────── (points ledger; append-only, signed, auditable)
                 │
                 ▼
           SPENDS POINTS  ─────── price = BCU estimate of the request
                 │
                 ▼
              AI COMPUTE
                 │  (single machine OR a cluster assembled on demand)
                 ▼
     Text / Image / Video / Audio
```

The loop closes entirely inside the network: compute is the only way to mint points, and AI
usage is the only way to burn them. Nobody needs a bank account, an exchange, or a wallet.

---

## 2. Why this can work — and where it hurts

**Honest starting position, from the real-world state of the art:**

| Fact | Implication |
|---|---|
| Pipeline-parallel LLM inference over ordinary internet works today. Petals runs 70B–405B models BitTorrent-style across volunteer machines; measured ~0.9–6 tok/s depending on swarm conditions. | The "300 GB model across GPU A/B/C" dream is real but *slow and fragile* over WAN. It's a capability we offer for huge models, not the default path. |
| Tensor parallelism across machines saturates consumer links instantly (vLLM TP=2 across 2.5 GbE: ~1.8 tok/s vs 14 tok/s with NVLink on one box). | We **never** do tensor parallelism over the internet. It's reserved for intra-host (NVLink/PCIe) and co-located racks. |
| Pipeline parallelism survives 1 Gbps (~3–6 tok/s on 70B across machines). | Pipeline + micro-batching is our WAN workhorse. |
| MoE models (e.g. Mixtral-class: ~47B params, ~13B active per token) split beautifully by expert: only the *active* experts' activations cross the wire. | Expert-parallelism is the killer architecture for WAN clusters — big-model quality, small-model traffic. |
| KV-cache streaming/compression (CacheGen-style) ships a context at ~10× smaller size with minor accuracy loss. | Enables cross-machine cache handoff and fast reconnects after worker failure. |
| Verification exists that is dramatically cheaper than re-execution: TOPLOC fingerprints verify an untrusted worker's inference ~100× faster than generating it (used in INTELLECT-2, the first permissionless 32B decentralized training run). zkML (DeepProve) is improving fast (10–158× faster than prior zkML) but is still too heavy for routine use. | Our verification stack: sampling + fingerprint spot-checks as the default, redundancy for high-value jobs, TEE/zk as optional tiers. |
| DePIN token histories (Render's burn-and-mint etc.) show the recurring failure mode: emissions outpace real usage and the token detaches from utility. | We solve it structurally: points are non-transferable, minted only from verified work, burned on use, with emission tied to measured utilization. No secondary market to detach from. |

**The honest sentence we design around:** over a datacenter fabric, collective inference is an
engineering problem; over residential internet it is an *economics and topology* problem. We
win by (a) preferring the cheapest topology that fits the model, (b) clustering by geography
and link quality, and (c) being transparent that giant-model WAN inference is a "slow but
free" tier, not a latency competitor to a paid API.

---

## 3. Architecture overview

```
                    ┌───────────────────────────────┐
                    │      BANYAN CONTROL PLANE      │
                    │  (federated coordinators —     │
                    │   centralized at first,        │
                    │   federated by MVP4)           │
                    │                                │
                    │  • job queue & scheduler       │
                    │  • cluster assembly            │
                    │  • points ledger (append-only, │
                    │    signed, replicated)         │
                    │  • verification service        │
                    │  • model registry & licensing  │
                    │  • reputation store            │
                    └───────┬───────────────┬───────┘
                            │ control/mgmt  │ results/proofs
                            │ (gRPC/QUIC)   │
        ┌───────────────────┼───────────────┼───────────────────┐
        │                   │               │                   │
   ┌────▼────┐         ┌────▼────┐     ┌────▼────┐         ┌────▼────┐
   │ WORKER A│         │ WORKER B│     │ WORKER C│         │ WORKER D│
   │ 4090    │         │ 2×3060  │     │ M3 Max  │         │ 3090    │
   │ 24 GB   │         │ 24 GB   │     │ 36 GB   │         │ 24 GB   │
   └────┬────┘         └────┬────┘     └────┬────┘         └────┬────┘
        │                   │               │                   │
        └────────────── data plane: activation/KV/data streams ──┘
                 (workers in the same cluster talk peer-to-peer)

   CLIENTS (web app / desktop / API) talk only to the control plane.
   They never see workers, shards, retries, or clusters.
```

**Key boundary:** the *control plane* handles money-points, scheduling, identity, and
verification. The *data plane* (bulk tensor traffic) flows worker-to-worker directly, so the
coordinator never becomes a bandwidth bottleneck. AI workloads never touch the ledger — the
ledger only ever sees *settlement records* (who did verified work, who consumed capacity).

### 3.1 Components

| Component | Role |
|---|---|
| **Worker daemon** (`banyand`) | Cross-platform (Win/macOS/Linux) agent: hardware detection, benchmarking, sandboxed execution, telemetry, sandbox + watchdogs enforcing user limits. |
| **Coordinator** | Queue, scheduling, cluster assembly, metering, settlement batching, challenge issuance. Horizontal-scale stateless services over a replicated log (NATS/Redis Streams at MVP scale). |
| **Model registry** | Signed model manifests: architecture, shard map, quantization variants, license class, FLOP tables for pricing, minimum VRAM/link requirements. |
| **Verifier pool** | Independent processes (later, independent operators) that re-execute spot checks and validate fingerprints. Must be cheap enough to run generously. |
| **Points ledger** | Append-only, hash-chained, signed log of mints/burns/escrows. Every entry links to a settlement receipt referencing the verified job. Mirrors to periodic transparency reports. |
| **Client apps** | Web + desktop + API. Chat/image/video UI, balance meter, model picker. |

---

## 4. Collective compute engine

The core scheduling question: *given a model, a request, and the live worker pool, what is the
cheapest execution topology that meets the request's latency/quality bar?*

### 4.1 Topology ladder (preferred, in order)

```
T0  Single machine           model fits in one worker's VRAM budget
        ↓ (too big, or busy)
T1  Intra-host parallel      multi-GPU box: tensor-parallel over NVLink/PCIe
        ↓ (still too big)
T2  LAN cluster              2–10 machines on one LAN / same rack: pipeline (+TP intra-host)
        ↓ (no LAN capacity)
T3  Metro/regional cluster   same-region machines, good links (<40 ms RTT, >300 Mbps):
                             pipeline parallel + micro-batching + KV-cache streaming
        ↓ (still too big)
T4  Global swarm             Petals-style layer distribution; MoE expert-parallelism;
                             "slow but free" tier — used for huge models and batch jobs
```

Scheduling is a cost function, not a preference:

```
score(topology) = expected_latency(request, topology)
                + λ_failure × failure_probability
                + λ_bw × bandwidth_cost
                + λ_warm × (1 - cache_warmth)      // prefer clusters already hosting the model
```

### 4.2 Parallelism playbook (what we use, where, and why)

| Technique | Use in Banyan | Why / why not over WAN |
|---|---|---|
| **Pipeline parallelism (PP)** | **Default for collective inference.** Layers split contiguously across workers; activations shipped between stages. Micro-batching (4–16 concurrent sequences) hides the pipeline bubble. | Only layer-boundary activations cross the wire (tens–hundreds of KB per token-step). Survives 1 Gbps. This is what Petals/llama.cpp-RPC/exo do. |
| **Tensor parallelism (TP)** | Only intra-host (NVLink/PCIe) or same-rack. | Requires all-reduce every layer; consumer internet latency destroys it (measured: cross-node TP=2 ≈ 1.8 tok/s vs 14 on one NVLink box). |
| **Expert/MoE parallelism** | **Preferred for large models on WAN.** Route each token only to its top-k experts; experts live on different workers; only active-expert activations cross the wire. | A Mixtral-class model moves ~13B-active-params worth of compute per token, not 47B — wire traffic drops ~3.6×. Best quality-per-byte for swarms. |
| **Sequence/data parallelism** | Embarrassingly parallel jobs (image batches, video shots, RL rollouts, embeddings): split the *work*, not the model. | No per-token chatter. The most reliable use of unreliable workers. Also the workhorse of future decentralized training (INTELLECT-2 showed rollouts are parallel-friendly; weights broadcast tree-style via Shardcast-like distribution). |
| **KV-cache streaming** | Serialize a session's KV cache (CacheGen-style compression, ~10×) and ship it to a new worker on failure/preemption. | Turns worker death from "session lost" into "300 ms hiccup." Also enables prefill/decode disaggregation: prefill on a beefy idle GPU, decode on a nearby one. |
| **Model sharding & quantization** | Every model ships in quantization ladders (Q8/Q6/Q4/AWQ/GPTQ + FP8 where supported). The scheduler picks the largest quality tier that fits the assembled cluster. Shards are content-addressed, P2P-distributed (BitTorrent-style), hash-pinned. | Quantization is the cheapest way to make a model fit; 4-bit is typically ~99% cosine-similar quality and cuts VRAM ~4×. |
| **Speculative execution** | Speculative decoding within a worker (draft model + verify) as usual; *speculative redundancy* at the cluster level (below). | Latency wins without protocol changes. |
| **Dynamic worker assignment** | Workers advertise a live capability vector; clusters are *soft state*, re-formed around failures; the scheduler continuously rebalances shard placement by measured throughput. | The pool is churning and heterogeneous; placement must be a continuous optimization, not a static config. |

### 4.3 The 300 GB example, done realistically

```
             300 GB MODEL (e.g. 175B at Q4, or MoE variant)
                        │
        scheduler assembles a cluster by link quality
                        │
      ┌─────────────────┼──────────────────┐
      ▼                 ▼                  ▼
   GPU A             GPU B              GPU C
   80 GB free       100 GB free        120 GB free
   stage 1..14      stage 15..26       stage 27..40
   (or: experts     (or: experts       (or: experts
    e0..e15)         e16..e31)          e32..e47)
      │                 │                  │
      └─────────────────┼──────────────────┘
                        ▼
     micro-batched pipeline, 8 concurrent sequences
     → ~3–8 tok/s single-stream; ~40–120 tok/s aggregate
     → cost priced honestly: distributed overhead included
```

And the **hierarchical cluster** generalization (MVP4+): local groups of machines that know
each other (LAN/metro "cells") form first, then cells chain into a swarm. Discovery uses a
DHT; link-quality probing (throughput + RTT + jitter measurements on join and periodically)
feeds the scheduler so clusters assemble *fast-first, metro-first*.

### 4.4 The internet-latency budget (why batching everywhere)

Per generated token in a k-hop pipeline: `T_token ≈ Σ(compute_i) + k × RTT_hop`.
At 40 ms RTT and 4 hops, that's 160 ms of pure network per token (~6 tok/s ceiling
single-stream). Therefore:

- **Decode is always micro-batched** (concurrent users share pipeline passes) — aggregate
  throughput, not single-stream latency, is the product for collective tiers.
- **Prompt processing (prefill) is disaggregated** — it's compute-bound and batchable;
  ship it to whichever worker has the warmest shard and idle FLOPs.
- **Interleaving:** while stage k decodes token n, stage k−1 already works on token n+1;
  the pipeline is kept deliberately over-subscribed (2× admitted load) to cover stragglers.
- **Honest UX:** the client shows an honest class — "Instant" (single machine), "Fast"
  (regional cluster), "Swarm / slow but free" (global). No fake promises.

### 4.5 Heterogeneity, failures, unreliable workers

| Problem | Mechanism |
|---|---|
| Mixed GPUs (VRAM, FLOPs, bandwidth) | Capability vector per worker: `{VRAM_free, FLOPS_eff (measured), mem_bw, net_rtt, net_mbps, quant_tiers, arch_flags}`. Shard sizes assigned *proportional to measured throughput*, not VRAM size. |
| Worker dies mid-generation | Hedged execution for frontier requests (start on 2 workers, first-wins); KV-cache re-stream to a replacement (≤ seconds); checkpoint handoff every N tokens for long jobs. |
| Worker flakes (slow, lossy) | Continuous link scoring; stragglers are drained and replaced; clusters hold ~20% spare stage capacity when pool allows. |
| Worker returns garbage | Verification stack (§6) catches it; reputation drop; points escrowed until verification passes, so fraud pays nothing. |
| Churn / flash crowds | Queue with class-based priority: paid-class (points) > free-tier; batch jobs elastic-fill idle capacity. |
| Coordinated flood / Sybil | Device attestation + benchmark proof + small points stake to join paid work; new workers earn full rates only after N verified jobs ("credit history"). |

---

## 5. The Banyan Compute Unit (BCU) — one ruler for all hardware

Everything is denominated in one standardized unit so a 4090, a 3060, and an M-series laptop
can be compared honestly:

> **1 BCU = 10¹² FLOP-equivalents of verified, quality-normalized useful work.**

"Quality-normalized" is the crucial word — raw FLOPs lie (FP4 vs FP32, idle spinning,
re-execution). The meter counts **work that survived verification**:

```
BCU_earned(worker) = Σ over completed batches:

      useful_flops(batch)                      // from model FLOP tables × actual batch shape
    × Q   quality factor                       // 1.0 nominal; 0 if verification fails; <1 partial
    × S   scarcity multiplier                  // model-specific demand/capacity ratio (see §7)
    × R   reputation factor                    // 0.8 … 1.1, earned over verified history
    × L   locality bonus                       // +0–15% for LAN/warm-cache work (saves network)
```

### 5.1 What gets measured, per job

| Signal | Source |
|---|---|
| GPU time (active, not wall-clock) | Kernel-level timers (CUDA events / Metal / ROCm counters) |
| GPU model & effective throughput | Onboarding benchmark + rolling measured MFU |
| VRAM usage & peak | Device memory counters |
| Model size / precision / steps / resolution / seq len | Job manifest (signed by coordinator, echoed by worker) |
| Bandwidth & distributed overhead | Data-plane byte counters per hop (charged to the job, priced in) |
| Deterministic re-checks | Verifier pool samples |

### 5.2 Why "1 hour online ≠ X points" is enforced structurally

- **Idle ≠ earning.** Only batches with accepted verification results mint points. A machine
  that sits online doing nothing earns exactly zero (a tiny availability stipend may exist for
  *reserved* capacity during proven scarcity — paid only if the reservation was actually
  matchable, and priced by the same BCU math).
- **Fast GPU, more points.** Earnings are per verified batch. A 4090 completing ~10× the
  batches of a laptop in the same window earns ~10× the points. Same window, same availability — different verified work.
- **Cheating pays nothing.** Points sit in escrow until verification clears (§6). Failed
  verification → no mint + reputation damage.

### 5.3 Reference earning rates (order-of-magnitude, at Q=S=R=1)

| Machine | Effective FP16 throughput (30–45% MFU) | Verified BCUs/hour (approx) |
|---|---|---|
| RTX 4090 (24 GB) | ~50–75 TFLOPS | ~180,000–270,000 |
| RTX 3060 (12 GB) | ~15–25 TFLOPS | ~55,000–90,000 |
| Apple M-series laptop (16 GB, 50% duty cycle) | ~7–14 TFLOPS | ~12,000–50,000 |
| RTX 3090 ×2 box | ~2× 35–52 TFLOPS | ~250,000–375,000 |

(These are targets for the metering engine to validate empirically in MVP1–2, not promises.)

---

## 6. Points — economics of a closed loop

**Points are not coins.** They are non-transferable credits in an append-only, hash-chained
ledger. Every mint cites a settlement receipt for verified work; every burn cites a completed
inference. The ledger is public (transparency dashboard), auditable, and mirror-anchored
(Merkle root published periodically) for tamper-evidence — but there is **no trading, no
wallet-to-wallet transfer, no exchange**. Points are a *right to compute*, not an asset.

### 6.1 Mint side (supply)

```
mint(worker, epoch) = BCU_earned × base_rate × emission_governor
```

- **base_rate**: starts at 1 BPT per BCU. Fixed by protocol, changeable only by governance.
- **emission_governor** targets a **utilization band**. With `U = verified demand BCU ÷ verified supply BCU`:
  - `U < 0.5` → governor 0.7 (cool the mint; supply is outrunning demand)
  - `0.5 ≤ U ≤ 0.85` → governor 1.0 (healthy)
  - `U > 0.85` → governor 1.25 (reward supply growth — but see burn side)
- **Bonus emission** funds targeted growth: new-region bootstrap, scarce model hosting,
  verifier pool rewards (verifiers are paid from a 5% mint share, keeping verification cheap
  and abundant — it must never be economical to skip verification).

### 6.2 Burn side (demand) — sinks that keep points honest

| Sink | Mechanism |
|---|---|
| **Inference burns** | Every request burns `price_BCU × price_multiplier(U)` points. This is the primary sink and the anchor of the whole economy. |
| **Utilization price multiplier** | `price_multiplier = 1 + max(0, U − 0.8) × k` — when capacity is scarce, requests cost more points, which (a) rations capacity, (b) attracts supply, (c) increases burn pressure exactly when supply growth is also rewarded. The two governors bracket the band from both sides. |
| **Reservation burns** | Reserving guaranteed capacity burns points up-front (refunded if the network fails to deliver; forfeited on no-show). |
| **Priority fees** | Urgent jobs can burn extra points for queue priority. |
| **Expiring promo points** | Promotional/airdrop points expire (18-month horizon); earned points do not. Prevents dead-weight hoarding from masquerading as demand. |
| **Slashing** | Fraud slashes escrowed points and burns them (not redistributed — no bounty-hunting incentive). |

### 6.3 Why the loop stays closed (the anti-detachment argument)

The classic DePIN failure is a tradable token decoupling from utility: emissions outpace
usage, sellers outnumber buyers, price and utility divorce. Banyan structurally can't detach:

1. **The only mint input is verified compute; the only burn output is compute.** Points are
   claims on the network and nothing else. Their "price" *is* the network's compute price.
2. **No secondary market.** No speculators to front-run utility; no wash demand. (Cost: no
   speculative bootstrapping either — we bootstrap with product value, promo points, and
   genuine contributors. We consider that the honest trade.)
3. **Emission and price governors are tied to measured utilization**, not a fixed schedule —
   supply inflates only when demand for capacity is provably there.
4. **Effective USD pricing can still be stable for users**: when we (later) allow optional
   fiat top-up purchase of points at a compute-indexed rate, user-facing prices stay in
   "dollars of compute" while the internal unit remains BCU. Purchased points are burned on
   use exactly like earned points, and the proceeds fund emission-adjacent rewards — one more
   sink, same loop.

### 6.4 The growth flywheel, honestly

```
More contributors → more compute → more AI capacity → lower point prices
      ▲                                                     │
      │                                                     ▼
More incentive to contribute     ←     more people use AI (cheap access)
      ▲                                                     │
      │                                                     ▼
Emission governor raises rewards ◄── utilization rises toward the band ceiling
```

And the honest failure modes we watch on the dashboard: **supply glut** (U persistently <0.5 →
governor cools mint, product team ships demand-side features), **demand glut** (U >0.85 with
latency SLA misses → price multiplier rises, capacity campaigns fire), **dead inventory**
(large balances, no burns → expiring promos, usage streak bonuses).

---

## 7. Compute-based pricing engine

User-facing price is computed *before* execution from signed FLOP tables, reconciled after
execution against the meter, with a ±10% band (user charged the estimate; meter deltas beyond
10% are absorbed/rebated by protocol — predictability over precision).

```
price_BCU = Σ_model ( FLOPs(model, shape, steps) × quality_tier_mult )
          + bandwidth_BCU          // activation/KV/data bytes × distance factor
          + overhead_BCU           // distributed coordination, retries, verification reserve
          ; all × price_multiplier(U)
```

### 7.1 Indicative price table (single machine, Q4-tier, U in band)

| Request | FLOP math (order of magnitude) | Price |
|---|---|---|
| Short completion (500 tok, 8B model) | 2 × 8e9 × 500 ≈ 8e12 | **~10 BCU** |
| Long completion (4k tok, 70B model, Q4) | 2 × 7e10 × 4e3 ≈ 5.6e14 | **~600 BCU** |
| Image, 1024×1024, 30 steps (SDXL-class) | ~2–5e14 | **~250–500 BCU** |
| Audio speech, 1 minute | ~1e13–1e14 | **~50–150 BCU** |
| Video, 5 s @ 768p, 24 fps, 50 steps | ~2–5e16 | **~20,000–50,000 BCU** |
| Embeddings (10k docs × 512 tok, 0.1B model) | 2 × 1e10 × 5e6 ≈ 1e17 | **~100,000 BCU** (bulk tier discount applies) |

So: a 4090 owner earns roughly a *long 70B completion per minute* of verified work, a
SDXL image every ~2–3 minutes, and a 5-second video's worth of points every ~20–30 minutes —
at plausible utilization. Those are the honest magnitudes the MVP will validate.

### 7.2 Estimation vs measurement

- **Pre-execution estimate**: from model FLOP tables + request shape (resolution, steps,
  seq len) + cluster topology overhead model. Displayed to the user *before* Generate.
- **Post-execution meter**: kernel timers + byte counters, the truth that actually settles.
- **Dispute rule**: |meter − estimate| > 10% → protocol absorbs the difference; recurring
  estimation error retrains the FLOP tables automatically. (This keeps the *user experience*
  honest even when the *system* is still learning a model's true cost.)

---

## 8. Verification — the anti-fake-work stack

**Threat:** earn points without doing useful work (return cached/garbage/short results,
under-compute, fork identities).

**Design law:** verification cost per job must be ≪ compute cost per job. We never re-run
everything; we run a layered regime where the *expected value of cheating is negative*.

| Layer | What it catches | Cost | Coverage |
|---|---|---|---|
| **L0 — Telemetry attestation** | Faking GPU activity (no real kernels), resource-limit violations | ~0 (counters signed by daemon + optional OS/GPU attestation) | 100% of jobs |
| **L1 — Fingerprint spot-check (TOPLOC-style)** | Wrong model, truncated compute, quantization downgrade, most result tampering. Worker commits to a locality-sensitive hash of intermediate activations; validators recompute the fingerprint ~100× cheaper than generation. | ~1% of job cost | Sampled ~5–20% of jobs (more for low-reputation workers) |
| **L2 — Deterministic re-execution of slices** | Everything L1 catches, plus subtle numeric cheating: re-run K random tokens/layers with pinned seeds/precision and compare within tolerance | ~2–10% of sampled job | Sampled 1–5% of jobs; 100% for new workers' first N jobs |
| **L3 — Redundant execution (hedged/quorum)** | Byzantine workers returning plausible garbage | 2–3× on affected jobs | High-value jobs (video, API-tier), or probabilistically when a worker's reputation wobbles |
| **L4 — TEE attestation (optional tier)** | Anything below the TEE boundary; adds confidential-compute for privacy-sensitive jobs | ~2–5% overhead | Premium/confidential tier only |
| **L5 — zkML proofs** | Full cryptographic correctness | Still impractical for routine LLM work (orders of magnitude overhead; improving yearly) | Research track; targeted at small models & audit jobs first |
| **Reputation + escrow + slashing** | The economic wrapper around all of the above | 0 | 100% |

**The escrow is the key economic primitive:** points for a batch are *escrowed at job start
and mint only after verification clears*. Expected value of cheating:

```
E[cheat] = P(detect) × (0 earnings − slash − reputation_sovereign_risk)
         + (1 − P(detect)) × payout
With P(detect) ≥ ~20% and slash ≥ 2× batch payout, cheating is EV-negative at any scale.
```

Reputation `R` (0.8–1.1 earnings multiplier, and sampling-rate selector) is earned by verified
history and decays on disputes; it makes a clean long history itself worth protecting.

**Determinism caveat (honesty box):** GPU floats are not bit-deterministic across hardware.
L2 compares within numerically justified tolerances on pinned seeds/precision; L1 fingerprints
are locality-sensitive precisely because exact equality is the wrong tool. "Reproducible" here
means *statistically indistinguishable from honest*, and that is sufficient — because the
reward is for useful compute, not for bit-exactness.

---

## 9. Worker experience

One installer, one slider panel, one toggle. Designed to feel like SETI@home × a torrent
client × a screensaver — not like operating a datacenter.

```
1. INSTALL  →  banyand (single binary / installer, <100 MB, auto-updates signed)
2. DETECT   →  hardware report: GPU(s), VRAM, CPU, RAM, disk, network probe
3. BENCHMARK→  3-minute measured benchmark → capability vector → your earning estimate
4. CONFIGURE→  user dials (all defaults conservative):
                 Max GPU utilization:      [====|----] 50%
                 Max VRAM share:           [======|--] 70%
                 Max CPU:                  [===|-----] 30%
                 Only while idle:          YES
                 Only while charging:      YES   (laptops)
                 Active hours:             18:00 – 08:00
                 Max temp / acoustic lim:  80 °C / quiet mode
5. EARN MODE→  daemon picks work matching limits; sleeps otherwise; one-click pause
6. TRANSPARENCY→ live view: current job class, BCU meter, points accruing,
                 temperatures, "your machine ran 1,240 completions this week"
7. CASH OUT→  points spendable in the AI app immediately; that's the whole story
```

**Engineering details that make it trustworthy:** all workloads run sandboxed (containers /
gVisor/Firecracker-style isolation; on Windows, a locked-down service account + job chroot);
hard watchdogs enforce the user dials (utilization, VRAM, thermals) by *pausing* the worker;
kernel-level metering is tamper-evident (signed counters, cross-checked by L0–L2); the daemon
is auto-updating with signed releases and a kill switch. The user's machine is never
remotely shell-accessible — jobs are declarative (model shard + batch spec), not code.

**Laptop ergonomics:** charging-only + idle-only + thermal governor means the machine behaves
like a laptop first and a contributor second. If a game launches, the worker yields in <2 s
(preemption with KV-cache checkpoint).

---

## 10. Reliability engineering

| Failure | Response |
|---|---|
| Worker crash mid-token | KV-cache re-stream (compressed) to replacement; hedged dispatch for interactive jobs; credit for partial verified work (pro-rated BCUs for completed batches) |
| Network partition / flaky link | Stage-level timeouts; cluster drains the bad link; session survives via cache handoff; link score drops → fewer assignments |
| Coordinator outage | Stateless coordinators behind replicas; ledger log replicated (RAFT-style); workers keep executing in-flight batches and re-sync on reconnect |
| Model shard corruption | Content-addressed shards, hash-pinned at load; corrupt shard → re-fetch from P2P swarm, worker flagged |
| Poisoned model update (future training) | Signed model manifests; gated registry; training runs (MVP5+, research) adopt INTELLECT-2-style verification of contributions |
| Flash crowd / demand spike | Price multiplier rations; batch queue absorbs elastic jobs; burst partnerships (spare datacenter capacity) purchasable with points at premium |
| Bad rollout of daemon/model runtime | Staged signed releases, canary fleet, instant kill switch, version pinning per model |

---

## 11. Security & privacy

| Surface | Threat | Control |
|---|---|---|
| Prompts (user → network) | Snooping by workers | Transport-encrypted end-to-end; **privacy tiers**: (a) public/cheap — plaintext to workers; (b) private — prompts decrypted only inside TEE workers, or prefill split so no single worker sees the full context; (c) local-hybrid — sensitive context stays client-side, only embeddings/shards leave |
| Model weights | Theft of licensed/gated models | Per-shard encryption; shards decrypted in sandbox only; attestation-gated loading for gated models; watermarking of shard deliveries |
| Workers | Malicious payloads from coordinator | Jobs are declarative data (shard + batch spec), never arbitrary code; sandbox escape assumed hard (gVisor/Firecracker-class isolation); all coordinator responses signed |
| Coordinator | Censorship, fraud, capture | Multiple independent coordinators (federation from MVP4); every settlement receipt challengeable; verifier pool independent of scheduler; transparency ledger makes mint/burn auditable by anyone |
| Identity | Sybil farms | Device attestation + benchmark proof + points stake + slow-trust credit history; earnings cap for un-proven devices |
| Supply chain | Tampered daemon/model runtime | Signed binaries + signed model manifests + reproducible-build policy |
| Abuse | Illegal content generation through the network | Model-license-aware policy filters, abuse reporting, points-account-level enforcement (non-transferability actually *helps* moderation: accounts, not anonymous coins) |

**Non-transferability is a security feature:** because points bind to identity and can't be
sold, buying a botnet's points is pointless — the economy is Sybil-starved by design.

---

## 12. Model licensing

The marketplace is only as legit as its registry.

| License class | Examples | Banyan policy |
|---|---|---|
| Permissive (Apache/MIT) | Qwen (Apache-2.0), Mistral (Apache-2.0), Phi (MIT), Granite | Full marketplace, anyone can host |
| Community/source-available with use terms | Llama Community, Gemma terms | Allowed with per-model terms enforcement: host attestation, outputs policy, attribution pipeline |
| Research-only / non-commercial | Various | Sandbox research tier only; no points settlement |
| Proprietary partners | Studios, labs | Partner tier: revenue-share accounting computed *in BCU* (per-token royalties from burn share), enforced by the ledger |

Every model manifest carries: license class, allowed quantizations, revenue-share table,
geographic restrictions if any. The registry is the gate; the scheduler refuses unlicensed
shards. Royalty burns (a slice of every inference burn routed to license holders) make
Banyan the *distribution channel* rightsholders prefer over piracy, which is the only
realistic way a volunteer swarm stays shippable.

---

## 13. Points economy — control dashboard

Metrics that gate every protocol-parameter change:

- **Utilization U** (demand BCU ÷ supply BCU) — the master dial; band 0.5–0.85
- **Burn/mint ratio** — target ≥ 0.8 in steady state; persistent <0.5 → cool mint, ship demand features
- **Median request latency by tier** — SLA guard; breaches trigger capacity campaigns
- **Verifier cost ratio** — verification spend ÷ settled compute; must stay ≤ ~5%
- **Fraud rate** (challenges failed / jobs) — target <0.5%; spikes raise global sampling rate automatically
- **Balance half-life** — median time from mint to burn; a health signal for loop closure (too long → hoarding; promo expiry handles the tail)
- **Gini of earnings** — guard against whale-farm dominance; scheduler slightly favors diversity under equal capability

Governance (MVP4+): protocol-parameter changes (base_rate, governors, sampling rates) via
reputation-weighted contributor vote — one machine, one *verified-history* vote; weighting by
lifetime verified BCUs, capped to prevent plutocracy.

---

## 14. Roadmap

### MVP 1 — "One model, five GPUs, it works" (weeks, not months)
- 2–5 GPUs, one open model (e.g. Qwen3-32B/70B Q4 or Mixtral-class MoE), central coordinator.
- Pipeline-parallel inference over LAN + one WAN pair (to feel the pain early).
- Basic metering: kernel timers, byte counters, batch logs → **BCU v0 telemetry**.
- Client: bare-bones chat UI. No points yet — just honest measurement.
- *Exit criteria: collective inference works; measured tok/s and BCU/job published internally.*

### MVP 2 — "A real fleet" (10–50 workers)
- Heterogeneous GPUs (NVIDIA/AMD/Apple); capability-vector scheduler; automatic shard
  placement by measured throughput; MoE expert placement.
- Fault tolerance: KV-cache handoff, hedged dispatch, preemption, link scoring.
- Points **accounting engine** in shadow mode (earnings computed, not yet user-visible).
- *Exit criteria: cluster survives worker kills mid-session with <2 s hiccup; shadow ledger matches meters.*

### MVP 3 — "Points go live"
- Points ledger live: earn on verified batches, spend on inference; pricing engine with
  pre-execution estimates ±10% band; contribution dashboard.
- Verification v1: L0 telemetry + L2 spot re-execution + escrow; reputation alpha.
- *Exit criteria: a contributor with a mid GPU funds their daily AI usage purely from contributed compute.*

### MVP 4 — "Permissionless"
- Open worker onboarding (attestation + stake + slow-trust); independent verifier pool;
  TOPLOC-style fingerprint verification (L1) default-on; slashing live.
- Coordinator federation; regional cell self-assembly (LAN/metro discovery DHT).
- TEE tier (optional, NVIDIA CC / Apple SEP-class where available).
- *Exit criteria: network runs with zero staff ops; fraud EV demonstrably negative; verified third party can audit the ledger.*

### MVP 5 — "The marketplace"
- Text + image + video + audio + embeddings marketplace; partner model tier with BCU-based royalties.
- Large-scale collective inference: hierarchical clusters, optimized WAN pipelines, KV-cache
  streaming between cells; "slow but free" giant-model tier.
- Optional fiat bridge for top-up points (compute-indexed); periodic Merkle anchoring of the
  ledger for public tamper-evidence; decentralized training pilots (sequence-parallel rollouts,
  INTELLECT-2-style verification).
- *Exit criteria: the answer to "why not just pay an API?" is "because here my GPU pays my bill."*

---

## 15. The hardest problems — and the practical answer for each

| # | Hard problem | Why it's hard | Banyan's practical answer |
|---|---|---|---|
| 1 | **Distributed inference over ordinary internet** | Activation/KV traffic × RTT; cross-node TP dies; churn breaks clusters | Topology ladder (§4.1); pipeline + micro-batching as WAN workhorse; MoE expert-parallelism for big models; KV-cache streaming; disaggregated prefill; honest "slow but free" tier; never promise datacenter latency |
| 2 | **Verification without re-running everything** | Full re-execution = 2× cost; zkML still ~orders-of-magnitude overhead | Layered L0–L5 regime with escrow; fingerprint spot-checks (~1% cost, ~100× cheaper than generation); redundancy only for high-value jobs; TEE optional; zkML research track. Verification budget capped ≤5% of settled compute |
| 3 | **Heterogeneous hardware** | 4090 vs 3060 vs M3 vs old ROCm; bandwidth asymmetry | BCU normalization + measured-throughput (not spec-sheet) scheduling; quantization ladders per device class; capability vectors; LAN bonus |
| 4 | **Points staying honest** (economics) | Emission outruns demand; hoarding; whale farms | Closed loop by construction (non-transferable, compute-only mint/burn); utilization-band governors on both mint and burn; expiring promos; burn/mint ratio as a first-class metric |
| 5 | **Model licensing** | Volunteer swarm + gated weights = legal exposure | License-aware registry, royalty burns from settlement, allowlist-only shards, partner tier; refuse non-commercial misuse |
| 6 | **Security & privacy** | Untrusted hosts run your prompts; untrusted clients send payloads; supply chain | Sandbox isolation; declarative jobs (never remote code); privacy tiers incl. TEE; signed everything; account-based moderation enabled by non-transferability |
| 7 | **Worker reliability** | Consumer machines sleep, die, lag, quit | Hedging, KV-cache checkpointing, credit for partial verified work, link scoring, 20% cluster headroom, preemption <2 s |
| 8 | **Bootstrapping cold start** | No supply → bad UX; no demand → no earnings | Regional seeding; bonus emission for scarce models/regions; the MVP deliberately targets communities that *already* run local AI (they have GPUs and want cheaper frontier access) |

---

## 16. Prior art we build on (and how we differ)

| Project | What they proved | What Banyan takes / does differently |
|---|---|---|
| **Petals** | Layer-split LLM serving over the internet works (70B–405B on volunteer machines) | Take: pipeline sharding, swarm architecture. Differ: add verification, settlement, scheduling economics, MoE-first topology, honest tiering |
| **exo / llama.cpp RPC** | Heterogeneous pipeline clusters (incl. Apple Silicon) on LAN | Take: heterogeneous pipeline runtime. Differ: add WAN cells, metering, incentives |
| **AI Horde** | Volunteer image-generation crowdsourcing with kudos (points!) works for years | Take: credit-for-work ethos. Differ: verified metering, closed-loop economy, LLM/video scale |
| **INTELLECT-1/2 (Prime Intellect)** | Permissionless heterogeneous training over the internet; TOPLOC verifies untrusted inference ~100× cheaper than generation | Take: TOPLOC-style verification, async decentralization playbook. Differ: we apply it to a *consumer-serving inference network* with a points loop |
| **vLLM / SGLang / DistServe-class serving** | Paged KV, disaggregated prefill/decode, micro-batching | Take: serving engine internals per worker. Differ: wrap them in topology-aware scheduling |
| **Render-style burn-and-mint DePIN** | Burn-on-use ties token to work; emissions discipline matters | Take: burn-on-use philosophy. Differ: non-transferable points remove speculation-detachment entirely |
| **BOINC/Einstein@Home** | Decade-long volunteer compute + credit systems against flakes | Take: credit-scoring, hedged dispatch, idle-mode ergonomics. Differ: AI workloads are verifiable much more cheaply than generic science |

---

## 17. Verdict on the central thesis

> *"Can millions of people collectively provide AI compute by sharing idle hardware, and can
> that compute be converted into a native token that users spend to access powerful AI models?"*

**Yes — with three honest asterisks that this design is built around:**

1. **Millions of machines won't beam-ship frontier latency.** Small/medium models on single
   machines will feel instant; huge models over the swarm will feel like a fast torrent, not a
   fast API. The product sells *free-or-cheap access paid in hardware*, at honest speed tiers.
2. **Verification must be statistical, not absolute.** The layered regime gets the expected
   cost of fraud above the reward at ≤5% overhead — which is the practically achievable bar.
3. **The unit must stay welded to work.** Non-transferable points, minted only from verified
   BCU and burned only on BCU-denominated usage, keep the "token" from ever drifting into a
   speculative object detached from the network — which is the failure mode that has killed
   every compute economy that tried to be a coin first and a utility second.

The banyan tree is one organism that looks like a forest. The bet of this project is that a
million ordinary GPUs can be one machine that looks like a datacenter — and that the fairest
currency it can mint is the compute itself.
