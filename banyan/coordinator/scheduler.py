"""Scheduler — topology selection, cluster assembly, and job orchestration.

Implements the topology ladder from DESIGN §4 at MVP1 scale:
  TinyLM-MoE  -> MoE expert routing: each token's context hashes to exactly
                 one expert worker; shard (weights) are SHIPPED to workers
                 per job; failover = re-ship shard to a replacement.
  dense/MoE sim stages -> pipeline parallelism: layers split across workers,
                 activations (real bytes) flow stage→stage each token.
  image       -> data-parallel render: denoising steps split across workers.

Money flow (DESIGN §6): escrow on accept → meter → verify → burn user /
mint workers (governor × reputation) → release refund. Failed verification:
slash offender, refund user — the network absorbs fraud, users never pay for
unverified output.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import itertools
import json
import time

from ..common.models import ModelSpec, text_flops
from ..common.protocol import send_msg
from ..worker.tiny_lm import detokenize
from .verifier import Verifier

STEP_TIMEOUT_S = 20.0
RENDER_TIMEOUT_S = 90.0
MAX_STAGES = 4


class CapacityError(Exception):
    pass


class StepTimeout(Exception):
    pass


class Scheduler:
    def __init__(self, hub, pricing, verifier: Verifier):
        self.hub = hub
        self.pricing = pricing
        self.verifier = verifier
        self._ids = itertools.count(1)

    # ------------------------------------------------------------------ jobs
    async def start_job(self, user: str, model_id: str, prompt: str,
                        max_tokens: int, min_tokens: int = 0) -> dict:
        from ..common.models import get
        spec = get(model_id)
        job = {
            "id": f"job-{next(self._ids):05d}",
            "user": user,
            "spec": spec,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "min_tokens": min_tokens,
            "created": time.time(),
            "queue": asyncio.Queue(),   # UI events (SSE)
            "wq": asyncio.Queue(),      # worker RESULTs
            "stash": {},                # seq -> result (multi-in-flight)
            "step_log": [],             # per-step telemetry for metering/verify
            "cluster": [],
            "dead": set(),
            "seq": itertools.count(1),
            "status": "starting",
        }
        self.hub.jobs[job["id"]] = job
        job["task"] = asyncio.create_task(self._run(job))
        return {"job_id": job["id"], "estimate": self.estimate_for(job)}

    def estimate_for(self, job: dict) -> dict:
        spec = job["spec"]
        hops = 2 if spec.backend != "tinylm" else 1
        if spec.modality == "image":
            return self.pricing.estimate(spec, 1, 1, hops=hops)
        in_tok = max(len(job["prompt"].split()), 1)
        return self.pricing.estimate(spec, in_tok, job["max_tokens"], hops=hops)

    async def emit(self, job: dict, event: str, **data) -> None:
        await job["queue"].put({"event": event, "ts": round(time.time(), 3), **data})

    # ------------------------------------------------------------- assembly
    def assemble(self, job: dict) -> None:
        spec = job["spec"]
        idle = sorted(self.hub.idle_workers(), key=lambda w: -w.tflops)
        if spec.backend == "tinylm":
            if not idle:
                raise CapacityError("no workers online — contribute compute to the pool")
            members = idle[: self.hub.k_experts]
            owner_map = {}
            for e in range(self.hub.k_experts):
                m = members[e % len(members)]
                owner_map[e] = m.id
            job["cluster"] = [
                {"worker_id": m.id, "role": "expert", "experts":
                    sorted(e for e, w in owner_map.items() if w == m.id)}
                for m in {mm.id: mm for mm in members}.values()
            ]
            job["owner_map"] = owner_map
            job["hops"] = 1
        elif spec.modality == "text":
            if not idle:
                raise CapacityError("no workers online — contribute compute to the pool")
            chosen, vram = [], 0.0
            for w in idle:
                chosen.append(w)
                vram += w.vram_gb
                if vram >= spec.vram_gb:
                    break
            if vram < spec.vram_gb:
                raise CapacityError(
                    f"{spec.name} needs {spec.vram_gb} GB VRAM; pool offers "
                    f"{vram:.0f} GB — contribute more GPUs or pick a smaller model")
            n_stages = min(len(chosen), MAX_STAGES)
            chosen = chosen[:n_stages]
            tf = sum(w.tflops for w in chosen)
            job["cluster"] = []
            for i, w in enumerate(chosen):
                weight = w.tflops / tf
                job["cluster"].append({
                    "worker_id": w.id, "role": "stage", "stage_idx": i,
                    "manifest": {
                        "model_id": spec.id, "role": "stage", "stage_idx": i,
                        "stages": n_stages,
                        "stage_flops_per_token": 2 * spec.active_params_b * 1e9 * weight,
                        "prefill_flops": 2 * spec.active_params_b * 1e9 * weight * 1,
                        "activation_bytes": min(16384, spec.hidden * 2),
                    },
                })
            job["hops"] = n_stages
        elif spec.modality == "image":
            capable = [w for w in idle if w.vram_gb >= spec.vram_gb]
            if not capable:
                raise CapacityError(
                    f"{spec.name} needs {spec.vram_gb} GB VRAM per render worker; "
                    f"no idle worker qualifies")
            chosen = capable[:2]
            steps_total = 30
            per = spec.flops_per_image / steps_total
            job["cluster"] = []
            bounds = self._split_range(steps_total, len(chosen))
            for i, w in enumerate(chosen):
                job["cluster"].append({
                    "worker_id": w.id, "role": "render",
                    "manifest": {
                        "model_id": spec.id, "role": "render",
                        "render_step_from": bounds[i][0],
                        "render_step_to": bounds[i][1],
                        "render_steps_total": steps_total,
                        "render_flops_per_step": per,
                        "activation_bytes": 16384,
                    },
                })
            job["hops"] = 1
        else:
            raise CapacityError(f"unsupported backend {spec.backend}")

    @staticmethod
    def _split_range(total: int, parts: int) -> list[tuple[int, int]]:
        base = total // parts
        out, lo = [], 0
        for i in range(parts):
            hi = lo + base + (1 if i < total % parts else 0)
            out.append((lo, hi))
            lo = hi
        return out

    # ----------------------------------------------------------------- rpc
    async def rpc(self, job: dict, handle, mtype: str, akey: str, timeout: float,
                  emit_progress: bool = False, **fields) -> dict:
        seq = next(job["seq"])
        await send_msg(handle.writer, mtype, seq=seq, job_id=job["id"], akey=akey, **fields)
        t0 = time.time()
        while True:
            remaining = timeout - (time.time() - t0)
            if remaining <= 0:
                raise StepTimeout(f"{handle.id} timed out on {mtype}")
            if seq in job["stash"]:
                res = job["stash"].pop(seq)
            else:
                try:
                    res = await asyncio.wait_for(job["wq"].get(), remaining)
                except asyncio.TimeoutError:
                    raise StepTimeout(f"{handle.id} timed out on {mtype}")
            if res.get("seq") != seq:
                job["stash"][res.get("seq", -1)] = res   # sibling in-flight result
                continue
            if res.get("kind") == "render-progress" and emit_progress:
                await self.emit(job, "progress", worker=handle.id,
                                pct=res.get("progress", 0))
                continue
            if not res.get("ok", False):
                raise StepTimeout(f"{handle.id} refused {mtype}: {res.get('error')}")
            return res

    async def send_step(self, job, handle, akey, mtype, timeout,
                        emit_progress: bool = False, **fields):
        """rpc with failover: re-assign the role to a fresh worker, rewire the
        cluster, re-ship the shard/manifest, and retry. Returns (handle, res)."""
        attempts = 3
        while True:
            try:
                res = await self.rpc(job, handle, mtype, akey, timeout,
                                     emit_progress=emit_progress, **fields)
                return handle, res
            except (StepTimeout, ConnectionError, OSError, AssertionError):
                dead_id = handle.id
                job["dead"].add(dead_id)
                handle.busy_job = None
                await self.emit(job, "failover", lost=dead_id)
                handle = self._replacement(job, like=handle)
                if handle is None or attempts <= 0:
                    raise CapacityError("cluster exhausted — no replacement worker")
                attempts -= 1
                self._rewire(job, dead_id, handle)
                await self._assign_one(job, handle, self._role_of(job, handle))

    def _rewire(self, job: dict, dead_id: str, new) -> None:
        new.busy_job = job["id"]
        job["handles"][dead_id] = new
        job["handles"][new.id] = new      # reachable under its own id too
        for c in job["cluster"]:
            if c["worker_id"] == dead_id:
                c["worker_id"] = new.id
        for e, wid in job.get("owner_map", {}).items():
            if wid == dead_id:
                job["owner_map"][e] = new.id

    def _role_of(self, job: dict, handle) -> dict | None:
        for c in job["cluster"]:
            if c["worker_id"] == handle.id:
                return c
        return None

    def _replacement(self, job: dict, like) -> "WorkerHandle | None":
        want_vram = like.vram_gb if like else 0
        # free workers first; failing that, a surviving member of the SAME
        # cluster can host the lost role (the daemon supports multiple
        # assignments — true to MoE/pipeline flexibility)
        cands = [w for w in self.hub.workers.values()
                 if w.id not in job["dead"]
                 and (w.busy_job is None or w.busy_job == job["id"])
                 and w.vram_gb >= want_vram * 0.5]
        if not cands:
            return None
        return max(cands, key=lambda w: (w.busy_job is None, w.tflops))

    # ------------------------------------------------------------ assignment
    async def _assign_one(self, job: dict, handle, member: dict | None) -> None:
        if member is None:
            raise CapacityError("worker has no role in this cluster")
        if member["role"] == "expert":
            for e in member["experts"]:
                shard = self.hub.shards[e]
                await send_msg(handle.writer, "ASSIGN",
                               assignment_id=f"{job['id']}-e{e}", job_id=job["id"],
                               kind="tinylm", akey=f"e{e}", expert_id=e,
                               shard_json=json.dumps(shard, separators=(",", ":")))
        else:
            akey = "render" if member["role"] == "render" else f"s{member['stage_idx']}"
            await send_msg(handle.writer, "ASSIGN",
                           assignment_id=f"{job['id']}-{akey}", job_id=job["id"],
                           kind="sim_" + member["role"], akey=akey,
                           manifest=member["manifest"])

    async def assign_cluster(self, job: dict) -> None:
        handles = {}
        t0 = time.time()
        total_bytes = 0
        for member in job["cluster"]:
            h = self.hub.workers.get(member["worker_id"])
            if h is None or h.busy_job is not None:
                raise CapacityError(f"worker {member['worker_id']} vanished during assembly")
            h.busy_job = job["id"]
            handles[member["worker_id"]] = h
            await self._assign_one(job, h, member)
            if member["role"] == "expert":
                total_bytes += sum(self.hub.shard_bytes[e] for e in member["experts"])
        job["handles"] = handles
        await self.emit(job, "cluster", members=[
            {**m, "device": handles[m["worker_id"]].capability["label"]}
            for m in job["cluster"]],
            shard_bytes=total_bytes, ms=round((time.time() - t0) * 1000, 1))

    # ----------------------------------------------------------------- run
    async def _run(self, job: dict) -> None:
        try:
            spec = job["spec"]
            job["estimate"] = self.estimate_for(job)
            await self.emit(job, "created", estimate=job["estimate"])
            try:
                self.hub.ledger.apply("escrow", job["user"],
                                      max(job["estimate"]["pts_estimate"], 0.01),
                                      ref=job["id"])
            except Exception as e:
                job["status"] = "failed"
                await self.emit(job, "error",
                                message=f"insufficient points: {e}. Contribute compute "
                                        f"or request a demo top-up.")
                return
            await self.emit(job, "escrow", amount=job["estimate"]["pts_estimate"],
                            balance=self.hub.ledger.balance(job["user"]))

            self.assemble(job)
            await self.assign_cluster(job)

            if spec.modality == "image":
                await self._run_image(job)
            elif spec.backend == "tinylm":
                await self._run_tinylm(job)
            else:
                await self._run_sim_text(job)

            if job["status"] == "flagged":
                await self._settle_failed(job)
            else:
                await self._settle(job)
            await self._release_all(job)
        except CapacityError as e:
            job["status"] = "failed"
            await self._release_all(job)
            self._refund(job)
            await self.emit(job, "error", message=str(e))
        except Exception as e:  # noqa: BLE001 — surface any bug to the UI
            job["status"] = "failed"
            await self._release_all(job)
            self._refund(job)
            await self.emit(job, "error", message=f"internal error: {type(e).__name__}: {e}")
        finally:
            self.hub.jobs.pop(job["id"], None)
            self.hub.job_history.append(self._summary(job))
            await job["queue"].put(None)  # closes the SSE stream

    # ------------------------------------------------------------- text: MoE
    async def _run_tinylm(self, job: dict) -> None:
        from ..worker.tiny_lm import tokenize
        spec = job["spec"]
        toks = tokenize(job["prompt"])
        if len(toks) >= 2:
            w1, w2 = toks[-2], toks[-1]
        elif len(toks) == 1:
            w1, w2 = ".", toks[0]
        else:
            w1, w2 = ".", "."
        seed = hashlib.sha256(f"{job['id']}".encode()).hexdigest()[:12]
        job["status"] = "decoding"
        await self.emit(job, "phase", phase="decode",
                        context=[w1, w2], experts=self.hub.k_experts)
        out = []
        sentences = 0
        for i in range(job["max_tokens"]):
            owner = self.hub.ref_lm.owner(w1, w2)
            wid = job["owner_map"][owner]
            handle = job["handles"].get(wid) or self.hub.workers.get(wid)
            akey = f"e{owner}"
            handle, res = await self.send_step(job, handle, akey, "STEP",
                                               STEP_TIMEOUT_S,
                                               ctx=[w1, w2], seed_key=f"{seed}:{i}")
            wid = handle.id                      # attribution: who ACTUALLY ran it
            tok = res["token"]
            job["step_log"].append({"worker": wid, "ctx": [w1, w2],
                                    "seed_key": f"{seed}:{i}", "token": tok,
                                    "stats": res.get("stats", {})})
            out.append(tok)
            w1, w2 = w2, tok
            await self.emit(job, "token", i=i, text=tok, worker=wid, expert=owner,
                            stats=res.get("stats", {}))
            if tok in (".", "!", "?") and (i + 1) >= job.get("min_tokens", 0):
                sentences += 1
                if sentences >= 5:
                    break
        job["output_tokens"] = out
        job["output_text"] = detokenize(out)
        job["status"] = "verifying"
        await self.emit(job, "phase", phase="verify", samples_pending=True)
        verdict = await self.verifier.verify_text_job(job)
        job["verdict"] = verdict
        await self.emit(job, "verify", **verdict.to_dict())
        if verdict.failed_workers:
            job["status"] = "flagged"

    # ------------------------------------------------------- text: sim stages
    async def _run_sim_text(self, job: dict) -> None:
        spec = job["spec"]
        in_tok = max(len(job["prompt"].split()), 1)
        seed = hashlib.sha256(f"{job['id']}".encode()).hexdigest()[:12]
        job["status"] = "prefill"
        await self.emit(job, "phase", phase="prefill", tokens=in_tok)
        for member in job["cluster"]:
            handle = job["handles"][member["worker_id"]]
            handle, res = await self.send_step(job, handle,
                                               f"s{member['stage_idx']}",
                                               "PREFILL", STEP_TIMEOUT_S, n_tokens=in_tok)
            job["step_log"].append({"worker": handle.id, "kind": "prefill",
                                    "stats": res})
        await self.emit(job, "phase", phase="decode", stages=len(job["cluster"]))
        toks = []
        from ..worker.tiny_lm import tokenize as _tok
        ptoks = _tok(job["prompt"])
        ctx = (ptoks[-2], ptoks[-1]) if len(ptoks) >= 2 else (".", ".")
        for i in range(job["max_tokens"]):
            for member in job["cluster"]:
                handle = job["handles"][member["worker_id"]]
                handle, res = await self.send_step(job, handle,
                                                   f"s{member['stage_idx']}",
                                                   "STEP", STEP_TIMEOUT_S,
                                                   seed_key=f"{seed}:{i}")
                job["step_log"].append({"worker": handle.id, "kind": "step",
                                        "stats": res})
            # reference text head (simulation glue — see README honesty box)
            tok, _ = self.hub.ref_lm.step(ctx[0], ctx[1], f"{seed}:{i}")
            toks.append(tok)
            ctx = (ctx[1], tok)
            await self.emit(job, "token", i=i, text=tok,
                            worker=job["cluster"][-1]["worker_id"],
                            stage=len(job["cluster"]), stats={})
            if tok in (".", "!", "?") and i > 24 \
                    and (i + 1) >= job.get("min_tokens", 0):
                break
        job["output_tokens"] = toks
        job["output_text"] = detokenize(toks)
        job["status"] = "verifying"
        await self.emit(job, "phase", phase="verify", samples_pending=True)
        verdict = await self.verifier.verify_text_job(job)
        job["verdict"] = verdict
        await self.emit(job, "verify", **verdict.to_dict())
        if verdict.failed_workers:
            job["status"] = "flagged"

    # -------------------------------------------------------------- image
    async def _run_image(self, job: dict) -> None:
        spec = job["spec"]
        seed = hashlib.sha256(f"{job['id']}".encode()).hexdigest()[:12]
        job["status"] = "rendering"
        await self.emit(job, "phase", phase="render", workers=len(job["cluster"]))
        total_flops = 0.0
        pending = []
        for member in job["cluster"]:
            handle = job["handles"][member["worker_id"]]
            pending.append(asyncio.create_task(
                self.send_step(job, handle, "render", "RENDER", RENDER_TIMEOUT_S,
                               emit_progress=True, seed_key=seed)))
        results = await asyncio.gather(*pending)
        for handle, r in results:
            total_flops += r.get("flops", 0.0)
            job["step_log"].append({"worker": handle.id, "kind": "render",
                                    "stats": {"flops": r.get("flops", 0.0),
                                              "wall_ms": r.get("wall_ms", 0)}})
        artifact = self._placeholder_svg(job["prompt"])
        job["output_image"] = artifact
        job["output_text"] = f"[image: {spec.name}]"
        job["status"] = "verifying"
        verdict = await self.verifier.verify_text_job(job)
        job["verdict"] = verdict
        await self.emit(job, "verify", **verdict.to_dict())
        if verdict.failed_workers:
            job["status"] = "flagged"

    # ---------------------------------------------------------- settlement
    def _metered_bcu(self, job: dict) -> tuple[float, dict[str, float]]:
        per: dict[str, float] = {}
        total = 0.0
        for s in job.get("step_log", []):
            f = float(s.get("stats", {}).get("flops", 0.0))
            per[s["worker"]] = per.get(s["worker"], 0.0) + f
            total += f
        return total / 1e12, {w: f / 1e12 for w, f in per.items()}

    async def _settle(self, job: dict) -> None:
        ledger = self.hub.ledger
        est = job["estimate"]
        actual_bcu, per_bcu = self._metered_bcu(job)
        charged_bcu = min(actual_bcu, est["bcu_total"] * 1.1)  # ±10% band (§7.2)
        escrowed = max(est["pts_estimate"], 0.01)
        user_burn = max(charged_bcu * est["price_multiplier"], 0.01)
        governor = self.hub.emission_governor()
        ledger.apply("burn", job["user"], round(user_burn, 4), ref=job["id"])
        refund = max(escrowed - user_burn, 0.0)
        if refund > 0:
            ledger.apply("release", job["user"], round(refund, 4), ref=job["id"])
        mints = []
        total_flops = sum(per_bcu.values()) or 1.0
        for member in job["cluster"]:
            wid = member["worker_id"]
            if wid in job["dead"]:
                continue
            handle = self.hub.workers.get(wid)
            share = per_bcu.get(wid, 0.0) / total_flops
            rep = self.hub.credit_file(wid)
            mint = round(user_burn * share * governor * rep["reputation"], 4)
            if mint > 0:
                account = handle.owner if (handle and handle.owner) else f"worker:{wid}"
                ledger.apply("mint", account, mint, ref=job["id"])
            rep["jobs_done"] += 1
            rep["earned_session"] = round(rep["earned_session"] + mint, 4)
            rep["reputation"] = min(1.1, rep["reputation"] + 0.01)
            mints.append({"worker": wid, "bcu": round(per_bcu.get(wid, 0.0), 4),
                          "minted": mint})
        self.hub.record_demand(charged_bcu)
        job["status"] = "done"
        await self.emit(job, "settlement", burn=round(user_burn, 3),
                        refund=round(refund, 3), bcu_actual=round(actual_bcu, 4),
                        governor=governor, mints=mints,
                        user_balance=ledger.balance(job["user"]))
        await self.emit(job, "done", text=job.get("output_text", ""),
                        image=job.get("output_image"),
                        tokens=len(job.get("output_tokens", [])))

    async def _settle_failed(self, job: dict) -> None:
        """Verification failed: slash offenders, refund the user in full."""
        ledger = self.hub.ledger
        slashed = []
        if getattr(job.get("verdict"), "failed_workers", set()):
            est = job["estimate"]
            would_share = max(est["pts_estimate"], 0.01) / max(len(job["cluster"]), 1)
            for wid in job["verdict"].failed_workers:
                rep = self.hub.credit_file(wid)
                handle = self.hub.workers.get(wid)
                account = handle.owner if (handle and handle.owner) else f"worker:{wid}"
                penalty = round(min(2 * would_share, ledger.balance(account)), 4)
                if penalty > 0:
                    ledger.apply("penalty", account, penalty, ref=f"slash:{job['id']}")
                rep["reputation"] = max(0.3, rep["reputation"] - 0.3)
                rep["earned_session"] = round(max(0.0, rep["earned_session"] - penalty), 4)
                slashed.append({"worker": wid, "penalty": penalty,
                                "reputation": round(rep["reputation"], 3)})
        self._refund(job)
        job["status"] = "rejected"
        await self.emit(job, "settlement", burn=0, refund=escrowed_refund(job),
                        slashed=slashed, user_balance=ledger.balance(job["user"]))
        await self.emit(job, "error",
                        message="verification FAILED — worker output rejected, "
                                "points slashed, user refunded in full.")

    def _refund(self, job: dict) -> None:
        try:
            amt = self.hub.ledger.escrow_balance(job["user"])
            if amt > 0:
                self.hub.ledger.apply("release", job["user"], round(amt, 4), ref=f"refund:{job['id']}")
        except Exception:
            pass

    async def _release_all(self, job: dict) -> None:
        for wid, handle in job.get("handles", {}).items():
            try:
                await send_msg(handle.writer, "RELEASE", job_id=job["id"])
            except Exception:
                pass
            if handle.busy_job == job["id"]:
                handle.busy_job = None

    # ---------------------------------------------------------------- misc
    def _placeholder_svg(self, prompt: str) -> str:
        h = hashlib.sha256(prompt.encode()).digest()
        rng = __import__("random").Random(h)
        hues = [rng.randint(0, 360) for _ in range(3)]
        blobs = []
        for i in range(7):
            x, y = rng.randint(0, 512), rng.randint(0, 512)
            r = rng.randint(60, 200)
            c = f"hsl({(hues[i % 3] + rng.randint(-20, 20)) % 360},70%,55%)"
            blobs.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" opacity="0.35"/>')
        esc = (prompt[:64].replace("&", "&amp;").replace("<", "&lt;")
               .replace(">", "&gt;"))
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512">'
               f'<rect width="512" height="512" fill="hsl({hues[0]},30%,12%)"/>'
               + "".join(blobs) +
               f'<text x="24" y="480" fill="white" font-family="monospace" '
               f'font-size="16">{esc}</text>'
               f'<text x="24" y="34" fill="#7ee787" font-family="monospace" '
               f'font-size="13">BANYAN SIM RENDER — SDXL placeholder (MVP1)</text></svg>')
        return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()

    def _summary(self, job: dict) -> dict:
        return {
            "id": job["id"], "model": job["spec"].id, "prompt": job["prompt"][:80],
            "status": job["status"], "s": round(time.time() - job["created"], 2),
            "tokens": len(job.get("output_tokens", [])),
            "pts": job.get("estimate", {}).get("pts_estimate"),
        }


def escrowed_refund(job: dict) -> float:
    return round(job.get("estimate", {}).get("pts_estimate", 0.0), 3)
