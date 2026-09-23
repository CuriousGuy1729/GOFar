"""Hub — coordinator state: connected workers, reputation, utilization stats,
the reference TinyLM (used for routing + L2 verification), and the TCP
worker-plane server.

Key state kept per worker id (survives reconnects):
  reputation (0.3–1.1), jobs_done, earned_session — the worker's credit file.
"""
from __future__ import annotations

import asyncio
import time

from ..common.protocol import recv_msg, send_msg
from ..worker.tiny_lm import TinyLM
from .ledger import Ledger

DEMAND_WINDOW_S = 60.0


class WorkerHandle:
    def __init__(self, wid: str, writer: asyncio.StreamWriter, hello: dict, rep: dict):
        self.id = wid
        self.writer = writer
        self.capability = hello["worker"]["capability"]
        self.limits = hello["worker"].get("limits", {})
        self.owner = hello["worker"].get("owner")
        self.cheat = bool(hello["worker"].get("cheat"))
        self.rep = rep                     # shared dict {reputation, jobs_done, earned_session}
        self.busy_job: str | None = None
        self.connected_since = time.time()
        self.last_heartbeat: dict = {}

    @property
    def tflops(self) -> float:
        return float(self.capability.get("tflops", 0.1))

    @property
    def vram_gb(self) -> float:
        return float(self.capability.get("vram_gb", 0))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "device": self.capability.get("label"),
            "kind": self.capability.get("kind"),
            "real": self.capability.get("real", False),
            "vram_gb": self.vram_gb,
            "tflops": self.tflops,
            "cpu_gflops_measured": self.capability.get("cpu_gflops_measured"),
            "cpu_model": self.capability.get("cpu_model"),
            "limits": self.limits,
            "owner": self.owner,
            "cheat": self.cheat,
            "busy_job": self.busy_job,
            "reputation": round(self.rep["reputation"], 3),
            "jobs_done": self.rep["jobs_done"],
            "earned_session": round(self.rep["earned_session"], 2),
            "connected_s": round(time.time() - self.connected_since, 1),
            "heartbeat": self.last_heartbeat,
        }


class Hub:
    def __init__(self, ledger_path: str, corpus_text: str, k_experts: int = 4):
        self.ledger = Ledger(ledger_path)
        self.ref_lm = TinyLM(corpus_text, k_experts=k_experts)
        self.k_experts = k_experts
        self.shards: list[dict] = [self.ref_lm.shard(i) for i in range(k_experts)]
        self.shard_bytes = [len(__import__("json").dumps(s)) for s in self.shards]
        self.workers: dict[str, WorkerHandle] = {}
        self.rep: dict[str, dict] = {}      # wid -> credit file
        self.jobs: dict[str, dict] = {}     # active jobs
        self.job_history: list[dict] = []
        self.demand: list[tuple[float, float]] = []   # (ts, burned_bcus)
        self.demo_user = "demo"

    # -- worker lifecycle ----------------------------------------------------
    def credit_file(self, wid: str) -> dict:
        if wid not in self.rep:
            self.rep[wid] = {"reputation": 1.0, "jobs_done": 0, "earned_session": 0.0}
        return self.rep[wid]

    async def serve_worker(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        hello = await recv_msg(reader)
        if not hello or hello.get("type") != "HELLO":
            writer.close()
            return
        wid = hello["worker"]["id"]
        old = self.workers.get(wid)
        if old is not None:
            try:
                old.writer.close()
            except Exception:
                pass
        handle = WorkerHandle(wid, writer, hello, self.credit_file(wid))
        self.workers[wid] = handle
        print(f"[hub] worker online: {wid} device={handle.capability['label']} "
              f"tflops={handle.tflops} cheat={handle.cheat}", flush=True)
        try:
            await send_msg(writer, "WELCOME", worker_id=wid,
                           heartbeat_interval=4, plane="banyan-mvp1")
            while True:
                msg = await recv_msg(reader)
                if msg is None:
                    break
                mtype = msg.get("type")
                if mtype == "HEARTBEAT":
                    handle.last_heartbeat = msg.get("stats", {})
                elif mtype == "ACK":
                    pass
                elif mtype == "RESULT":
                    job = self.jobs.get(msg.get("job_id"))
                    if job is not None:
                        await job["wq"].put(msg)
                elif mtype == "BYE":
                    break
        except (ConnectionError, OSError):
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass
            if self.workers.get(wid) is handle:
                del self.workers[wid]
                print(f"[hub] worker offline: {wid}", flush=True)

    def kill_worker(self, wid: str, hard: bool = False) -> bool:
        """hard=True: SHUTDOWN message + transport abort — the daemon process
        exits and its assignment is truly lost (exercises shard re-assignment).
        soft: just drop the socket (daemon reconnects with state intact)."""
        h = self.workers.get(wid)
        if h is None:
            return False
        async def _do():
            if hard:
                try:
                    await send_msg(h.writer, "SHUTDOWN")
                except Exception:
                    pass
            try:
                h.writer.transport.abort() if hard else h.writer.close()
            except Exception:
                pass
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_do())
        except RuntimeError:
            pass
        return True

    def idle_workers(self) -> list[WorkerHandle]:
        return [w for w in self.workers.values() if w.busy_job is None]

    # -- economy stats ---------------------------------------------------------
    def record_demand(self, bcus: float) -> None:
        now = time.time()
        self.demand.append((now, bcus))
        self.demand[:] = [(t, b) for t, b in self.demand if now - t <= DEMAND_WINDOW_S]

    def utilization(self) -> float:
        now = time.time()
        self.demand[:] = [(t, b) for t, b in self.demand if now - t <= DEMAND_WINDOW_S]
        demand_bcu = sum(b for _, b in self.demand)
        capacity_tflops = sum(w.tflops for w in self.workers.values())
        capacity_bcu = capacity_tflops * DEMAND_WINDOW_S   # tflops*s = 1e12*s flops / 1e12
        if capacity_bcu <= 0:
            return 0.0
        return min(demand_bcu / capacity_bcu, 1.0)

    def price_multiplier(self) -> float:
        u = self.utilization()
        return min(1.0 + max(0.0, u - 0.8) * 2.0, 2.0)

    def emission_governor(self) -> float:
        u = self.utilization()
        if u < 0.5:
            return 0.7
        if u <= 0.85:
            return 1.0
        return 1.25

    # -- accounts -----------------------------------------------------------
    def ensure_demo_grant(self, amount: float = 25000.0) -> bool:
        """Seed the demo user once per fresh ledger (type: grant = promo)."""
        if self.ledger.balance(self.demo_user) == 0 and \
                sum(1 for e in self.ledger.entries if e["account"] == self.demo_user) == 0:
            self.ledger.apply("grant", self.demo_user, amount, ref="bootstrap-promo")
            return True
        return False

    def tinylm_job(self, job: dict) -> bool:
        return job["spec"].backend == "tinylm"

    def state_dict(self) -> dict:
        return {
            "workers": [w.to_dict() for w in self.workers.values()],
            "demo_user": {
                "id": self.demo_user,
                "balance": self.ledger.balance(self.demo_user),
                "escrowed": self.ledger.escrow_balance(self.demo_user),
            },
            "economy": {
                "utilization": round(self.utilization(), 4),
                "price_multiplier": round(self.price_multiplier(), 3),
                "emission_governor": self.emission_governor(),
                "ledger": self.ledger.stats(),
            },
            "jobs_active": [j["id"] for j in self.jobs.values()],
            "jobs_recent": self.job_history[-12:],
            "model_stats": {
                "ref_vocab": self.ref_lm.vocab_size,
                "experts": self.k_experts,
                "shard_kb": [round(b / 1024, 1) for b in self.shard_bytes],
            },
        }
