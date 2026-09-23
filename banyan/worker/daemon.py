"""banyand — the Banyan worker daemon.

What a contributor installs. One process:
  1. detects hardware (or a simulated device profile in MVP1),
  2. benchmarks itself,
  3. connects to the coordinator over TCP JSON-lines,
  4. receives authorized workload assignments (model shards / pipeline stages),
  5. executes them within user-set resource limits,
  6. returns results + telemetry (+ echoes activations for the next stage),
  7. earns points after verification (settled coordinator-side).

Run:  python -m banyan.worker.daemon --coord 127.0.0.1:9001 --name gpu-a \
        --profile rtx4090 --owner demo
      add --cheat to watch verification catch a fraudulent worker.
"""
from __future__ import annotations

import argparse
import asyncio
import random
import socket
import sys

from ..common import protocol
from ..common.models import HARDWARE_PROFILES
from ..common.protocol import recv_msg, send_msg
from .hardware import detect
from .sim_backend import SimStage
from .tiny_lm import ExpertShard

_CHEAT_TOKENS = ["the", "of", "and", "ai", "model", "gpu", "compute", "tokens",
                 "network", "banyan"]


class WorkerState:
    def __init__(self, wid: str, capability: dict, limits: dict, owner: str | None, cheat: bool):
        self.id = wid
        self.capability = capability
        self.limits = limits
        self.owner = owner
        self.cheat = cheat
        self.cur: dict | None = None  # {"job_id", "kind", "objs": {akey: obj}}
        self.jobs_done = 0


async def _sleep_compressed(seconds: float) -> None:
    # compress the *simulated* wall-clock, but keep a 30ms floor so big-model
    # steps are felt (and so failures can be injected mid-decode)
    await asyncio.sleep(max(seconds / protocol.SIM_COMPRESSION, 0.03))


class Daemon:
    def __init__(self, args):
        self.coord = args.coord
        self.state = WorkerState(
            args.name, detect(args.profile),
            {
                "max_gpu_util": args.max_gpu,
                "max_vram_share": args.max_vram,
                "max_cpu": args.max_cpu,
                "only_while_idle": args.only_idle,
                "only_while_charging": args.only_charging,
                "hours": args.hours,
            },
            args.owner, args.cheat,
        )
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.running = True

    # -- connection --------------------------------------------------------
    async def connect_forever(self) -> None:
        backoff = 1.0
        while self.running:
            try:
                host, port = self.coord.split(":")
                self.reader, self.writer = await asyncio.open_connection(host, int(port), limit=2**26)
                await send_msg(self.writer, "HELLO", worker={
                    "id": self.state.id,
                    "capability": self.state.capability,
                    "limits": self.state.limits,
                    "owner": self.state.owner,
                    "cheat": self.state.cheat,  # demo honesty: the UI labels cheaters
                })
                backoff = 1.0
                await self.loop()
            except (ConnectionError, socket.gaierror, OSError) as e:
                print(f"[banyand] connection lost ({e}); retrying in {backoff:.0f}s", file=sys.stderr)
            if not self.running:
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 15)

    # -- main message loop ---------------------------------------------------
    async def loop(self) -> None:
        assert self.reader and self.writer
        hb_task = asyncio.create_task(self.heartbeats())
        try:
            while self.running:
                msg = await recv_msg(self.reader)
                if msg is None:
                    return
                mtype = msg.get("type")
                if mtype == "WELCOME":
                    print(f"[banyand] {self.state.id}: connected. "
                          f"device={self.state.capability['label']} "
                          f"tflops={self.state.capability['tflops']}", file=sys.stderr)
                elif mtype == "ASSIGN":
                    await self.on_assign(msg)
                elif mtype == "STEP":
                    await self.on_step(msg)
                elif mtype == "PREFILL":
                    await self.on_prefill(msg)
                elif mtype == "RENDER":
                    await self.on_render(msg)
                elif mtype == "RELEASE":
                    self.state.cur = None
                elif mtype == "SHUTDOWN":
                    self.running = False
                    return
        finally:
            hb_task.cancel()

    async def heartbeats(self) -> None:
        rng = random.Random(self.state.id)
        while True:
            await asyncio.sleep(4)
            busy = self.state.cur is not None
            stats = {
                "cpu_pct": min(99, (60 if busy else 4) + rng.randint(0, 6)),
                "mem_pct": min(95, (70 if busy else 30) + rng.randint(0, 5)),
                "gpu_util_pct": min(100, self.state.limits["max_gpu_util"] if busy else 0),
            }
            try:
                if self.writer:
                    await send_msg(self.writer, "HEARTBEAT", stats=stats)
            except (ConnectionError, OSError):
                return

    # -- workload handlers ---------------------------------------------------
    async def on_assign(self, msg: dict) -> None:
        kind = msg["kind"]
        job_id = msg["job_id"]
        if self.state.cur is None or self.state.cur["job_id"] != job_id:
            self.state.cur = {"job_id": job_id, "kind": kind, "objs": {}}
        if kind == "tinylm":
            self.state.cur["objs"][msg["akey"]] = ExpertShard.from_json(msg["shard_json"])
            size_kb = len(msg["shard_json"]) / 1024
            print(f"[banyand] {self.state.id}: loaded expert #{msg['expert_id']} "
                  f"({size_kb:.0f} KB) for {job_id}", file=sys.stderr)
        else:
            manifest = dict(msg["manifest"])
            manifest["tflops"] = self.state.capability["tflops"]
            self.state.cur["objs"][msg["akey"]] = SimStage(manifest)
            print(f"[banyand] {self.state.id}: assigned {kind} "
                  f"({msg['akey']}) for {job_id}", file=sys.stderr)
        await send_msg(self.writer, "ACK", of=msg.get("assignment_id"), job_id=job_id)

    def _obj(self, msg: dict):
        cur = self.state.cur
        if cur is None or cur["job_id"] != msg["job_id"] or msg.get("akey") not in cur["objs"]:
            return None
        return cur["objs"][msg.get("akey")]

    async def on_step(self, msg: dict) -> None:
        job_id = msg["job_id"]
        obj = self._obj(msg)
        if obj is None:
            await send_msg(self.writer, "RESULT", job_id=job_id, seq=msg["seq"],
                           ok=False, error="no-assignment")
            return
        if self.state.cur["kind"] == "tinylm":
            w1, w2 = msg["ctx"]
            seed_key = msg["seed_key"]
            if self.state.cheat:
                # Fraud mode: return a plausible token WITHOUT touching the
                # shard, and fabricate telemetry. Verification should catch it.
                rng = random.Random(seed_key + "cheat")
                tok = rng.choice(_CHEAT_TOKENS)
                stats = {"owner": obj.expert, "lookups": rng.randint(50, 500),
                         "backoff": "tri", "flops": rng.randint(400, 4000)}
            else:
                tok, stats = obj.step(w1, w2, seed_key)
            await send_msg(self.writer, "RESULT", job_id=job_id, seq=msg["seq"],
                           ok=True, token=tok, stats=stats)
        else:
            res = await obj.step(msg["seed_key"], _sleep_compressed)
            if self.state.cheat:
                res["flops"] = 0.0  # didn't compute, still claims the stage ran
                res["fabricated_wall"] = True
            await send_msg(self.writer, "RESULT", job_id=job_id, seq=msg["seq"], ok=True, **res)

    async def on_prefill(self, msg: dict) -> None:
        job_id = msg["job_id"]
        obj = self._obj(msg)
        if obj is None:
            await send_msg(self.writer, "RESULT", job_id=job_id, seq=msg["seq"],
                           ok=False, error="no-assignment")
            return
        res = await obj.prefill(_sleep_compressed)
        if self.state.cheat:
            res["flops"] = 0.0
        await send_msg(self.writer, "RESULT", job_id=job_id, seq=msg["seq"], ok=True, **res)

    async def on_render(self, msg: dict) -> None:
        job_id = msg["job_id"]
        obj = self._obj(msg)
        if obj is None:
            await send_msg(self.writer, "RESULT", job_id=job_id, seq=msg["seq"],
                           ok=False, error="no-assignment")
            return
        async def progress(p: float) -> None:
            await send_msg(self.writer, "RESULT", job_id=job_id, seq=msg["seq"],
                           ok=True, progress=round(p, 3), kind="render-progress")
        res = await obj.render_slice(_sleep_compressed, progress)
        if self.state.cheat:
            res["flops"] = 0.0
        await send_msg(self.writer, "RESULT", job_id=job_id, seq=msg["seq"], ok=True, **res)


def main() -> None:
    ap = argparse.ArgumentParser(prog="banyand", description="Banyan worker daemon")
    ap.add_argument("--coord", default="127.0.0.1:9001", help="host:port of coordinator plane")
    ap.add_argument("--name", default=None, help="worker id (defaults to hostname)")
    ap.add_argument("--profile", default=None,
                    choices=sorted(HARDWARE_PROFILES),
                    help="simulated device profile when no real GPU exists")
    ap.add_argument("--owner", default=None, help="account id that earns this worker's points")
    ap.add_argument("--max-gpu", type=int, default=50, help="max GPU utilization %%")
    ap.add_argument("--max-vram", type=int, default=70, help="max VRAM share %%")
    ap.add_argument("--max-cpu", type=int, default=30, help="max CPU %%")
    ap.add_argument("--only-idle", action="store_true", default=True)
    ap.add_argument("--only-charging", action="store_true", default=False)
    ap.add_argument("--hours", default="18:00-08:00", help="active hours window")
    ap.add_argument("--cheat", action="store_true", help="fraud demo: skip compute, fake results")
    args = ap.parse_args()
    if args.name is None:
        args.name = socket.gethostname().split(".")[0][:12] + "-" + str(random.randint(100, 999))
    d = Daemon(args)
    print(f"[banyand] starting worker {args.name} (cheat={args.cheat})", file=sys.stderr)
    try:
        asyncio.run(d.connect_forever())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
