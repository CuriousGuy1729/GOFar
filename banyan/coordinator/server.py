"""Banyan coordinator — HTTP API + SSE streams + the worker TCP plane.

  GET  /                      web UI
  GET  /api/models            registry + indicative prices
  GET  /api/state             workers, economy, recent jobs (poll)
  POST /api/jobs              {model, prompt, max_tokens} -> {job_id, estimate}
  GET  /api/jobs/{id}/stream  SSE: tokens, cluster, verify, settlement...
  GET  /api/ledger            hash-chained ledger tail + stats
  GET  /api/price             live price estimate
  POST /api/demo/grant        +5,000 promo points (demo top-up)
  POST /api/demo/kill/{wid}   kill a worker (fault-tolerance demo)
  POST /api/demo/spawn        add a worker {profile, name, cheat}

Worker plane: newline-delimited JSON TCP on PLANE_PORT (see hub.serve_worker).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from ..common.models import REGISTRY, price_examples, image_bcu, job_bcu
from ..common.protocol import send_msg
from .hub import Hub
from .pricing import Pricing
from .scheduler import Scheduler
from .verifier import Verifier

BASE = Path(__file__).resolve().parents[2]


def load_corpus(data_dir: Path) -> str:
    """Boot-time training data: the project's own design doc + a themed corpus."""
    merged = data_dir / "corpus.txt"
    if merged.exists():
        return merged.read_text(errors="ignore")
    parts = []
    for p in [BASE / "DESIGN.md", BASE / "corpus" / "extra.txt"]:
        if p.exists():
            parts.append(p.read_text(errors="ignore"))
    return "\n".join(parts)


def create_app(plane_port: int = 9001, data_dir: Path | None = None) -> FastAPI:
    data_dir = data_dir or (BASE / "data")
    data_dir.mkdir(parents=True, exist_ok=True)
    hub = Hub(str(data_dir / "ledger.jsonl"), load_corpus(data_dir),
              k_experts=4)
    pricing = Pricing(hub.utilization, hub.price_multiplier)
    scheduler = Scheduler(hub, pricing, None)
    hub.verifier = Verifier(hub)
    scheduler.verifier = hub.verifier
    hub.ensure_demo_grant(25000.0)
    hub.scheduler = scheduler

    app = FastAPI(title="Banyan", version="0.1.0")
    app.state.hub = hub
    app.state.children: list[subprocess.Popen] = []

    @app.on_event("startup")
    async def _start() -> None:
        server = await asyncio.start_server(
            hub.serve_worker, "0.0.0.0", plane_port, limit=2**26)
        app.state.plane = server
        print(f"[banyan] worker plane listening on 0.0.0.0:{plane_port}", flush=True)

    @app.on_event("shutdown")
    async def _stop() -> None:
        app.state.plane.close()
        for child in app.state.children:
            try:
                child.terminate()
            except Exception:
                pass

    # ------------------------------------------------------------- pages
    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse((BASE / "web" / "index.html").read_text())

    # ------------------------------------------------------------- api
    @app.get("/api/models")
    async def models() -> dict:
        out = []
        for spec in REGISTRY.values():
            d = spec.to_dict()
            d["prices"] = price_examples(spec.id)
            out.append(d)
        return {"models": out}

    @app.get("/api/state")
    async def state() -> dict:
        return hub.state_dict()

    @app.get("/api/ledger")
    async def ledger(n: int = 40) -> dict:
        return {"tail": hub.ledger.tail(n), "stats": hub.ledger.stats()}

    @app.get("/api/price")
    async def price(model: str, in_tok: int = 30, out_tok: int = 120) -> dict:
        spec = REGISTRY.get(model)
        if spec is None:
            raise HTTPException(404, "unknown model")
        hops = 1 if spec.backend == "tinylm" else 2
        if spec.modality == "image":
            return pricing.estimate(spec, 1, 1, hops=1)
        return pricing.estimate(spec, in_tok, out_tok, hops=hops)

    @app.post("/api/jobs")
    async def create_job(request: Request) -> JSONResponse:
        body = await request.json()
        model = body.get("model")
        prompt = (body.get("prompt") or "").strip()
        if model not in REGISTRY:
            raise HTTPException(404, "unknown model")
        if not prompt:
            raise HTTPException(400, "empty prompt")
        spec = REGISTRY[model]
        if not spec.available:
            raise HTTPException(409, f"{spec.name} is roadmap (MVP5) — locked")
        max_tokens = int(body.get("max_tokens") or 96)
        max_tokens = max(8, min(max_tokens, 256))
        min_tokens = max(0, min(int(body.get("min_tokens") or 0), max_tokens))
        user = body.get("user") or hub.demo_user
        info = await scheduler.start_job(user, model, prompt, max_tokens,
                                         min_tokens=min_tokens)
        return JSONResponse(info)

    @app.get("/api/jobs/{job_id}/stream")
    async def job_stream(job_id: str) -> StreamingResponse:
        job = hub.jobs.get(job_id)
        if job is None:
            # job already finished (and was reaped): replay its summary
            summary = next((j for j in hub.job_history if j["id"] == job_id), None)
            if summary is None:
                raise HTTPException(404, "unknown job")

            async def replay():
                for ev in ({"event": "created", "replay": True, "summary": summary},
                           {"event": "done", "replay": True, "text": "",
                            "tokens": summary.get("tokens", 0)}):
                    yield f"data: {json.dumps(ev)}\n\n"
                yield "data: {\"event\": \"stream_end\"}\n\n"

            return StreamingResponse(replay(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache"})

        async def gen():
            q = job["queue"]
            while True:
                item = await q.get()
                if item is None:
                    yield "data: {\"event\": \"stream_end\"}\n\n"
                    return
                yield f"data: {json.dumps(item, separators=(',', ':'))}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------ demo rpcs
    @app.post("/api/demo/grant")
    async def grant(request: Request) -> dict:
        body = await request.json()
        user = body.get("user") or hub.demo_user
        hub.ledger.apply("grant", user, 5000.0, ref="demo-topup")
        return {"balance": hub.ledger.balance(user)}

    @app.post("/api/demo/kill/{wid}")
    async def kill(wid: str, hard: bool = True) -> dict:
        if not hub.kill_worker(wid, hard=hard):
            raise HTTPException(404, "no such worker")
        # if this worker was spawned via the API, also reap its process
        for child in app.state.children:
            argv = getattr(child, "args", [])
            if isinstance(argv, list) and any(wid in str(a) for a in argv):
                try:
                    child.terminate()
                except Exception:
                    pass
        return {"killed": wid, "hard": hard}

    def _spawn_worker(name: str, profile: str, owner: str | None, cheat: bool) -> str:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(BASE) + os.pathsep + env.get("PYTHONPATH", "")
        argv = [sys.executable, "-m", "banyan.worker.daemon",
                "--coord", f"127.0.0.1:{plane_port}",
                "--name", name, "--profile", profile]
        if owner:
            argv += ["--owner", owner]
        if cheat:
            argv += ["--cheat"]
        child = subprocess.Popen(argv, env=env, cwd=str(BASE),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        app.state.children.append(child)
        if cheat:
            # give the fraud demo teeth: the cheater has earlier earnings to lose
            try:
                hub.ledger.apply("grant", f"worker:{name}", 50.0,
                                 ref="demo-cheater-seed")
            except Exception:
                pass
        return name

    @app.post("/api/demo/spawn")
    async def spawn(request: Request) -> dict:
        body = await request.json()
        profile = body.get("profile") or random.choice(
            ["rtx4090", "rtx3090", "rtx3060", "m3max"])
        name = body.get("name") or f"{profile}-{random.randint(100, 999)}"
        cheat = bool(body.get("cheat"))
        _spawn_worker(name, profile, body.get("owner"), cheat)
        return {"spawned": name, "profile": profile, "cheat": cheat}

    return app


def main() -> None:
    ap = argparse.ArgumentParser(prog="banyan-coordinator")
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--plane-port", type=int, default=9001)
    args = ap.parse_args()
    import uvicorn
    app = create_app(plane_port=args.plane_port)
    uvicorn.run(app, host="0.0.0.0", port=args.web_port, log_level="warning")


if __name__ == "__main__":
    main()
