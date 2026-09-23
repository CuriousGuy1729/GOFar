#!/usr/bin/env python3
"""Boot the full Banyan MVP1 demo in one command.

  python scripts/boot_demo.py

Spawns:
  * coordinator (HTTP UI on :8080, worker plane on :9001)
  * 4 workers: rtx4090 (owned by demo user), rtx3090, rtx3060, m3max

Then open http://localhost:8080 .
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))


def build_corpus() -> None:
    data = BASE / "data"
    data.mkdir(exist_ok=True)
    parts = []
    for p in [BASE / "DESIGN.md", BASE / "corpus" / "extra.txt"]:
        if p.exists():
            parts.append(p.read_text(errors="ignore"))
    (data / "corpus.txt").write_text("\n".join(parts))


def spawn_worker(args, name: str, profile: str, owner: str | None = None,
                 cheat: bool = False) -> subprocess.Popen:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(BASE) + os.pathsep + env.get("PYTHONPATH", "")
    argv = [sys.executable, "-m", "banyan.worker.daemon",
            "--coord", f"127.0.0.1:{args.plane_port}",
            "--name", name, "--profile", profile]
    if owner:
        argv += ["--owner", owner]
    if cheat:
        argv += ["--cheat"]
    return subprocess.Popen(argv, env=env, cwd=str(BASE))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--plane-port", type=int, default=9001)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cheaters", type=int, default=0,
                    help="also spawn N cheating workers (verification demo)")
    args = ap.parse_args()

    build_corpus()
    children: list[subprocess.Popen] = []

    def shutdown(*_a) -> None:
        for c in children:
            try:
                c.terminate()
            except Exception:
                pass
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    profiles = ["rtx4090", "rtx3090", "rtx3060", "m3max"]
    for i in range(args.workers):
        profile = profiles[i % len(profiles)]
        owner = "demo" if i == 0 else None   # one worker funds the demo user
        name = f"{profile}-{i + 1:02d}"
        children.append(spawn_worker(args, name, profile, owner))
        print(f"[boot] worker {name} ({profile}, owner={owner})")

    for i in range(args.cheaters):
        name = f"cheater-{i + 1:02d}"
        children.append(spawn_worker(args, name, "rtx3090", cheat=True))
        print(f"[boot] CHEATER worker {name} (will be caught by verification)")

    print(f"[boot] coordinator  http://0.0.0.0:{args.web_port}")
    print(f"[boot] worker plane tcp://0.0.0.0:{args.plane_port}")

    import uvicorn
    from banyan.coordinator.server import create_app
    uvicorn.run(create_app(plane_port=args.plane_port),
                host="0.0.0.0", port=args.web_port, log_level="warning")


if __name__ == "__main__":
    main()
