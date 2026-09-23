#!/usr/bin/env python3
"""Prepare Banyan's training data: merge DESIGN.md + the themed corpus into
data/corpus.txt (the text TinyLM-MoE is really trained on at boot).

Idempotent — safe to run from the devcontainer postCreateCommand.
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))


def build_corpus() -> Path:
    data = BASE / "data"
    data.mkdir(exist_ok=True)
    parts = []
    for p in [BASE / "DESIGN.md", BASE / "corpus" / "extra.txt"]:
        if p.exists():
            parts.append(p.read_text(errors="ignore"))
    out = data / "corpus.txt"
    out.write_text("\n".join(parts))
    return out


if __name__ == "__main__":
    path = build_corpus()
    toks = len(path.read_text().split())
    print(f"[prepare] corpus ready: {path} ({path.stat().st_size / 1024:.0f} KB, "
          f"{toks} words)")
