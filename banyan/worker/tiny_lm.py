"""TinyLM-MoE — the one model that is REALLY executed across workers in MVP1.

A word-level trigram language model with backoff, trained by counting over a
bundled corpus, and sharded MoE-style: every context (w1,w2) routes by stable
hash to exactly one expert worker, which owns the continuation distribution.

Why it exists: it lets the whole protocol run for real — shard distribution,
per-token expert routing, activation traffic between processes, deterministic
L2 re-execution verification, and fraud detection — on any machine, no GPU,
no gigabytes of weights. Big models run through the same protocol with timing
simulated from their real FLOP tables (see sim_backend.py).

Determinism: sampling uses a per-step seed key derived from (job_seed, step_i),
so the coordinator's reference model can independently re-execute any step and
catch a worker that returns tokens it did not compute.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from typing import Iterable

from ..common.protocol import stable_hash

_TOKEN_RE = re.compile(r"[a-z0-9']+|[.,!?;:]")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def detokenize(tokens: Iterable[str]) -> str:
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if i > 0 and tok not in ".,!?;:":
            out.append(" ")
        out.append(tok)
    text = "".join(out)
    sentences = text.split(". ")
    return ". ".join(s[:1].upper() + s[1:] for s in sentences).strip()


def sample_dist(pairs: list, seed_key: str) -> str:
    """Deterministic sample from [[token, count], ...] given a seed key."""
    rng = random.Random(seed_key)
    ordered = sorted(pairs, key=lambda p: p[0])
    total = sum(c for _, c in ordered)
    r = rng.random() * total
    cum = 0.0
    for tok, c in ordered:
        cum += c
        if r <= cum:
            return tok
    return ordered[-1][0]


class TinyLM:
    """Full model (used by the coordinator as reference / verification copy)."""

    def __init__(self, corpus_text: str, k_experts: int = 4):
        self.k = k_experts
        toks = tokenize(corpus_text)
        if len(toks) < 3:
            raise ValueError("corpus too small")
        self.uni: Counter = Counter(toks)
        self.bi: dict[str, Counter] = {}
        self.tri: dict[tuple[str, str], Counter] = {}
        for a, b, c in zip(toks, toks[1:], toks[2:]):
            self.bi.setdefault(b, Counter())[c] += 1   # P(next | last word)
            self.tri.setdefault((a, b), Counter())[c] += 1
        self.vocab_size = len(self.uni)

    # -- sharding ----------------------------------------------------------
    def shard(self, expert_id: int) -> dict:
        """MoE-style expert slice.

        Trigram entries route by hash(w1,w2) % K — the expert owns contexts.
        The bigram and unigram backoff tables are replicated on EVERY expert
        so that a shard's fallback chain is identical to the full model's
        (required for exact L2 re-execution verification).
        """
        tri_s: dict[str, list] = {}
        for (a, b), cnt in self.tri.items():
            if stable_hash(a, b, mod=self.k) == expert_id:
                tri_s[f"{a} {b}"] = [[t, c] for t, c in cnt.items()]
        bi_all: dict[str, list] = {
            w: [[t, c] for t, c in cnt.items()] for w, cnt in self.bi.items()
        }
        uni_top = [[t, c] for t, c in self.uni.most_common(1500)]
        return {"k": self.k, "expert": expert_id, "tri": tri_s, "bi": bi_all,
                "uni": uni_top}

    def shard_size(self, expert_id: int) -> int:
        return len(json.dumps(self.shard(expert_id)))

    # -- inference ----------------------------------------------------------
    def owner(self, w1: str, w2: str) -> int:
        return stable_hash(w1, w2, mod=self.k)

    def step(self, w1: str, w2: str, seed_key: str) -> tuple[str, dict]:
        if (w1, w2) in self.tri:
            pairs = [[t, c] for t, c in self.tri[(w1, w2)].items()]
            backoff = "tri"
        elif w2 in self.bi:
            pairs = [[t, c] for t, c in self.bi[w2].items()]
            backoff = "bi"
        else:
            pairs = [[t, c] for t, c in self.uni.most_common(500)]
            backoff = "uni"
        tok = sample_dist(pairs, seed_key)
        stats = {
            "owner": self.owner(w1, w2),
            "lookups": len(pairs),
            "backoff": backoff,
            "flops": len(pairs) * 8,  # table-scan cost, counted honestly
        }
        return tok, stats


class ExpertShard:
    """One expert slice, as loaded on a worker."""

    def __init__(self, data: dict):
        self.k = data["k"]
        self.expert = data["expert"]
        self.tri: dict[str, list] = data["tri"]
        self.bi: dict[str, list] = data["bi"]
        self.uni: list = data["uni"]

    @classmethod
    def from_json(cls, raw: str | bytes) -> "ExpertShard":
        return cls(json.loads(raw))

    def step(self, w1: str, w2: str, seed_key: str) -> tuple[str, dict]:
        dist = self.tri.get(f"{w1} {w2}")
        backoff = "tri"
        if dist is None:
            dist = self.bi.get(w2)
            backoff = "bi"
        if dist is None:
            dist = self.uni[:500]
            backoff = "uni"
        tok = sample_dist(dist, seed_key)
        stats = {
            "owner": stable_hash(w1, w2, mod=self.k),
            "lookups": len(dist),
            "backoff": backoff,
            "flops": len(dist) * 8,
        }
        return tok, stats
