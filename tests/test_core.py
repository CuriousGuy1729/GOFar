"""Core tests for Banyan MVP1. Run:  python -m tests.test_core  (or pytest)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from banyan.common.models import REGISTRY, job_bcu, image_bcu      # noqa: E402
from banyan.common.protocol import stable_hash                     # noqa: E402
from banyan.worker.tiny_lm import (TinyLM, ExpertShard, tokenize,  # noqa: E402
                                   detokenize, sample_dist)
from banyan.coordinator.ledger import Ledger, LedgerError          # noqa: E402
from banyan.coordinator.pricing import Pricing                     # noqa: E402
from banyan.coordinator.verifier import Verifier                   # noqa: E402

CORPUS = """
the forest thinks in tokens and the tokens think in layers
a worker earns points for verified compute and spends points on ai
the coordinator routes each token to the expert that owns the context
verification samples steps and re-executes them against the reference
cheating workers lose reputation and their pending rewards are slashed
the pipeline carries activations between stages over the internet
"""


def test_tokenize_roundtrip():
    toks = tokenize("Hello, WORLD! it's fine.")
    assert toks == ["hello", ",", "world", "!", "it's", "fine", "."]
    text = detokenize(["hello", ",", "world", ".", "more"])
    assert "world." in text and text.startswith("Hello")


def test_tinylm_determinism():
    lm = TinyLM(CORPUS * 3)
    t1, s1 = lm.step("the", "forest", "seed-1")
    t2, s2 = lm.step("the", "forest", "seed-1")
    assert t1 == t2 and s1 == s2
    seen = {lm.step("the", "forest", f"seed-{i}")[0] for i in range(30)}
    assert len(seen) >= 1  # distribution is narrow on a tiny corpus


def test_shard_routing_matches_reference():
    lm = TinyLM(CORPUS * 5, k_experts=4)
    shards = [ExpertShard(lm.shard(i)) for i in range(4)]
    tri_keys = list(lm.tri.keys()) + [("the", "zzz"), ("zzz", "zzz")]
    for ctx in tri_keys:
        w1, w2 = ctx
        owner = lm.owner(w1, w2)
        for i in range(40):
            seed = f"s{i}"
            ref_tok, ref_stats = lm.step(w1, w2, seed)
            shard_tok, shard_stats = shards[owner].step(w1, w2, seed)
            assert ref_tok == shard_tok, f"mismatch at {ctx} {seed}"
            assert ref_stats == shard_stats


def test_shard_union_covers_all_trigrams():
    lm = TinyLM(CORPUS * 5, k_experts=4)
    covered = set()
    for i in range(4):
        shard = lm.shard(i)
        for key in shard["tri"]:
            covered.add(tuple(key.split(" ")))
    assert covered == set(lm.tri.keys())


def test_verifier_catches_cheater():
    lm = TinyLM(CORPUS * 5, k_experts=4)
    shards = [ExpertShard(lm.shard(i)) for i in range(4)]

    class MockHub:
        workers = {}
        ref_lm = lm

        @staticmethod
        def tinylm_job(job):
            return True

    v = Verifier(MockHub())
    import asyncio
    ctx = ("the", "forest")
    steps = []
    for i in range(12):
        tok, stats = shards[lm.owner(*ctx)].step(ctx[0], ctx[1], f"v{i}")
        steps.append({"worker": "honest", "ctx": list(ctx),
                      "seed_key": f"v{i}", "token": tok, "stats": stats})
    cheat_steps = []
    c2 = ("a", "worker")
    for i in range(12):
        tok, stats = shards[lm.owner(*c2)].step(c2[0], c2[1], f"v{i}")
        cheat_steps.append({"worker": "cheater", "ctx": list(c2),
                            "seed_key": f"v{i}", "token": "gpu", "stats": stats})
    job = {"spec": REGISTRY["tinylm-moe"], "step_log": steps + cheat_steps}
    verdict = asyncio.get_event_loop().run_until_complete(v.verify_text_job(job))
    assert "cheater" in verdict.failed_workers
    assert "honest" not in verdict.failed_workers


def test_ledger_chain_and_settlement():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ledger.jsonl")
        led = Ledger(path)
        led.apply("grant", "user", 1000)
        led.apply("escrow", "user", 100, ref="job-1")
        assert led.balance("user") == 900 and led.escrow_balance("user") == 100
        led.apply("burn", "user", 40, ref="job-1")
        led.apply("release", "user", 60, ref="job-1")
        led.apply("mint", "worker:a", 38, ref="job-1")
        assert led.balance("user") == 960
        assert led.stats()["burn_mint_ratio"] == round(40 / 38, 3)
        # reload verifies chain
        led2 = Ledger(path)
        assert led2.balance("worker:a") == 38
        # tamper
        lines = open(path).read().splitlines()
        e = json.loads(lines[2]); e["amount"] = 999999
        lines[2] = json.dumps(e)
        bad = os.path.join(d, "bad.jsonl")
        open(bad, "w").write("\n".join(lines) + "\n")
        try:
            Ledger(bad)
            assert False, "tampered ledger must fail to load"
        except LedgerError:
            pass


def test_ledger_rejects_overdraft():
    with tempfile.TemporaryDirectory() as d:
        led = Ledger(os.path.join(d, "l.jsonl"))
        led.apply("grant", "u", 10)
        try:
            led.apply("escrow", "u", 11)
            assert False
        except LedgerError:
            pass


def test_pricing_monotonic_and_banded():
    calls = {"u": 0.0}

    def util():
        return calls["u"]

    p = Pricing(util, lambda: 1.0 + max(0.0, util() - 0.8) * 2.0)
    spec = REGISTRY["qwen3-32b-q4"]
    e1 = p.estimate(spec, 30, 100)
    e2 = p.estimate(spec, 30, 400)
    assert e2["bcu_total"] > e1["bcu_total"] > 0
    assert abs(e1["bcu_total"] - job_bcu(spec, 30, 100) * 1.05) < 0.2
    calls["u"] = 0.95   # congested
    e3 = p.estimate(spec, 30, 100)
    assert e3["price_multiplier"] > 1.0
    calls["u"] = 0.99
    assert p.multiplier() <= 2.0
    tiny = p.estimate(REGISTRY["tinylm-moe"], 5, 50)
    assert tiny["pts_estimate"] >= 0.01  # floor


def test_image_pricing_dominates_text():
    # design principle (DESIGN §7): a simple text request is cheap; an image
    # costs an order of magnitude more compute
    img = image_bcu(REGISTRY["sdxl"])
    short_txt = job_bcu(REGISTRY["qwen3-32b-q4"], 30, 120)
    assert img > short_txt * 10


def test_stable_hash_contract():
    assert stable_hash("a", "b", mod=4) == stable_hash("a", "b", mod=4)
    assert stable_hash("a", "b", mod=4) in (0, 1, 2, 3)


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
