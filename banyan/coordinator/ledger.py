"""Append-only, hash-chained points ledger (the MVP1 stand-in for the
eventual replicated/anchored ledger in DESIGN.md §6).

Entry types:
  grant          +balance   bootstrap/promotional points (expireable in prod)
  escrow         balance→escrowed   hold funds for a job's estimated price
  release        escrowed→balance   refund unused escrow
  burn           escrowed−=amt      user pays for a completed job (primary sink)
  mint           +balance   worker reward for VERIFIED compute (primary faucet)
  penalty        balance−=amt       fraud slash, burned (not redistributed)
  slash          escrowed−=amt      (reserved) slash of escrowed rewards

Chain: each entry carries prev_hash; hash = sha256(canonical(entry)).
The file is JSONL, re-verified on load. Tamper with a line and the next
load refuses to run — the MVP1 version of the Merkle-anchored transparency
log.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

from ..common.protocol import canonical

MAX_BALANCE = 10**12


class LedgerError(Exception):
    pass


class Ledger:
    def __init__(self, path: str):
        self.path = path
        self.entries: list[dict] = []
        self.balances: dict[str, float] = {}
        self.escrowed: dict[str, float] = {}
        if os.path.exists(path):
            self._load()
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "a").close()

    # -- chain -------------------------------------------------------------
    def _hash(self, entry: dict) -> str:
        body = {k: v for k, v in entry.items() if k != "hash"}
        return hashlib.sha256(canonical(body).encode()).hexdigest()[:32]

    def _load(self) -> None:
        prev = "GENESIS"
        with open(self.path) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                if e.get("prev") != prev or e.get("hash") != self._hash(e):
                    raise LedgerError(f"ledger integrity failure at entry {i}")
                prev = e["hash"]
                self.entries.append(e)
        self._rebuild_balances()

    def _rebuild_balances(self) -> None:
        self.balances, self.escrowed = {}, {}
        for e in self.entries:
            self._apply_balances(e)

    def _apply_balances(self, e: dict) -> None:
        t, a, amt = e["type"], e["account"], e["amount"]
        if t in ("grant", "mint"):
            self.balances[a] = self.balances.get(a, 0.0) + amt
        elif t == "escrow":
            need = amt
            have = self.balances.get(a, 0.0)
            if have + 1e-9 < need:
                raise LedgerError(f"escrow overdraft for {a}")
            self.balances[a] = have - need
            self.escrowed[a] = self.escrowed.get(a, 0.0) + need
        elif t == "release":
            self.escrowed[a] = self.escrowed.get(a, 0.0) - amt
            self.balances[a] = self.balances.get(a, 0.0) + amt
        elif t == "burn":
            self.escrowed[a] = self.escrowed.get(a, 0.0) - amt
        elif t == "slash":
            self.escrowed[a] = self.escrowed.get(a, 0.0) - amt
        elif t == "penalty":
            have = self.balances.get(a, 0.0)
            if have + 1e-9 < amt:
                raise LedgerError(f"penalty overdraft for {a}")
            self.balances[a] = have - amt
        else:
            raise LedgerError(f"unknown entry type {t}")

    # -- writes --------------------------------------------------------------
    def apply(self, type_: str, account: str, amount: float, ref: str = "") -> dict:
        amount = round(float(amount), 6)
        if amount < 0:
            raise LedgerError("negative amounts not allowed")
        entry = {
            "seq": len(self.entries),
            "ts": round(time.time(), 3),
            "type": type_,
            "account": account,
            "amount": amount,
            "ref": ref,
            "prev": self.entries[-1]["hash"] if self.entries else "GENESIS",
        }
        # validate against balances BEFORE committing (non-mutating check)
        if type_ == "escrow":
            if self.balances.get(account, 0.0) + 1e-9 < amount:
                raise LedgerError(f"escrow overdraft for {account}")
        elif type_ == "penalty":
            if self.balances.get(account, 0.0) + 1e-9 < amount:
                raise LedgerError(f"penalty overdraft for {account}")
        entry["hash"] = self._hash(entry)
        self.entries.append(entry)
        self._apply_balances(entry)
        with open(self.path, "a") as f:
            f.write(json.dumps(entry, separators=(",", ":")) + "\n")
        return entry

    # -- views ---------------------------------------------------------------
    def balance(self, account: str) -> float:
        return round(self.balances.get(account, 0.0), 3)

    def escrow_balance(self, account: str) -> float:
        return round(self.escrowed.get(account, 0.0), 3)

    def tail(self, n: int = 40) -> list[dict]:
        return list(reversed(self.entries[-n:]))

    def stats(self) -> dict:
        minted = sum(e["amount"] for e in self.entries if e["type"] == "mint")
        burned = sum(e["amount"] for e in self.entries if e["type"] in ("burn", "slash"))
        granted = sum(e["amount"] for e in self.entries if e["type"] == "grant")
        return {
            "entries": len(self.entries),
            "total_minted": round(minted, 2),
            "total_burned": round(burned, 2),
            "total_granted": round(granted, 2),
            "burn_mint_ratio": round(burned / minted, 3) if minted > 0 else None,
            "supply_live": round(minted + granted - burned, 2),
            "head": self.entries[-1]["hash"] if self.entries else "GENESIS",
        }
