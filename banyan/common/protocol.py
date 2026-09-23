"""Wire protocol shared by workers and coordinator.

Transport: newline-delimited JSON over TCP (asyncio streams).
Every message: {"type": ..., "v": 1, ...fields}
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any

VERSION = 1

# simulation wall-clock compression: simulated GPU work runs this factor
# faster than reality so demos stay interactive. Raw FLOP numbers in
# telemetry are the TRUE figures; only the sleeps are compressed.
SIM_COMPRESSION = 40

# max activation payload (bytes) shipped between stages per step in sim mode
MAX_ACTIVATION_BYTES = 16384


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def stable_hash(*parts: str, mod: int | None = None) -> int:
    """Cross-process stable hash (md5-based; crypto-irrelevant, determinism-relevant)."""
    h = hashlib.md5("|".join(parts).encode()).digest()
    v = int.from_bytes(h[:8], "big")
    return v % mod if mod is not None else v


async def send_msg(writer: asyncio.StreamWriter, type_: str, **fields: Any) -> None:
    msg = {"type": type_, "v": VERSION, **fields}
    writer.write((json.dumps(msg, separators=(",", ":")) + "\n").encode())
    await writer.drain()


async def recv_msg(reader: asyncio.StreamReader) -> dict[str, Any] | None:
    """Returns None on clean EOF."""
    try:
        line = await reader.readline()
    except (ConnectionResetError, asyncio.IncompleteReadError):
        return None
    if not line:
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return {"type": "BADMSG", "raw": line[:200].decode(errors="replace")}
