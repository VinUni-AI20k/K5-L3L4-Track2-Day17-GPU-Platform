"""Section 2 · three kinds of work.  FROZEN.

W1  route cost   pure-Python arithmetic       CPU-bound, holds the GIL
W2  checksum     hashlib.sha256 over 160 x 1 MB CPU-bound, releases the GIL inside C
W3  remote call  socket round trip to iosrv   IO-bound, waits on the network
Each task is a tuple of plain ints so it can be pickled to another process.
"""
from __future__ import annotations

import asyncio
import hashlib
import socket

from lab.s2.iosrv import HOST, PORT

W1_STEPS = 800_000      # ~80-250 ms per task on a laptop core
W2_BLOCKS = 160         # 160 x 1 MB
W3_LATENCY_MS = 60


def w1_route_cost(seed: int, steps: int = W1_STEPS) -> int:
    x, acc = seed or 1, 0
    for _ in range(steps):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        acc += (x % 97) * (x % 13)
    return acc


_BLOCK = bytes(range(256)) * 4096   # 1 MB


def w2_checksum(seed: int, blocks: int = W2_BLOCKS) -> str:
    h = hashlib.sha256(seed.to_bytes(8, "little"))
    for _ in range(blocks):
        h.update(_BLOCK)
    return h.hexdigest()[:16]


def w3_remote_call(seed: int, latency_ms: int = W3_LATENCY_MS, port: int = PORT) -> str:
    with socket.create_connection((HOST, port), timeout=10) as s:
        s.sendall(f"{latency_ms}\n".encode())
        return s.makefile().readline().strip()


async def w3_remote_call_async(seed: int, latency_ms: int = W3_LATENCY_MS, port: int = PORT) -> str:
    reader, writer = await asyncio.open_connection(HOST, port)
    writer.write(f"{latency_ms}\n".encode())
    await writer.drain()
    line = (await reader.readline()).decode().strip()
    writer.close()
    await writer.wait_closed()
    return line


WORKLOADS = {"w1": w1_route_cost, "w2": w2_checksum, "w3": w3_remote_call}
