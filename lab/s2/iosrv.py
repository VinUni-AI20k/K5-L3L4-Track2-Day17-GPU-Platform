"""Local IO service: plays the role of 'a GPU replica behind the network'.  FROZEN.

Protocol (one line per request):  "<latency_ms>\n"  ->  replies "ok <pid>\n" after that delay.
Bound to 127.0.0.1 only.
"""
from __future__ import annotations

import asyncio
import os
import socket

HOST = "127.0.0.1"
PORT = int(os.environ.get("LAB_PORT", "29170"))


async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while line := await reader.readline():
            ms = min(max(float(line.strip() or 0), 0.0), 5000.0)
            await asyncio.sleep(ms / 1000)
            writer.write(f"ok {os.getpid()}\n".encode())
            await writer.drain()
    except (ConnectionError, ValueError):
        pass
    finally:
        writer.close()


async def _serve(port: int) -> None:
    server = await asyncio.start_server(_handle, HOST, port, backlog=2048)
    async with server:
        await server.serve_forever()


def serve(port: int = PORT) -> None:
    asyncio.run(_serve(port))


def is_up(port: int = PORT) -> bool:
    try:
        with socket.create_connection((HOST, port), timeout=0.5):
            return True
    except OSError:
        return False
