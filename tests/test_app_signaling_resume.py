"""Signaling survives a dropped websocket: the member resumes with its id and
nobody hears it left; after the grace period it does leave; newcomers during
the gap are introduced so offers still go one way."""

import asyncio
import socket

import pytest
from aiohttp import web

from semface.app.signaling import SignalingClient, SignalingServer


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


async def _server(grace_s: float):
    srv = SignalingServer(grace_s=grace_s)
    runner = web.AppRunner(srv.build_app())
    await runner.setup()
    port = _port()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    return srv, runner, f"ws://127.0.0.1:{port}/ws"


class Recorder:
    def __init__(self, name, url, room="r"):
        self.c = SignalingClient(url, room, name)
        self.events = []
        self.c.on_peers = lambda peers: self.events.append(("peers", sorted(p["name"] for p in peers)))
        self.c.on_peer_joined = lambda p: self.events.append(("joined", p["name"]))
        self.c.on_peer_left = lambda pid: self.events.append(("left", pid))
        self.c.on_reconnecting = lambda: self.events.append(("reconnecting",))
        self.c.on_rejoined = lambda resumed, peers: self.events.append(
            ("rejoined", resumed, sorted(p["name"] for p in peers)))

    async def start(self):
        await self.c.connect()
        self.task = asyncio.ensure_future(self.c.run())

    async def drop(self):
        """The network goes away: the socket closes without a "bye"."""
        await self.c._ws.close()


async def _wait(cond, timeout=5.0):
    t = 0.0
    while not cond():
        await asyncio.sleep(0.02)
        t += 0.02
        if t > timeout:
            raise AssertionError("timed out")


def test_resume_within_grace_keeps_the_id_and_introduces_newcomers():
    async def main():
        srv, runner, url = await _server(grace_s=5.0)
        a, b, c = Recorder("A", url), Recorder("B", url), Recorder("C", url)
        try:
            await a.start()
            await _wait(lambda: a.c.peer_id)
            await b.start()
            await _wait(lambda: ("joined", "B") in a.events)
            a_id = a.c.peer_id
            await a.drop()
            await _wait(lambda: ("reconnecting",) in a.events)
            await c.start()                                  # joins while A is away
            await _wait(lambda: c.events and c.events[0][0] == "peers")
            assert c.events[0] == ("peers", ["B"])           # A is a ghost: not offered to
            await _wait(lambda: any(e[0] == "rejoined" for e in a.events), timeout=6)
            assert a.c.peer_id == a_id
            assert ("rejoined", True, ["B", "C"]) in a.events
            await _wait(lambda: ("joined", "A") in c.events)  # C waits for A's offer
            assert not any(e[0] == "left" for e in b.events) # B never saw A leave
            assert ("joined", "A") not in b.events           # ...nor join again
        finally:
            for r in (a, b, c):
                await r.c.close()
            await runner.cleanup()
    asyncio.run(main())


def test_after_the_grace_the_member_leaves():
    async def main():
        srv, runner, url = await _server(grace_s=0.3)
        a, b = Recorder("A", url), Recorder("B", url)
        a.c.reconnect = False                                # gone for good
        try:
            await a.start()
            await _wait(lambda: a.c.peer_id)
            await b.start()
            await _wait(lambda: ("joined", "B") in a.events)
            a_id = a.c.peer_id
            await a.drop()
            await asyncio.sleep(0.1)
            assert ("left", a_id) not in b.events
            await _wait(lambda: ("left", a_id) in b.events, timeout=3)
        finally:
            for r in (a, b):
                await r.c.close()
            await runner.cleanup()
    asyncio.run(main())


def test_bye_leaves_at_once():
    async def main():
        srv, runner, url = await _server(grace_s=30.0)
        a, b = Recorder("A", url), Recorder("B", url)
        try:
            await a.start()
            await _wait(lambda: a.c.peer_id)
            await b.start()
            await _wait(lambda: ("joined", "B") in a.events)
            a_id = a.c.peer_id
            await a.c.close()                                # sends "bye"
            await _wait(lambda: ("left", a_id) in b.events, timeout=2)
        finally:
            await b.c.close()
            await runner.cleanup()
    asyncio.run(main())


def test_new_id_after_a_server_restart():
    async def main():
        srv, runner, url = await _server(grace_s=5.0)
        a = Recorder("A", url)
        await a.start()
        await _wait(lambda: a.c.peer_id)
        old = a.c.peer_id
        srv.rooms.clear()                                    # the server forgot everyone
        await a.drop()
        await _wait(lambda: any(e[0] == "rejoined" for e in a.events), timeout=6)
        assert ("rejoined", False, []) in a.events and a.c.peer_id != old
        await a.c.close()
        await runner.cleanup()
    asyncio.run(main())
