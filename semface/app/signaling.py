# coding: utf-8
# Adapted from the team's fomm_conference app (D:\FYP\FOMM\fomm_conference).
"""
Room signaling over a websocket.

    python -m semface.app.signaling            # ws://0.0.0.0:8765/ws, GET /rooms

The server is a pure relay: it never sees media, only SDP and ICE. Rooms form a
full mesh, and the join order settles who offers — a newcomer receives the list
of peers already present and offers to each of them, so both sides of every pair
agree on their role without any glare handling.

Reconnecting: a websocket that drops without "bye" (Wi-Fi blip, laptop lid)
leaves its member in the room for GRACE_S as a ghost. The calls themselves are
peer to peer and carry on; nobody is told the member left. If the client comes
back within the grace ("join" with "resume": its old id) it gets the same id
back ("resumed": true) and anyone who joined meanwhile is introduced to it as
"peer-joined", so they still settle who offers. After the grace, "peer-left".
"""

import argparse
import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from aiohttp import WSMsgType, web

log = logging.getLogger("signaling")

DEFAULT_PORT = 8765
GRACE_S = 15.0               # a dropped member stays in its room this long, waiting to resume


# ── server ───────────────────────────────────────────────────────────────────

@dataclass
class _Member:
    peer_id: str
    name: str
    ws: Optional[web.WebSocketResponse]          # None while it is a ghost (dropped, may resume)
    joined_at: float = field(default_factory=time.monotonic)
    ghost_since: Optional[float] = None
    expire: Optional[asyncio.TimerHandle] = None


@dataclass
class _Room:
    name: str
    members: dict[str, _Member] = field(default_factory=dict)


class SignalingServer:
    def __init__(self, grace_s: float = GRACE_S):
        self.rooms: dict[str, _Room] = {}
        self.grace_s = grace_s

    def build_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/ws", self.ws_handler)
        app.router.add_get("/rooms", self.rooms_handler)
        app.router.add_get("/", self.index_handler)
        return app

    async def index_handler(self, request):
        return web.Response(
            text="SemFace conference signaling server. Connect to /ws\n")

    async def rooms_handler(self, request):
        return web.json_response({
            name: [{"id": m.peer_id, "name": m.name} for m in room.members.values()]
            for name, room in self.rooms.items()
        })

    async def ws_handler(self, request):
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=4 * 1024 * 1024)
        await ws.prepare(request)

        member: Optional[_Member] = None
        room: Optional[_Room] = None
        said_bye = False

        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue
                kind = data.get("type")

                if kind == "join" and member is None:
                    room_name = str(data.get("room", "lobby"))
                    room = self.rooms.setdefault(room_name, _Room(room_name))
                    old = room.members.get(str(data.get("resume") or ""))
                    if old is not None:
                        member = old
                        await self._resume(room, member, ws, str(data.get("name") or member.name))
                        continue
                    peer_id = str(data.get("peer_id") or uuid.uuid4().hex[:8])
                    name = str(data.get("name") or peer_id)

                    existing = [{"id": m.peer_id, "name": m.name}
                                for m in room.members.values() if m.ws is not None]
                    member = _Member(peer_id, name, ws)
                    room.members[peer_id] = member
                    log.info("%s (%s) joined %s (%d present)",
                             name, peer_id, room_name, len(room.members))

                    await _send(ws, {"type": "joined", "peer_id": peer_id,
                                     "room": room_name, "peers": existing, "resumed": False})
                    await self._broadcast(room, {
                        "type": "peer-joined",
                        "peer": {"id": peer_id, "name": name},
                    }, exclude=peer_id)

                elif kind == "signal" and member is not None and room is not None:
                    target = room.members.get(str(data.get("to")))
                    if target is not None:
                        await _send(target.ws, {"type": "signal",
                                                "from": member.peer_id,
                                                "data": data.get("data")})

                elif kind == "bye":
                    said_bye = True
                    break
        finally:
            # A newer connection may have taken this member over (resume):
            # then this one's end means nothing.
            if member is not None and room is not None and member.ws is ws:
                if said_bye or self.grace_s <= 0:
                    await self._remove(room, member)
                else:
                    member.ws = None
                    member.ghost_since = time.monotonic()
                    log.info("%s (%s) dropped from %s; holding the place %.0f s",
                             member.name, member.peer_id, room.name, self.grace_s)
                    member.expire = asyncio.get_running_loop().call_later(
                        self.grace_s, lambda: asyncio.ensure_future(self._expire(room, member)))
        return ws

    async def _resume(self, room: _Room, member: _Member, ws, name: str):
        """`member` comes back on a new websocket: same id, no peer-left."""
        if member.expire is not None:
            member.expire.cancel()
            member.expire = None
        stale, member.ws, member.name = member.ws, ws, name
        since = member.ghost_since if member.ghost_since is not None else member.joined_at
        member.ghost_since = None
        others = [m for m in room.members.values() if m is not member and m.ws is not None]
        log.info("%s (%s) resumed in %s", name, member.peer_id, room.name)
        await _send(ws, {"type": "joined", "peer_id": member.peer_id, "room": room.name,
                         "peers": [{"id": m.peer_id, "name": m.name} for m in others], "resumed": True})
        for m in others:
            if m.joined_at >= since:                 # never heard of it: it offers to them
                await _send(m.ws, {"type": "peer-joined", "peer": {"id": member.peer_id, "name": name}})
        if stale is not None and not stale.closed:
            await stale.close()

    async def _expire(self, room: _Room, member: _Member):
        member.expire = None
        if member.ws is None and room.members.get(member.peer_id) is member:
            await self._remove(room, member)

    async def _remove(self, room: _Room, member: _Member):
        if room.members.get(member.peer_id) is not member:
            return
        room.members.pop(member.peer_id, None)
        log.info("%s left %s (%d remain)", member.name, room.name, len(room.members))
        await self._broadcast(room, {"type": "peer-left", "peer_id": member.peer_id})
        if not room.members and self.rooms.get(room.name) is room:
            self.rooms.pop(room.name, None)

    async def _broadcast(self, room: _Room, payload: dict, exclude: str = ""):
        for m in list(room.members.values()):
            if m.peer_id != exclude and m.ws is not None:
                await _send(m.ws, payload)


async def _send(ws, payload: dict):
    if ws is None:                                   # a ghost: dropped until it resumes
        return
    try:
        await ws.send_str(json.dumps(payload))
    except Exception:
        pass


# ── client ───────────────────────────────────────────────────────────────────

class SignalingClient:
    """Thin websocket client; dispatches server events to registered handlers."""

    def __init__(self, url: str, room: str, name: str):
        self.url = url
        self.room = room
        self.name = name
        self.peer_id: Optional[str] = None
        self._ws = None
        self._session = None
        self.on_peers: Callable[[list], Any] = lambda peers: None
        self.on_peer_joined: Callable[[dict], Any] = lambda peer: None
        self.on_peer_left: Callable[[str], Any] = lambda pid: None
        self.on_signal: Callable[[str, dict], Any] = lambda src, data: None
        # Reconnecting (see the module docstring): the link dropped, and the
        # join after it: (resumed with the same id?, the peers present now).
        self.on_reconnecting: Callable[[], Any] = lambda: None
        self.on_rejoined: Callable[[bool, list], Any] = lambda resumed, peers: None
        self.reconnect = True
        self._closing = False
        self._joined = False

    async def connect(self):
        import aiohttp
        if self._session is None:
            self._session = aiohttp.ClientSession()
        self._ws = await self._session.ws_connect(self.url, heartbeat=20,
                                                  max_msg_size=4 * 1024 * 1024)
        join = {"type": "join", "room": self.room, "name": self.name}
        if self.peer_id:
            join["resume"] = self.peer_id
        await self._ws.send_str(json.dumps(join))

    async def run(self):
        """Read events until close(); after a drop, reconnect (1, 2, 4 ... 10 s apart)."""
        while True:
            await self._read()
            if self._closing or not self.reconnect:
                return
            log.warning("signaling connection lost; reconnecting")
            await _maybe_await(self.on_reconnecting())
            delay = 1.0
            while not self._closing:
                await asyncio.sleep(delay)
                try:
                    await self.connect()
                    break
                except Exception as exc:
                    log.info("signaling: still unreachable (%s)", exc)
                    delay = min(10.0, delay * 2)
            if self._closing:
                return

    async def _read(self):
        async for msg in self._ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            kind = data.get("type")
            if kind == "joined":
                old, self.peer_id = self.peer_id, data["peer_id"]
                if not self._joined:
                    self._joined = True
                    await _maybe_await(self.on_peers(data.get("peers", [])))
                else:
                    resumed = bool(data.get("resumed")) and old == self.peer_id
                    await _maybe_await(self.on_rejoined(resumed, data.get("peers", [])))
            elif kind == "peer-joined":
                await _maybe_await(self.on_peer_joined(data["peer"]))
            elif kind == "peer-left":
                await _maybe_await(self.on_peer_left(data["peer_id"]))
            elif kind == "signal":
                await _maybe_await(self.on_signal(data["from"], data["data"]))

    async def signal(self, to: str, data: dict):
        if self._ws is not None and not self._ws.closed:
            await self._ws.send_str(json.dumps(
                {"type": "signal", "to": to, "data": data}))

    async def close(self):
        self._closing = True
        try:
            if self._ws is not None and not self._ws.closed:
                await self._ws.send_str(json.dumps({"type": "bye"}))
                await self._ws.close()
        finally:
            if self._session is not None:
                await self._session.close()


async def _maybe_await(value):
    if asyncio.iscoroutine(value):
        await value


# ── entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Signaling server for the SemFace conference app")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--grace", type=float, default=GRACE_S,
                        help="seconds a dropped member keeps its place, to resume (0: leave at once)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(name)-12s %(message)s", datefmt="%H:%M:%S")

    server = SignalingServer(grace_s=args.grace)
    print(f"Signaling on ws://{args.host}:{args.port}/ws")
    web.run_app(server.build_app(), host=args.host, port=args.port,
                access_log=None)


if __name__ == "__main__":
    main()
