"""aiohttp front end: the WebSocket endpoint, the WebRTC "voice" datachannel, and a status page.

    GET /v1/conf?room=&peer=&name=&speaks=&hear=&token=   WebSocket (the conference app's AudioRelay)
    GET /healthz                                           JSON: rooms, streams, worker backlogs

A client starts with audio on the WebSocket and offers WebRTC ({"type": "rtc_offer"}); the server
answers with the same pre-negotiated channel (id 1, ordered, maxPacketLifeTime 300 ms). Binary
audio then flows on the channel; JSON (captions, errors) always stays on the WebSocket, which is
where the app reads it. Without aiortc, or with --no-rtc, the offer is declined
(error code rtc_unavailable) and audio stays on the WebSocket, which is also what happens through
an SSH tunnel (TCP only).
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
import uuid

from aiohttp import WSMsgType, web

from .config import ServerConfig
from .engine import Engine
from .hub import Hub, Peer
from .protocol import RTC_CHANNEL_ID, RTC_LABEL, RTC_PACKET_LIFETIME_MS, msg_error, parse_json

log = logging.getLogger("semface.server.app")

RTC_BACKPRESSURE_BYTES = 64 * 1024


class WsLink:
    """Everything sent to one client, through one queue (oldest dropped when it is full)."""

    def __init__(self, ws: web.WebSocketResponse, maxsize: int):
        self.ws = ws
        self.dc = None  # aiortc datachannel once open
        self.pc = None
        self.closed = False
        self.dropped = 0
        self._q: asyncio.Queue = asyncio.Queue(maxsize)
        self._task = asyncio.get_running_loop().create_task(self._send_loop())

    @property
    def rtc(self) -> bool:
        return self.dc is not None and self.dc.readyState == "open"

    def send_binary(self, data: bytes) -> None:
        self._put(("b", data))

    def send_json(self, msg: dict) -> None:
        self._put(("t", json.dumps(msg, ensure_ascii=False)))

    def _put(self, item) -> None:
        if self.closed:
            return
        if self._q.full():
            try:
                self._q.get_nowait()
                self.dropped += 1
            except asyncio.QueueEmpty:
                pass
        self._q.put_nowait(item)

    async def _send_loop(self) -> None:
        while True:
            kind, data = await self._q.get()
            if self.ws.closed:
                continue
            try:
                if kind == "b":
                    dc = self.dc
                    if dc is not None and dc.readyState == "open":
                        if dc.bufferedAmount > RTC_BACKPRESSURE_BYTES:
                            self.dropped += 1  # congested: drop, stay live (as the app does upstream)
                            continue
                        dc.send(data)
                    else:
                        await self.ws.send_bytes(data)
                else:
                    await self.ws.send_str(data)
            except Exception as exc:  # connection going away
                log.debug("send failed: %s", exc)

    def close(self) -> None:
        self.closed = True
        self._task.cancel()
        pc, self.pc, self.dc = self.pc, None, None
        if pc is not None:
            asyncio.get_running_loop().create_task(_close_pc(pc))
        if not self.ws.closed:
            asyncio.get_running_loop().create_task(self.ws.close())


async def _close_pc(pc) -> None:
    try:
        await pc.close()
    except Exception:
        pass


async def answer_rtc(hub: Hub, peer: Peer, link: WsLink, sdp: str, config: ServerConfig) -> None:
    """Answer the client's offer with the pre-negotiated "voice" channel."""
    if not config.rtc:
        link.send_json(msg_error("rtc_unavailable", "WebRTC is off on this server; voice stays on the WebSocket"))
        return
    try:
        from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
    except ImportError:
        link.send_json(msg_error("rtc_unavailable", "aiortc is not installed on the server"))
        return
    if link.pc is not None:
        await _close_pc(link.pc)
        link.pc = link.dc = None
    try:
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[RTCIceServer(urls=u) for u in config.stun]))
        link.pc = pc
        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
        dc = pc.createDataChannel(RTC_LABEL, negotiated=True, id=RTC_CHANNEL_ID, ordered=True,
                                  maxPacketLifeTime=RTC_PACKET_LIFETIME_MS)

        @dc.on("open")
        def _open():
            link.dc = dc
            log.info("%s: voice on WebRTC", peer.id)

        @dc.on("close")
        def _close():
            if link.dc is dc:
                link.dc = None

        @dc.on("message")
        def _message(data):
            if isinstance(data, (bytes, bytearray)):
                hub.on_binary(peer, bytes(data))
            else:
                msg = parse_json(data)
                if msg is not None:
                    hub.on_control(peer, msg)

        @pc.on("connectionstatechange")
        async def _state():
            if pc.connectionState in ("failed", "closed") and link.dc is dc:
                link.dc = None
                log.info("%s: WebRTC %s, voice back on the WebSocket", peer.id, pc.connectionState)

        await pc.setLocalDescription(await pc.createAnswer())
        link.send_json({"type": "rtc_answer", "sdp": pc.localDescription.sdp})
    except Exception as exc:
        log.warning("%s: WebRTC setup failed: %s", peer.id, exc)
        link.send_json(msg_error("rtc_failed", str(exc)))
        if link.pc is not None:
            await _close_pc(link.pc)
            link.pc = link.dc = None


def create_app(config: ServerConfig, engine: Engine) -> web.Application:
    app = web.Application()

    async def on_startup(app: web.Application) -> None:
        app["hub"] = Hub(engine, asyncio.get_running_loop())
        app["hub"].start()

    async def on_cleanup(app: web.Application) -> None:
        await app["hub"].close()

    async def conference(request: web.Request) -> web.StreamResponse:
        q = request.query
        hub: Hub = request.app["hub"]
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=0)
        await ws.prepare(request)
        if config.token and not hmac.compare_digest(q.get("token", ""), config.token):
            await ws.send_str(json.dumps(msg_error("unauthorized", "bad or missing token")))
            await ws.close()
            return ws
        room = q.get("room", "").strip()
        if not room:
            await ws.send_str(json.dumps(msg_error("bad_request", "room is required")))
            await ws.close()
            return ws
        peer_id = q.get("peer") or uuid.uuid4().hex[:8]
        link = WsLink(ws, config.send_queue)
        peer = hub.join(room, peer_id, q.get("name", ""), q.get("speaks"), q.get("hear"), link)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    hub.on_binary(peer, msg.data, time.monotonic())
                elif msg.type == WSMsgType.TEXT:
                    ev = parse_json(msg.data)
                    if ev is None:
                        continue
                    kind = hub.on_control(peer, ev)
                    if kind == "rtc_offer":
                        await answer_rtc(hub, peer, link, ev.get("sdp", ""), config)
                    elif kind == "leave":
                        break
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR):
                    break
        finally:
            hub.leave(peer)
            link.close()
        return ws

    async def health(request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "delay_s": config.delay_s, **request.app["hub"].status()})

    async def index(request: web.Request) -> web.Response:
        return web.Response(text=f"SemFace relay: WebSocket at {config.path}, status at /healthz\n")

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get(config.path, conference)
    app.router.add_get("/healthz", health)
    app.router.add_get("/", index)
    return app
