"""The installed WebRTC stack can open a datachannel at all (two aiortc peers in one process, loopback).

On 25 Dec 2026 cryptography 51.x broke aiortc 1.15's DTLS handshake: ICE completed, DTLS timed out, no channel
ever opened, so every call fell back to the TCP relay and the relay voice stayed on the WebSocket, without an
error. Both the plain channel (peer to peer) and the pre-negotiated one (the relay's "voice" channel) are checked.
"""
from __future__ import annotations

import asyncio

import pytest

aiortc = pytest.importorskip("aiortc")


async def _open(negotiated: bool) -> bool:
    from aiortc import RTCConfiguration, RTCPeerConnection
    a, b = RTCPeerConnection(RTCConfiguration(iceServers=[])), RTCPeerConnection(RTCConfiguration(iceServers=[]))
    opened = asyncio.Event()
    got = []
    try:
        if negotiated:
            da = a.createDataChannel("voice", negotiated=True, id=1, ordered=True, maxPacketLifeTime=300)
        else:
            da = a.createDataChannel("motion", ordered=False, maxRetransmits=0)

        @da.on("open")
        def _a_open():
            da.send(b"ping")

        def on_msg(m):
            got.append(m)
            opened.set()

        await a.setLocalDescription(await a.createOffer())
        await b.setRemoteDescription(a.localDescription)
        if negotiated:
            db = b.createDataChannel("voice", negotiated=True, id=1, ordered=True, maxPacketLifeTime=300)
            db.on("message", on_msg)
        else:
            b.on("datachannel", lambda ch: ch.on("message", on_msg))
        await b.setLocalDescription(await b.createAnswer())
        await a.setRemoteDescription(b.localDescription)
        try:
            await asyncio.wait_for(opened.wait(), 15)
        except asyncio.TimeoutError:
            return False
        return got == [b"ping"]
    finally:
        await a.close()
        await b.close()


@pytest.mark.parametrize("negotiated", [False, True])
def test_datachannel_opens_on_loopback(negotiated):
    import cryptography
    ok = asyncio.run(_open(negotiated))
    assert ok, (f"no WebRTC datachannel opened (cryptography {cryptography.__version__}): "
                "install cryptography<51, see setup/app.md")
