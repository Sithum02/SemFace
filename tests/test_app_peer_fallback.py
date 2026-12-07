"""SemFace app: the call carried through the signaling server when the direct
WebRTC link cannot be made (NeuralPeer.use_relay).

Two real NeuralPeers talk through an in-memory stand-in for the signaling
server. aiortc is needed (it is imported by semface.app.peer).

    python -m pytest -q tests/test_app_peer_fallback.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("aiortc")
cv2 = pytest.importorskip("cv2")

from semface.app import peer as PM  # noqa: E402
from semface.app.codec import PACKET_MAGIC  # noqa: E402


class Pair:
    """Two peers, A (offerer) and B, wired through a fake signaling server that
    can drop the direct link's SDP (as a network that blocks UDP would, in
    effect: the link never comes up)."""

    def __init__(self, relay_after_s, drop_sdp=False):
        self.drop_sdp = drop_sdp
        self.got = {"A": [], "B": []}
        self.opened = {"A": 0, "B": 0}
        self.a = self._peer("A", "B", True, relay_after_s)
        self.b = self._peer("B", "A", False, relay_after_s)

    def _peer(self, me, other, offerer, relay_after_s):
        async def send(to, data):
            if self.drop_sdp and data.get("kind") in ("sdp", "ice"):
                return
            target = self.a if to == "A" else self.b
            await asyncio.sleep(0)
            await target.handle_signal(data)

        p = PM.NeuralPeer(other, other, offerer, send, ice_servers=[], relay_after_s=relay_after_s)
        p.on_ctrl = lambda pid, msg: self.got[me].append(("ctrl", msg))
        p.on_motion = lambda pid, data: self.got[me].append(("motion", data))
        p.on_reference = lambda pid, imgs: self.got[me].append(("ref", len(imgs)))

        def opened(pid):
            self.opened[me] += 1
        p.on_open = opened
        return p

    async def close(self):
        await self.a.close()
        await self.b.close()


def _jpeg() -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((32, 32, 3), 128, np.uint8))
    return buf.tobytes()


async def _exchange(pair: Pair):
    a, b = pair.a, pair.b
    assert a.send_ctrl({"type": "hello", "n": 1})
    assert a.send_reference(7, [_jpeg(), _jpeg()])
    for i in range(5):
        assert a.send_motion(PACKET_MAGIC + bytes([i]) * 20)
    assert b.send_ctrl({"type": "hello", "n": 2})
    for _ in range(50):
        await asyncio.sleep(0.01)
        if len(pair.got["B"]) >= 7 and pair.got["A"]:
            break


def test_forced_relay_carries_all_three_channels_in_order():
    async def run():
        pair = Pair(relay_after_s=10.0)
        await pair.a.use_relay()                       # --transport relay
        for _ in range(20):
            await asyncio.sleep(0.01)
        assert pair.a.relayed and pair.b.relayed       # the notice switched B too
        assert pair.opened == {"A": 1, "B": 1}
        await _exchange(pair)
        kinds = [k for k, _ in pair.got["B"]]
        assert kinds == ["ctrl", "ref", "motion", "motion", "motion", "motion", "motion"]
        assert pair.got["B"][1] == ("ref", 2)
        assert [d[1] for k, d in pair.got["B"] if k == "motion"] == list(range(5))
        assert pair.got["A"] == [("ctrl", {"type": "hello", "n": 2})]
        assert pair.a.transport_counters() is None
        await pair.close()
    asyncio.run(run())


def test_link_that_never_comes_up_falls_back_after_the_timeout():
    async def run():
        pair = Pair(relay_after_s=0.3, drop_sdp=True)
        await pair.a.start_offer()                     # dropped: no direct link
        await asyncio.sleep(0.2)
        assert not pair.a.relayed and not pair.b.relayed
        for _ in range(50):
            await asyncio.sleep(0.02)
            if pair.a.relayed and pair.b.relayed:
                break
        assert pair.a.relayed and pair.b.relayed
        assert pair.opened == {"A": 1, "B": 1}
        await _exchange(pair)
        assert [k for k, _ in pair.got["B"]][:2] == ["ctrl", "ref"]
        await pair.close()
    asyncio.run(run())


def test_direct_only_never_relays():
    async def run():
        pair = Pair(relay_after_s=None, drop_sdp=True)
        await pair.a.start_offer()
        await asyncio.sleep(0.4)
        assert not pair.a.relayed and not pair.b.relayed
        assert not pair.a.allow_relay
        await pair.close()
    asyncio.run(run())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
