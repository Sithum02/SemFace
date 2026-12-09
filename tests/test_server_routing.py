"""Hub routing with stand-in links and models: pass-through vs translated, configure, leave.

Run: python -m pytest tests/test_server_routing.py   or   python tests/test_server_routing.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semface.server.config import ServerConfig
from semface.server.engine import Engine
from semface.server.hub import Hub
from semface.server.protocol import pack_up, unpack_down


class FakeLink:
    rtc = False

    def __init__(self):
        self.binary, self.json, self.closed = [], [], False

    def send_binary(self, data):
        self.binary.append(data)

    def send_json(self, msg):
        self.json.append(msg)

    def close(self):
        self.closed = True

    def voices(self):
        return [unpack_down(b) for b in self.binary if b[:1] == b"V"]


def _engine():
    return Engine.build(ServerConfig(fake_models=True, log_dir=None), warm_up=False)


def test_routing():
    engine = _engine()

    async def scenario():
        hub = Hub(engine, asyncio.get_running_loop())
        a, b, c, d = FakeLink(), FakeLink(), FakeLink(), FakeLink()
        pa = hub.join("r", "A", "Alice", "en", None, a)
        pb = hub.join("r", "B", "Bob", "en", "", b)
        pc = hub.join("r", "C", "Carol", "es", "en", c)
        assert a.json[0]["type"] == "joined" and a.json[0]["peer"] == "A"

        # Nobody needs a translation of A: B hears originals, C hears English = A's language.
        hub.on_binary(pa, pack_up(1, 1000, b"\xfc\xff\xfe"))
        for link in (b, c):
            (v,) = link.voices()
            assert (v.peer_id, v.seq, v.t_ms, v.translated, v.payload) == ("A", 1, 1000, False, b"\xfc\xff\xfe")
        assert not a.binary  # never your own voice
        assert not hub.speakers[("r", "A")].streams
        # C speaks Spanish and A hears originals, B too: C passes through; but B hearing nothing set
        assert hub.speakers[("r", "C")].streams.keys() == set()

        # B now wants Spanish: A (en) must be translated for B, C (es) passes through to B.
        hub.on_control(pb, {"type": "configure", "hear": "es"})
        assert set(hub.speakers[("r", "A")].streams) == {"es"}
        assert [p.id for p in hub.listeners("r", "A", "es")] == ["B"]
        b.binary.clear(), c.binary.clear()
        hub.on_binary(pa, pack_up(2, 1020, b"\xfc\xff\xfe"))
        assert b.voices() == []  # B gets A only translated
        assert [v.peer_id for v in c.voices()] == ["A"]  # C still gets A's original
        hub.on_binary(pc, pack_up(1, 50, b"\xfc\xff\xfe"))
        assert [(v.peer_id, v.translated) for v in b.voices()] == [("C", False)]

        # A listener asking for a language TTS cannot speak hears the original, and is told so.
        pd = hub.join("r", "D", "Dan", "en", "si", d)
        assert any(m["type"] == "error" and m["code"] == "unsupported_language" for m in d.json)
        a.binary.clear()
        hub.on_binary(pc, pack_up(2, 70, b"\xfc\xff\xfe"))
        assert [v.peer_id for v in d.voices()] == ["C"]
        # D also hears C (es) untranslated since "si" is not available; A hears originals
        assert [v.peer_id for v in a.voices()] == ["C"]

        # 'original' means no translation; same language as the speaker means pass-through too.
        hub.on_control(pb, {"type": "configure", "hear": "original"})
        assert not hub.speakers[("r", "A")].streams
        hub.on_control(pb, {"type": "configure", "hear": "en"})
        assert set(hub.speakers[("r", "C")].streams) == {"en"}  # C (es) translated into English for B

        # Leaving removes the streams that only the leaver needed.
        hub.leave(pb)
        assert not hub.speakers[("r", "C")].streams
        assert ("r", "B") not in hub.speakers
        # Reconnecting with the same peer id replaces the old connection.
        a2 = FakeLink()
        hub.join("r", "A", "Alice", "en", None, a2)
        assert a.closed and hub.rooms["r"]["A"].link is a2
        hub.leave(pd)
        hub.on_control(hub.rooms["r"]["C"], {"type": "ping", "t": 5})
        assert c.json[-1] == {"type": "pong", "t": 5}
        await hub.close()
        assert hub.rooms == {}

    try:
        asyncio.run(scenario())
    finally:
        engine.stop()


if __name__ == "__main__":
    test_routing()
    print("ok   test_routing")


def test_chat_translation():
    """{"type": "translate"} -> {"type": "translation"} on the asker's link (stub MT: "[es] ...")."""
    engine = _engine()

    async def scenario():
        hub = Hub(engine, asyncio.get_running_loop())
        a = FakeLink()
        pa = hub.join("r", "A", "Alice", "en", "es", a)
        a.json.clear()
        hub.on_control(pa, {"type": "translate", "id": 7, "texts": ["Hello", "See you"], "source": "en",
                            "target": "es"})
        for _ in range(200):
            if a.json:
                break
            await asyncio.sleep(0.01)
        (m,) = a.json
        assert m == {"type": "translation", "id": 7, "texts": ["[es] Hello", "[es] See you"],
                     "source": "en", "target": "es"}
        a.json.clear()
        hub.on_control(pa, {"type": "translate", "id": 8, "texts": ["Hi"], "source": "en", "target": "en"})
        assert a.json == [{"type": "translation", "id": 8, "texts": ["Hi"], "source": "en", "target": "en"}]
        a.json.clear()
        hub.on_control(pa, {"type": "translate", "id": 9, "texts": ["Hi"], "source": "en", "target": "xx"})
        assert a.json[0]["error"] == "unsupported_language" and a.json[0]["texts"] == ["Hi"]

    try:
        asyncio.run(scenario())
    finally:
        engine.stop()
