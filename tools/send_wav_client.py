"""Test client for the SemFace relay: speak a WAV into a room, record what a listener receives.

    python tools/send_wav_client.py --server ws://localhost:8770/v1/conf --wav speech.wav --speaks en --hear es

Two participants join the room over WebSockets (the conference app's protocol, no GUI):
  - a *speaker* that streams the WAV in real time as 20 ms Opus 'U' packets (24 kHz mono), stamped
    with a t_ms capture clock exactly as the app does;
  - a *listener* that hears `--hear`, and records every 'V' voice packet, every 'M' mouth packet and
    every caption, with its arrival time.

Results go to --out (default outputs/send_wav/<wav>_<hear>/):
  translated_arrival.wav  what the listener would hear, each packet played when it arrived
  mix_arrival.wav         stereo: the source as spoken (left), the listener's audio (right)
  translated_concat.wav   all received audio back to back
  captions.jsonl, mouth.jsonl, packets.csv, summary.json (clause start delays, counts)

--inprocess runs a relay inside this process instead of connecting to one (stand-in models unless
--real-models), so the client and the server can be checked without a network or aiohttp.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from semface.server import opus
from semface.server.protocol import (MASK32, diff_t_ms, decode_mouth, pack_up, parse_json, unpack_down,
                                     unpack_mouth_down)

SR = 24_000
FRAME = 480


def load_wav(path: str) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SR:
        try:
            import soxr

            wav = soxr.resample(wav, sr, SR)
        except ImportError:
            from math import gcd

            from scipy.signal import resample_poly

            g = gcd(sr, SR)
            wav = resample_poly(wav, SR // g, sr // g)
    return np.asarray(wav, np.float32)


# ── connections ───────────────────────────────────────────────────────────────

class WsSession:
    """One participant over aiohttp's WebSocket client."""

    def __init__(self, ws, http):
        self.ws, self.http = ws, http

    @classmethod
    async def open(cls, url: str, **query) -> "WsSession":
        import aiohttp
        from urllib.parse import urlencode

        http = aiohttp.ClientSession()
        q = {k: v for k, v in query.items() if v is not None}
        ws = await http.ws_connect(f"{url}{'&' if '?' in url else '?'}{urlencode(q)}", heartbeat=20, max_msg_size=0)
        return cls(ws, http)

    async def send_bytes(self, data: bytes) -> None:
        await self.ws.send_bytes(data)

    async def send_msg(self, msg: dict) -> None:
        await self.ws.send_str(json.dumps(msg))

    async def recv(self):
        import aiohttp

        msg = await self.ws.receive()
        if msg.type == aiohttp.WSMsgType.BINARY:
            return "bin", msg.data
        if msg.type == aiohttp.WSMsgType.TEXT:
            return "json", parse_json(msg.data)
        return None

    async def close(self) -> None:
        await self.ws.close()
        await self.http.close()


class LocalSession:
    """One participant of an in-process Hub (same interface as WsSession)."""

    rtc = False

    def __init__(self, hub, room: str, peer: str, name: str, speaks: str, hear: str | None):
        self.hub = hub
        self.q: asyncio.Queue = asyncio.Queue()
        self.peer = hub.join(room, peer, name, speaks, hear, self)

    # PeerLink side (called by the hub)
    def send_binary(self, data: bytes) -> None:
        self.q.put_nowait(("bin", data))

    def send_json(self, msg: dict) -> None:
        self.q.put_nowait(("json", msg))

    # client side
    async def send_bytes(self, data: bytes) -> None:
        self.hub.on_binary(self.peer, data)

    async def send_msg(self, msg: dict) -> None:
        self.hub.on_control(self.peer, msg)

    async def recv(self):
        return await self.q.get()

    async def close(self) -> None:
        self.hub.leave(self.peer)
        self.q.put_nowait(None)


# ── the run ───────────────────────────────────────────────────────────────────

class Recorder:
    def __init__(self, t_start: float):
        self.t_start = t_start
        self.voices: list[tuple[float, object]] = []  # (arrival s, DownPacket)
        self.mouths: list[dict] = []
        self.captions: list[dict] = []
        self.notices: list[dict] = []

    async def run(self, session) -> None:
        while True:
            item = await session.recv()
            if item is None:
                return
            kind, data = item
            now = time.monotonic() - self.t_start
            if kind == "json":
                if data and data.get("type") in ("text", "utterance_end"):
                    self.captions.append({"arrival_s": round(now, 3), **data})
                elif data:
                    self.notices.append({"arrival_s": round(now, 3), **data})
            elif data[:1] == b"V":
                self.voices.append((now, unpack_down(data)))
            elif data[:1] == b"M":
                peer, packet = unpack_mouth_down(data)
                seq, t_ms, art = decode_mouth(packet)
                self.mouths.append({"arrival_s": round(now, 3), "peer": peer, "seq": seq, "t_ms": t_ms,
                                    "articulation": [round(float(a), 3) for a in art]})


async def run(args) -> dict:
    wav = load_wav(args.wav)
    tag = uuid.uuid4().hex[:6]
    hub = engine = None
    if args.inprocess:
        from semface.server.config import ServerConfig
        from semface.server.engine import Engine
        from semface.server.hub import Hub

        cfg = ServerConfig(fake_models=not args.real_models, delay_s=args.delay, log_dir=str(Path(args.out) / "server"),
                           asr_device=args.asr_device, mt_device=args.mt_device, tts_devices=(args.tts_device,),
                           tts_dtype=args.tts_dtype, mouth=args.mouth, mouth_device=args.tts_device)
        print("starting an in-process relay (models load first)...")
        engine = await asyncio.get_running_loop().run_in_executor(None, Engine.build, cfg)
        hub = Hub(engine, asyncio.get_running_loop())
        hub.start()

        async def connect(peer, name, speaks, hear):
            return LocalSession(hub, args.room, peer, name, speaks, hear)
    else:
        async def connect(peer, name, speaks, hear):
            return await WsSession.open(args.server, room=args.room, peer=peer, name=name, speaks=speaks,
                                        hear=hear, token=args.token)

    listener = await connect(f"listener-{tag}", "Listener", args.hear, args.hear)
    speaker = await connect(f"wav-{tag}", "WavSpeaker", args.speaks, None)
    t_start = time.monotonic()
    rec, spk_rec = Recorder(t_start), Recorder(t_start)
    tasks = [asyncio.create_task(rec.run(listener)), asyncio.create_task(spk_rec.run(speaker))]

    # as the app (semface/app/audio_relay.py): the enrolment bitrate until the relay's "voice" notice, at most 60 s
    enrol = args.enrol_kbps if args.enrol_kbps and args.enrol_kbps > args.kbps else None
    enc = opus.OpusEncoder(enrol or args.kbps)
    enrol_until, up_bytes = (60.0 if enrol else 0.0), {"enrol": 0, "steady": 0}
    t0_ms = int(time.monotonic() * 1000) & MASK32
    sent_at: dict[int, float] = {}  # t_ms -> seconds after start it was sent
    frames = wav.size // FRAME
    print(f"streaming {frames * FRAME / SR:.1f} s of {args.wav} as {args.speaks}; listener hears {args.hear}")
    for k in range(frames):
        t_ms = (t0_ms + 20 * k) & MASK32
        sent_at[t_ms] = time.monotonic() - t_start
        if enc.bitrate_kbps != args.kbps and (k * 0.02 >= enrol_until or any(
                n.get("type") == "voice" and n.get("final") for n in spk_rec.notices)):
            enc.set_bitrate(args.kbps)
            enrol_until = k * 0.02
            print(f"uplink {args.kbps:g} kbps from {enrol_until:.1f} s", flush=True)
        payload = enc.encode(wav[k * FRAME:(k + 1) * FRAME])
        up_bytes["enrol" if enc.bitrate_kbps != args.kbps else "steady"] += len(payload)
        await speaker.send_bytes(pack_up(k + 1, t_ms, payload))
        await asyncio.sleep(max(0.0, t_start + (k + 1) * 0.02 - time.monotonic()))
    print(f"sent; listening {args.tail:.0f} s more for the translation to finish")
    await asyncio.sleep(args.tail)
    for s in (speaker, listener):
        await s.close()
    for t in tasks:
        t.cancel()
    if hub is not None:
        await hub.close()
        engine.stop()
    uplink = {"enrol_kbps": enrol, "enrol_s": round(enrol_until if enrol else 0.0, 2), "kbps": args.kbps,
              "enrol_payload_kbps": round(8 * up_bytes["enrol"] / max(enrol_until, 1e-9) / 1000, 2) if enrol else None,
              "steady_payload_kbps": round(8 * up_bytes["steady"] / max(frames * 0.02 - (enrol_until if enrol else 0), 1e-9)
                                           / 1000, 2)}
    return save(args, wav, rec, spk_rec, sent_at, t0_ms, uplink)


def save(args, wav, rec: Recorder, spk_rec: Recorder, sent_at: dict, t0_ms: int, uplink: dict | None = None) -> dict:
    import soundfile as sf

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    decoders: dict = {}
    total = int((max([a for a, _ in rec.voices] + [wav.size / SR]) + 1.0) * SR)
    arrival = np.zeros(total, np.float32)
    concat, cursor = [], 0
    def source_sent(t_ms: int) -> float | None:
        """When the source audio stamped t_ms was sent (clause starts fall between 20 ms frames)."""
        ms = diff_t_ms(t_ms, t0_ms)
        frame_t = (t0_ms + 20 * (ms // 20)) & MASK32
        return None if frame_t not in sent_at else sent_at[frame_t] + (ms % 20) / 1000

    rows = ["arrival_s,peer,seq,t_ms,translated,bytes,source_sent_s,delay_s"]
    for when, pkt in rec.voices:
        dec = decoders.setdefault((pkt.peer_id, pkt.translated), opus.OpusDecoder())
        pcm = dec.decode(pkt.payload)
        concat.append(pcm)
        start = max(cursor, int(when * SR))  # the app plays each packet on arrival, after what is queued
        n = min(pcm.size, total - start)
        if n > 0:
            arrival[start:start + n] += pcm[:n]
        cursor = start + pcm.size
        src = source_sent(pkt.t_ms)
        rows.append(f"{when:.3f},{pkt.peer_id},{pkt.seq},{pkt.t_ms},{int(pkt.translated)},{len(pkt.payload)},"
                    f"{'' if src is None else f'{src:.3f}'},{'' if src is None else f'{when - src:.3f}'}")
    (out / "packets.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    sf.write(out / "translated_arrival.wav", arrival, SR)
    sf.write(out / "translated_concat.wav", np.concatenate(concat) if concat else np.zeros(1, np.float32), SR)
    mix = np.zeros((total, 2), np.float32)
    mix[: wav.size, 0] = wav[:total]
    mix[:, 1] = arrival
    sf.write(out / "mix_arrival.wav", mix, SR)
    with (out / "captions.jsonl").open("w", encoding="utf-8") as f:
        for c in rec.captions:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (out / "mouth.jsonl").open("w", encoding="utf-8") as f:
        for m in rec.mouths:
            f.write(json.dumps(m) + "\n")

    # clause starts = breaks in the translated t_ms sequence; their delay = arrival - when their source was sent
    translated = [(w, p) for w, p in rec.voices if p.translated]
    starts = [0] + [i for i in range(1, len(translated))
                    if diff_t_ms(translated[i][1].t_ms, translated[i - 1][1].t_ms) != 20]

    delays = [round(translated[i][0] - source_sent(translated[i][1].t_ms), 3) for i in starts
              if translated and source_sent(translated[i][1].t_ms) is not None]
    summary = {
        "wav": str(args.wav), "speaks": args.speaks, "hear": args.hear, "seconds_sent": round(wav.size / SR, 2),
        "translated_packets": len(translated), "original_packets": len(rec.voices) - len(translated),
        "translated_seconds": round(len(translated) * 0.02, 2), "mouth_packets": len(rec.mouths),
        "captions": len(rec.captions), "clauses": len(delays), "clause_start_delays_s": delays,
        "mean_start_delay_s": round(float(np.mean(delays)), 3) if delays else None,
        "final_captions": [c["target_text"] for c in rec.captions if c["type"] == "utterance_end"],
        "notices": rec.notices + spk_rec.notices,
        "uplink": uplink,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--wav", required=True)
    p.add_argument("--server", default="ws://localhost:8770/v1/conf")
    p.add_argument("--room", default="semface-test")
    p.add_argument("--speaks", default="en")
    p.add_argument("--hear", default="es")
    p.add_argument("--token", default=None)
    p.add_argument("--kbps", type=float, default=24.0)
    p.add_argument("--enrol-kbps", type=float, default=64.0,
                   help="Opus bitrate until the relay's 'voice' notice (as the app); 0 = off")
    p.add_argument("--tail", type=float, default=10.0, help="seconds to keep listening after the WAV ends")
    p.add_argument("--out", default=None)
    g = p.add_argument_group("in-process relay (no network)")
    g.add_argument("--inprocess", action="store_true")
    g.add_argument("--real-models", action="store_true", help="with --inprocess: Whisper, NLLB, Qwen3-TTS")
    g.add_argument("--delay", type=float, default=3.0)
    g.add_argument("--asr-device", default="cuda:0")
    g.add_argument("--mt-device", default="cpu")
    g.add_argument("--tts-device", default="cuda:0")
    g.add_argument("--tts-dtype", default="auto")
    g.add_argument("--mouth", default="null")
    args = p.parse_args(argv)
    if args.out is None:
        args.out = str(Path("outputs") / "send_wav" / f"{Path(args.wav).stem}_{args.hear}")
    summary = asyncio.run(run(args))
    print(json.dumps({k: v for k, v in summary.items() if k != "notices"}, indent=2, ensure_ascii=False))
    print(f"files in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
