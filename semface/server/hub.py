"""Rooms, peers and routing. Transport-agnostic: a peer is reached through a `PeerLink`.

Routing of a speaker S's voice to each listener L in the same room:
  - L.hear is empty/"original", equals S.speaks, or the pair cannot be translated: pass-through,
    S's own Opus packets with their own seq and t_ms, flags = 0;
  - otherwise: S's translated stream in L.hear (flags = 1), with captions (`text`,
    `utterance_end`) and 'M' mouth packets. L then does not get S's original voice.
One translated stream exists per (speaker, language) however many listeners hear it.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from semface.speech.audio import VoiceReference, condition_reference

from .engine import Engine
from .protocol import msg_error, msg_joined, pack_down, parse_json, unpack_up
from .speaker import SpeakerPipeline

log = logging.getLogger("semface.server.hub")

NO_TRANSLATION = ("", "original", "none", "off")


class PeerLink(Protocol):
    rtc: bool

    def send_binary(self, data: bytes) -> None: ...

    def send_json(self, msg: dict) -> None: ...

    def close(self) -> None: ...


@dataclass(eq=False)
class Peer:
    id: str
    room: str
    name: str
    speaks: str
    hear: str | None
    link: PeerLink
    joined_at: float = field(default_factory=time.monotonic)
    rx_packets: int = 0


def normalize_hear(value: str | None) -> str | None:
    value = (value or "").strip().lower()
    return None if value in NO_TRANSLATION else value


def normalize_speaks(value: str | None) -> str:
    return (value or "").strip().lower() or "en"


class Hub:
    def __init__(self, engine: Engine, loop: asyncio.AbstractEventLoop | None = None):
        self.engine = engine
        self.loop = loop or asyncio.get_running_loop()
        self.rooms: dict[str, dict[str, Peer]] = {}
        self.speakers: dict[tuple[str, str], SpeakerPipeline] = {}
        self._ticker: asyncio.Task | None = None

    def start(self) -> None:
        if self._ticker is None:
            self._ticker = self.loop.create_task(self._tick())

    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(0.25)
            wall = time.monotonic()
            for sp in list(self.speakers.values()):
                sp.tick(wall)

    async def close(self) -> None:
        if self._ticker is not None:
            self._ticker.cancel()
        for room in list(self.rooms.values()):
            for peer in list(room.values()):
                self.leave(peer)

    # ── membership ────────────────────────────────────────────────────────────

    def join(self, room: str, peer_id: str, name: str, speaks: str | None, hear: str | None, link: PeerLink) -> Peer:
        old = self.rooms.get(room, {}).get(peer_id)
        if old is not None:  # the same participant reconnecting: the new connection wins
            self.leave(old)
            old.link.close()
        peer = Peer(peer_id, room, name or peer_id, normalize_speaks(speaks), normalize_hear(hear), link)
        self.rooms.setdefault(room, {})[peer_id] = peer
        self.speakers[(room, peer_id)] = SpeakerPipeline(self, room, peer_id, peer.speaks)
        link.send_json(msg_joined(room, peer_id, link.rtc, self.engine.config.delay_s,
                                  sorted(self.engine.target_languages)))
        self._check_languages(peer)
        self.refresh(room)
        log.info("%s joined %s (speaks %s, hears %s)", peer_id, room, peer.speaks, peer.hear or "original")
        return peer

    def leave(self, peer: Peer) -> None:
        room = self.rooms.get(peer.room)
        if room is None or room.get(peer.id) is not peer:
            return
        del room[peer.id]
        sp = self.speakers.pop((peer.room, peer.id), None)
        if sp is not None:
            sp.close()
        if room:
            self.refresh(peer.room)
        else:
            del self.rooms[peer.room]
        log.info("%s left %s", peer.id, peer.room)

    def configure(self, peer: Peer, msg: dict) -> None:
        if "hear" in msg:
            peer.hear = normalize_hear(msg.get("hear"))
        if msg.get("speaks"):
            peer.speaks = normalize_speaks(msg["speaks"])
            sp = self.speakers.get((peer.room, peer.id))
            if sp is not None:
                sp.set_language(peer.speaks)
        self._check_languages(peer)
        self.refresh(peer.room)
        log.info("%s now speaks %s, hears %s", peer.id, peer.speaks, peer.hear or "original")

    def _check_languages(self, peer: Peer) -> None:
        eng = self.engine
        if peer.hear and peer.hear not in eng.target_languages:
            peer.link.send_json(msg_error("unsupported_language",
                                          f"Cannot speak '{peer.hear}'; you will hear the original voices. "
                                          f"Available: {', '.join(sorted(eng.target_languages))}"))
        if peer.speaks not in eng.source_languages:
            peer.link.send_json(msg_error("unsupported_language",
                                          f"Cannot recognise '{peer.speaks}'; others will hear your original voice."))

    # ── routing ───────────────────────────────────────────────────────────────

    def translated_for(self, speaker: Peer, listener: Peer) -> bool:
        return listener.id != speaker.id and self.engine.can_translate(speaker.speaks, listener.hear)

    def listeners(self, room: str, speaker_id: str, target: str) -> list[Peer]:
        """Who hears `speaker_id` translated into `target`."""
        peers = self.rooms.get(room, {})
        speaker = peers.get(speaker_id)
        if speaker is None:
            return []
        return [p for p in peers.values() if p.hear == target and self.translated_for(speaker, p)]

    def refresh(self, room: str) -> None:
        """Recompute which translated streams every speaker in `room` needs."""
        peers = self.rooms.get(room, {})
        for speaker in peers.values():
            sp = self.speakers.get((room, speaker.id))
            if sp is not None:
                sp.set_targets({p.hear for p in peers.values() if self.translated_for(speaker, p)})

    # ── messages from a peer ──────────────────────────────────────────────────

    def on_binary(self, peer: Peer, data: bytes, wall: float | None = None) -> None:
        if data[:1] == b"{":  # a JSON message sent as bytes
            msg = parse_json(data)
            if msg is not None:
                self.on_control(peer, msg)
            return
        try:
            pkt = unpack_up(data)
        except ValueError:
            return
        peer.rx_packets += 1
        room = self.rooms.get(peer.room, {})
        if room.get(peer.id) is not peer:
            return  # replaced by a newer connection
        passthrough = None
        for other in room.values():
            if other is peer or self.translated_for(peer, other):
                continue
            if passthrough is None:
                passthrough = pack_down(peer.id, pkt.seq, pkt.t_ms, pkt.payload, translated=False)
            other.link.send_binary(passthrough)
        sp = self.speakers.get((peer.room, peer.id))
        if sp is not None:
            sp.on_packet(pkt, time.monotonic() if wall is None else wall)

    def on_control(self, peer: Peer, msg: dict) -> str | None:
        """Handle a JSON control message; returns its type for the transport to act on (rtc_offer, leave)."""
        kind = msg.get("type")
        if kind == "configure":
            self.configure(peer, msg)
        elif kind == "ping":
            peer.link.send_json({"type": "pong", "t": msg.get("t")})
        elif kind == "translate":
            self.translate_text(peer, msg)
        elif kind == "voice_profile":
            self.voice_profile(peer, msg)
        elif kind == "voice_preview":
            self.voice_preview(peer, msg)
        return kind

    # ── voice recorded in the lobby ───────────────────────────────────────────

    PROFILE_RATES = (16_000, 24_000, 48_000)
    PROFILE_SECONDS = (3.0, 60.0)
    PROFILE_TEXT = 2000                   # characters
    PREVIEW_TARGETS = 3

    def _profile_reference(self, msg: dict) -> VoiceReference:
        """{audio: base64 of 16-bit mono PCM, sample_rate, text}: the speaker reading shown text, so the transcript
        is exact. Raises ValueError on anything malformed."""
        sr, text = int(msg.get("sample_rate") or 0), " ".join(str(msg.get("text") or "").split())[:self.PROFILE_TEXT]
        if sr not in self.PROFILE_RATES or not text:
            raise ValueError("needs sample_rate (16, 24 or 48 kHz) and the text that was read")
        try:
            raw = base64.b64decode(str(msg.get("audio") or ""), validate=True)
        except ValueError as exc:
            raise ValueError("audio is not base64") from exc
        wav = np.frombuffer(raw[: len(raw) // 2 * 2], "<i2").astype(np.float32) / 32768.0
        lo, hi = self.PROFILE_SECONDS
        if not lo <= len(wav) / sr <= hi:
            raise ValueError(f"the recording must last {lo:g}-{hi:g} s")
        ref = VoiceReference(wav, sr, text, exact=True)
        return condition_reference(ref) if self.engine.config.condition_reference else ref

    def voice_profile(self, peer: Peer, msg: dict) -> None:
        """The speaker's saved voice: their clauses are spoken with it from the first one (no live enrolment).
        Sent again after every (re)join, as a new connection gets a new speaker pipeline."""
        try:
            ref = self._profile_reference(msg)
        except ValueError as exc:
            peer.link.send_json(msg_error("voice_profile", str(exc)))
            return
        sp = self.speakers.get((peer.room, peer.id))
        if sp is not None:
            sp.set_profile(ref)

    def voice_preview(self, peer: Peer, msg: dict) -> None:
        """Lobby: speak a sentence in each target language with the voice just recorded, so the speaker can listen
        and record again if it does not sound like them.
        {"type": "voice_preview", "id", audio, sample_rate, text, "source", "targets": [..], "say"?}
        -> one {"type": "voice_preview", "id", "lang", "text", "sample_rate", "audio"} per target (or "error").
        "say" (in the source language) is translated first; by default the first sentence of what was read."""
        rid = msg.get("id")
        source = str(msg.get("source") or peer.speaks)

        def reply(lang: str, text: str = "", wav=None, sr: int = 0, error: str | None = None) -> None:
            m = {"type": "voice_preview", "id": rid, "lang": lang, "text": text}
            if wav is not None:
                pcm = (np.clip(wav, -1.0, 1.0) * 32767).astype("<i2").tobytes()
                m.update(sample_rate=int(sr), audio=base64.b64encode(pcm).decode("ascii"))
            if error:
                m["error"] = error
            peer.link.send_json(m)

        try:
            ref = self._profile_reference(msg)
        except ValueError as exc:
            reply("", error=str(exc))
            return
        say = " ".join(str(msg.get("say") or "").split())[:300]
        if not say:
            first = re.split(r"(?<=[.!?])\s+", ref.text, maxsplit=1)[0]
            say = first[:300]
        targets = [str(t) for t in (msg.get("targets") or [source])][:self.PREVIEW_TARGETS]
        for target in targets:
            if target not in self.engine.target_languages:
                reply(target, error="unsupported_language")
                continue
            if target == source or source not in self.engine.source_languages:
                self._preview_tts(peer.id, ref, target, say, reply)
                continue

            def translated(fut, target=target) -> None:
                try:
                    text = list(fut.result())[0]
                except Exception as exc:          # noqa: BLE001 - reported to the client
                    log.warning("preview translation failed: %s", exc)
                    self.loop.call_soon_threadsafe(reply, target, "", None, 0, "failed")
                    return
                self.loop.call_soon_threadsafe(self._preview_tts, peer.id, ref, target, text, reply)
            job = self.engine.mt.submit(lambda state, target=target: state.translate([say], source, target))
            job.add_done_callback(translated)

    def _preview_tts(self, peer_id: str, ref: VoiceReference, target: str, text: str, reply) -> None:
        """Event loop: synthesize `text` with the recorded voice on a TTS worker, then reply."""
        def job(state):
            voice = state.backend.make_voice(ref)
            pieces = [np.asarray(p, np.float32) for p in state.backend.stream(text, target, voice)]
            return (np.concatenate(pieces) if pieces else np.zeros(0, np.float32)), state.backend.sample_rate

        def done(fut) -> None:
            try:
                wav, sr = fut.result()
            except Exception as exc:              # noqa: BLE001 - reported to the client
                log.warning("voice preview failed: %s", exc)
                self.loop.call_soon_threadsafe(reply, target, text, None, 0, "failed")
                return
            self.loop.call_soon_threadsafe(reply, target, text, wav, sr)
        self.engine.tts_worker_for(f"preview/{peer_id}").submit(job).add_done_callback(done)

    MAX_TRANSLATE = 20                    # texts per request
    MAX_TRANSLATE_CHARS = 2000            # per text

    def translate_text(self, peer: Peer, msg: dict) -> None:
        """Text translation for chat: {"type": "translate", "id", "texts", "source", "target"}
        -> {"type": "translation", "id", "texts", "source", "target"} on the same link, with
        "error" (and the texts unchanged) when it can't. Runs on the MT worker, between clauses."""
        rid = msg.get("id")
        texts = [str(t)[:self.MAX_TRANSLATE_CHARS] for t in (msg.get("texts") or [])][:self.MAX_TRANSLATE]
        source, target = str(msg.get("source") or ""), str(msg.get("target") or "")

        def reply(out: list, error: str | None = None) -> None:
            m = {"type": "translation", "id": rid, "texts": out, "source": source, "target": target}
            if error:
                m["error"] = error
            peer.link.send_json(m)

        langs = self.engine.source_languages
        if not texts or source == target:
            reply(texts)
            return
        if source not in langs or target not in langs:
            reply(texts, "unsupported_language")
            return

        def done(fut) -> None:
            try:
                out, err = list(fut.result()), None
            except Exception as exc:                # noqa: BLE001 - reported to the client
                log.warning("chat translation failed: %s", exc)
                out, err = texts, "failed"
            self.loop.call_soon_threadsafe(reply, out, err)
        self.engine.mt.submit(lambda state: state.translate(texts, source, target)).add_done_callback(done)

    def status(self) -> dict:
        return {
            "rooms": {name: [{"peer": p.id, "speaks": p.speaks, "hear": p.hear, "rtc": p.link.rtc,
                              "rx_packets": p.rx_packets} for p in room.values()] for name, room in self.rooms.items()},
            "streams": {f"{r}/{pid}": {lang: s.stats for lang, s in sp.streams.items()}
                        for (r, pid), sp in self.speakers.items() if sp.streams},
            "workers": self.engine.status(),
        }
