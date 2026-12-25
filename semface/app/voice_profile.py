# coding: utf-8
"""Your voice, recorded once in the lobby by reading shown text, saved like an avatar.

Why: the relay otherwise clones your voice from your first 3-15 s of live speech, so the first clauses use a
rough provisional voice, and it can only use x-vector cloning, because a live transcript is not exact. Reading
known text gives an exact transcript, which allows in-context (ICL) cloning, and the voice is right from the
first word. You hear it in each language before you keep it, and record again if it does not sound like you.

Saved in weights/voices/NAME/ (private, never in git): voice.wav (24 kHz mono 16-bit) + voice.json (text,
language). At every (re)join the app sends it to the relay once ("voice_profile"); nothing else changes.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VOICES = ROOT / "weights" / "voices"
SAMPLE_RATE = 24_000
MIN_S, MAX_S = 8.0, 45.0
PROMPTS = {
    # About 30 s each when read at an easy pace, with many different sounds.
    "en": ("Good morning, everyone! I hope you can hear me clearly today. "
           "Yesterday we walked to the market and bought oranges, cheese and fresh bread. "
           "The weather changed quickly, so we waited under a big tree until the rain stopped. "
           "Could you share the report before Thursday, please? Thank you, that was very helpful."),
    "es": ("Buenos días a todos, espero que me escuchen con claridad. "
           "Ayer fuimos al mercado y compramos naranjas, queso y pan recién hecho. "
           "¿Podrías enviarme el informe antes del jueves, por favor? "
           "Muchas gracias, me ayudó mucho hablar contigo hoy."),
    "fr": ("Bonjour à tous, j'espère que vous m'entendez bien aujourd'hui. "
           "Hier, nous sommes allés au marché acheter des oranges, du fromage et du pain frais. "
           "Pourriez-vous m'envoyer le rapport avant jeudi, s'il vous plaît ? "
           "Merci beaucoup, cette conversation m'a vraiment aidé."),
}


def slug(name: str) -> str:
    """The folder name for a person's voice (the same rule as the avatar wizard's)."""
    s = re.sub(r"[^a-z0-9_-]+", "_", name.strip().lower()).strip("_")
    return s[:32] or "me"


def prompt_for(lang: str) -> tuple[str, str]:
    """(language the text is in, text to read). Languages without a prompt read the English one."""
    return (lang, PROMPTS[lang]) if lang in PROMPTS else ("en", PROMPTS["en"])


@dataclass
class VoiceProfile:
    name: str
    lang: str                 # the language of `text`
    text: str                 # exactly what was read
    wav: np.ndarray           # float32 mono at SAMPLE_RATE
    created: float = 0.0

    @property
    def seconds(self) -> float:
        return len(self.wav) / SAMPLE_RATE

    def message(self) -> dict:
        """The relay's "voice_profile" message."""
        pcm = (np.clip(self.wav, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        return {"type": "voice_profile", "audio": base64.b64encode(pcm).decode("ascii"),
                "sample_rate": SAMPLE_RATE, "text": self.text, "lang": self.lang}

    def save(self, root: Path = VOICES) -> Path:
        import soundfile as sf
        d = Path(root) / self.name
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / "voice.wav", self.wav, SAMPLE_RATE, subtype="PCM_16")
        (d / "voice.json").write_text(json.dumps({"lang": self.lang, "text": self.text,
                                                  "created": self.created or time.time(),
                                                  "seconds": round(self.seconds, 2)}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
        return d

    @classmethod
    def load(cls, name: str, root: Path = VOICES) -> "VoiceProfile":
        import soundfile as sf
        d = Path(root) / name
        meta = json.loads((d / "voice.json").read_text(encoding="utf-8"))
        wav, sr = sf.read(d / "voice.wav", dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(1)
        if sr != SAMPLE_RATE:
            raise ValueError(f"{d / 'voice.wav'}: {sr} Hz, expected {SAMPLE_RATE}")
        return cls(name, meta["lang"], meta["text"], wav, float(meta.get("created") or 0.0))


def list_voices(root: Path = VOICES) -> list[str]:
    root = Path(root)
    return sorted(d.name for d in root.iterdir() if (d / "voice.json").is_file()) if root.is_dir() else []


def load_for(arg: Optional[str], name: str, root: Path = VOICES) -> Optional[VoiceProfile]:
    """--voice: "none" -> None; "auto" -> weights/voices/NAME if saved; else that saved voice (by name)."""
    if not arg or arg == "none":
        return None
    want = slug(name) if arg == "auto" else arg
    try:
        return VoiceProfile.load(want, root)
    except (OSError, ValueError, KeyError) as exc:
        if arg != "auto":
            print(f"  voice {want!r} not loaded: {exc}")
        return None


def clean(wav: np.ndarray) -> np.ndarray:
    """Remove background noise as the call's microphone path does (RNNoise), so the clone does not copy it.
    Unchanged when RNNoise is not installed."""
    try:
        from .denoise import RNNoiseDenoiser
        dn = RNNoiseDenoiser(SAMPLE_RATE)
    except Exception:
        return wav
    lag = int(round(dn.latency_samples))
    out = dn.process(np.concatenate([np.asarray(wav, np.float32), np.zeros(lag + 480, np.float32)]))
    return out[lag:lag + len(wav)].astype(np.float32)


def check_recording(wav: np.ndarray) -> Optional[str]:
    """None if the recording can be used, else what to tell the speaker."""
    secs = len(wav) / SAMPLE_RATE
    if secs < MIN_S:
        return f"That was {secs:.0f} s. Please read all of the text (at least {MIN_S:.0f} s)."
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak < 0.02:
        return "We could hardly hear you. Move closer to the microphone, or check that it is not muted."
    if np.mean(np.abs(wav) > 0.99) > 0.002:
        return "The recording is distorted (too loud). Move a little further from the microphone."
    return None


# ── preview through the relay ────────────────────────────────────────────────

async def _preview(url: str, profile: VoiceProfile, targets: list, say: str, timeout_s: float,
                   token: Optional[str]) -> dict:
    import aiohttp
    tag = secrets.token_hex(4)
    query = {"room": f"voice-preview-{tag}", "peer": f"preview-{tag}", "name": profile.name, "speaks": profile.lang}
    if token:
        query["token"] = token
    full = f"{url}{'&' if '?' in url else '?'}{urlencode(query)}"
    out: dict = {}
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(full, heartbeat=20, max_msg_size=0) as ws:
            msg = dict(profile.message(), type="voice_preview", id=1, source=profile.lang, targets=list(targets))
            if say:
                msg["say"] = say
            joined = False
            deadline = time.monotonic() + timeout_s
            async for m in _until(ws, deadline):
                ev = json.loads(m)
                if ev.get("type") == "joined" and not joined:
                    joined = True
                    await ws.send_str(json.dumps(msg))
                elif ev.get("type") == "voice_preview" and ev.get("id") == 1:
                    lang = ev.get("lang") or ""
                    if ev.get("error"):
                        out[lang] = {"error": ev["error"], "text": ev.get("text", "")}
                    else:
                        pcm = np.frombuffer(base64.b64decode(ev["audio"]), "<i2").astype(np.float32) / 32768.0
                        out[lang] = {"text": ev.get("text", ""), "wav": pcm, "sample_rate": int(ev["sample_rate"])}
                    if len(out) >= len(targets):
                        break
                elif ev.get("type") == "error" and not joined:
                    raise RuntimeError(ev.get("message") or ev.get("code") or "the voice server refused")
            try:
                await ws.send_str(json.dumps({"type": "leave"}))
            except Exception:
                pass
    return out


async def _until(ws, deadline: float):
    from aiohttp import WSMsgType
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the voice server did not answer in time")
        m = await ws.receive(timeout=left)
        if m.type == WSMsgType.TEXT:
            yield m.data
        elif m.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR):
            raise ConnectionError("the voice server closed the connection")


def preview(url: str, profile: VoiceProfile, targets: list, say: str = "", timeout_s: float = 60.0,
            token: Optional[str] = None) -> dict:
    """Blocking (call it off the UI thread): {lang: {"text", "wav", "sample_rate"} or {"error"}} for each target,
    spoken by the relay with the recorded voice. Raises on no connection or no answer."""
    return asyncio.run(_preview(url, profile, targets, say, timeout_s, token))
