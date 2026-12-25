"""Audio I/O and selection of the voice-reference segment."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .segments import TimedText

ASR_SAMPLE_RATE = 16_000


def load_audio(path: str | Path, sample_rate: int = ASR_SAMPLE_RATE) -> np.ndarray:
    """Load any audio file as mono float32 at `sample_rate`."""
    import librosa      # lazy: the relay's --fake-models mode runs without it
    wav, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    return wav.astype(np.float32)


def save_audio(path: str | Path, wav: np.ndarray, sample_rate: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sample_rate)
    return path


def resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav
    import librosa
    return librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr)


@dataclass
class VoiceReference:
    """A short clip of the speaker plus its transcript, used to clone the voice."""

    wav: np.ndarray
    sample_rate: int
    text: str
    # True when `text` is exactly what is said: a voice recorded in the lobby by reading shown text. Only then
    # may in-context cloning use the transcript (TTSConfig.mode "auto"); a live ASR transcript is not exact enough.
    exact: bool = False

    @property
    def duration(self) -> float:
        return len(self.wav) / self.sample_rate


def select_reference(
    wav: np.ndarray,
    sample_rate: int,
    segments: list[TimedText],
    min_seconds: float = 3.0,
    max_seconds: float = 10.0,
) -> VoiceReference:
    """Pick the longest run of consecutive ASR segments lasting at most `max_seconds`.

    Cutting only on segment boundaries keeps the reference transcript exactly aligned with its
    audio, which voice-cloning models that take a reference transcript (e.g. Qwen3-TTS) depend on.
    If every single segment is longer than `max_seconds`, the shortest segment is used whole.
    """
    if not segments:
        raise ValueError("Cannot select a voice reference: the transcript has no segments.")

    best: tuple[int, int] | None = None
    best_duration = 0.0
    for i in range(len(segments)):
        for j in range(i, len(segments)):
            duration = segments[j].end - segments[i].start
            if duration > max_seconds:
                break
            if duration > best_duration:
                best, best_duration = (i, j), duration

    if best is None:
        k = min(range(len(segments)), key=lambda n: segments[n].end - segments[n].start)
        best, best_duration = (k, k), segments[k].end - segments[k].start

    if best_duration < min_seconds:
        raise ValueError(
            f"Not enough clean speech for a voice reference: longest usable stretch is "
            f"{best_duration:.1f}s, need at least {min_seconds:.1f}s."
        )

    i, j = best
    start, end = segments[i].start, segments[j].end
    text = " ".join(s.text.strip() for s in segments[i : j + 1])
    clip = wav[int(start * sample_rate) : int(end * sample_rate)]
    return VoiceReference(wav=clip, sample_rate=sample_rate, text=text)


def without_pauses(ref: VoiceReference, wav16: np.ndarray, min_seconds: float = 2.0, max_seconds: float = 10.0) -> VoiceReference:
    """Only the speech of a reference (Silero's, found in `wav16`, the same clip at 16 kHz), `max_seconds` at most.

    For voice models that take no transcript (Qwen3-TTS's x-vector mode): the cuts break its match with the audio.
    `select_reference` goes by Whisper's segments, which reach over silence and past the end of the clip: its "10 s"
    could hold 3 s of voice, or none, and it found nothing at all in short phrases (11 Dec 2026).
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(wav16, VadOptions(min_silence_duration_ms=200, speech_pad_ms=100))
    k = ref.sample_rate / 16_000
    parts = [ref.wav[int(s["start"] * k): int(s["end"] * k)] for s in spans]
    wav = np.concatenate(parts)[: int(max_seconds * ref.sample_rate)] if parts else ref.wav[:0]
    if len(wav) < min_seconds * ref.sample_rate:
        raise ValueError(f"only {len(wav) / ref.sample_rate:.1f}s of speech for a voice reference")
    return VoiceReference(wav=wav, sample_rate=ref.sample_rate, text=ref.text)


def condition_reference(
    ref: VoiceReference,
    target_dbfs: float = -20.0,
    peak_dbfs: float = -1.0,
    floor_db: float = 30.0,
    pad_seconds: float = 0.1,
) -> VoiceReference:
    """Trim the silence at both ends of the reference and normalise its loudness.

    Recordings differ by ~30 dB in level (FLEURS peaks range from 0.01 to 0.6). In Pasidu's
    benchmark, trimming plus -20 dBFS normalisation raised ECAPA speaker similarity from 0.48 to 0.59
    and stopped outputs that ran on without an end (`condition_prompt` in bench_translation.py on the
    pipeline branch); this follows his method, with soft peak limiting added.

    - Trimming: 50 ms frames within `floor_db` of the 90th-percentile frame level count as speech
      (relative, so it works at any recording level; a percentile, so one click does not set it).
      Everything before the first and after the last speech frame is cut, keeping `pad_seconds`.
      Only the ends are cut, so the transcript still matches the audio exactly.
    - Loudness: plain RMS over the trimmed clip, scaled to `target_dbfs` (dB relative to full scale).
      Not LUFS: no K-weighting and no gating, which matter little for one speaker's speech.
    - Peak limiting: samples above `peak_dbfs - 6 dB` are bent smoothly (tanh) so none reaches
      `peak_dbfs`; the gain is then re-applied, so the RMS still lands on the target.
    """
    wav = np.asarray(ref.wav, dtype=np.float32)
    hop = max(1, int(0.05 * ref.sample_rate))
    n = len(wav) // hop
    if n >= 1:
        frames = wav[: n * hop].astype(np.float64).reshape(n, hop)
        level = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
        speech = np.flatnonzero(level > np.percentile(level, 90) - floor_db)
        pad = int(pad_seconds * ref.sample_rate)
        start = max(0, speech[0] * hop - pad)
        end = len(wav) if speech[-1] == n - 1 else min(len(wav), (speech[-1] + 1) * hop + pad)
        wav = wav[start:end]

    target_rms = 10 ** (target_dbfs / 20)
    ceiling = 10 ** (peak_dbfs / 20)
    if _rms(wav) == 0:
        return VoiceReference(wav=wav, sample_rate=ref.sample_rate, text=ref.text, exact=ref.exact)
    for _ in range(8):
        wav = _soft_limit(wav * (target_rms / _rms(wav)), ceiling)
        if abs(20 * np.log10(_rms(wav) / target_rms)) < 0.05:
            break
    return VoiceReference(wav=wav.astype(np.float32), sample_rate=ref.sample_rate, text=ref.text, exact=ref.exact)


def _rms(wav: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(wav, dtype=np.float64)))) if len(wav) else 0.0


def _soft_limit(wav: np.ndarray, ceiling: float) -> np.ndarray:
    """Leave samples below `ceiling / 2` (-6 dB) unchanged; compress the rest so |x| stays under `ceiling`."""
    knee = ceiling / 2
    magnitude = np.abs(wav)
    over = magnitude > knee
    if not over.any():
        return wav
    out = wav.copy()
    out[over] = np.sign(wav[over]) * (knee + (ceiling - knee) * np.tanh((magnitude[over] - knee) / (ceiling - knee)))
    return out
