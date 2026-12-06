"""A long input for live-sim: FLEURS clips joined with short pauses into one recording.

    python -m semface.speech.live.longform --minutes 5 -o data/live/fleurs_en_5min.wav

A few seconds of speech cannot show whether the delay stays constant: backlogs build up over
minutes. The clips are taken in a random but fixed order (`seed`) until the recording is
`minutes` long, with a pause of 0.3-1.5 s (uniform, same seed) between two clips, about the pauses
between sentences in a talk. A .json next to the .wav lists each clip's place in the recording and,
if the FLEURS transcript table is in the Hugging Face cache, its transcript.

FLEURS clips are read by many speakers, so the voice cloned from the first seconds is not the voice
of most of the recording: fine for delay measurements, not for speaker similarity.
"""

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..audio import ASR_SAMPLE_RATE, load_audio, save_audio


@dataclass
class Placed:
    file: str
    start: float
    end: float
    text: str | None = None


def concatenate(
    paths: list[Path],
    seconds: float,
    pause_s: tuple[float, float] = (0.3, 1.5),
    seed: int = 0,
    sample_rate: int = ASR_SAMPLE_RATE,
    texts: dict[str, str] | None = None,
) -> tuple[np.ndarray, list[Placed]]:
    """Clips from `paths` in a seeded random order, separated by random pauses, until `seconds` long."""
    if not paths:
        raise ValueError("No clips to join.")
    rng = random.Random(seed)
    order = sorted(paths)
    rng.shuffle(order)
    parts: list[np.ndarray] = []
    placed: list[Placed] = []
    t = 0.0
    for path in order:
        if t >= seconds:
            break
        if parts:
            gap = rng.uniform(*pause_s)
            parts.append(np.zeros(int(round(gap * sample_rate)), dtype=np.float32))
            t += len(parts[-1]) / sample_rate
        clip = load_audio(path, sample_rate)
        parts.append(clip)
        placed.append(Placed(path.name, round(t, 3), round(t + len(clip) / sample_rate, 3), (texts or {}).get(path.name)))
        t += len(clip) / sample_rate
    return np.concatenate(parts), placed


def cached_fleurs_texts(locale: str, split: str) -> dict[str, str]:
    """File name -> transcript, from the FLEURS TSV if it is already downloaded (no network)."""
    try:
        from huggingface_hub import hf_hub_download

        from ..evaluation.fleurs import REPO, read_tsv

        tsv = hf_hub_download(REPO, f"data/{locale}/{split}.tsv", repo_type="dataset", local_files_only=True)
    except Exception:
        return {}
    return {row.file_name: row.text for row in read_tsv(tsv)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m semface.speech.live.longform", description=__doc__.splitlines()[0])
    parser.add_argument("--clips", type=Path, default=Path("data/fleurs/en_us/test"), help="Folder of FLEURS .wav clips")
    parser.add_argument("--minutes", type=float, default=5.0, help="Length of the recording (default: 5)")
    parser.add_argument("--min-pause", type=float, default=0.3, help="Shortest pause between clips, seconds")
    parser.add_argument("--max-pause", type=float, default=1.5, help="Longest pause between clips, seconds")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the clip order and the pauses")
    parser.add_argument("-o", "--output", type=Path, default=Path("data/live/fleurs_en_5min.wav"), help="Output .wav")
    args = parser.parse_args(argv)

    paths = sorted(args.clips.glob("*.wav"))
    split, locale = args.clips.name, args.clips.parent.name
    wav, placed = concatenate(paths, args.minutes * 60, (args.min_pause, args.max_pause), args.seed,
                              texts=cached_fleurs_texts(locale, split))
    save_audio(args.output, wav, ASR_SAMPLE_RATE)
    manifest = args.output.with_suffix(".json")
    manifest.write_text(json.dumps({
        "seconds": round(len(wav) / ASR_SAMPLE_RATE, 2),
        "sample_rate": ASR_SAMPLE_RATE,
        "seed": args.seed,
        "pause_s": [args.min_pause, args.max_pause],
        "clips": [asdict(p) for p in placed],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(placed)} clips, {len(wav) / ASR_SAMPLE_RATE:.1f} s -> {args.output}\nClip list: {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
