"""Timestamped text segments, sentence grouping and sentence splitting."""

import re
from dataclasses import dataclass

SENTENCE_ENDINGS = (".", "?", "!", "。", "？", "！")
_TITLES = {"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "jr.", "sr.", "vs."}
_CLOSING = "\"'”’»)]"
_OPENING = "\"'“‘«([¿¡"


@dataclass
class TimedText:
    start: float
    end: float
    text: str


def group_sentences(segments: list[TimedText], max_seconds: float = 20.0) -> list[TimedText]:
    """Merge consecutive ASR segments into whole sentences.

    Whisper often splits mid-sentence, and translating fragments gives poor results. A group is
    closed at sentence-ending punctuation, or before it would exceed `max_seconds` so that a run of
    unpunctuated speech cannot grow without bound. Empty segments are dropped.
    """
    groups: list[TimedText] = []
    current: list[TimedText] = []

    def flush():
        if current:
            groups.append(TimedText(current[0].start, current[-1].end, " ".join(s.text for s in current)))
            current.clear()

    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if current and seg.end - current[0].start > max_seconds:
            flush()
        current.append(TimedText(seg.start, seg.end, text))
        if text.endswith(SENTENCE_ENDINGS):
            flush()
    flush()
    return groups


def split_sentences(text: str) -> list[str]:
    """Split text into sentences.

    A '.', '?' or '!' ends a sentence only when the next word starts with a capital letter or a digit
    (after any opening quote or bracket), and a '.' does not end one after a title ("Dr.") or an
    initialism ("U.S."). Chinese and Japanese full-width endings always end a sentence.
    """
    sentences: list[str] = []
    for part in re.split(r"(?<=[。？！])", text):
        current: list[str] = []
        words = part.split()
        for i, word in enumerate(words):
            current.append(word)
            if i + 1 == len(words) or _ends_sentence(word, words[i + 1]):
                sentences.append(" ".join(current))
                current = []
    return sentences


def _ends_sentence(word: str, next_word: str) -> bool:
    word = word.rstrip(_CLOSING)
    if not word.endswith((".", "?", "!")):
        return False
    if word.lower() in _TITLES or re.fullmatch(r"(?:\w\.){2,}", word):
        return False
    first = next_word.lstrip(_OPENING)[:1]
    return first.isupper() or first.isdigit()
