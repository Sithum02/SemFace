"""Streaming clause segmentation: committed words in, units to translate out.

A unit is released as soon as it is known to be finished, because translation cannot start before
that and, with a constant delay, every second spent waiting here has to fit inside D:

    D >= longest unit + time to commit its last word + MT + TTS

So units should be whole sentences (MT translates fragments badly) but not long ones. They are
released

  - at a sentence end, trusted only once more speech has been heard after it (see `Word.sentence_end`;
    for words without that flag, when the next word arrives and starts with a capital);
  - at a pause of at least `pause_s`, between two words or reported by the transcriber;
  - for a sentence still going after `max_unit_s`, at its latest clause boundary that leaves at least
    `min_unit_s` in front: after a comma/semicolon/colon or before a word that always opens a clause
    ("because", "but", ...), where each side keeps its meaning;
  - past `hard_max_unit_s`, at the weaker joiners ("and", "or", "then") too, or failing that wherever
    it is, because one unbounded unit would make everything after it late.

The rules and the clause word lists follow StreamingTranscriber in
LivePortrait-encodec/webrtc_conference/translator.py. The time limits are shorter here (4 s / 8 s
instead of 6 s and no limit), because the unit length bounds the smallest delay that can be kept.
"""

from ..segments import _ends_sentence
from .units import SourceUnit, Word

CLAUSE_END = (",", ";", ":", "，", "；")
# Always open a new clause, so a split before them leaves two meaningful halves.
CLAUSE_WORDS = {"so", "because", "but", "which", "while", "although", "though", "whereas", "unless"}
# Often join two nouns instead ("Maria and John"): only for a unit that has run on far too long.
WEAK_CLAUSE_WORDS = {"and", "or", "then"}
_FULL_WIDTH_ENDINGS = ("。", "？", "！")


def is_sentence_end(word: str, next_word: str) -> bool:
    """Whether `word` ends a sentence, given the word after it (abbreviations and "3.5" do not)."""
    return word.rstrip().endswith(_FULL_WIDTH_ENDINGS) or _ends_sentence(word.strip(), next_word.strip())


class ClauseSegmenter:
    def __init__(
        self,
        pause_s: float = 0.8,
        max_unit_s: float = 4.0,
        min_unit_s: float = 1.5,
        hard_max_unit_s: float | None = 8.0,
    ):
        self.pause_s = pause_s
        self.max_unit_s = max_unit_s
        self.min_unit_s = min_unit_s
        self.hard_max_unit_s = hard_max_unit_s
        self._pending: list[Word] = []
        self._next_id = 0

    def push(self, words: list[Word], now: float, utterance_end: bool = False) -> list[SourceUnit]:
        """Add newly committed words; `utterance_end` means the speaker has stopped after them.

        `now` is the time the words were committed, recorded as each released unit's `released_at`.
        """
        out: list[SourceUnit] = []
        for word in words:
            if self._pending:
                prev = self._pending[-1]
                gap = word.start - prev.end
                if gap >= self.pause_s:
                    out.append(self._release(len(self._pending), now, "pause", gap))
                elif not prev.sentence_end and is_sentence_end(prev.text, word.text):
                    out.append(self._release(len(self._pending), now, "sentence", max(0.0, gap)))
            self._pending.append(word)
            if word.sentence_end:
                out.append(self._release(len(self._pending), now, "sentence", 0.0))
            else:
                out.extend(self._split_long(now))
        if utterance_end and self._pending:
            out.append(self._release(len(self._pending), now, "pause", self.pause_s))
        return out

    def flush(self, now: float) -> list[SourceUnit]:
        """End of stream: whatever is pending becomes the last unit."""
        return [self._release(len(self._pending), now, "flush", 0.0)] if self._pending else []

    def _split_long(self, now: float) -> list[SourceUnit]:
        span = self._pending[-1].end - self._pending[0].start
        if span <= self.max_unit_s:
            return []
        cut = self._clause_cut(CLAUSE_WORDS)
        reason = "clause"
        if cut is None and self.hard_max_unit_s is not None and span > self.hard_max_unit_s:
            cut, reason = self._clause_cut(CLAUSE_WORDS | WEAK_CLAUSE_WORDS), "max"
            if cut is None:  # before the word that crossed the limit
                cut = max(1, len(self._pending) - 1)
        if cut is None:
            return []
        gap = self._pending[cut].start - self._pending[cut - 1].end if cut < len(self._pending) else 0.0
        return [self._release(cut, now, reason, max(0.0, gap))]

    def _clause_cut(self, openers: set[str]) -> int | None:
        """Index to split the pending words at: the latest clause boundary leaving `min_unit_s` in front."""
        words = self._pending
        for i in range(len(words) - 1, 0, -1):
            if not (words[i].key in openers or words[i - 1].text.rstrip().endswith(CLAUSE_END)):
                continue
            if words[i - 1].end - words[0].start >= self.min_unit_s:
                return i
        return None

    def _release(self, n: int, now: float, reason: str, pause_after: float) -> SourceUnit:
        words, self._pending = self._pending[:n], self._pending[n:]
        unit = SourceUnit(
            id=self._next_id,
            text=" ".join(w.text.strip() for w in words),
            src_start=words[0].start,
            src_end=words[-1].end,
            released_at=now,
            reason=reason,
            pause_after=pause_after,
            words=words,
        )
        self._next_id += 1
        return unit
