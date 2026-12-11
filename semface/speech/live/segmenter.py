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

import re

from ..segments import _ends_sentence
from .units import SourceUnit, Word

CLAUSE_END = (",", ";", ":", "，", "；")
# Always open a new clause, so a split before them leaves two meaningful halves. (Keys: no accents removed, no
# apostrophes, so French "qu'il" is "quil".)
CLAUSE_WORDS = {
    "en": {"so", "because", "but", "which", "while", "although", "though", "whereas", "unless"},
    "es": {"porque", "pero", "aunque", "mientras", "sino", "pues", "cuando", "donde"},
    "fr": {"parce", "mais", "puisque", "puisquil", "puisquelle", "puisquon", "tandis", "lorsque", "lorsquil", "lorsquelle",
           "lorsquon", "car", "quand", "alors", "donc"},
}
# Often join two nouns instead ("Maria and John"): only for a unit that has run on far too long.
WEAK_CLAUSE_WORDS = {
    "en": {"and", "or", "then", "that", "who", "when", "where", "if", "after", "before"},
    "es": {"y", "e", "o", "u", "que", "quien", "quienes", "entonces", "si", "como", "para", "desde", "hasta"},
    "fr": {"et", "ou", "qui", "que", "quil", "quelle", "quils", "quelles", "quon", "dont", "où", "puis", "pour", "si",
           "comme", "depuis", "jusque", "jusquà"},
}
# A unit cut off after one of these has lost the word it belongs to ("in the | house").
NOT_LAST = {
    "en": set("the a an of to in on at for with and or by from as his her their its my your our is are was were be that "
              "this these those not very".split()),
    "es": set("el la los las un una unos unas de del a al en con por para y e o u que su sus se es son era fue lo le les "
              "no muy más mi tu nuestro nuestra este esta".split()),
    "fr": set("le la les l un une des de du d à au aux en dans avec pour par sur et ou que qui ce cet cette ces son sa ses "
              "leur leurs est sont était ne pas se s plus très mon ma mes".split()),
}
_FULL_WIDTH_ENDINGS = ("。", "？", "！")


def is_sentence_end(word: str, next_word: str) -> bool:
    """Whether `word` ends a sentence, given the word after it (abbreviations and "3.5" do not)."""
    return word.rstrip().endswith(_FULL_WIDTH_ENDINGS) or _ends_sentence(word.strip(), next_word.strip())


def _clause_text(words: list[str]) -> str:
    """The words as one line, without the full stops Whisper writes wherever its audio broke off: a full stop before
    a lower-case word ends nothing, and left in ("árabe y francés. japonés") it cuts the translation in two."""
    out = []
    for w, following in zip(words, [*words[1:], ""]):
        if following[:1].islower() and w.endswith(".") and not re.search(r"\w\.\w", w):
            w = w.rstrip(".")
        out.append(w)
    return " ".join(w for w in out if w)


class ClauseSegmenter:
    def __init__(
        self,
        pause_s: float = 0.8,
        max_unit_s: float = 4.0,
        min_unit_s: float = 1.5,
        hard_max_unit_s: float | None = 8.0,
        language: str = "en",
    ):
        self.clause_words = CLAUSE_WORDS.get(language, set())
        self.weak_clause_words = WEAK_CLAUSE_WORDS.get(language, set())
        self.not_last = NOT_LAST.get(language, set())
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

    @property
    def pending_since(self) -> float | None:
        """Start of the words not released yet."""
        return self._pending[0].start if self._pending else None

    def flush(self, now: float) -> list[SourceUnit]:
        """End of stream: whatever is pending becomes the last unit."""
        return [self._release(len(self._pending), now, "flush", 0.0)] if self._pending else []

    def _split_long(self, now: float) -> list[SourceUnit]:
        span = self._pending[-1].end - self._pending[0].start
        if span <= self.max_unit_s:
            return []
        cut = self._clause_cut(self.clause_words)
        reason = "clause"
        if cut is None and self.hard_max_unit_s is not None and span > self.hard_max_unit_s:
            cut, reason = self._clause_cut(self.clause_words | self.weak_clause_words), "max"
            if cut is None:
                cut = self._forced_cut()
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

    def _forced_cut(self) -> int:
        """No clause boundary: at the longest gap between words that leaves `min_unit_s` in front and does not end
        on a word that needs the next one; failing that, before the word that crossed the limit."""
        words = self._pending
        best, best_gap = max(1, len(words) - 1), -1.0
        for i in range(1, len(words)):
            if words[i - 1].end - words[0].start < self.min_unit_s or words[i - 1].key in self.not_last:
                continue
            gap = words[i].start - words[i - 1].end
            if gap >= best_gap:  # of equal gaps, the latest
                best, best_gap = i, gap
        return best

    def _release(self, n: int, now: float, reason: str, pause_after: float) -> SourceUnit:
        words, self._pending = self._pending[:n], self._pending[n:]
        unit = SourceUnit(
            id=self._next_id,
            text=_clause_text([w.text.strip() for w in words]),
            src_start=words[0].start,
            src_end=words[-1].end,
            released_at=now,
            reason=reason,
            pause_after=pause_after,
            words=words,
        )
        self._next_id += 1
        return unit
