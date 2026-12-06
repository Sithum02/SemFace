# Copied from D:/FYP/SemCon/Speech/tests/test_live_segmenter.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import pytest

from semface.speech.live.segmenter import ClauseSegmenter, is_sentence_end
from semface.speech.live.stubs import script_words
from semface.speech.live.units import Word


def _texts(units):
    return [u.text for u in units]


def test_sentence_end_released_when_next_word_arrives():
    seg = ClauseSegmenter()
    words = script_words("Hello there. We are here", 0.0)
    assert seg.push(words[:2], now=1.0) == []  # "there." could still be followed by anything
    units = seg.push(words[2:3], now=2.0)
    assert _texts(units) == ["Hello there."]
    assert units[0].reason == "sentence"
    assert units[0].released_at == 2.0
    assert (units[0].src_start, units[0].src_end) == (words[0].start, words[1].end)


def test_confirmed_sentence_end_flag_releases_immediately():
    seg = ClauseSegmenter()
    words = script_words("Hello there.", 0.0)
    words[-1].sentence_end = True
    assert _texts(seg.push(words, now=1.0)) == ["Hello there."]


def test_abbreviations_and_lowercase_do_not_end_a_sentence():
    seg = ClauseSegmenter()
    assert seg.push(script_words("Dr. Smith said 3.5 million. and more", 0.0), now=3.0) == []
    assert not is_sentence_end("Dr.", "Smith")
    assert is_sentence_end("well.", "Then")
    assert is_sentence_end("好。", "你")


def test_pause_between_words_releases():
    seg = ClauseSegmenter(pause_s=0.8)
    first = script_words("so we went", 0.0)
    second = script_words("and then", first[-1].end + 1.0)
    units = seg.push(first + second, now=5.0)
    assert _texts(units) == ["so we went"]
    assert units[0].reason == "pause"
    assert units[0].pause_after == pytest.approx(1.0)


def test_utterance_end_releases_pending_words():
    seg = ClauseSegmenter(pause_s=0.8)
    seg.push(script_words("no punctuation here", 0.0), now=1.5)
    units = seg.push([], now=2.5, utterance_end=True)
    assert _texts(units) == ["no punctuation here"]
    assert units[0].reason == "pause"
    assert units[0].pause_after == 0.8
    assert seg.push([], now=3.0, utterance_end=True) == []


def test_long_sentence_split_at_latest_comma_leaving_min_unit():
    seg = ClauseSegmenter(max_unit_s=4.0, min_unit_s=1.5)
    # 0.35 s per word: "early," ends at 0.65 s (too short to split there), "afternoon," at ~2.8 s
    words = script_words("Early, we walked through the town all afternoon, and then we sat down by the river", 0.0)
    units = [u for i in range(len(words)) for u in seg.push(words[i : i + 1], now=float(i))]
    assert _texts(units) == ["Early, we walked through the town all afternoon,"]
    assert units[0].reason == "clause"
    assert units[0].duration >= 1.5


def test_long_sentence_split_before_clause_opener():
    seg = ClauseSegmenter(max_unit_s=4.0, min_unit_s=1.5)
    words = script_words("we stayed inside the whole long day because it was raining very hard outside", 0.0)
    units = seg.push(words, now=10.0)
    assert _texts(units) == ["we stayed inside the whole long day"]
    assert _texts(seg.flush(now=11.0)) == ["because it was raining very hard outside"]


def test_weak_joiners_and_forced_cut_only_past_hard_max():
    words = script_words(" ".join(["word"] * 8 + ["and"] + ["word"] * 20), 0.0)
    seg = ClauseSegmenter(max_unit_s=4.0, min_unit_s=1.5, hard_max_unit_s=8.0)
    units = [u for i in range(len(words)) for u in seg.push(words[i : i + 1], now=float(i))]
    assert units[0].reason == "max"
    assert units[0].text == " ".join(["word"] * 8)  # cut before "and"
    assert all(u.duration <= 8.0 for u in units)

    no_joiner = script_words(" ".join(["word"] * 30), 0.0)
    seg = ClauseSegmenter(max_unit_s=4.0, hard_max_unit_s=8.0)
    units = [u for i in range(len(no_joiner)) for u in seg.push(no_joiner[i : i + 1], now=float(i))]
    assert units and all(u.duration <= 8.0 for u in units)

    seg = ClauseSegmenter(max_unit_s=4.0, hard_max_unit_s=None)
    assert seg.push(no_joiner, now=1.0) == []  # without a hard limit it waits for a pause


def test_flush_ids_and_text():
    seg = ClauseSegmenter()
    units = seg.push(script_words("One. Two. Three", 0.0), now=1.0) + seg.flush(now=2.0)
    assert _texts(units) == ["One.", "Two.", "Three"]
    assert [u.id for u in units] == [0, 1, 2]
    assert units[-1].reason == "flush"
    assert seg.flush(now=3.0) == []


def test_word_key_ignores_case_and_punctuation():
    assert Word("¿Hola,", 0, 1).key == "hola"
    assert Word(" World.", 0, 1).key == "world"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
