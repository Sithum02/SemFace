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


def test_spanish_and_french_clauses_split_before_their_own_openers():
    es = ClauseSegmenter(max_unit_s=3.0, min_unit_s=1.0, language="es")
    words = script_words("Fuimos al mercado muy temprano esa mañana pero estaba cerrado y volvimos", 0.0)
    units = es.push(words, 10.0)
    assert units and units[0].text.endswith("mañana") and units[0].reason == "clause"
    fr = ClauseSegmenter(max_unit_s=3.0, min_unit_s=1.0, language="fr")
    units = fr.push(script_words("Nous sommes allés au marché ce matin lorsqu'il faisait encore nuit dehors", 0.0), 10.0)
    assert units and units[0].text.endswith("matin")


def test_forced_cut_takes_the_longest_gap_and_not_after_an_article():
    W = Word
    seg = ClauseSegmenter(max_unit_s=2.0, min_unit_s=1.0, hard_max_unit_s=4.0)
    texts = ["one", "two", "three", "four", "the", "five", "six", "seven"]
    starts = [0.0, 0.6, 1.2, 1.8, 2.6, 3.4, 3.9, 4.4]   # the gap after "the" is the longest, then the one after "four"
    ends = [0.5, 1.1, 1.7, 2.3, 2.8, 3.8, 4.3, 4.8]
    units = seg.push([W(t, a, b) for t, a, b in zip(texts, starts, ends)], 5.0)
    assert [u.text for u in units] == ["one two three four"] and units[0].reason == "max"


def test_flush_ids_and_text():
    seg = ClauseSegmenter()
    units = seg.push(script_words("One. Two. Three", 0.0), now=1.0) + seg.flush(now=2.0)
    assert _texts(units) == ["One.", "Two.", "Three"]
    assert [u.id for u in units] == [0, 1, 2]
    assert units[-1].reason == "flush"
    assert seg.flush(now=3.0) == []


def test_word_pieces_without_a_leading_space_are_one_word():
    # faster-whisper starts a new piece at an apostrophe or hyphen; spaced apart they reached the translator.
    from semface.speech.asr import _join_parts

    def join(parts, language="fr"):
        return [w.text for w in _join_parts([(i, i + 1, p) for i, p in enumerate(parts)], language)]

    assert join([" de", " l", "'USOC.", " d", "'autres", " ville", "-état"]) == ["de", "l'USOC.", "d'autres", "ville-état"]
    assert join(["Hello", " don't", " well", "-known"], "en") == ["Hello", "don't", "well-known"]
    assert join(["今", "日"], "ja") == ["今", "日"]
    joined = _join_parts([(0.0, 0.2, " l"), (0.2, 0.9, "'eau")], "fr")
    assert (joined[0].start, joined[0].end) == (0.0, 0.9)


def test_full_stop_before_a_lower_case_word_is_dropped_from_the_clause_text():
    seg = ClauseSegmenter(pause_s=0.8, max_unit_s=20.0, min_unit_s=1.0, hard_max_unit_s=None)
    words = script_words("francés. árabe y francés. japonés. The U.S. team met Dr. Smith. again", 0.0)
    units = seg.push(words, 10.0) + seg.flush(10.0)
    assert " ".join(u.text for u in units) == "francés árabe y francés japonés. The U.S. team met Dr. Smith again"


def test_word_key_ignores_case_and_punctuation():
    assert Word("¿Hola,", 0, 1).key == "hola"
    assert Word(" World.", 0, 1).key == "world"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
