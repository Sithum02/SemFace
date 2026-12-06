# Copied from D:/FYP/SemCon/Speech/tests/test_segments.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from semface.speech.segments import TimedText, group_sentences, split_sentences


def test_fragments_are_merged_until_sentence_end():
    segments = [
        TimedText(0.0, 1.5, "I was going to the"),
        TimedText(1.5, 3.0, "market yesterday."),
        TimedText(3.0, 4.0, "Were you there?"),
    ]
    groups = group_sentences(segments)
    assert [g.text for g in groups] == ["I was going to the market yesterday.", "Were you there?"]
    assert (groups[0].start, groups[0].end) == (0.0, 3.0)


def test_unpunctuated_speech_is_split_at_max_duration():
    segments = [TimedText(i * 5.0, (i + 1) * 5.0, f"part{i}") for i in range(6)]
    groups = group_sentences(segments, max_seconds=12.0)
    assert [g.text for g in groups] == ["part0 part1", "part2 part3", "part4 part5"]
    assert all(g.end - g.start <= 12.0 for g in groups)


def test_trailing_fragment_is_kept():
    groups = group_sentences([TimedText(0.0, 1.0, "Hello."), TimedText(1.0, 2.0, "and then")])
    assert [g.text for g in groups] == ["Hello.", "and then"]


def test_empty_segments_are_dropped():
    groups = group_sentences([TimedText(0.0, 1.0, "  "), TimedText(1.0, 2.0, "Hi.")])
    assert [g.text for g in groups] == ["Hi."]
    assert groups[0].start == 1.0


def test_split_sentences_at_sentence_ends():
    text = 'His work is famous among "philatelists." Some collect only his work. Why? 2 reasons!'
    assert split_sentences(text) == [
        'His work is famous among "philatelists."', "Some collect only his work.", "Why?", "2 reasons!",
    ]


def test_split_sentences_keeps_abbreviations_and_lowercase_continuations():
    assert split_sentences("Dr. Smith moved to the U.S. Army in 1990.") == ["Dr. Smith moved to the U.S. Army in 1990."]
    assert split_sentences("It costs 3.5 million. that is a lot") == ["It costs 3.5 million. that is a lot"]


def test_split_sentences_spanish_and_chinese():
    assert split_sentences("Hola. ¿Cómo estás?") == ["Hola.", "¿Cómo estás?"]
    assert split_sentences("你好。你好吗？") == ["你好。", "你好吗？"]


def test_split_sentences_empty():
    assert split_sentences("   ") == []


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
