# Copied from D:/FYP/SemCon/Speech/tests/test_live_streaming_asr.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import numpy as np

from semface.speech.live.streaming_asr import LocalAgreementTranscriber
from semface.speech.live.stubs import ScriptedRecognizer, script_audio, script_words

SR = 16_000


def _stream(transcriber, wav, chunk_s=0.02):
    """(stream time, update) for every push that committed something or ended an utterance."""
    out = []
    chunk = int(chunk_s * SR)
    for i in range(0, len(wav), chunk):
        update = transcriber.push(wav[i : i + chunk])
        if update.words or update.utterance_end:
            out.append(((i + chunk) / SR, update))
    return out


def _scene():
    first = script_words("Hello there. We are testing the system today.", 0.5)
    second = script_words("Thank you.", first[-1].end + 3.0)
    words = first + second
    return words, script_audio(words, words[-1].end + 2.0)


def test_commits_every_word_once_in_order_without_guesses():
    words, wav = _scene()
    t = LocalAgreementTranscriber(ScriptedRecognizer(words))
    updates = _stream(t, wav)
    committed = [w for _, u in updates for w in u.words] + t.flush().words
    assert [w.text for w in committed] == [w.text for w in words]
    assert not any(w.text.endswith("-") for w in committed)  # half-heard guesses never committed


def test_word_is_committed_only_after_being_heard_whole_twice():
    words, wav = _scene()
    t = LocalAgreementTranscriber(ScriptedRecognizer(words), step_s=1.0)
    for at, update in _stream(t, wav):
        for w in update.words:
            assert at >= w.end + 1.0 - 0.02 or update.utterance_end


def test_pause_ends_utterance_and_confirms_sentence_ends():
    words, wav = _scene()
    t = LocalAgreementTranscriber(ScriptedRecognizer(words), pause_s=0.8)
    updates = _stream(t, wav)
    ends = [at for at, u in updates if u.utterance_end]
    first_end = next(w.end for w in words if w.text == "today.")
    assert len(ends) == 2
    assert first_end + 0.8 <= ends[0] <= first_end + 0.8 + 1.0 + 0.02  # within one reading of the pause
    committed = {w.text: w for _, u in updates for w in u.words}
    assert committed["there."].sentence_end  # more speech was heard after it
    assert not committed["today."].sentence_end  # ended by the pause instead


def test_buffer_is_trimmed_after_sentences_and_silence():
    words, wav = _scene()
    t = LocalAgreementTranscriber(ScriptedRecognizer(words))
    longest = 0.0
    chunk = int(0.02 * SR)
    for i in range(0, len(wav), chunk):
        t.push(wav[i : i + chunk])
        longest = max(longest, t._buffered / SR)
    assert t._buf_t0 > words[-1].start - 1.0  # old speech dropped
    assert longest < 5.0  # never the whole stream (about 9 s)


def test_flush_commits_speech_still_in_progress():
    words = script_words("Still talking at the end", 0.2)
    wav = script_audio(words, words[-1].end + 0.1)
    t = LocalAgreementTranscriber(ScriptedRecognizer(words))
    committed = [w for _, u in _stream(t, wav) for w in u.words]
    final = t.flush()
    assert final.utterance_end
    assert [w.text for w in committed + final.words] == [w.text for w in words]


def test_silence_alone_commits_nothing():
    t = LocalAgreementTranscriber(ScriptedRecognizer([]))
    assert _stream(t, np.zeros(5 * SR, dtype=np.float32)) == []
    assert t.flush().words == []
    assert t._buffered < 1.5 * SR


def test_idle_keep_gives_a_recogniser_that_needs_context_enough_audio():
    # In noise Whisper hears the first words only from ~1.5 s of audio on; with 0.5 s kept it never had that much.
    words = script_words("hello there my friends", 2.0)
    wav = script_audio(words, words[-1].end + 2.0)
    script = ScriptedRecognizer(words)

    def deaf_when_short(audio, start_s, prompt):
        return script(audio, start_s, prompt) if len(audio) >= 1.5 * SR else []

    heard = {}
    for keep in (0.5, 2.0):
        t = LocalAgreementTranscriber(deaf_when_short, step_s=0.3, idle_keep_s=keep)
        heard[keep] = [w.text for _, u in _stream(t, wav) for w in u.words] + [w.text for w in t.flush().words]
    assert heard[2.0] == [w.text for w in words]
    assert len(heard[0.5]) < len(words)


def test_prompt_holds_only_text_whose_audio_left_the_buffer():
    # Committed words still in the buffer are re-read; as prompt too, Whisper skipped them and mis-timed the next.
    words = script_words("one two three four five six seven eight nine ten eleven twelve", 0.3)
    wav = script_audio(words, words[-1].end + 2.0)
    script = ScriptedRecognizer(words)
    calls = []

    def recognizer(audio, start_s, prompt):
        calls.append((start_s, prompt))
        return script(audio, start_s, prompt)

    t = LocalAgreementTranscriber(recognizer, step_s=0.3, pause_s=0.7)
    _stream(t, wav)
    ends = {w.text: w.end for w in words}
    assert any(p for _, p in calls)                       # context is still given once audio is trimmed
    for start_s, prompt in calls:
        assert all(ends[w] <= start_s + 0.05 for w in prompt.split())
    old = LocalAgreementTranscriber(ScriptedRecognizer(words), prompt_in_buffer=True)
    _stream(old, wav)
    assert old._prompt().split()[-1] == "twelve"


def _missed_word_scene():
    """Whisper hears 'we went' and 'to the market', but nothing for the 1.2 s word spoken between them."""
    first = script_words("we went", 0.5)
    second = script_words("to the market", first[-1].end + 1.2)
    wav = script_audio(first + second, second[-1].end + 3.0)
    a, b = int(first[-1].end * SR), int(second[0].start * SR)
    wav[a:b] = 0.1 * np.random.default_rng(1).standard_normal(b - a).astype(np.float32)  # the missed word
    return first + second, wav


def test_pause_needs_quiet_audio_not_just_no_words():
    words, wav = _missed_word_scene()
    new = LocalAgreementTranscriber(ScriptedRecognizer(words), step_s=0.3, pause_s=0.7)
    old = LocalAgreementTranscriber(ScriptedRecognizer(words), step_s=0.3, pause_s=0.7, quiet_db=None)
    new_ends = [at for at, u in _stream(new, wav) if u.utterance_end]
    old_ends = [at for at, u in _stream(old, wav) if u.utterance_end]
    assert len(old_ends) == 2                            # the old rule cut the clause inside the missed word
    assert len(new_ends) == 1 and new_ends[0] > words[-1].end + 0.7


def test_loud_audio_without_words_still_ends_the_utterance():
    # Noise that never becomes words must not hold the clause open for ever.
    words = script_words("hello there", 0.5)
    wav = script_audio(words, words[-1].end + 4.0)
    a = int(words[-1].end * SR)
    wav[a:] = 0.05 * np.random.default_rng(2).standard_normal(len(wav) - a).astype(np.float32)
    t = LocalAgreementTranscriber(ScriptedRecognizer(words), step_s=0.3, pause_s=0.7, loud_pause_extra_s=1.0)
    ends = [at for at, u in _stream(t, wav) if u.utterance_end]
    assert len(ends) == 1 and words[-1].end + 1.7 <= ends[0] <= words[-1].end + 1.7 + 0.3 + 0.02


class _StretchedLastWord(ScriptedRecognizer):
    """Whisper at the end of a buffer: the last word is stretched to the buffer's end and followed by '...'."""

    def __call__(self, audio, start_s, prompt):
        words = super().__call__(audio, start_s, prompt)
        end = start_s + len(audio) / SR
        if words and end - words[-1].end < 0.6:
            words[-1] = type(words[-1])(words[-1].text.rstrip("-.") + "...", words[-1].start, end)
        return words


def test_words_after_a_stretched_last_word_are_not_lost():
    # "under..." committed with the buffer's end as its end time hid "scrutiny", spoken inside that time.
    words = script_words("became rich and powerful came under scrutiny in those years", 0.3)
    wav = script_audio(words, words[-1].end + 2.0)
    def run(**kw):
        t = LocalAgreementTranscriber(_StretchedLastWord(words), step_s=0.3, pause_s=0.7, **kw)
        return [w.text for _, u in _stream(t, wav) for w in u.words] + [w.text for w in t.flush().words]
    assert [w.rstrip(".") for w in run()] == [w.text for w in words]
    assert not any(w.endswith("...") for w in run())


def test_text_anchor_finds_committed_words_by_text_not_by_end_time():
    Word = type(script_words("a", 0.0)[0])
    t = LocalAgreementTranscriber(ScriptedRecognizer([]))
    t._tail, t._committed_end = [Word("came", 5.0, 5.3), Word("under", 5.3, 6.4)], 6.4
    heard = [Word("came", 5.0, 5.3), Word("under", 5.32, 5.7), Word("scrutiny", 5.7, 6.2)]
    assert [w.text for w in t._uncommitted(heard)] == ["scrutiny"]
    t.anchor_text = False
    assert t._uncommitted(heard) == []                   # the old rule: hidden behind the stretched end
    t.anchor_text = True                                 # a genuine repeat is kept
    t._tail, t._committed_end = [Word("that", 5.0, 5.2)], 5.2
    assert [w.start for w in t._uncommitted([Word("that", 5.0, 5.2), Word("that", 5.25, 5.4)])] == [5.25]


def test_silence_detector_decides_the_pause_when_given():
    words, wav = _missed_word_scene()
    t = LocalAgreementTranscriber(ScriptedRecognizer(words), step_s=0.3, pause_s=0.7,
                                  silence=lambda a: 5.0)  # "always silent": back to Whisper's word times alone
    assert sum(u.utterance_end for _, u in _stream(t, wav)) == 2


def test_quiet_speakers_are_not_taken_for_silence():
    words, wav = _missed_word_scene()
    t = LocalAgreementTranscriber(ScriptedRecognizer(words), step_s=0.3, pause_s=0.7)
    assert sum(u.utterance_end for _, u in _stream(t, wav * 0.03)) == 1   # about -50 dBFS, as many FLEURS clips


def test_agree_needs_that_many_readings_and_commits_the_same_words():
    words, wav = _scene()
    when = {}
    for agree in (2, 4):
        t = LocalAgreementTranscriber(ScriptedRecognizer(words), step_s=0.3, pause_s=0.8, agree=agree)
        ups = _stream(t, wav)
        got = [w.text for _, u in ups for w in u.words] + [w.text for w in t.flush().words]
        assert got == [w.text for w in words]
        when[agree] = next(at for at, u in ups if any(w.text == "there." for w in u.words))
    assert 0.5 < when[4] - when[2] < 0.7                 # two more readings of 0.3 s


def test_sentence_audio_stays_as_context_until_the_buffer_is_long_enough():
    words = script_words("We went home. Then we ate. Then we slept well that night.", 0.3)
    wav = script_audio(words, words[-1].end + 2.0)
    starts = {}
    for trim_min in (0.0, 20.0):
        script = ScriptedRecognizer(words)
        seen = []
        t = LocalAgreementTranscriber(lambda a, s, p: seen.append(s) or script(a, s, p), step_s=0.3, trim_min_s=trim_min)
        got = [w.text for _, u in _stream(t, wav) for w in u.words] + [w.text for w in t.flush().words]
        assert got == [w.text for w in words]
        starts[trim_min] = max(s for s in seen if s < words[-1].end)
    assert starts[0.0] > 1.0 and starts[20.0] == 0.0     # trimmed at each sentence / kept until the pause


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_quiet_until_stops_at_the_first_word_not_yet_committed():
    words, wav = _scene()
    t = LocalAgreementTranscriber(ScriptedRecognizer(words), step_s=1.0)
    spoken_until = words[-3].end  # the end of the first sentences
    for i in range(0, int((spoken_until + 2.5) * SR), 320):
        t.push(wav[i : i + 320])
    assert spoken_until < t.quiet_until <= t.stream_time  # a pause: quiet almost up to now
    for i in range(int((spoken_until + 2.5) * SR) // 320 * 320, int((words[-2].end + 0.9) * SR), 320):
        t.push(wav[i : i + 320])
    assert t.quiet_until <= words[-2].end  # "Thank you" has begun, so no further than that
