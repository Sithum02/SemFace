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


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
