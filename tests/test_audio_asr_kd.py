"""train/audio/asr_kd.py: label filtering and the decoder targets (prompt, prefix, timestamps, masked loss)."""
from train.audio import asr_kd

SPECIAL = ["<|endoftext|>", "<|startoftranscript|>", "<|es|>", "<|transcribe|>", "<|notimestamps|>", "<|startofprev|>",
           "<|0.00|>"]


class FakeTok:
    """Words are ids 1000+; specials as listed; timestamps start at <|0.00|> = 50000."""

    def __init__(self):
        self.ids = {s: 900 + i for i, s in enumerate(SPECIAL)}
        self.ids["<|0.00|>"] = 50000
        self.words: dict[str, int] = {}

    def convert_tokens_to_ids(self, s):
        return self.ids[s]

    def encode(self, text, add_special_tokens=False):
        return [self.words.setdefault(w, 1000 + len(self.words)) for w in text.split()]


def test_norm_and_wer_ignore_case_accents_and_punctuation():
    assert asr_kd.norm("¡Señoras, Clemencia!") == ["senoras", "clemencia"]
    assert asr_kd.wer(asr_kd.norm("las senoras y isabel"), asr_kd.norm("Las señoras, y Isabel.")) == 0.0
    assert asr_kd.wer(["a", "b", "c", "d"], ["a", "x", "c"]) == 0.5


def test_targets_learn_only_the_transcript_and_end():
    tok = FakeTok()
    ts = tok.ids["<|0.00|>"]
    row = {"lang": "es", "ids": [ts, 1, 2, 3, ts + 100], "hyp": "uno dos tres"}
    eot, sot, es, tr, nots, prev = (tok.ids[s] for s in SPECIAL[:6])

    dec, lab = asr_kd.build_target(tok, row, None, timestamps=True)
    assert dec == [sot, es, tr, ts, 1, 2, 3, ts + 100]
    assert lab == [-100, -100, ts, 1, 2, 3, ts + 100, eot]   # the first timestamp is learnt, the prefix is not

    dec, lab = asr_kd.build_target(tok, row, None, timestamps=False)
    assert dec == [sot, es, tr, nots, 1, 2, 3]
    assert lab == [-100, -100, -100, 1, 2, 3, eot]

    dec, lab = asr_kd.build_target(tok, row, {"hyp": "antes de esto"}, timestamps=False)
    p = tok.encode(" antes de esto")
    assert dec == [prev, *p, sot, es, tr, nots, 1, 2, 3]
    assert lab == [-100] * (len(p) + 4) + [1, 2, 3, eot]


def test_a_long_prompt_is_cut_from_its_start_and_keeps_startofprev():
    tok = FakeTok()
    row = {"lang": "es", "ids": list(range(1, 201)), "hyp": "x"}
    dec, lab = asr_kd.build_target(tok, row, {"hyp": " ".join(f"w{i}" for i in range(400))}, timestamps=False,
                                   max_len=448)
    assert len(dec) + 1 <= 448
    assert dec[0] == tok.ids["<|startofprev|>"]
    assert lab[-1] == tok.ids["<|endoftext|>"] and sum(x != -100 for x in lab) == 201
