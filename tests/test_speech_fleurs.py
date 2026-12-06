# Copied from D:/FYP/SemCon/Speech/tests/test_fleurs.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from semface.speech.evaluation.fleurs import FleursRow, pair_rows, read_tsv


def _row(id, name, text):
    return FleursRow(id, name, text, 16000, "FEMALE")


def test_read_tsv_keeps_raw_text_and_ignores_quotes(tmp_path):
    tsv = tmp_path / "test.tsv"
    tsv.write_text(
        '1980\ta.wav\tHe said "hi", then left.\the said hi then left\th e |\t202240\tMALE\n',
        encoding="utf-8",
    )
    [row] = read_tsv(tsv)
    assert (row.id, row.file_name, row.text) == (1980, "a.wav", 'He said "hi", then left.')
    assert (row.num_samples, row.gender) == (202240, "MALE")


def test_pairs_use_first_recording_and_only_shared_sentences():
    source = [_row(1, "a1.wav", "One."), _row(1, "a2.wav", "One."), _row(2, "b.wav", "Two."), _row(3, "c.wav", "Three.")]
    target = [_row(1, "x.wav", "Uno."), _row(1, "y.wav", "Uno."), _row(3, "z.wav", "Tres.")]
    pairs = pair_rows(source, target)
    assert [(row.file_name, translation) for row, translation in pairs] == [("a1.wav", "Uno."), ("c.wav", "Tres.")]


def test_limited_selection_is_repeatable_and_sorted():
    source = [_row(i, f"{i}.wav", "s") for i in range(100)]
    target = [_row(i, f"t{i}.wav", "t") for i in range(100)]
    first = [row.id for row, _ in pair_rows(source, target, limit=10, seed=0)]
    again = [row.id for row, _ in pair_rows(source, target, limit=10, seed=0)]
    assert first == again == sorted(first)
    assert len(set(first)) == 10


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
