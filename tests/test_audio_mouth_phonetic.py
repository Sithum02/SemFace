"""train/audio/mouth_phonetic.py: spelling -> phonetic classes, token sampling and the contrast statistics."""
import numpy as np

from semface.code.channels import MOUTH_ARTICULATION
from train.audio import mouth_phonetic as mp


def classes(word, lang):
    return {word[j] + str(j): c for j, c in mp.letter_classes(word, lang).items()}


def test_normalise_drops_accents_and_punctuation():
    assert mp.normalise("¿Cómo está, señor?") == ["como", "esta", "senor"]
    assert mp.normalise("N'est-ce pas ? Cœur") == ["n'est", "ce", "pas", "coeur"]


def test_bilabials_only_before_a_vowel_r_or_l():
    assert classes("pablo", "es") == {"p0": "bilabial", "a1": "open", "b2": "bilabial", "o4": "round"}
    assert "m2" not in classes("temps", "fr")        # nasal vowel, not a closure
    assert "p3" not in classes("trop", "fr")         # silent final p
    assert "p0" not in classes("phone", "en")        # ph = f
    assert classes("vamos", "es")["v0"] == "bilabial" and "v0" not in classes("vous", "fr")


def test_rounding_classes_per_language():
    assert classes("que", "es") == {"e2": "spread"}  # silent u after q
    assert classes("vous", "fr") == {"o1": "round", "u2": "round"}
    assert "o1" not in classes("moi", "fr")          # oi = /wa/
    assert classes("we", "en") == {"w0": "round"} and classes("moon", "en")["o1"] == "round"
    assert "o1" not in classes("not", "en")          # English o is not reliably rounded


def test_sample_takes_the_frames_around_each_letter():
    track = np.zeros((10, len(MOUTH_ARTICULATION)), np.float32)
    track[5, MOUTH_ARTICULATION.index("jawOpen")] = 0.9
    rows = mp.sample(mp.features(track, MOUTH_ARTICULATION), [("open", 0.21), ("open", 0.05), ("spread", 9.0)])
    assert len(rows) == 2                           # the letter past the end is dropped
    assert abs(rows[0]["jaw"] - 0.3) < 1e-6         # frames 4..6 around frame 5
    assert rows[1]["jaw"] == 0.0


def test_contrasts_signs_and_counts():
    rng = np.random.default_rng(1)
    utts = []
    for _ in range(40):
        utts.append([{"cls": "open", "lip": 1 + 0.3 * rng.normal(), "round": 0.0, "jaw": 1 + 0.3 * rng.normal()},
                     {"cls": "bilabial", "lip": 0.3 * rng.normal(), "round": 0.0, "jaw": 0.0},
                     {"cls": "round", "lip": 0.0, "round": 0.3 * rng.normal(), "jaw": 0.0},
                     {"cls": "spread", "lip": 0.0, "round": 1 + 0.3 * rng.normal(), "jaw": 0.3 * rng.normal()}])
    res = mp.contrasts(utts, boot=50)
    assert res["closure"]["d"] > 2 and res["opening"]["d"] > 2
    assert res["rounding"]["d"] < -2                 # the wrong direction shows as a negative d
    lo, hi = res["closure"]["ci"]
    assert lo < res["closure"]["d"] < hi
    assert res["tokens"] == {"bilabial": 40, "open": 40, "round": 40, "spread": 40} and res["utterances"] == 40
    assert np.isnan(mp.cohen_d(np.array([1.0]), np.array([0.0, 1.0, 2.0])))
