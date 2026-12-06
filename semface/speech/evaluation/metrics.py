"""Text metrics: WER/CER (jiwer) and BLEU/chrF (sacrebleu). All corpus-level, in percent."""

import math
import unicodedata

# sacrebleu's default tokenizer splits on spaces, which Chinese and Japanese do not use.
BLEU_TOKENIZERS = {"zh": "zh", "ja": "char"}


def normalize_text(text: str) -> str:
    """Lowercase and drop punctuation and symbols, so that WER counts wrong words, not formatting.

    Applied identically to reference and hypothesis. Numbers are not spelled out, so "100" against
    "one hundred" still counts as an error.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def word_error_rate(references: list[str], hypotheses: list[str]) -> float:
    """Pairs whose reference is empty after normalization are skipped (jiwer cannot score them)."""
    import jiwer

    refs, hyps = _normalized_pairs(references, hypotheses)
    return 100 * jiwer.wer(refs, hyps) if refs else math.nan


def character_error_rate(references: list[str], hypotheses: list[str]) -> float:
    import jiwer

    refs, hyps = _normalized_pairs(references, hypotheses)
    return 100 * jiwer.cer(refs, hyps) if refs else math.nan


def bleu(hypotheses: list[str], references: list[str], language: str = "") -> float:
    """BLEU on raw (unnormalized) text, as sacrebleu's own tokenizer expects."""
    import sacrebleu

    tokenize = BLEU_TOKENIZERS.get(language, "13a")
    return sacrebleu.corpus_bleu(hypotheses, [references], tokenize=tokenize).score


def chrf(hypotheses: list[str], references: list[str]) -> float:
    import sacrebleu

    return sacrebleu.corpus_chrf(hypotheses, [references]).score


def _normalized_pairs(references: list[str], hypotheses: list[str]) -> tuple[list[str], list[str]]:
    pairs = [(normalize_text(r), normalize_text(h)) for r, h in zip(references, hypotheses, strict=True)]
    pairs = [(r, h) for r, h in pairs if r]
    return [r for r, _ in pairs], [h for _, h in pairs]
