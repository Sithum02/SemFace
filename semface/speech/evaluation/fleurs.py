"""FLEURS test data: recordings in one language paired with human translations in another.

In FLEURS (Conneau et al., 2022) speakers read the same FLoRes-200 sentences in 102 languages, so rows
that share an `id` across languages are translations of each other. An English recording therefore
comes with its English transcript and a reference Spanish translation, and ASR, MT and the whole
cascade can be scored on the same clips.

The TSV files and the audio tarball are fetched from the `google/fleurs` dataset repo directly, which
avoids a dependency on the `datasets` library. Only the selected clips are extracted from the tarball.
"""

import csv
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

REPO = "google/fleurs"
SAMPLE_RATE = 16_000

# Our language code -> FLEURS locale. FLEURS has no Sinhala.
FLEURS_LOCALES = {
    "en": "en_us", "es": "es_419", "fr": "fr_fr", "de": "de_de", "it": "it_it", "pt": "pt_br",
    "ru": "ru_ru", "zh": "cmn_hans_cn", "ja": "ja_jp", "ko": "ko_kr", "pl": "pl_pl", "tr": "tr_tr",
    "nl": "nl_nl", "cs": "cs_cz", "ar": "ar_eg", "hu": "hu_hu", "hi": "hi_in", "ta": "ta_in",
}


@dataclass
class FleursRow:
    id: int
    file_name: str
    text: str  # raw transcription: original casing and punctuation
    num_samples: int
    gender: str


@dataclass
class FleursItem:
    id: int
    audio_path: Path
    source_text: str
    reference_translation: str
    gender: str
    seconds: float


def read_tsv(path: str | Path) -> list[FleursRow]:
    """Columns: id, file name, raw transcription, normalized transcription, characters, samples, gender."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for cols in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(cols) < 7:
                continue
            rows.append(FleursRow(int(cols[0]), cols[1], cols[2].strip(), int(cols[5]), cols[6]))
    return rows


def pair_rows(
    source_rows: list[FleursRow],
    target_rows: list[FleursRow],
    limit: int | None = None,
    seed: int = 0,
) -> list[tuple[FleursRow, str]]:
    """One recording per sentence, for sentences that exist in both languages.

    FLEURS has several recordings of most sentences (by different speakers); the first one listed is
    used. `limit` sentences are drawn at random with `seed`, so a run always uses the same clips.
    """
    translations: dict[int, str] = {}
    for row in target_rows:
        translations.setdefault(row.id, row.text)
    recordings: dict[int, FleursRow] = {}
    for row in source_rows:
        if row.id in translations:
            recordings.setdefault(row.id, row)

    ids = sorted(recordings)
    if limit is not None and limit < len(ids):
        ids = sorted(random.Random(seed).sample(ids, limit))
    return [(recordings[i], translations[i]) for i in ids]


def load_fleurs(
    source: str,
    target: str,
    split: str = "test",
    limit: int | None = 50,
    seed: int = 0,
    data_dir: str | Path = Path("data/fleurs"),
) -> list[FleursItem]:
    """Download (once) and return `limit` source-language clips with reference translations into `target`."""
    source_locale, target_locale = _locale(source), _locale(target)
    pairs = pair_rows(
        read_tsv(_download(f"data/{source_locale}/{split}.tsv")),
        read_tsv(_download(f"data/{target_locale}/{split}.tsv")),
        limit,
        seed,
    )
    audio_dir = Path(data_dir) / source_locale / split
    _extract_audio(source_locale, split, [row.file_name for row, _ in pairs], audio_dir)
    return [
        FleursItem(row.id, audio_dir / row.file_name, row.text, translation, row.gender, row.num_samples / SAMPLE_RATE)
        for row, translation in pairs
    ]


def _locale(code: str) -> str:
    try:
        return FLEURS_LOCALES[code]
    except KeyError:
        raise ValueError(f"FLEURS has no data for '{code}'. Available: {', '.join(FLEURS_LOCALES)}") from None


def _download(filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, filename, repo_type="dataset"))


def _extract_audio(locale: str, split: str, file_names: list[str], out_dir: Path) -> None:
    """Extract only the needed clips (the full test tarball is ~290 MB for English)."""
    missing = {name for name in file_names if not (out_dir / name).exists()}
    if not missing:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(_download(f"data/{locale}/audio/{split}.tar.gz"), "r:gz") as tar:
        for member in tar:
            # Match on the file name alone, whatever directory the archive stores it under.
            name = PurePosixPath(member.name).name
            if member.isfile() and name in missing:
                with tar.extractfile(member) as src:
                    (out_dir / name).write_bytes(src.read())
                missing.discard(name)
                if not missing:
                    break
    if missing:
        raise FileNotFoundError(f"{len(missing)} clips listed in the FLEURS {locale} {split} TSV are not in its tarball.")
