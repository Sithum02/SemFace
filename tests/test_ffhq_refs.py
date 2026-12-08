import io
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mediapipe")
from PIL import Image  # noqa: E402

from train.data import ffhq_refs  # noqa: E402
from train.data import records as R  # noqa: E402
from train.data.track_refs import pending_clips  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FACE = ROOT / "outputs" / "refiner" / "extra_refs" / "d11_f10.png"     # a public test face


def _png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.skipif(not FACE.is_file(), reason="public test face not on this machine")
def test_ffhq_refs_writes_a_trackable_manifest(tmp_path, monkeypatch):
    face = np.asarray(Image.open(FACE).convert("RGB").resize((512, 512)))
    blank = np.full((512, 512, 3), 128, np.uint8)
    monkeypatch.setattr(ffhq_refs, "iter_parquet", lambda files: iter([(0, _png(face)), (1, _png(blank))]))
    (tmp_path / "x.parquet").write_bytes(b"")
    out = tmp_path / "prep"
    assert ffhq_refs.main(["--parquet", str(tmp_path / "x.parquet"), "--out", str(out)]) == 0

    rows = R.load_manifest(out / "manifest.jsonl", status=None)
    by_id = {r["id"]: r for r in rows}
    assert by_id["ffhq_00000"]["status"] == "ok" and by_id["ffhq_00000"]["dataset"] == "ffhq"
    assert by_id["ffhq_00001"]["status"] == "skipped" and by_id["ffhq_00001"]["reason"] == "no face"
    assert by_id["ffhq_00000"]["split"] in R.SPLITS and by_id["ffhq_00001"]["split"] is None
    # track_refs would track exactly the usable photo, from its ref_0.png
    clips = pending_clips(R.load_manifest(out / "manifest.jsonl"))
    assert [c.clip_id for c in clips] == ["ffhq_00000"]
    assert clips[0].refs[0][1].is_file()

    # resumable: a second run skips both photos and keeps the manifest
    assert ffhq_refs.main(["--parquet", str(tmp_path / "x.parquet"), "--out", str(out)]) == 0
    assert len(R.load_manifest(out / "manifest.jsonl", status=None)) == 2
