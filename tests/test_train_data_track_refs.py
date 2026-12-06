"""train/data/track_refs.py without a GPU: batching across clips, per-clip
saving, failures, batch fallback and resuming, with a fake tracker
function. Also hdtf_download's command list. Numpy + OpenCV only.

Run:  python -m tests.test_train_data_track_refs
"""
from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.data import records as R  # noqa: E402
from train.data import track_refs as TR  # noqa: E402

CALLS: list[int] = []


def fake_track(images: list[np.ndarray], keys: list[str]) -> dict:
    """Tracks every image except all-black ones; a batch with a grey-128 image raises."""
    CALLS.append(len(images))
    if len(images) > 1 and any(int(im.mean()) == 128 for im in images):
        raise RuntimeError("simulated CUDA error")
    return {k: {"image": np.zeros((3, 512, 512), np.uint8), "shapecode": np.full(300, im.mean(), np.float32),
                "transform_matrix": np.eye(3, 4, dtype=np.float32)}
            for im, k in zip(images, keys) if im.any()}


def _prep(out: Path, levels: dict[str, list[int]]) -> Path:
    """A minimal prepared dataset: per clip, reference PNGs of the given grey levels."""
    import cv2
    for cid, lv in levels.items():
        d = out / "clips" / cid
        d.mkdir(parents=True)
        refs = []
        for j, v in enumerate(lv):
            cv2.imwrite(str(d / f"ref_{j}.png"), np.full((64, 64, 3), v, np.uint8))
            refs.append({"file": f"ref_{j}.png", "frame": j})
        R.write_meta(d, {"version": R.VERSION, "id": cid, "clip_dir": f"clips/{cid}", "dataset": "generic",
                         "identity": cid, "status": "ok", "frames": 10, "fps": 25, "refs": refs, "bytes": {}})
    R.build_manifest(out)
    return out / "manifest.jsonl"


def test_batches_across_clips_save_and_resume():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        man = _prep(out, {"a": [10, 20, 30], "b": [0, 40], "c": [50, 128, 60]})
        CALLS.clear()
        assert TR.main(["--manifest", str(man), "--batch", "4"], track_fn=fake_track) == 0
        tracked, failed = R.load_tracked_refs(out / "clips" / "a" / R.TRACKED_NAME)
        assert set(tracked) == {"ref_0", "ref_1", "ref_2"} and failed == []
        assert np.allclose(tracked["ref_1"]["shapecode"], 20)
        tracked, failed = R.load_tracked_refs(out / "clips" / "b" / R.TRACKED_NAME)
        assert set(tracked) == {"ref_1"} and failed == ["ref_0"]                 # black image: no head
        tracked, failed = R.load_tracked_refs(out / "clips" / "c" / R.TRACKED_NAME)
        assert set(tracked) == {"ref_0", "ref_1", "ref_2"}                         # batch error -> one by one
        assert CALLS[0] == 4 and 1 in CALLS
        CALLS.clear()
        assert TR.main(["--manifest", str(man)], track_fn=fake_track) == 0      # resume: nothing left
        assert CALLS == []
        rows = R.load_manifest(man)
        assert len(TR.pending_clips(rows)) == 0 and len(TR.pending_clips(rows, force=True)) == 3


def test_hdtf_download_lists_every_interval():
    from train.data import hdtf_download as HD
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "ann"
        d.mkdir()
        (d / "WRA_video_url.txt").write_text("AdamKinzinger2 https://youtu.be/x\nAllenWest https://youtu.be/y\n")
        (d / "WRA_annotion_time.txt").write_text("AdamKinzinger2.mp4 00:40-01:20 02:00-02:40 \nAllenWest.mp4 00:20-04:55\n")
        (d / "WRA_crop_wh.txt").write_text("AdamKinzinger2_0 1 2 3 4\nAdamKinzinger2_1 1 2 3 4\nAllenWest_0 1 2 3 4\n")
        (d / "WRA_resolution.txt").write_text("AdamKinzinger2.mp4 1080\nAllenWest.mp4 720\n")
        out = Path(td) / "raw"
        assert HD.main(["--hdtf-dir", str(d), "--out", str(out), "--subsets", "WRA"]) == 0
        clips = json.loads((out / "hdtf_all.json").read_text())
        assert [c["name"] for c in clips] == ["WRA_AdamKinzinger2_0", "WRA_AdamKinzinger2_1", "WRA_AllenWest_0"]
        sh = (out / "download_all.sh").read_text()
        assert "*00:02:00-00:02:40" in sh and "height<=720" in sh and "height<=1080" not in sh
        assert R.identity_for("WRA_AdamKinzinger2_1.mp4")["identity"] == "AdamKinzinger"


def _run(ns: dict) -> int:
    fails = 0
    for name, fn in list(ns.items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception:
                fails += 1
                traceback.print_exc()
                print(f"FAIL {name}")
    print(f"{'all passed' if not fails else f'{fails} failed'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run(globals()) else 0)
