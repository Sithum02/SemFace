"""train/data/records.py: identities (HDTF rules, same as get_hdtf.py),
identity-level splits, meta.json completeness, the manifest, and the
tracked-reference file. Numpy only.

Run:  python -m tests.test_train_data_records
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


def test_hdtf_names():
    assert R.parse_hdtf("WDA_CarolynMaloney2_0")["identity"] == "CarolynMaloney"
    assert R.parse_hdtf("WRA_AdamKinzinger0_3") == {"dataset": "hdtf", "subset": "WRA", "video": "AdamKinzinger0",
                                                    "clip_index": 3, "identity": "AdamKinzinger"}
    assert R.parse_hdtf("RD_Radio11_1")["identity"] == "Radio11"          # RD: one identity per video
    assert R.parse_hdtf("WDA_BrendaLawrence_0")["identity"] == "BrendaLawrence"
    assert R.parse_hdtf("d11") is None and R.parse_hdtf("XX_Name_0") is None


def test_identity_modes():
    assert R.identity_for("WDA_NancyPelosi3_1.mp4")["identity"] == "NancyPelosi"
    assert R.identity_for("id00012/abc/00001.mp4") == {"dataset": "generic", "identity": "id00012"}
    assert R.identity_for("clip7.mp4") == {"dataset": "generic", "identity": "clip7"}
    assert R.identity_for("M003/front/001.mp4", "stem")["identity"] == "001"
    for bad, mode in (("clip7.mp4", "hdtf"), ("clip7.mp4", "dir")):
        try:
            R.identity_for(bad, mode)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_identity_rule_matches_get_hdtf():
    """Our parser on get_hdtf's file names gives get_hdtf's own identities."""
    from baselines.datasets.get_hdtf import load_subset
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        files = {
            "WDA": (["CarolynMaloney2 https://youtu.be/a", "CarolynMaloney1 https://youtu.be/b",
                     "BrendaLawrence https://youtu.be/c"],
                    ["CarolynMaloney2.mp4 00:05-02:55", "CarolynMaloney1.mp4 00:05-01:55 02:00-02:40",
                     "BrendaLawrence.mp4 00:20-04:55"]),
            "RD": (["Radio11 https://youtu.be/d"], ["Radio11.mp4 00:30-01:00 01:30-02:30"]),
        }
        for sub, (urls, times) in files.items():
            (d / f"{sub}_video_url.txt").write_text("\n".join(urls))
            (d / f"{sub}_annotion_time.txt").write_text("\n".join(times))
            crops = [f"{ln.split()[0][:-4]}_{i} 10 300 20 300" for ln in times for i in range(len(ln.split()) - 1)]
            (d / f"{sub}_crop_wh.txt").write_text("\n".join(crops))
        clips = load_subset(d, "WDA") + load_subset(d, "RD")
        assert len(clips) == 6
        for c in clips:
            mine = R.identity_for(f"{c['subset']}_{c['clip']}.mp4")
            assert mine["identity"] == c["identity"], (c, mine)


def test_splits_by_identity_deterministic_and_stable():
    keys = [f"hdtf/person{i}" for i in range(2000)]
    s1 = R.assign_splits(keys, seed=7)
    s2 = R.assign_splits(list(reversed(keys)), seed=7)
    assert s1 == s2
    frac = {s: sum(v == s for v in s1.values()) / len(keys) for s in R.SPLITS}
    assert abs(frac["train"] - 0.9) < 0.03 and abs(frac["val"] - 0.05) < 0.02
    more = R.assign_splits(keys + ["hdtf/newcomer"], seed=7)                 # adding ids moves nobody
    assert all(more[k] == s1[k] for k in keys)
    assert R.assign_splits(keys, seed=8) != s1
    forced = R.assign_splits(keys, seed=7, force_test=["person3", "hdtf/person4"])
    assert forced["hdtf/person3"] == forced["hdtf/person4"] == "test"


def test_read_force_test_from_get_hdtf_selection():
    with tempfile.TemporaryDirectory() as td:
        sel = Path(td) / "selection.json"
        sel.write_text(json.dumps([{"identity": "AdamKinzinger", "clip": "AdamKinzinger0_0"},
                                   {"identity": "Radio11"}]))
        assert R.read_force_test(sel) == ["hdtf/AdamKinzinger", "hdtf/Radio11"]
        txt = Path(td) / "ids.txt"
        txt.write_text("# test ids\ngeneric/d11\n\nRadio2\n")
        assert R.read_force_test(txt) == ["generic/d11", "Radio2"]


def _fake_clip(out: Path, cid: str, identity: str, status: str = "ok", frames: int = 250) -> Path:
    d = out / "clips" / cid
    d.mkdir(parents=True)
    (d / "codes.npz").write_bytes(b"x" * 10)
    meta = {"version": R.VERSION, "id": cid, "clip_dir": f"clips/{cid}", "dataset": "hdtf", "identity": identity,
            "status": status, "frames": frames, "fps": 25, "bytes": {"codes.npz": 10} if status == "ok" else {}}
    R.write_meta(d, meta)
    return d


def test_completeness_and_manifest():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        d1 = _fake_clip(out, "WDA_A1_0", "A")
        _fake_clip(out, "WDA_A2_0", "A")
        _fake_clip(out, "RD_Radio1_0", "Radio1", status="skipped")
        d4 = _fake_clip(out, "WRA_B_0", "B", status="failed")
        assert R.is_complete(d1) and R.is_complete(out / "clips" / "RD_Radio1_0") and not R.is_complete(d4)
        assert not R.is_complete(out / "clips" / "RD_Radio1_0", accept=("ok",))
        (d1 / ".tmp-crop512.mp4").write_bytes(b"partial")
        assert R.clean_partial(d1) == 1
        rows = R.build_manifest(out, seed=1, force_test=["hdtf/A"])
        by = {r["id"]: r for r in rows}
        assert by["WDA_A1_0"]["split"] == by["WDA_A2_0"]["split"] == "test"      # same person, same split
        assert by["RD_Radio1_0"]["split"] is None and by["WRA_B_0"]["split"] is None
        st = json.loads((out / "splits.json").read_text())
        assert st["status"] == {"ok": 2, "skipped": 1, "failed": 1}
        assert st["counts"]["test"]["clips"] == 2 and st["counts"]["test"]["identities"] == 1
        ok = R.load_manifest(out / "manifest.jsonl")
        assert [r["id"] for r in ok] == ["WDA_A1_0", "WDA_A2_0"] and Path(ok[0]["dir"]).is_dir()
        assert len(R.load_manifest(out / "manifest.jsonl", status=None)) == 4
        rows = R.build_manifest(out, identity_map={"WDA_A2_0": "C"})                # merge/split by hand
        assert {r["id"]: r["identity"] for r in rows}["WDA_A2_0"] == "C"
        (d1 / "codes.npz").write_bytes(b"x" * 11)                                    # size changed: not complete
        assert not R.is_complete(d1)


def test_tracked_refs_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        t = {"ref_0": {"image": np.zeros((3, 512, 512), np.uint8), "shapecode": np.ones(300, np.float32),
                       "transform_matrix": np.eye(3, 4, dtype=np.float32)}}
        p = R.save_tracked_refs(Path(td) / R.TRACKED_NAME, t, failed=["ref_1"])
        back, failed = R.load_tracked_refs(p)
        assert failed == ["ref_1"] and set(back) == {"ref_0"}
        assert back["ref_0"]["image"].dtype == np.uint8 and back["ref_0"]["shapecode"].shape == (300,)
        assert np.array_equal(back["ref_0"]["transform_matrix"], np.eye(3, 4))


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
