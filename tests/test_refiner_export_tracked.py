"""train/refiner/export_tracked.py: the tracked-avatar folders the refiner
trains on away from the laptop. Public mode must never write the user's own
clip, anything of unknown origin, or a local path; HDTF mode must respect the
identity splits. CPU only (numpy + torch).

    python -m pytest -q tests/test_refiner_export_tracked.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from train.data import records as R  # noqa: E402
from train.refiner import export_tracked as E  # noqa: E402


def _tracked(level: int = 0, float_image: bool = False) -> dict:
    img = np.full((3, 512, 512), level, np.uint8)
    return {"image": img.astype(np.float32) / 255.0 if float_image else img,
            "shapecode": np.full(300, level, np.float32), "transform_matrix": np.eye(3, 4, dtype=np.float32),
            "expcode": np.zeros(50, np.float32)}


def test_public_names():
    assert E.public_name("D:/FYP/x/vendor/LivePortrait/assets/examples/driving/d3.mp4#0") == "liveportrait/driving/d3.mp4#0"
    assert E.public_name(r"D:\FYP\LivePortrait-encodec\assets\examples\source\s5.jpg") == "liveportrait/source/s5.jpg"
    assert E.public_name("D:/FYP/FOMM/img/s7.jpg") == "fomm/s7.jpg"
    assert E.public_name(r"D:\FYP\New folder\outputs\refiner\extra_refs\d11_f10.png") == "extra_refs/d11_f10.png"
    assert E.public_name(r"D:\FYP\New folder\06.12.2026\me\WIN_20261206_18_17_50_Pro.mp4#13") is None
    assert E.public_name("D:/FYP/other_project/data/frames/frame_00001.png") is None      # unknown origin
    # a private marker wins even inside a public-looking path
    assert E.public_name("D:/FYP/LivePortrait/assets/examples/06.12.2026/a.jpg") is None


def test_public_export_keeps_only_public_faces_and_splits_off_holdouts():
    specs = {
        "aaa": r"D:\FYP\New folder\06.12.2026\me\WIN_20261206_18_17_50_Pro.mp4#13",
        "bbb": "D:/FYP/someone/vendor/LivePortrait/assets/examples/driving/d3.mp4#0",
        "ccc": "D:/FYP/FOMM/img/s42.jpg",
        "ddd": "D:/FYP/LivePortrait-encodec/assets/examples/source/s5.jpg",       # a hold-out
        "eee": "D:/FYP/elsewhere/frame_00001.png",
    }
    with tempfile.TemporaryDirectory() as td:
        src, out, hold = Path(td) / "src", Path(td) / "out", Path(td) / "hold"
        src.mkdir()
        for name, spec in specs.items():
            t = _tracked(7, float_image=(name == "ccc"))
            t["spec"] = spec
            torch.save(t, src / f"{name}.pt")
        stats = E.export_public(src, out, hold, echo=lambda s: None)
        assert sorted(p.name for p in out.glob("*.pt")) == ["bbb.pt", "ccc.pt"]
        assert sorted(p.name for p in hold.glob("*.pt")) == ["ddd.pt"]
        assert stats["skipped"] == 2
        for f in [*out.glob("*.pt"), *hold.glob("*.pt")]:
            d = torch.load(f, weights_only=False)
            assert set(d) == {"image", "shapecode", "transform_matrix", "spec"}
            assert d["image"].dtype == np.uint8 and int(d["image"].max()) == 7
            assert ":" not in d["spec"] and "FYP" not in d["spec"] and "someone" not in d["spec"]
        assert torch.load(out / "bbb.pt", weights_only=False)["spec"] == "liveportrait/driving/d3.mp4#0"
        # without --holdout-out the hold-outs are simply not written
        out2 = Path(td) / "out2"
        E.export_public(src, out2, None, echo=lambda s: None)
        assert sorted(p.name for p in out2.glob("*.pt")) == ["bbb.pt", "ccc.pt"]


def _prep(root: Path, clips: dict[str, tuple[str, int]]) -> Path:
    """clips: id -> (identity, number of tracked refs; 0 = not tracked yet)."""
    for cid, (ident, n) in clips.items():
        d = root / "clips" / cid
        d.mkdir(parents=True)
        R.write_meta(d, {"version": R.VERSION, "id": cid, "clip_dir": f"clips/{cid}", "dataset": "hdtf",
                         "identity": ident, "status": "ok", "frames": 10, "fps": 25, "refs": [], "bytes": {}})
        if n:
            R.save_tracked_refs(d / R.TRACKED_NAME, {f"ref_{j}": _tracked(j + 1) for j in range(n)})
    rows = R.build_manifest(root)
    return root / "manifest.jsonl", {r["identity_key"]: r["split"] for r in rows}


def test_hdtf_export_spreads_over_clips_and_respects_splits():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        clips = {}
        for i in range(40):                                   # 40 people, so every split gets someone
            clips[f"WDA_P{i}_000"] = (f"P{i}", 3)
            clips[f"WDA_P{i}_001"] = (f"P{i}", 2)
        clips["WDA_Q_000"] = ("Q", 0)                         # not tracked yet
        man, split_of = _prep(root, clips)
        train_ids = {k for k, s in split_of.items() if s == "train" and k != "hdtf/Q"}
        out = root / "out"
        stats = E.export_hdtf(man, "train", out, per_identity=2, echo=lambda s: None)
        files = sorted(out.glob("*.pt"))
        assert stats["identities"] == len(train_ids) and len(files) == 2 * len(train_ids)
        seen = set()
        for f in files:
            d = torch.load(f, weights_only=False)
            assert d["identity"] in train_ids and d["spec"].startswith("hdtf/")
            assert d["image"].shape == (3, 512, 512) and d["image"].dtype == np.uint8
            seen.add(d["spec"].split("/")[1])
        # two references per person come from two different clips (each clip's ref_0)
        some = sorted(train_ids)[0].split("/")[1]
        assert {f"WDA_{some}_000", f"WDA_{some}_001"} <= seen
        assert all(f.name.endswith("__ref_0.pt") for f in files)
        # a capped, seeded subset
        out3 = root / "out3"
        s3 = E.export_hdtf(man, "train", out3, per_identity=1, max_identities=5, echo=lambda s: None)
        assert s3["identities"] == 5 and len(list(out3.glob("*.pt"))) == 5


def test_trainer_takes_a_tracked_holdout_folder():
    from train.refiner import data as D
    from train.refiner import train as T
    args = T.parse_args(["--refs", "--refs-from-tracked", "a", "--holdout-from-tracked", "b"])
    assert args.refs == [] and args.holdout_from_tracked == "b"
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "x.pt"
        torch.save({}, f)
        assert D.reference_exists(D.TRACKED_PREFIX + str(f))
        assert not D.reference_exists(D.TRACKED_PREFIX + str(Path(td) / "missing.pt"))
        assert D.expand_refs([], None, 0, 0, td) == [D.TRACKED_PREFIX + str(f)]
    assert T.public_refs(["hdtf/WDA_A_000/ref_0", "liveportrait/source/s5.jpg", "D:/x/FOMM/img/s7.jpg",
                          r"D:\FYP\New folder\06.12.2026\me\a.mp4#13"]) == [
        "hdtf/WDA_A_000/ref_0", "liveportrait/source/s5.jpg", "s7.jpg", "user clip (local only)"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
