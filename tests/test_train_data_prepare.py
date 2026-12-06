"""train/data/prepare.py end to end on synthetic videos with a fake tracker
(CPU, no MediaPipe): every artifact, the 20 % no-face skip, resuming, the
pool, the manifest, --print-done, --status and the dry run.

Run:  python -m tests.test_train_data_prepare
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code.channels import ARKIT_INDEX  # noqa: E402
from semface.code.sequence import load_npz  # noqa: E402
from tests import test_train_data_helpers as H  # noqa: E402
from train.data import prepare as P  # noqa: E402
from train.data import records as R  # noqa: E402
from train.data.video_io import count_frames, probe, read_wav  # noqa: E402

CFG = P.PrepareConfig(size=128, n_refs=2, ref_gap_s=0.4, preset="ultrafast")


def _job(src: Path, out: Path, cid: str = "WDA_TestPerson1_0") -> P.ClipJob:
    return P.ClipJob(cid, str(src), src.name, str(out), R.identity_for(f"{cid}.mp4"))


def test_process_clip_writes_every_artifact():
    with tempfile.TemporaryDirectory() as td:
        src = H.make_video(Path(td) / "raw" / "v.mp4", 60, 30.0, audio=True)      # 2 s at 30 fps
        out = Path(td) / "prep"
        m = P.process_clip(_job(src, out), CFG, H.fake_tracker_factory)
        d = out / "clips" / "WDA_TestPerson1_0"
        assert m["status"] == "ok" and m["frames"] == 50 and m["face_pct"] == 100.0
        assert m["identity"] == "TestPerson" and m["subset"] == "WDA"
        assert R.is_complete(d) and json.loads((d / "meta.json").read_text())["id"] == m["id"]
        a = load_npz(d / "codes.npz")                        # semface/code/sequence.py format
        assert len(a) == 50 and a.fps == 25.0 and a.t_ms[1] == 40
        assert a.extra["landmarks"].shape == (50, 478, 3) and a.extra["landmarks"].dtype == np.float16
        assert a.extra["raw_blend"].shape == (50, 52) and a.extra["crop_box"].shape == (50, 3)
        assert a.extra["neutral"].shape == (52,) and len(m["neutral"]) == 52
        assert np.allclose(a.blend[:, ARKIT_INDEX["jawOpen"]], (np.arange(50) % 10) / 10)
        expect = [int(np.argmin(np.abs(np.arange(60) / 30 - k / 25))) for k in range(50)]
        assert a.extra["src_index"].tolist() == expect
        for name, size in (("crop128.mp4", 128), ("crop256.mp4", 256)):
            info = probe(d / name)
            assert (info.width, info.height, info.fps) == (size, size, 25.0) and count_frames(d / name) == 50
        x, rate = read_wav(d / "audio16k.wav")
        assert rate == 16000 and len(x) == 50 * 640
        assert len(m["refs"]) == 2 and all((d / r["file"]).is_file() for r in m["refs"])
        assert abs(m["refs"][0]["frame"] - m["refs"][1]["frame"]) >= 10
        assert not list(d.glob(".tmp-*"))
        # crop framing: the bright square (40 px face, zoom 2.1) fills ~1/2.1 of the crop
        import av
        with av.open(str(d / "crop128.mp4")) as c:
            f0 = next(c.decode(video=0)).to_ndarray(format="rgb24")
        bright = (f0[..., 0] > 180).mean(axis=0) > 0.3
        assert abs(bright.sum() / 128 - 1 / 2.1) < 0.08


def test_skip_when_face_missing_in_too_many_frames():
    with tempfile.TemporaryDirectory() as td:
        src = H.make_video(Path(td) / "v.mp4", 50, 25.0, audio=False, dark=set(range(10, 25)))   # 30 % dark
        out = Path(td) / "prep"
        m = P.process_clip(_job(src, out), CFG, H.fake_tracker_factory)
        assert m["status"] == "skipped" and "70.0 %" in m["reason"] and m["face_pct"] == 70.0
        d = out / "clips" / "WDA_TestPerson1_0"
        assert R.is_complete(d) and not list(d.glob("*.mp4")) and not (d / "codes.npz").exists()
        src2 = H.make_video(Path(td) / "v2.mp4", 50, 25.0, audio=False, dark=set(range(10, 15)))  # 10 %: kept
        m2 = P.process_clip(_job(src2, out, "WDA_Other_0"), CFG, H.fake_tracker_factory)
        assert m2["status"] == "ok" and m2["has_audio"] is False and "audio" not in m2["files"]
        a = load_npz(out / "clips" / "WDA_Other_0" / "codes.npz")
        assert int((~a.face).sum()) == 5 and np.isnan(a.extra["landmarks"][12].astype(np.float32)).all()
        assert np.isfinite(a.extra["crop_box"]).all()                     # boxes bridged over the gap


def test_failure_is_recorded_not_raised():
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "broken.mp4"
        bad.write_bytes(b"not a video")
        m = P.run_job((_job(bad, Path(td) / "prep", "broken"), CFG, H.fake_tracker_factory))
        assert m["status"] == "failed" and m["reason"]
        assert not R.is_complete(Path(td) / "prep" / "clips" / "broken")         # retried next run


def _main(args: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = P.main(args, tracker_factory=H.fake_tracker_factory)
    for h in list(P.log.handlers):                         # each main() call adds handlers for its --out
        h.close()
        P.log.removeHandler(h)
    return rc, buf.getvalue()


def test_main_resumes_builds_manifest_and_lists_done():
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw"
        H.make_video(raw / "WDA_PersonA1_0.mp4", 40, 25.0)
        H.make_video(raw / "WDA_PersonA2_0.mp4", 30, 30.0)
        H.make_video(raw / "RD_Radio7_0.mp4", 40, 25.0, dark=set(range(0, 20)))       # skipped
        out = Path(td) / "prep"
        common = ["--src", str(raw), "--out", str(out), "--workers", "2", "--size", "64", "--preset", "ultrafast",
                  "--refs", "1"]
        rc, _ = _main(common)
        assert rc == 0
        rows = [json.loads(ln) for ln in (out / "manifest.jsonl").read_text().splitlines()]
        by = {r["id"]: r for r in rows}
        assert set(by) == {"WDA_PersonA1_0", "WDA_PersonA2_0", "RD_Radio7_0"}
        assert by["RD_Radio7_0"]["status"] == "skipped" and by["RD_Radio7_0"]["split"] is None
        assert by["WDA_PersonA1_0"]["split"] == by["WDA_PersonA2_0"]["split"] is not None
        assert by["WDA_PersonA1_0"]["identity_key"] == "hdtf/PersonA"
        stamp = (out / "clips" / "WDA_PersonA1_0" / "meta.json").stat().st_mtime_ns
        rc, _ = _main(common + ["--workers", "1"])                       # resume: nothing to redo
        assert rc == 0 and (out / "clips" / "WDA_PersonA1_0" / "meta.json").stat().st_mtime_ns == stamp
        assert "0 to process" in (out / "prepare.log").read_text()
        rc, txt = _main(["--src", str(raw), "--out", str(out), "--print-done"])
        assert sorted(Path(p).name for p in txt.split()) == sorted(p.name for p in raw.iterdir())
        (out / "clips" / "WDA_PersonA2_0" / "crop64.mp4").unlink()        # damaged: becomes pending
        rc, txt = _main(["--src", str(raw), "--out", str(out), "--status"])
        st = json.loads(txt)
        assert st["ok"] == 1 and st["skipped"] == 1 and st["pending"] == 1
        rc, _ = _main(common + ["--workers", "1"])
        assert R.is_complete(out / "clips" / "WDA_PersonA2_0")


def test_dry_run_estimates_and_cleans_up():
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw"
        H.make_video(raw / "a.mp4", 50, 25.0)
        out = Path(td) / "prep"
        rc, txt = _main(["--src", str(raw), "--out", str(out), "--dry-run", "--hours", "15.8", "--clips", "400",
                         "--sample-seconds", "1", "--size", "64", "--preset", "ultrafast"])
        assert rc == 0 and "GB" in txt
        e = json.loads((out / "dry_run.json").read_text())
        assert e["estimate_hours"] == 15.8 and e["sampled_video_s"] == 1.0
        assert {"codes", "crop64", "crop256", "audio", "refs"} <= set(e["artifacts"])
        assert e["artifacts"]["audio"]["GB_per_hour"] > 0.1                     # 16 kHz s16 = 0.115 GB/h
        assert not (out / "_dryrun").exists() and not (out / "clips").exists()


def test_pick_references_spacing_and_validity():
    score = np.array([5, 1, 2, 0.5, 9, 3, 0.1], np.float64)
    valid = np.array([1, 1, 1, 1, 1, 1, 0], bool)
    assert P.pick_references(score, valid, 3, 2) == [3, 1, 5]
    assert P.pick_references(score, np.zeros(7, bool), 3, 2) == []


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
