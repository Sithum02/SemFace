"""train/data/link_hdtf.py: someone else's HDTF clips (<video>_<n>.mp4) get
symlinks named the way prepare.py expects (<subset>_<video>_<n>.mp4), with
the subset read from the HDTF annotation lists, and parse to the right
identities. Skipped where the OS does not allow symlinks (Windows without
developer mode).

    python -m pytest -q tests/test_train_data_link_hdtf.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.data import link_hdtf as L  # noqa: E402
from train.data import records as R  # noqa: E402


def _symlinks_allowed(d: Path) -> bool:
    try:
        (d / "probe_target").write_text("x")
        os.symlink(d / "probe_target", d / "probe_link")
        return True
    except (OSError, NotImplementedError):
        return False


def _annotations(d: Path) -> None:
    d.mkdir()
    rows = {"WRA": {"AdamKinzinger2": 2}, "WDA": {"CarolynMaloney1": 1}, "RD": {"Radio11": 2}}
    for sub, vids in rows.items():
        (d / f"{sub}_video_url.txt").write_text("".join(f"{v} https://youtu.be/{v}\n" for v in vids))
        (d / f"{sub}_annotion_time.txt").write_text(
            "".join(f"{v}.mp4 " + " ".join(f"0{i}:00-0{i}:30" for i in range(n)) + "\n" for v, n in vids.items()))
        (d / f"{sub}_crop_wh.txt").write_text(
            "".join(f"{v}_{i}.mp4 10 100 20 120\n" for v, n in vids.items() for i in range(n)))
    # a WDA video with an interval but no crop box (HDTF has some)
    with open(d / "WDA_annotion_time.txt", "a") as f:
        f.write("JimMcGovern.mp4 00:10-00:50\n")
    with open(d / "WDA_video_url.txt", "a") as f:
        f.write("JimMcGovern https://youtu.be/j\n")


def test_links_are_named_by_subset_and_parse_to_identities():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        if not _symlinks_allowed(td):
            pytest.skip("symlinks are not allowed here")
        ann, src, out = td / "ann", td / "src", td / "out"
        _annotations(ann)
        src.mkdir()
        for name in ("AdamKinzinger2_0.mp4", "AdamKinzinger2_1.mp4", "CarolynMaloney1_0.mp4",
                     "Radio11_1.mp4", "JimMcGovern_0.mp4", "NotInHDTF_0.mp4", "notes.txt"):
            (src / name).write_bytes(b"video")
        subsets = L.subset_of_clips(ann)
        assert subsets["AdamKinzinger2_1"] == "WRA" and subsets["Radio11_0"] == "RD"
        assert subsets["JimMcGovern_0"] == "WDA"                 # no crop box, still known
        stats = L.link_clips(src, out, subsets, echo=lambda s: None)
        names = sorted(p.name for p in out.iterdir())
        assert names == ["RD_Radio11_1.mp4", "WDA_CarolynMaloney1_0.mp4", "WDA_JimMcGovern_0.mp4",
                         "WRA_AdamKinzinger2_0.mp4", "WRA_AdamKinzinger2_1.mp4"]
        assert stats["unknown"] == ["NotInHDTF_0.mp4"]
        assert all((out / n).is_symlink() and (out / n).read_bytes() == b"video" for n in names)
        idents = {n: R.identity_for(n)["identity"] for n in names}
        assert idents["WRA_AdamKinzinger2_0.mp4"] == idents["WRA_AdamKinzinger2_1.mp4"] == "AdamKinzinger"
        assert idents["RD_Radio11_1.mp4"] == "Radio11"
        # re-running keeps the links and changes nothing
        again = L.link_clips(src, out, subsets, echo=lambda s: None)
        assert again["linked"] == 0 and again["existing"] == 5
        # deleting a link never touches the source
        (out / names[0]).unlink()
        assert (src / "Radio11_1.mp4").read_bytes() == b"video"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
