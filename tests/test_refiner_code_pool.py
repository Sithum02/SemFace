from pathlib import Path

import numpy as np
import pytest

from train.refiner import code_pool

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "weights" / "arkit_to_flame" / "gagavatar_synth.npz"


@pytest.mark.skipif(not MAP.is_file(), reason="map not on this machine")
def test_code_pool_maps_blendshapes_and_adds_samples(tmp_path):
    rng = np.random.default_rng(0)
    files = []
    for i in range(2):
        f = tmp_path / f"p{i}.npz"
        np.savez(f, blend=rng.random((50, 52), dtype=np.float32) * 0.5,
                 expression=rng.normal(size=(50, 100)).astype(np.float32),
                 jaw_pose=rng.normal(size=(50, 3)).astype(np.float32),
                 eye_pose=rng.normal(size=(50, 6)).astype(np.float32),
                 identity=np.zeros(50, np.int32), refs=np.array(["fomm/s7.jpg"]))
        files.append(str(f))
    old = tmp_path / "old.npz"
    np.savez(old, expression=np.zeros((7, 50), np.float32), jaw_pose=np.zeros((7, 3), np.float32),
             eye_pose=np.zeros((7, 6), np.float32))
    out = tmp_path / "pool.npz"
    assert code_pool.main(["--pairs", str(tmp_path / "p*.npz"), "--map", str(MAP), "--sampled", "1",
                           "--also", str(old), "--out", str(out)]) == 0
    z = np.load(out)
    assert sorted(z.files) == ["expression", "eye_pose", "jaw_pose"]        # FLAME rows only
    assert z["expression"].shape == (2 * 50 + 2 * 50 + 7, 100) and z["jaw_pose"].shape[1] == 3
    from semface.code.arkit_to_flame import ArkitToFlame
    first = ArkitToFlame.load(MAP)(np.load(files[0])["blend"])
    assert np.allclose(z["jaw_pose"][:50], first["jaw_pose"], atol=1e-6)   # the live map's output first
    assert np.allclose(z["expression"][50:100], np.load(files[0])["expression"])
