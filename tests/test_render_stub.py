"""Stub renderer, synthetic driver and benchmark script (no models needed)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from semface.code.channels import ARKIT_INDEX
from semface.code.semantic_code import FLAG_NO_FACE, SemanticCode
from semface.render import Renderer, get_renderer
from semface.render.stub import StubRenderer
from semface.render.synthetic import SyntheticDriver

REPO = Path(__file__).resolve().parents[1]


def _face(h: int = 360, w: int = 300) -> np.ndarray:
    """A synthetic, non-square 'face' image with some structure."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = (xx * 255 // w).astype(np.uint8)
    img[..., 1] = (yy * 255 // h).astype(np.uint8)
    img[((yy - h / 2) / (h * 0.35)) ** 2 + ((xx - w / 2) / (w * 0.3)) ** 2 < 1] = (220, 180, 150)
    return img


def test_stub_matches_protocol_and_shapes():
    r = StubRenderer(size=256)
    assert isinstance(r, Renderer)
    av = r.build([_face()])
    assert av.reference.shape == (256, 256, 3) and av.size == 256
    out = r.render(av, SyntheticDriver().code(0))
    assert out.shape == (256, 256, 3) and out.dtype == np.uint8


def test_stub_alpha_option():
    r = StubRenderer(size=128, with_alpha=True)
    av = r.build([_face()])
    out = r.render(av, SyntheticDriver().code(3))
    assert out.shape == (128, 128, 4) and (out[..., 3] == 255).all()


def test_stub_pose_and_jaw_change_the_picture():
    r = StubRenderer(size=128, overlay=True)
    av = r.build([_face()])
    blend = np.zeros(52, np.float32)
    a = r.render(av, SemanticCode(0, np.zeros(6), blend)).astype(int)
    b = r.render(av, SemanticCode(40, [25, 0, 10, 0, 0, 0], blend)).astype(int)
    blend2 = blend.copy()
    blend2[ARKIT_INDEX["jawOpen"]] = 1.0
    c = r.render(av, SemanticCode(80, np.zeros(6), blend2)).astype(int)
    assert np.abs(a - b).mean() > 1.0
    assert np.abs(a - c).mean() > 0.1


def test_stub_holds_last_frame_when_no_face():
    r = StubRenderer(size=96, overlay=False)
    av = r.build([_face()])
    good = r.render(av, SemanticCode(0, [10, 0, 0, 0, 0, 0], np.zeros(52)))
    held = r.render(av, SemanticCode(40, np.zeros(6), np.zeros(52), flags=FLAG_NO_FACE))
    assert np.array_equal(good, held)


def test_stub_render_flame():
    r = get_renderer("stub", size=128)
    av = r.build([_face()])
    out = r.render_flame(av, SyntheticDriver().flame(5))
    assert out.shape == (128, 128, 3)


def test_build_needs_frames():
    with pytest.raises(ValueError):
        StubRenderer().build([])


def test_synthetic_driver_timeline():
    d = SyntheticDriver(fps=100.0)
    n = 1000                                            # 10 s
    jaw = np.array([d.code(i).blend[ARKIT_INDEX["jawOpen"]] for i in range(n)])
    spec = np.abs(np.fft.rfft(jaw - jaw.mean()))
    freqs = np.fft.rfftfreq(n, 1 / d.fps)
    assert abs(freqs[spec.argmax()] - 4.0) < 0.2       # talking jaw at 4 Hz
    yaw = np.array([d.code(i).pose[0] for i in range(n)])
    assert 20 < yaw.max() <= 25.01 and -25.01 <= yaw.min() < -20
    blinks = np.array([d.code(i).blend[ARKIT_INDEX["eyeBlinkLeft"]] for i in range(n)])
    assert blinks.max() > 0.8 and (blinks > 0.5).mean() < 0.1
    f = d.flame(10)
    assert f["expression"].shape == (100,) and f["eye_pose"].shape == (6,)
    assert np.all((d.code(7).blend >= 0) & (d.code(7).blend <= 1))


def test_bench_script_runs_with_stub(tmp_path: Path):
    from PIL import Image
    ref = tmp_path / "ref.png"
    Image.fromarray(_face()).save(ref)
    out = tmp_path / "bench.json"
    cmd = [sys.executable, str(REPO / "bench" / "bench_renderer.py"), "--renderer", "stub",
           "--ref", str(ref), "--frames", "12", "--warmup", "2", "--res", "128",
           "--drive", "code", "--out", str(out)]
    subprocess.run(cmd, check=True, cwd=REPO, capture_output=True, timeout=120)
    r = json.loads(out.read_text())
    assert r["renderer"] == "stub" and r["frames"] == 12
    assert r["output_shape"] == [128, 128, 3]
    assert r["render_ms"]["p95"] >= r["render_ms"]["p50"] > 0
    assert r["fps_mean"] > 0
    assert Path(r["outputs"]["frame0_png"]).is_file()
