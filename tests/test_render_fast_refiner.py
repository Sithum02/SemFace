"""CPU tests for the distilled fast refiner (semface/render/fast_refiner.py),
its renderer / bench plumbing and the training helpers (train/refiner).
No GPU, GAGAvatar repo or weights needed."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from semface.render.fast_refiner import (PRESETS, FastRefiner, FastRefinerConfig,  # noqa: E402
                                         count_params, export_onnx, load_student, save_student)

REPO = Path(__file__).resolve().parents[1]


def _randomize(model: torch.nn.Module, std: float = 0.05) -> None:
    for p in model.parameters():
        torch.nn.init.normal_(p, 0, std)


# ── the student ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", sorted(PRESETS))
def test_presets_keep_shape(name: str) -> None:
    cfg = PRESETS[name]
    model = FastRefiner(cfg).eval()
    side = cfg.unshuffle * 2 ** (len(cfg.widths) - 1) * 2          # smallest valid size x2
    x = torch.randn(2, 32, side, side)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 3, side, side)
    assert count_params(model) > 0


def test_untrained_student_outputs_the_splat_rgb() -> None:
    """The zero-initialised head plus the RGB skip make the untrained
    student pass channels 0-2 through exactly: PixelUnshuffle and
    PixelShuffle line up."""
    model = FastRefiner().eval()
    x = torch.randn(1, 32, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert torch.allclose(y, x[:, :3], atol=1e-6)


def test_no_rgb_skip_untrained_outputs_zero() -> None:
    model = FastRefiner(FastRefinerConfig(rgb_skip=False)).eval()
    with torch.no_grad():
        y = model(torch.randn(1, 32, 32, 32))
    assert torch.count_nonzero(y) == 0


def test_backward_reaches_every_parameter() -> None:
    model = FastRefiner(PRESETS["tiny"])
    _randomize(model)
    model(torch.randn(1, 32, 32, 32)).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("kwargs", [
    {"enc_blocks": (1, 1)},                       # wrong length
    {"dec_blocks": (1,)},
    {"upsample": "nearest"},
    {"in_ch": 2},                                 # rgb_skip needs 3 RGB channels
])
def test_config_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        FastRefinerConfig(**kwargs)


def test_config_dict_round_trip() -> None:
    cfg = PRESETS["wide"]
    d = cfg.to_dict()
    assert isinstance(d["widths"], list)
    assert FastRefinerConfig(**d) == cfg


def test_save_load_round_trip(tmp_path: Path) -> None:
    model = FastRefiner(PRESETS["tiny"]).eval()
    _randomize(model)
    path = save_student(tmp_path / "s.pt", model, {"note": "test"})
    loaded = load_student(path)
    x = torch.randn(1, 32, 32, 32)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x))
    assert not any(p.requires_grad for p in loaded.parameters())
    assert torch.load(path, weights_only=False)["meta"] == {"note": "test"}


def test_load_training_checkpoint_prefers_ema(tmp_path: Path) -> None:
    raw, ema = FastRefiner(PRESETS["tiny"]), FastRefiner(PRESETS["tiny"])
    _randomize(raw)
    _randomize(ema)
    torch.save({"config": raw.config.to_dict(), "model": raw.state_dict(), "ema": ema.state_dict()},
               tmp_path / "ckpt.pt")
    got = load_student(tmp_path / "ckpt.pt")
    assert torch.equal(got.head.weight, ema.head.weight)
    torch.save({"config": raw.config.to_dict(), "model": raw.state_dict(), "ema": None}, tmp_path / "noema.pt")
    assert torch.equal(load_student(tmp_path / "noema.pt").head.weight, raw.head.weight)


def test_onnx_export_matches_torch(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx.reference import ReferenceEvaluator
    cfg = FastRefinerConfig(widths=(8, 16), enc_blocks=(1, 1), dec_blocks=(1,))
    model = FastRefiner(cfg).eval()
    _randomize(model)
    path = export_onnx(model, tmp_path / "s.onnx", size=32, opset=17, dynamic=True)
    proto = onnx.load(str(path))
    onnx.checker.check_model(proto)
    assert proto.opset_import[0].version >= 17
    x = torch.randn(1, 32, 16, 16)                # dynamic axes: a different size than exported
    want = model(x).detach().numpy()
    got = ReferenceEvaluator(proto).run(None, {"features": x.numpy()})[0]
    assert got.shape == want.shape
    assert np.abs(got - want).max() < 1e-4


# ── renderer and bench plumbing ──────────────────────────────────────────────

def test_gagavatar_config_default_keeps_teacher() -> None:
    from semface.render.gagavatar import GAGAvatarConfig, GAGAvatarRenderer
    assert GAGAvatarConfig().refiner_ckpt is None
    r = GAGAvatarRenderer(refiner_ckpt=Path("x.pt"), refiner_cuda_graph=True)
    assert r.cfg.refiner_ckpt == Path("x.pt") and r.cfg.refiner_cuda_graph
    assert r.student is None                          # loaded lazily in load()


def test_refine_routes_to_student_in_fp16() -> None:
    """refine() uses the student, fed fp16, when one is loaded; the teacher otherwise."""
    from semface.render.gagavatar import GAGAvatarRenderer
    r = GAGAvatarRenderer()
    r._loaded, r.torch = True, torch                  # skip the real load()
    seen = {}

    def student(x):
        seen["dtype"] = x.dtype
        return x[:, :3]

    class Teacher(torch.nn.Module):
        def forward(self, x):
            seen["teacher"] = True
            return x[:, :3] * 0

    r.model = type("M", (), {"upsampler": Teacher()})()
    raw = torch.rand(1, 32, 8, 8)
    r.student = student
    out = r.refine(raw)
    assert seen["dtype"] == torch.float16 and out.shape == (1, 3, 8, 8)
    r.student = None
    r.refine(raw)
    assert seen.get("teacher")


def test_track_cache_key_matches_contiguous_copy() -> None:
    from semface.render.gagavatar import track_cache_key
    img = np.random.default_rng(0).integers(0, 255, (8, 8, 3), np.uint8)
    assert track_cache_key(img) == track_cache_key(np.asfortranarray(img))
    assert track_cache_key(img) != track_cache_key(img[:, ::-1])


def _load_script(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_bench_renderer_passes_refiner_ckpt() -> None:
    bench = _load_script("bench/bench_renderer.py", "_bench_renderer_t2")
    args = bench.parse_args(["--renderer", "gagavatar", "--ref", "x.jpg", "--fp16",
                             "--refiner-ckpt", "weights/refiner/student_random.pt", "--refiner-cuda-graph"])
    r = bench.make_renderer(args)
    assert r.cfg.refiner_ckpt == Path("weights/refiner/student_random.pt")
    assert r.cfg.refiner_cuda_graph and r.cfg.fp16
    r0 = bench.make_renderer(bench.parse_args(["--renderer", "gagavatar", "--ref", "x.jpg"]))
    assert r0.cfg.refiner_ckpt is None
    with pytest.raises(SystemExit):
        bench.make_renderer(bench.parse_args(["--renderer", "stub", "--ref", "x.jpg", "--refiner-ckpt", "a.pt"]))


def test_candidate_bench_finds_teacher_class() -> None:
    bench = _load_script("bench/bench_refiner_candidates.py", "_bench_cands_t2")
    args = bench.parse_args(["--candidates", "tiny,base", "--out", "x.json"])
    assert args.iters == 100 and not args.with_teacher
    cls = bench.load_styleunet_class(Path(args.gag_repo))
    if cls is None:
        pytest.skip("third_party/GAGAvatar not present")
    assert cls.__name__ == "StyleUNet"


# ── training helpers ──────────────────────────────────────────────────────────

def test_train_args_and_model_config() -> None:
    from train.refiner.train import lr_lambda, model_config, parse_args
    a = parse_args(["--preset", "tiny", "--widths", "16,32,64,64", "--steps", "100"])
    cfg = model_config(a)
    assert cfg.widths == (16, 32, 64, 64) and cfg.enc_blocks == PRESETS["tiny"].enc_blocks
    assert a.resume is None and parse_args(["--resume"]).resume == "auto"
    lrs = [lr_lambda(s, 100, 10, 0.02) for s in range(100)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert max(lrs) <= 1.0 and lrs[-1] == pytest.approx(0.02, abs=1e-3)
    assert all(b <= a + 1e-9 for a, b in zip(lrs[10:], lrs[11:]))     # cosine only goes down


def test_ema_update_moves_towards_model() -> None:
    from train.refiner.train import ema_update
    m, e = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    before = (e.weight - m.weight).abs().sum()
    ema_update(e, m, 0.999, step=0)                   # ramped decay: 1/10 at step 0
    assert (e.weight - m.weight).abs().sum() < before


def test_losses() -> None:
    from train.refiner.losses import DistillLoss, psnr, sobel, ssim
    x = torch.rand(2, 3, 32, 32)
    assert float(ssim(x, x)) == pytest.approx(1.0, abs=1e-5)
    assert float(ssim(x, torch.rand_like(x))) < 0.5
    assert sobel(x).shape == (2, 6, 32, 32)
    assert float(psnr(x, x + 0.1)) == pytest.approx(20.0, abs=0.01)
    crit = DistillLoss(perceptual="none")
    total, terms = crit(x, x)
    assert float(total) == pytest.approx(0.0, abs=1e-5) and set(terms) == {"l1", "ssim", "grad"}
    total2, _ = crit(x * 0, x)
    assert float(total2) > 0.1
    with pytest.raises(ValueError):
        DistillLoss(perceptual="vgg-face")


def _pairs(tmp_path: Path, n: int = 50) -> Path:
    rng = np.random.default_rng(0)
    p = tmp_path / "pairs.npz"
    np.savez(p, expression=rng.normal(0, 1, (n, 100)).astype(np.float32),
             jaw_pose=np.abs(rng.normal(0, 0.1, (n, 3))).astype(np.float32),
             eye_pose=rng.normal(0, 0.1, (n, 6)).astype(np.float32))
    return p


def test_flame_sampler_split_and_ranges(tmp_path: Path) -> None:
    from semface.render.base import axis_angle_to_matrix, matrix_to_euler_deg
    from train.refiner.data import FlameSampler
    s = FlameSampler(_pairs(tmp_path), holdout=0.2, max_yaw=30, max_pitch=15, max_roll=8)
    assert set(s.split["train"]).isdisjoint(s.split["val"])
    assert len(s.split["train"]) + len(s.split["val"]) == len(s) == 50
    rng = np.random.default_rng(1)
    for _ in range(50):
        p = s.sample(rng, "val")
        assert p["expression"].shape == (100,) and p["jaw_pose"].shape == (3,) and p["eye_pose"].shape == (6,)
        yaw, pitch, roll = matrix_to_euler_deg(axis_angle_to_matrix(p["global_pose"]))
        assert abs(yaw) <= 30.01 and abs(pitch) <= 15.01 and abs(roll) <= 8.01
        assert -0.05 <= p["jaw_pose"][0] <= 0.5
    with pytest.raises(FileNotFoundError):
        FlameSampler(tmp_path / "missing.npz")


def test_flame_sampler_extra_rows_and_public_refs(tmp_path: Path) -> None:
    from train.refiner.data import FlameSampler
    from train.refiner.train import public_refs
    extra = {"expression": np.ones((10, 100), np.float32), "jaw_pose": np.zeros((10, 3), np.float32),
             "eye_pose": np.zeros((10, 6), np.float32)}
    s = FlameSampler(_pairs(tmp_path), extra=extra)
    assert len(s) == 60 and s.exp.shape == (60, 100)
    names = public_refs(["D:/FYP/FOMM/img/s7.jpg", "D:/FYP/New folder/06.12.2026/me/clip.mp4#13"])
    assert names == ["s7.jpg", "user clip (local only)"]


def test_expand_refs(tmp_path: Path) -> None:
    from PIL import Image
    from train.refiner.data import _split_frame_spec, expand_refs
    d = tmp_path / "frames" / "sub"
    d.mkdir(parents=True)
    for i in range(5):
        Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(d / f"f{i}.png")
    (d / "notes.txt").write_text("x")
    one = tmp_path / "one.jpg"
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(one)
    refs = expand_refs([str(one), str(tmp_path / "missing.jpg")], str(tmp_path / "frames"), max_refs=3)
    assert refs[0] == str(one) and len(refs) == 4 and all(r.endswith((".jpg", ".png")) for r in refs)
    assert len(expand_refs([], str(tmp_path / "frames"))) == 5
    assert _split_frame_spec("D:/a b/clip.mp4#13") == ("D:/a b/clip.mp4", 13)
    assert _split_frame_spec("img#x.jpg") == ("img#x.jpg", None)


def test_replay_buffer_ring() -> None:
    from train.refiner.data import ReplayBuffer

    class Source:
        renderer = type("R", (), {"device": torch.device("cpu")})()
        made = 0

        def batch(self, n, rng, split="train", avatar_index=None):
            vals = torch.arange(self.made, self.made + n, dtype=torch.float16)
            self.made += n
            return vals.view(n, 1, 1, 1).expand(n, 32, 4, 4).clone(), vals.view(n, 1, 1, 1).expand(n, 3, 4, 4).clone()

    src = Source()
    buf = ReplayBuffer(src, size=6, fresh=1, device="cpu")
    rng = np.random.default_rng(0)
    for _ in range(10):
        x, y = buf.next(4, rng)
        assert x.shape == (4, 32, 4, 4) and y.shape == (4, 3, 4, 4)
        assert torch.equal(x[:, 0, 0, 0], y[:, 0, 0, 0])          # pairs stay aligned
    assert buf.filled == 6 and src.made == 4 + 10                   # one fill batch, then 1 fresh per step
    assert float(x.max()) >= src.made - 6                           # only the newest 6 are kept
    fresh = ReplayBuffer(src, size=0, fresh=1, device="cpu")
    x, _ = fresh.next(2, rng)
    assert x.shape[0] == 2
