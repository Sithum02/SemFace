import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from train.refiner.identity import ARCFACE_DST, IdentityLoss, OnnxNet, crop_theta, similarity_transform  # noqa: E402


def _tiny_graph(path, rng):
    """Conv -> BN -> PRelu -> Conv + skip (Add) -> Flatten -> Gemm, ArcFace's op set."""
    w = lambda *s: rng.normal(0, 0.3, s).astype(np.float32)  # noqa: E731
    inits = [numpy_helper.from_array(a, n) for n, a in [
        ("c1.w", w(4, 3, 3, 3)), ("c1.b", w(4)),
        ("bn.s", np.abs(w(4)) + 0.5), ("bn.b", w(4)), ("bn.m", w(4)), ("bn.v", np.abs(w(4)) + 0.5),
        ("pr", w(4, 1, 1)), ("c2.w", w(4, 4, 3, 3)),
        ("fc.w", w(5, 4 * 8 * 8)), ("fc.b", w(5))]]
    nodes = [
        helper.make_node("Conv", ["x", "c1.w", "c1.b"], ["a"], pads=[1, 1, 1, 1], strides=[2, 2]),
        helper.make_node("BatchNormalization", ["a", "bn.s", "bn.b", "bn.m", "bn.v"], ["b"], epsilon=1e-5),
        helper.make_node("PRelu", ["b", "pr"], ["c"]),
        helper.make_node("Conv", ["c", "c2.w"], ["d"], pads=[1, 1, 1, 1]),
        helper.make_node("Add", ["c", "d"], ["e"]),
        helper.make_node("Flatten", ["e"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "fc.w", "fc.b"], ["y"], transB=1),
    ]
    g = helper.make_graph(nodes, "tiny", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 5])], inits)
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), str(path))


def test_onnxnet_matches_the_onnx_reference_runtime(tmp_path):
    from onnx.reference import ReferenceEvaluator
    rng = np.random.default_rng(0)
    _tiny_graph(tmp_path / "tiny.onnx", rng)
    x = rng.normal(0, 1, (1, 3, 16, 16)).astype(np.float32)
    want = ReferenceEvaluator(str(tmp_path / "tiny.onnx")).run(None, {"x": x})[0]
    xt = torch.from_numpy(x).requires_grad_(True)
    got = OnnxNet(tmp_path / "tiny.onnx")(xt)
    assert np.allclose(got.detach().numpy(), want, rtol=1e-4, atol=1e-4)
    got.sum().backward()                                  # gradients reach the input
    assert xt.grad is not None and float(xt.grad.abs().sum()) > 0


def test_crop_matches_cv2_warp():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.uniform(0, 1, (512, 512, 3)).astype(np.float32), (0, 0), 3)
    kps = np.array([[200, 250], [300, 252], [251, 305], [210, 355], [292, 356]], np.float32)
    want = cv2.warpAffine(img, similarity_transform(kps, ARCFACE_DST), (112, 112))
    theta = crop_theta(kps, 512)[None]
    grid = torch.nn.functional.affine_grid(theta, [1, 3, 112, 112], align_corners=False)
    got = torch.nn.functional.grid_sample(torch.from_numpy(img).permute(2, 0, 1)[None], grid,
                                          align_corners=False)[0].permute(1, 2, 0).numpy()
    assert np.abs(got[4:-4, 4:-4] - want[4:-4, 4:-4]).mean() < 2e-3


def test_identity_loss_is_zero_for_identical_images_and_has_gradients(tmp_path):
    rng = np.random.default_rng(2)
    _tiny_graph(tmp_path / "tiny.onnx", rng)
    loss = IdentityLoss(tmp_path / "tiny.onnx", size=512)
    loss.net = OnnxNet(tmp_path / "tiny.onnx")           # tiny net: feed it a 16 px crop
    loss.crop = lambda img: torch.nn.functional.interpolate(img, size=16, mode="bilinear", align_corners=False)
    t = torch.rand(2, 3, 512, 512)
    assert float(loss(t, t)) == pytest.approx(0.0, abs=1e-5)
    p = (t + 0.2 * torch.rand_like(t)).clamp(0, 1).requires_grad_(True)
    val = loss(p, t)
    val.backward()
    assert float(val) > 0 and float(p.grad.abs().sum()) > 0
