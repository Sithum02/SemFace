"""Small runtime patches for third-party code that breaks on Windows."""
from __future__ import annotations

_patched = False


def patch_onnx2torch() -> None:
    """onnx2torch runs shape inference through a NamedTemporaryFile and then
    re-opens it by name, which Windows forbids while the file is open
    (PermissionError). Do the inference in memory instead; models over 2 GB
    still go through a temporary *directory*, which is safe on Windows."""
    global _patched
    if _patched:
        return
    try:
        import onnx2torch.converter as conv
        import onnx2torch.utils.safe_shape_inference as ssi
    except ImportError:
        return
    import tempfile
    from pathlib import Path

    import onnx
    from onnx.shape_inference import infer_shapes

    original = ssi.safe_shape_inference

    def safe_shape_inference(onnx_model_or_path, **kwargs):
        if isinstance(onnx_model_or_path, (str, Path)):
            model = onnx.load(str(onnx_model_or_path))
            if not ssi._is_big_model(model):
                return infer_shapes(model, **kwargs)
            with tempfile.TemporaryDirectory() as tmp_dir:
                out = Path(tmp_dir) / "model.onnx"
                return ssi._shape_inference_by_model_path(onnx_model_or_path, output_path=out, **kwargs)
        return original(onnx_model_or_path, **kwargs)

    ssi.safe_shape_inference = safe_shape_inference
    conv.safe_shape_inference = safe_shape_inference      # converter imported the name directly
    _patched = True


_fa_patched = False


def patch_face_alignment() -> None:
    """face_alignment >= 1.5 wraps its network in torch.compile by default,
    which needs Triton (not installed on Windows). Turn compile off when
    Triton is missing; eager mode is only a one-off cost per reference."""
    global _fa_patched
    if _fa_patched:
        return
    import importlib.util
    if importlib.util.find_spec("triton") is not None:
        return
    try:
        import face_alignment
    except ImportError:
        return
    import inspect
    init = face_alignment.FaceAlignment.__init__
    if "compile" not in inspect.signature(init).parameters:
        return

    def __init__(self, *args, **kwargs):
        kwargs["compile"] = False
        init(self, *args, **kwargs)

    face_alignment.FaceAlignment.__init__ = __init__
    _fa_patched = True


def apply_all() -> None:
    patch_onnx2torch()
    patch_face_alignment()
