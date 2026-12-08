#!/usr/bin/env bash
# SemFace on Kaggle: the render environment (GAGAvatar render path, its
# rasterizer, MediaPipe). Run from the unpacked code folder:
#   bash kaggle/setup_env.sh
# Needs: Accelerator "GPU T4 x2" (or one T4), Internet on. About 5-8 min,
# mostly the rasterizer build. No tracker and no pytorch3d: avatars come
# pre-tracked (train.refiner.export_tracked), and semface/render/_p3d_shim.py
# covers the two pytorch3d pieces the render path uses.
set -euo pipefail
trap 'echo "setup_env.sh FAILED at line $LINENO: $BASH_COMMAND" >&2' ERR
cd "$(dirname "$0")/.."
echo "== GPUs";  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -c "import sys, torch; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.version.cuda)"

echo "== packages (exactly one OpenCV: mediapipe brings opencv-contrib-python)"
# Kaggle ships several OpenCV packages that share the cv2/ folder; removing one
# empties it for the others (8 Dec: "cv2 has no attribute __version__"). So remove
# them all, then put back one clean copy.
others=$(python -c "
import importlib.metadata as md
def has(n):
    try:
        md.version(n); return True
    except md.PackageNotFoundError:
        return False
print(' '.join(n for n in ('opencv-python', 'opencv-python-headless', 'opencv-contrib-python-headless') if has(n)))")
broken=$(python -c "import cv2; print('' if hasattr(cv2, '__version__') else 'broken')" 2>/dev/null || echo broken)
if [ -n "$others$broken" ]; then
  echo "cleaning OpenCV: ${others:-} ${broken:-}"
  pip uninstall -y -q opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless >/dev/null 2>&1 || true
  pip install -q --force-reinstall --no-deps opencv-contrib-python
fi
pip install -q "mediapipe==0.10.35" lmdb colored
python -c "import cv2, mediapipe; print('cv2', cv2.__version__, '| mediapipe', mediapipe.__version__)"
# MediaPipe loads libGLESv2.so.2 even on the CPU
python -c "import ctypes; ctypes.CDLL('libGLESv2.so.2')" 2>/dev/null \
  || { apt-get -qq update >/dev/null && apt-get -qq install -y libgles2 libegl1 >/dev/null && echo "installed libgles2"; }

echo "== GAGAvatar, PeizhiYan's mapping, the rasterizer"
# GAGAvatar's submodules point at git@github.com: (SSH), and Kaggle has no GitHub key (8 Dec)
git config --global url."https://github.com/".insteadOf "git@github.com:"
mkdir -p third_party
[ -f third_party/GAGAvatar/gagavatar/libs/GAGAvatar_track/README.md ] || rm -rf third_party/GAGAvatar   # a half clone
[ -d third_party/GAGAvatar ] || git clone -q --depth 1 --recurse-submodules --shallow-submodules \
    https://github.com/xg-chu/GAGAvatar.git third_party/GAGAvatar
[ -d third_party/mediapipe-blendshapes-to-flame ] || git clone -q --depth 1 \
    https://github.com/PeizhiYan/mediapipe-blendshapes-to-flame third_party/mediapipe-blendshapes-to-flame
if ! python -c "import diff_gaussian_rasterization_32d" 2>/dev/null; then
  [ -d third_party/diff-gaussian-rasterization-32d ] || git clone -q --recurse-submodules \
      https://github.com/xg-chu/diff-gaussian-rasterization.git third_party/diff-gaussian-rasterization-32d
  grep -q "<cstdint>" third_party/diff-gaussian-rasterization-32d/cuda_rasterizer/rasterizer_impl.h \
    || sed -i '1i #include <cstdint>' third_party/diff-gaussian-rasterization-32d/cuda_rasterizer/rasterizer_impl.h
  TORCH_CUDA_ARCH_LIST="7.5" pip install -q --no-build-isolation ./third_party/diff-gaussian-rasterization-32d
fi
python -c "import diff_gaussian_rasterization_32d; print('rasterizer ok')"

echo "== GAGAvatar weights (public, Hugging Face)"
python - <<'EOF'
from huggingface_hub import hf_hub_download
for f in ("assets/GAGAvatar.pt", "assets/FLAME_with_eye.pt"):
    print(hf_hub_download("xg-chu/GAGAvatar", f, local_dir="third_party/GAGAvatar"))
EOF

echo "== render check (downloads DINOv2's code through torch.hub once)"
SEMFACE_P3D_SHIM=1 python - <<'EOF'
import glob, torch
from semface.render import get_renderer
r = get_renderer("gagavatar", fp16=True)
r.load()
f = sorted(glob.glob("outputs/refiner/tracked_public/*.pt"))[0]
av = r.build_from_tracked(torch.load(f, map_location="cpu", weights_only=False))
img = r.render_flame(av, {})
print("render ok", img.shape, img.dtype)
EOF
echo "== environment ready"
