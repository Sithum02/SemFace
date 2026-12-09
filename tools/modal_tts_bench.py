"""TTS candidates on Modal (T4, the same GPU as the Kaggle runs), for the ones Kaggle's two-session limit
would make wait. Outputs go to the Modal volume `semface-audio` under tts_bench/<model>/.

    modal run --detach tools/modal_tts_bench.py::qwen --model qwen3-0.6b
    modal run --detach tools/modal_tts_bench.py::xtts
    modal volume get semface-audio tts_bench/qwen3-0.6b outputs/modal_tts/    # afterwards
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("semface-tts-bench")
vol = modal.Volume.from_name("semface-audio", create_if_missing=True)
base = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "libsndfile1", "git")
qwen_image = (base.pip_install("torch==2.8.0", "torchaudio==2.8.0", "qwen-tts==0.1.1", "transformers==4.57.3",
                               "accelerate", "soundfile", "huggingface_hub", "numpy")
              .add_local_file(ROOT / "train" / "audio" / "tts_bench.py", "/root/tts_bench.py"))
xtts_image = (base.pip_install("coqui-tts", "soundfile", "huggingface_hub")
              .env({"COQUI_TOS_AGREED": "1"})
              .add_local_file(ROOT / "train" / "audio" / "tts_bench.py", "/root/tts_bench.py"))


def _generate(model: str) -> str:
    import argparse
    import sys
    sys.path.insert(0, "/root")
    import tts_bench
    tts_bench.generate(argparse.Namespace(model=model, out="/vol/tts_bench", fleurs="/tmp/fleurs", limit=0))
    vol.commit()
    return (Path("/vol/tts_bench") / model / "timing.json").read_text()


@app.function(gpu="T4", image=qwen_image, volumes={"/vol": vol}, timeout=4 * 3600)
def qwen(model: str = "qwen3-0.6b") -> str:
    return _generate(model)


@app.function(gpu="T4", image=xtts_image, volumes={"/vol": vol}, timeout=4 * 3600)
def xtts(model: str = "xtts-v2") -> str:
    return _generate(model)
