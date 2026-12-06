"""Speaker similarity with ECAPA-TDNN embeddings (SpeechBrain, trained on VoxCeleb).

The cosine similarity between the embeddings of the input and the synthesized output measures how
much the output sounds like the original speaker, independently of language and words.
"""

import os
from pathlib import Path

import numpy as np
import torch

MODEL = "speechbrain/spkrec-ecapa-voxceleb"
SAMPLE_RATE = 16_000


class SpeakerEncoder:
    def __init__(self, device: str = "cuda"):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        device = device if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            device = "cuda:0"  # SpeechBrain warns on a bare "cuda"
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        self.model = EncoderClassifier.from_hparams(
            source=MODEL,
            savedir=str(hf_home / "speechbrain" / MODEL.split("/")[1]),
            run_opts={"device": device},
            # The default (symlinks) needs Developer Mode or admin rights on Windows.
            local_strategy=LocalStrategy.COPY,
        )

    @torch.no_grad()
    def embed(self, wav: np.ndarray) -> np.ndarray:
        """Embedding of a 16 kHz mono float32 waveform."""
        batch = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0)
        return self.model.encode_batch(batch).squeeze().cpu().numpy()

    def close(self):
        del self.model


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
