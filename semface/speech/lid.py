"""Which language was spoken, by MMS-LID (facebook/mms-lid-126: 126 languages, Sinhala and Tamil among them).

Whisper's own guess (WhisperASR.language_probabilities) hardly knows Sinhala: on 240 Sinhala clips of 1-4 s
(OpenSLR 52) it guessed English, Tamil, Indonesian or Hindi and never Sinhala, so 36 % of the clips it wrote words for
passed the relay's language check; MMS named Sinhala on 179 and was sure of another language on all but a few. It is
weaker on very short phrases ("Hello." in a cloned voice: Faroese, 0.35), so the relay uses it only to veto clauses it
is sure are in another language (ServerConfig.asr_lid_sure). Results: paper/results/07_speech.md 7.18.
"""
from __future__ import annotations

import numpy as np

# ISO 639-3 (the model's labels) -> the ISO 639-1 codes used everywhere else, for the languages the relay meets
ISO1 = {"eng": "en", "spa": "es", "fra": "fr", "sin": "si", "tam": "ta", "hin": "hi", "deu": "de", "ita": "it",
        "por": "pt", "cmn": "zh", "jpn": "ja", "kor": "ko", "ara": "ar", "rus": "ru", "urd": "ur", "ben": "bn"}
SAMPLE_RATE = 16_000


class MmsLanguageId:
    """`probabilities(audio16)` -> {language: probability} over the model's 126 languages."""

    def __init__(self, model: str = "facebook/mms-lid-126", device: str = "cuda:0", max_s: float = 10.0):
        import torch
        from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification

        self._torch = torch
        self.device = device
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.max_samples = int(max_s * SAMPLE_RATE)
        self.features = AutoFeatureExtractor.from_pretrained(model)
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(model, torch_dtype=self.dtype)
        self.model = self.model.to(device).eval()
        names = {int(k): v for k, v in self.model.config.id2label.items()}
        self.labels = [ISO1.get(names[i], names[i]) for i in range(len(names))]

    def probabilities(self, audio16: np.ndarray) -> dict[str, float]:
        x = np.asarray(audio16, np.float32)[-self.max_samples:]
        if len(x) < SAMPLE_RATE // 4:
            return {}
        torch = self._torch
        with torch.inference_mode():
            inputs = self.features(x, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            logits = self.model(inputs.input_values.to(self.device, self.dtype)).logits
            p = logits.float().softmax(-1)[0].cpu().numpy()
        return dict(zip(self.labels, p.tolist()))
