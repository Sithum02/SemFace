"""Cross-lingual speech translation with voice preservation.

Copied from the user's own `semcon_speech` package (D:\\FYP\\SemCon\\Speech\\src\\semcon_speech, branch
`speech-translation`), with imports renamed to `semface.speech`. Changes made for the SemFace relay
server (semface/server/):
  - ASRConfig.device_index and MTConfig.ct2_device_index, so models can sit on different GPUs;
  - TTSConfig.dtype "auto": bfloat16 on GPUs with native bf16 (compute capability >= 8.0), float32
    otherwise (Turing, e.g. Quadro RTX 6000). float16 breaks Qwen3-TTS (it never emits its end code);
  - the TTS fast path captures its CUDA graph on the model's own device (multi-GPU servers);
  - QwenVoiceCloner.export_voice()/use_voice(), so one loaded model can speak in many cloned voices.
"""

__version__ = "0.1.0"
