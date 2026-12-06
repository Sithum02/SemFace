# SemFace

Semantic video conferencing with multilingual, voice-cloned speech.

The sender transmits a few reference frames once. After that it sends a code of about 60 numbers per frame: head pose, gaze, and ARKit-style expression channels, at roughly 1–3 kbps. The receiver redraws the face in real time with a one-shot 3D Gaussian head. A GPU server translates the speech into each listener's language in the speaker's own cloned voice, and sends the mouth motion that matches the translated speech.

- **The full plan: models, process, training jobs (which GPU, VRAM, Kaggle) and progress: [docs/PLAN.md](docs/PLAN.md)**
- Design and interfaces: [docs/DESIGN.md](docs/DESIGN.md)
- Research behind the choices: [docs/research/](docs/research/)
- **Current state and next steps: [STATUS.md](STATUS.md)**. Read this first when continuing work.
- Setup per component: [setup/](setup/)

## Layout

| Path | What |
|---|---|
| `semface/code/` | SemanticCode, channel list, binary packets, rate measurement, ARKit→FLAME mapping |
| `semface/tracker/` | sender-side face tracker (MediaPipe) → SemanticCode |
| `semface/render/` | receiver renderers (GAGAvatar, LAM, stub) behind one `Renderer` interface |
| `semface/speech/` | speech translation: ASR, MT, voice-clone TTS, streaming |
| `semface/server/` | translation relay server (runs on the GPU server) |
| `semface/app/` | conference app: signaling, WebRTC peers, lobby and call UI |
| `bench/` | renderer speed and VRAM benchmarks |
| `baselines/` | H.264/HEVC/AV1/VVC low-delay baselines, metrics, BD-rate |
| `tools/` | command-line helpers |
| `tests/` | tests |
| `third_party/` | cloned external repos (not committed) |
