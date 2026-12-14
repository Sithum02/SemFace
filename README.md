# SemFace

Video calls at a few kilobits per second, with speech translated live into the listener's language, in the speaker's own voice.

Instead of video, SemFace sends **what the face does**: 52 face-movement values and the head pose, about **5 kbps** at 25–30 fps. One photo, sent once, gives the receiver a 3D Gaussian head, which it animates in real time on a 4 GB laptop GPU. Speech goes through a GPU server that translates it (English, Spanish, French), speaks it in a clone of the speaker's voice, and moves the face's lips to the translated words.

## Run a call

Two Windows laptops on the same Wi-Fi or hotspot. Set up each one once: [setup/README.md](setup/README.md) (a guest laptop: [setup/app.md](setup/app.md)).

```powershell
# Host. Starts the translation server too (about a minute), and prints the guest's command
powershell -ExecutionPolicy Bypass -File tools\call_host.ps1 -Relay -Speaks en -Hear en

# Guest (here: speaks Spanish, and hears Spanish)
powershell -ExecutionPolicy Bypass -File tools\call_guest.ps1 -Server <host ip> -Audio -Speaks es -Hear es
```

- **No translation:** start the host with `-Audio` instead of `-Relay`.
- `-Speaks` is the language you speak and `-Hear` the one you want to hear: `en`, `es`, `fr`, or `original`.
- Wear headphones. Look at the camera with a relaxed face for the first second.
- Each call writes its frame rate, delay and data rate to `outputs\call_stats\`.
- **Your own face:** `.\.venv\Scripts\python.exe -m train.refiner.personalize --reference <photo> --name me`, once (8–30 minutes on a laptop GPU).

Everything else the app does (lobby, layouts, backgrounds, chat, recording): [semface/app/README.md](semface/app/README.md).

## How it works

```
speaker's laptop                      GPU server                         listener's laptop
camera → face tracker → code ──────────── ~5 kbps ───────────────────→ 3D head → refiner → face, 30–60 fps
mic ─────────────────────→ speech → text → translation → cloned voice ──→ voice
                                                       └→ lip movements → mouth
```

| Part | Model | Trained by us? |
|---|---|---|
| Face tracker | MediaPipe | no |
| Face movements → 3D head | linear map to FLAME | **yes**, through the renderer itself, then on real lips |
| Lip correction, on the sender | small network on the tracked lip points | **yes** (off by default since 14 Dec: it closed the mouth too much) |
| 3D head | GAGAvatar | no |
| Refiner (makes the drawn head look real) | 3.1 M-parameter network | **yes**: distilled from GAGAvatar's 48.7 M-parameter one on up to 13,000 faces |
| Speech → text | Whisper large-v3-turbo | no (the streaming around it is ours) |
| Translation | NLLB-1.3B | **fine-tuned**, with a larger model as its teacher |
| Cloned voice | Qwen3-TTS-1.7B | no (made 3× faster by us) |
| Voice → lips | small network on speech features | **yes** |

## Layout

| Path | What |
|---|---|
| `semface/code/` | the face code: channels, packets, entropy coding, face movements → FLAME |
| `semface/tracker/` | camera → face code |
| `semface/render/` | face code → picture (GAGAvatar, our refiner) |
| `semface/speech/` | speech recognition, translation, voice cloning, streaming |
| `semface/server/` | the translation relay, on the GPU server |
| `semface/app/` | the call app |
| `train/` | everything we trained: refiner, map, translation, lips |
| `baselines/`, `bench/` | comparison with H.264, HEVC, AV1 and VVC; speed tests |
| `tools/`, `tests/` | scripts; tests (`python -m pytest -q tests`) |
| `setup/` | how to install each part |

Design: [docs/DESIGN.md](docs/DESIGN.md). The plan and the training jobs: [docs/PLAN.md](docs/PLAN.md). Working notes: [STATUS.md](STATUS.md).
