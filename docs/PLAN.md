# SemFace: the full plan

What we build, which models do what, where every training job runs, and what is done. Written 6 Dec 2026; update the progress section as work lands. `STATUS.md` keeps the session-by-session detail, and `docs/DESIGN.md` the interfaces.

**Goal:** the best pipeline in the team, judged equally on visual quality, bandwidth, fps and a live demo.

---

## 1. The process, end to end

```
SENDER laptop                         GPU SERVER (aberdeen)                    RECEIVER laptop
─────────────                         ─────────────────────                    ───────────────
A. enrolment (once, ~1 s of frames)
   camera → neutral, smile, turns ──────── reference JPEGs (~20–30 KB) ─────→  GAGAvatar build:
   MediaPipe on the neutral frame                                              crop + matte + FLAME fit
   → neutral calibration (52 B) ──────────────────────────────────────────→   → 3D Gaussian head (~180k)
B. every frame (25–30 fps)
   camera → MediaPipe (7 ms CPU)
   → 52 blendshapes + head pose
   → minus neutral → quantise → packet ─── ~1.6–3 kbps ───────────────────→  decode → ARKit→FLAME map
                                                                              → FLAME mesh → splat
                                                                              → refiner → 512² face
C. speech (continuous)
   mic → Opus 24 kHz ────────────────→  ASR → MT → voice-clone TTS
                                        → audio→mouth (22 mouth channels)
                                        ── translated Opus + mouth packets ─→  mouth channels replaced
                                                                              → lips follow the
                                                                                translated speech
```

The receiver never gets pixels after the reference, only these numbers. Identity comes from the reference and motion from the code. With translation on, the mouth comes from the translated audio.

---

## 2. Every model in the pipeline

| Where      | Job                                                     | Model                                                                        | Ours or pretrained                                        | Status                                                              |
| ---------- | ------------------------------------------------------- | ---------------------------------------------------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------- |
| Sender     | Face landmarks + 52 blendshapes + head matrix           | MediaPipe Face Landmarker 0.10.35                                            | pretrained (Google)                                       | **runs**: 7 ms/frame on the CPU                               |
| Sender     | Neutral calibration                                     | none (median of neutral frames)                                              | ours                                                      | **runs**                                                      |
| Sender     | Code compression                                        | quantise + arithmetic coder                                                  | ours                                                      | **runs**: 1.6–3 kbps                                         |
| Receiver   | Blendshapes → FLAME parameters                         | linear map 52 → 109, fitted on GAGAvatar renders                            | **ours (trained 6 Dec)**                            | **runs**                                                      |
| Receiver   | Avatar build: crop, matting, FLAME fit of the reference | GAGAvatar_track (head detector, StyleMatte, EMICA)                           | pretrained                                                | **runs**: 45 s first time, then cached                        |
| Receiver   | Avatar build: image → Gaussians                        | GAGAvatar (DINOv2 encoder + Gaussian generators)                             | pretrained (NeurIPS'24)                                   | **runs**                                                      |
| Receiver   | Head mesh per frame                                     | **FLAME** (`FLAME_with_eye.pt`, ships with GAGAvatar)                | pretrained 3D face model                                  | **runs**: 1.4 ms                                              |
| Receiver   | Draw the Gaussians                                      | diff-gaussian-rasterization (32-channel)                                     | CUDA op                                                   | **runs**: 13.6 ms                                             |
| Receiver   | Feature image → final RGB                              | StyleUNet refiner (part of GAGAvatar)                                        | pretrained; **to be replaced by our distilled one** | **runs**: 78 ms (the bottleneck)                              |
| Server     | Speech → text                                          | faster-whisper large-v3-turbo                                                | pretrained                                                | runs on the laptop, not yet on the server                           |
| Server     | Translation                                             | NLLB-200-distilled-600M (CTranslate2)                                        | pretrained                                                | same                                                                |
| Server     | Voice-cloned speech                                     | Qwen3-TTS-12Hz-0.6B-Base                                                     | pretrained                                                | same                                                                |
| Server     | Translated audio → mouth                               | LAM_Audio2Expression (stage 1), **then our own multilingual model**    | pretrained, then ours                                     | written, **not yet run** (repo not cloned; loudness fallback) |
| Evaluation | Baselines                                               | VVenC (H.266), SVT-AV1, libaom, x265, x264                                   | codecs                                                    | **run** on 3 sample clips                                     |
| Evaluation | Metrics                                                 | LPIPS, DISTS, FVD, PSNR, ArcFace CSIM, SyncNet LSE-C/D, re-tracking fidelity | pretrained metric nets                                    | PSNR and fidelity run; the others not yet                           |

### Where FLAME fits (and what the FLAME account is for)

- FLAME is a 3D head model. Shape (300 numbers), expression (100), jaw (3) and eyes (6) give a mesh of 5,023 vertices.
- GAGAvatar's Gaussians are attached to that mesh, so **every rendered frame already runs FLAME**. Our map turns the 52 blendshapes into FLAME's 109 motion numbers.
- The FLAME model file we use is the copy bundled with GAGAvatar (`third_party/GAGAvatar/assets/FLAME_with_eye.pt`). The FLAME licence still covers it, so the account keeps us within the licence.
- **The account is needed for real downloads in stage 2.** SMIRK (the teacher for a better sender) and other FLAME trackers download the official `generic_model.pkl` (FLAME 2020) with these credentials. Keep the login handy for the server setup.

---

## 3. Training: what we train, on what, where

Everything in stage 1 is pretrained except the map. Stage 2 and 3 replace the weak parts with models we train. Each job below has its data, the machine it runs on, the VRAM it needs, and a time estimate. **The VRAM and time figures are estimates; measure on the first run.**

| #  | Job: what it learns                                                                                                                                                                        | Why (which criterion)                                       | Data                                                                                                   | Runs on                                                                 | VRAM (est.)                                    | Time (est.)  | When                                            |
| -- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------- | ---------------------------------------------- | ------------ | ----------------------------------------------- |
| T1 | **ARKit→FLAME map v2** (MLP; 50+ identities, 50k renders)                                                                                                                           | quality: jaw gain 0.59→~1, blinks, brows                   | GAGAvatar renders of HDTF/FFHQ faces, tracked by MediaPipe                                             | server **RTX 5000** (renders, 4–6 workers); fit on CPU or Kaggle | 2–3 GB per worker                             | ~1–2 h      | Dec (v1 done 6 Dec on the laptop)               |
| T2 | **Fast refiner (distillation)**: a small CNN that replaces the 78 ms StyleUNet; learns from the original's outputs                                                                   | **fps**: the go/no-go (≥20 fps on the RTX 4060)      | made on the fly: random avatars × random FLAME codes → (feature image, teacher RGB)                  | server **RTX 6000 #0**; Kaggle T4 as overflow                     | 10–14 GB (batch 8, fp16 AMP)                  | 10–20 GPU-h | **start first in stage 2**, before 10 Jan |
| T3 | **Sender refinement net**: corrects MediaPipe's weak mouth and gaze, and adds a small learned residual; trained *through* the frozen renderer so the render matches the real frame | quality (lips), and a better code for the same bits         | HDTF (15.8 h, CC BY) + MEAD frontal; SMIRK labels as an extra teacher for the lips                     | server **RTX 6000 #0**                                            | 12–18 GB (render forward + backward, batch 4) | 20–40 GPU-h | stage 2, after T2                               |
| T4 | **Renderer fine-tune**: mouth interior and teeth from a closed-mouth reference, multi-frame enrolment, alpha for compositing                                                         | quality                                                     | HDTF + MEAD talking frames (plus VFHQ if access)                                                       | server **RTX 6000 #0**, or both RTX 6000s                         | 18–22 GB (batch 2–4)                         | 1–2 days    | stage 2 (the largest job)                       |
| T5 | **Rate model**: temporal prediction + FSQ + learned entropy model                                                                                                                    | bandwidth: ~1 kbps                                          | code sequences (MediaPipe on HDTF/MEAD)                                                                | **Kaggle T4** or laptop                                           | <2 GB                                          | <2 h         | stage 2                                         |
| T6 | **Multilingual audio→mouth**: translated speech → 22 mouth channels, streaming                                                                                                     | the live demo: lips match translated speech in any language | TalkVid subset (multilingual) + HDTF; audio features precomputed with a frozen encoder (Whisper/XLS-R) | features on server **RTX 5000**; training on **Kaggle T4**  | 4–8 GB                                        | 10–20 GPU-h | stage 3                                         |
| T7 | **JSCC variant**: code ↔ channel symbols over AWGN/Rayleigh                                                                                                                         | the SDR phase (project plan Phase 3)                        | code sequences                                                                                         | **Kaggle T4** or laptop                                           | <2 GB                                          | <2 h         | stage 3                                         |

Not training, but GPU work:

- **TensorRT fp16** engine for the (distilled) refiner. Engines are GPU-specific, so build it on the **RTX 4060** laptop itself.
- **Data preprocessing** on the server's 40 CPU cores: MediaPipe codes for all videos, GAGAvatar_track per identity, SMIRK labels.

### Server GPU plan (shared account: check `nvidia-smi` first)

| GPU                        | Main use                                                                                 | Also                       |
| -------------------------- | ---------------------------------------------------------------------------------------- | -------------------------- |
| Quadro RTX 6000 #0 (24 GB) | renderer training: T2, then T3, then T4                                                  | –                         |
| Quadro RTX 6000 #1 (24 GB) | the **live relay server** for demos and tests: ASR + MT + TTS (TTS fp32 on Turing) | T4 when no demo is running |
| Quadro RTX 5000 (16 GB)    | map renders (T1), audio features (T6), SMIRK labels                                      | –                         |

All three are Turing (sm_75): **fp16 AMP with loss scaling, never bf16**. About 134 GB of disk is free and shared, so keep preprocessed features, not raw video.

### What goes to Kaggle (T4 16 GB, ~30 h/week)

- **Sent:**
  - our code: a zip as a private Kaggle dataset, or a clone of the private GitHub repo with a token;
  - **preprocessed, public-data features** as private Kaggle datasets: audio features + mouth targets (fp16 .npz) for T6, code sequences for T5 and T7, the render pairs for the T1 MLP;
  - for T2 overflow: `GAGAvatar.pt` (750 MB) and a set of built avatars.
- **Never sent:** the user's own recordings or faces (`06.12.2026/`), the SSH key, raw VoxCeleb/TalkVid video.
- **Comes back:** checkpoints (`.pt`), copied to `weights/` and the server.
- Sessions end after several hours (check the current limit), so every Kaggle job saves a checkpoint often and resumes.

---

## 4. Stages and dates

Pulled forward on 6 Dec: most of stage 1 was done in a day. What remains waits mainly on server setup, the second laptop and free shared GPUs, not on code. The stages overlap: training starts as soon as the server environment is up.

| Stage                      | Dates                                              | Goal                                                                                                | Exit check                                                                                                                                                                                               |
| -------------------------- | -------------------------------------------------- | --------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Working call            | 6–11 Dec                                          | pretrained models end to end: tracker → code → GAGAvatar; speech server; baselines                | a 2-laptop call with avatars + translated speech; the RTX 4060 fps number                                                                                                                                |
| 2. Our own models          | ~9 Dec – 3 Jan (starts when the server env is up) | T2 fast refiner first, then T3 sender net → T4 renderer fine-tune; T5 rate model; T1 v2            | **fps decision by ~20 Dec** (student refiner measured on the RTX 4060, target ≥20 fps); **10 Jan is the latest go/no-go**; else the fallback (2D warper distilled from IMTalker, same code) |
| 3. Distinguishing features | ~4 – 24 Jan                                       | T6 multilingual audio→mouth; T7 JSCC over AWGN/Rayleigh                                            | translated lips beat LAM_Audio2Expression on LSE-C/D                                                                                                                                                     |
| 4. Evidence                | late Jan – Mar                                    | BD-rate vs VVC/AV1 (JVET-style), CSIM, LPIPS/DISTS/FVD, lip-sync, fps, end-to-end delay, user study | the report and the final demo                                                                                                                                                                            |

Risks to these dates:

- shared server GPUs being busy;
- the time T4 (renderer fine-tune) takes on Turing GPUs;
- HDTF download speed (YouTube).

---

## 5. Progress (6 Dec 2026)

**Done (stage 1)**

- [X] Repo, design, interfaces, 74-byte packet, arithmetic coder: **1.6–3 kbps** on real webcam code
- [X] MediaPipe tracker on the real webcam (7 ms/frame); left/right and pose signs verified
- [X] Neutral calibration (fixes person-specific offsets, −18 % bits)
- [X] GAGAvatar runs on the RTX 2050: **10–11 fps** fp16, 512²
- [X] **Our own ARKit→FLAME map (T1 v1)**, by analysis-by-synthesis: jawOpen fidelity gain 0.03 → 0.59
- [X] Demo tool with a fidelity metric; **first demo with the user's own face** (`outputs/demo/me_ownmap.mp4`)
- [X] Baselines pipeline (VVC/AV1/HEVC/H.264, BD-rate) on sample clips
- [X] Speech relay server works with the real client on the laptop (translated Spanish, cloned voice)
- [X] Conference app ported, headless self-test passes

**Not done yet (stage 1, by 20 Dec)**

- [ ] RTX 4060 fps benchmark (the go/no-go number)
- [ ] Equal-bitrate VVC panel in the demo
- [ ] Server: deploy the relay, clone LAM_Audio2Expression, run the speech models on the RTX 6000
- [ ] App: GUI + real WebRTC call with GAGAvatar between two laptops
- [ ] HDTF download + baselines with LPIPS/DISTS/FVD
- [ ] First git commit + private GitHub repo

**Stage 2 and 3 training (T2–T7):** not started. T2 (fast refiner) is the first one, because fps is currently the weakest of the four criteria.
