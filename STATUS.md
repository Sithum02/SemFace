# SemFace: status

Read this first when continuing. Update it at the end of every working session (newest session at the top of "Session log").

## Where things stand (6 Dec 2026, night)

**First self-reenactment demo with the user's own face: `outputs/demo/me_ownmap.mp4`** (34.5 s, with audio).
- Chain: MediaPipe codes → neutral calibration → 74 B packets → decode → **our own fitted ARKit→FLAME map** → GAGAvatar.
- **1.63 kbps** at 10 fps (the clip is 10 fps: dim room), plus a one-time 21 KB reference.
- Renders at 10.4–10.9 fps on the RTX 2050.
- Identity, head pose, smile and mouth opening all come through.
- **104 laptop tests pass.** Speech and server tests run on the server.

The user's recording is `06.12.2026/me/WIN_20261206_18_17_50_Pro.mp4`. It is git-ignored (personal video). It is un-mirrored: the raised right hand appears on the image's left.

| Part | Path | State |
|---|---|---|
| Design + interfaces | `docs/DESIGN.md`, `semface/code/channels.py`, `semface/code/semantic_code.py` | done |
| Packet, rate, ARKit→FLAME | `semface/code/` | done. Packet 74 B; real webcam code **2.85 kbps** arithmetic-coded with calibration (3.47 without) |
| **Neutral calibration** (new) | `semface/code/calibration.py`; app: `SenderCodec(calibration=…)`, `client.py --calibrate` (on by default) | done, tested. Sends `(b − n)/(1 − n)`. The neutral n (52 B) is measured on the "neutral" enrolment frame |
| MediaPipe tracker | `semface/tracker/`, `tools/extract_code.py` | **runs on the real webcam**: 7 ms/frame, L/R checked |
| Renderers | `semface/render/` (gagavatar, lam, stub) + `bench/bench_renderer.py` | **GAGAvatar runs**: 10.1 fps fp16 on the RTX 2050. Default map: our own `weights/arkit_to_flame/gagavatar_synth.npz`, else PeizhiYan's |
| **Own ARKit→FLAME map** (new) | `tools/fit_map_synth.py` → `weights/arkit_to_flame/gagavatar_synth.npz` (kept in git) | fitted by analysis-by-synthesis on 2,400 GAGAvatar renders (user + s42). Held-out R²: jaw 0.89, eyes 0.55, expression 0.46. **Now with closed-loop gain correction** (round 1, left/right gains equal; previous map kept as `gagavatar_synth_v1.npz`). Held-out real frames, slope/corr: jaw 0.65/0.84 → **1.02/0.87**, pucker 0.47/0.55 → 0.81/0.65, lower lip 0.51/0.66 → 0.67/0.76, lookOut 0.78/0.71 → 0.98/0.80; blinks, smile and lookDown unchanged. Rounds 2–3 hurt the eyes, so they were not used |
| **Demo tool** (new) | `tools/demo_video.py` | done. Clip or codes → packet round trip → render → side-by-side mp4 (+ audio) + JSON + PNG sheet. It also prints an **expression-fidelity table** (MediaPipe on the camera vs on the render) |
| Baselines | `baselines/` | runs end to end with local ffmpeg. LPIPS, DISTS and FVD untested until installed |
| Speech + relay server | `semface/speech/`, `semface/server/`, `tools/send_wav_client.py` | works with the real client on the laptop (5.5–8 s late per clause on the 4 GB GPU). Not yet on the server |
| Conference app | `semface/app/` | headless self-test passes. **The GUI, real WebRTC and GAGAvatar in the app have not been run yet** |
| **Fast refiner** (agent B, in progress) | `semface/render/fast_refiner.py`, `bench/bench_refiner_candidates.py`, `GAGAvatarConfig(refiner_ckpt=…)`, `bench_renderer.py --refiner-ckpt` | 9 student architectures. Untrained "base" (1.5 M params) is 7.7 ms vs the teacher's 66 ms; end to end **25 ms = 40 fps on the RTX 2050** (speed only). Training code next |
| **Training-data pipeline** (agent C, done 7 Dec) | `train/data/` (prepare, crop, records, track_refs, hdtf_download, video_io), `setup/server_training.md` | 28 tests pass. Smoke test on 3 clips is OK. All of HDTF ≈ 12.6 GB prepared, 0.5–1 h on 38 workers. `track_refs` is only tested with a fake tracker. The FLAME .pkl for SMIRK needs a one-time chumpy-free conversion |
| **Two-laptop call** (agent D, 7 Dec) | `semface/app/` (DTLS 1.2 pin, `--avatar`, `--send-tracked`, `--ice-ip`, `--bundle`), `tools/call_host.ps1`, `tools/call_firewall.ps1`, kit `call_4060.ps1` | Local WebRTC call works. The sender sends its tracked params (~50 KB once), so receivers need no tracker. The GAGAvatar loopback test is pending |
| **RTX 4060 kit** (new) | `tools/make_4060_kit.py` → `outputs/kit_4060/` + `outputs/kit_4060.zip` (703 MB) | done; rehearsed here. Needs only Python 3.11 + pip there (prebuilt sm_89 rasterizer, pre-tracked s7/s42, bundled DINOv2 code). No user face inside |

**Agents (7 Dec, night; resumed after the 6 Dec usage limit):** each can be resumed with SendMessage to its id.
- **A** (`af1ee4bdc514ac41f`): VVC equal-bitrate panel in `tools/demo_video.py`. Working; it already added `--vvc` and an ArcFace identity score.
- **B** (`ab6329c68b5f4a143`): **training the fast refiner on the laptop GPU overnight** (`outputs/train/refiner/base_v1/`, 14 identities). The trained student goes into the kit before the 4060 visit (7 Dec, 12:00).
- **C** (`a6954b95ee7d79fc4`): **done**: the training-data pipeline (see the table).
- **D** (`a55c25c44676c41be`): the two-laptop call. Commands delivered; the GAGAvatar loopback test with the kit's guest script is running.

Laptop tests: 223 pass (7 Dec, after C's fix).

## Key numbers so far
- **Baselines** (3 sample clips, 256², 25 fps, low delay). BD-rate vs VVC on PSNR-Y: SVT-AV1 **+10 %**, libaom **+26 %**, x265 **+45 %**, x264 **+159 %**.
  - VVC's lowest point is about **2.9 kbps**, with CSIM about 0.33 at 3.3 kbps. The others bottom out at 5–9 kbps.
- **Motion code on the real webcam** (wink clip, 281 frames, 26.4 fps):
  - raw 15.6 kbps;
  - arithmetic-coded **3.47 kbps** absolute, **2.85 kbps** neutral-calibrated;
  - plus the reference once (512² JPEG q90 = **28 KB**) and the neutral (52 B).
  - WebRTC/SCTP headers would add 12–18 kbps at 25 packets/s, so bundle frames in the live app. Bitrate claims count the payload only, like codec bitstreams.
- **Tracker:** 6.7–7.2 ms/frame on the CPU (≈140 fps); the loop runs at 26–27 fps (camera-limited). Worst jitter: mouthPucker, eyeLookDown.
- **GAGAvatar on the RTX 2050** (512 px):
  - **fp16 99 ms (10.1 fps)**, fp32 110 ms (9.0 fps).
  - VRAM peak 1.1 GB fp16.
  - First build 43 s (tracking, then cached), later 0.75–9 s.
  - Stage split: FLAME 1.4 ms, splat 13.6 ms, **StyleUNet refiner 78 ms**. channels_last and a 256 input give no gain.
- **Left/right is settled** (wink test, 6 Dec):
  - MediaPipe's eyeBlinkLeft follows the subject's own left eye (17 vs 0 frames L>R during left winks; 15 vs 0 for right). No swap is needed.
  - The landmark check agrees on the wink clip (same side 0.94 > crossed 0.79, difference corr +0.93). The earlier "reversed" result came from a clip without winks, where the check means nothing.
  - Landmarks 33/133/159 are the subject's **right** eye in an un-mirrored frame (x = 0.32 on the s7 image).
- **Round trip** (code → GAGAvatar render → MediaPipe again), s7 avatar:
  - yaw +20 → +18.2, −20 → −16.3; pitch +15 → +12.1; roll +15 → +14.5. **All pose signs are consistent.**
  - Left blink, smile and gaze come back on the right side. Jaw (0.6 → 0.13) and pucker read back low. Partly that is MediaPipe on a cartoon face.
  - Script: scratchpad `roundtrip.py`; image: `outputs/bench/debug/roundtrip_mp2flame.png`.

- **Expression fidelity on the user's clip** (corr / gain, MediaPipe on the camera vs on the render; 1/1 = perfect):

  | Channel | PeizhiYan map | Own map | **Own map + gain loop (7 Dec)** |
  |---|---|---|---|
  | yaw / pitch / roll | 1.00/0.80, 0.96/1.07, 0.93/0.96 | 1.00/0.79, 0.96/1.15, 0.93/0.94 | 1.00/0.79, 0.96/1.17, 0.92/0.94 |
  | jawOpen | 0.47 / **0.03** | 0.73 / 0.59 | **0.79 / 1.05** |
  | mouthLowerDown L / R | 0.58/0.10, 0.60/0.12 | 0.71/0.72, 0.76/0.77 | 0.77/0.88, 0.83/0.94 |
  | smile L / R | 0.85/0.76, 0.85/0.73 | 0.93/0.98, 0.91/0.93 | 0.89/0.95, 0.88/0.91 |
  | upper lip L | 0.96/0.87 | 0.96/1.06 | 0.97/1.08 |
  | blink L / R | 0.79/1.44, 0.76/1.37 | 0.62/0.32, 0.63/0.45 | 0.62/0.34, 0.64/0.47 |
  | eyeLookOut L | | 0.76/0.71 | 0.82/0.84 |
  | pucker, stretch, brows | ≈0 | still ≈0–0.4 | pucker 0.19/0.10, stretch 0.49/0.13, brows ≈0.3/0.2 |

  - With PeizhiYan's map the jaw stayed shut while talking: 0.17 jawOpen became about 3° of FLAME jaw.

## Demo outputs
- **`outputs/demo/me_map_r1.mp4`** (7 Dec): the user's clip with the gain-corrected map; the mouth now opens with speech. **Current best demo.** Identity (ArcFace cosine, camera vs avatar) 0.80.
- `outputs/demo/me_ownmap.mp4`: the same with the first own map (jaw gain 0.59).
  - `outputs/demo/me.mp4` is the same clip with PeizhiYan's map (mouth barely opens); compare the two.
- `outputs/demo/webcam0_on_s7.mp4` (+ `.json`, `_sheet.png`): the user's wink-test code driving the s7 cartoon avatar. Eyes open at rest; winks on the correct side.
- Usage:
  - `python tools\demo_video.py data\me.mp4` (reference and neutral auto-picked from 0.5–6 s; `--ref-frame N` to override);
  - `--codes X.npz --ref img.jpg` to drive another face;
  - `--no-calib` to compare without calibration.
  - Set `$env:FFMPEG` to the ffmpeg path for audio.

## Open issues / decisions pending
1. **ARKit→FLAME map: our own linear map is in** (see the fidelity table). Still weak:
   - jaw gain 0.59, blinks under-shoot (gain 0.3–0.45), pucker, stretch and brows ≈0.
   - Next:
     - more identities and samples (on the server: ~50k pairs);
     - a small MLP instead of linear;
     - ~~a closed-loop per-channel gain correction~~ done (round 1, symmetric), see the table above. Squint (0.4), stretch (0.16) and brows (≈0) are still weak; they need more samples, not more gain;
     - check whether MediaPipe's mouthPucker is even reliable on this user (it is the jitteriest channel).
   - The seeds still come from PeizhiYan's map; that is only a sampling prior, so its licence does not carry into our map.
2. **Neutral calibration and gaze.** Calibrating on a "look into the lens" frame keeps the downward look at the screen. Option: an "eye contact" mode that zeroes that offset.
3. **Speed.** 10 fps on the RTX 2050; the RTX 4060 is unmeasured. The refiner is 79 % of the time. Routes: TensorRT fp16, or our own distilled lightweight refiner (stage 2).
4. **GAGAvatar has no alpha channel** (black background) and a weak mouth interior. Both are stage-2 work.
5. **Relay latency.** A clause is ready 3–5 s after its first word, so expect `--delay 4`. On the Turing server, Qwen3-TTS runs fp32 (no bf16; fp16 never stops generating).
6. **Shared server account** (`pasindu`): GPUs and port 8770 may be busy, and `~/semface` is readable by teammates.
   - Copy code to it only with the explicit-list `tar` in `setup/README.md` §7 (fixed 7 Dec). The old `tar … .` would have copied `06.12.2026/` (the personal clip).
   - Windows `tar` applies `--exclude=data` anywhere in a path, so exclude lists are unsafe.
   - `.gitignore` now ignores only `/data/`, so `train/data/` is kept.
7. **Voice-clone mode** for live: xvector (default) or ICL. Not decided.

## Next steps
1. **User:** watch `outputs/demo/me_ownmap.mp4` (and `me.mp4` for the before). For the next recordings, use a **brighter room**: the Camera app dropped to 10 fps in the dim light; 25–30 fps is needed for fair bitrate and smoothness numbers.
2. **Claude:** add an equal-bitrate **VVC panel** to the demo, the key visual argument against H.266. VVenC at ~2–3 kbps on the same crop.
3. **Claude:** improve the map (open issue 1): MLP, more identities on the server, blink/jaw gain.
4. **User:** the RTX 4060 benchmark with the kit: copy `outputs/kit_4060.zip`, unzip, run `setup_4060.ps1` then `run_4060.ps1` (see its `README_4060.md`), bring back `results\`, delete the kit there. That gives the go/no-go fps for the teacher and the fast-refiner students.
5. **Claude + user:** run the app with `--renderer gagavatar` on two machines (or `--video` on one).
6. **User + Claude:** server: copy the code (`setup/README.md` §7), install per `setup/server.md`, start the relay, test with `tools/send_wav_client.py`.
7. HDTF baselines on the server with LPIPS, DISTS and FVD.

## Machines
- **Laptop:**
  - RTX 2050 4 GB, Windows 11, CUDA 12.8 toolkit, VS 2019 Build Tools, Python 3.11 (`py -3.11`). Repo venv: `.venv`.
  - ffmpeg: `C:\Users\Sithum\Downloads\ffmpeg-2026-08-06-git-95c43d7df7-full_build\ffmpeg-2026-08-06-git-95c43d7df7-full_build\bin\ffmpeg.exe` (set `$env:FFMPEG`).
- **Server:** `ssh fyp-gpu` (= `pasindu@192.248.10.120`, host `aberdeen`; key set up in `setup/README.md` §0).
  - GPUs: 2× Quadro RTX 6000 24 GB + 1× Quadro RTX 5000 16 GB, all Turing sm_75: **no bf16**, no FlashAttention-2.
  - System: Ubuntu 24.04, Python 3.12, 40 cores, 93 GB RAM.
  - **Only about 134 GB of disk is free**, shared.
- **Demo receivers:** the RTX 2050 laptop and an RTX 4060 laptop.

## Decisions so far
- The user builds this pipeline alone. Teammates build competing pipelines, and the best is chosen on **visual quality, bandwidth, fps and a live demo**.
- **Renderer:** a one-shot 3D Gaussian head with a neural refiner. GAGAvatar comes first; LAM is the backup, server only.
  - Fallback if fps or quality fails by 10 Jan: a 2D warper distilled from IMTalker, driven by the same code.
- **Code:** ARKit-52 blendshapes + 6 pose values (+ a learned residual later). The mouth channels are swapped for audio-driven ones when the listener hears a translation.
- **Neutral calibration at the sender (6 Dec).** Expression is sent relative to the sender's resting face. It fixes person-specific offsets (eyeSquint ~0.4–0.5, eyeLookDown ~0.34 and eyeBlink ~0.2 at rest closed the avatar's eyes) and lowers the bitrate by ~18 %.
- **ARKit→FLAME is learned against the renderer itself (6 Dec).** GAGAvatar renders sampled FLAME parameters, MediaPipe tracks the renders, and blend→FLAME is regressed. This keeps the map consistent with what the receiver draws. It also matters for the translated-audio lips, which go through the same map.
- **Evaluation metric for expression:** re-track the rendered avatar with MediaPipe and report per-channel correlation and gain against the camera (`demo_video.py` prints it).
- **Left/right:** MediaPipe blendshapes are subject-based; track un-mirrored frames. Pose and L/R conventions are verified by the render round trip.
- **Speech:** the user's own semcon_speech, copied into `semface/speech/`, with Turing-safe dtype selection.
- **OpenCV:** only `opencv-contrib-python` (from MediaPipe). Never `opencv-python` as well.

## Session log
- **6 Dec 2026 (late):** wrote `docs/PLAN.md`, the full plan (process, every model, training jobs T1–T7 with GPU/VRAM/Kaggle placement, stages, progress), linked from the README.
- **6 Dec 2026 (night):**
  - The user recorded their clip (10 fps, un-mirrored). The first self-reenactment demo worked, but with PeizhiYan's map the jaw stayed shut (gain 0.03).
  - Wrote `tools/fit_map_synth.py` (analysis-by-synthesis, 2,400 renders, ~4.5 min on the laptop). The own map lifts jawOpen to 0.73/0.59 and smile to ~0.93/0.95. It is now the GAGAvatar default.
  - Added the fidelity table to `demo_video.py`.
  - Fixed doubled HUD text (OpenCV glyph advance differs with thickness).
  - `.gitignore`: keep the fitted map; ignore `06.12.2026/`.
  - Tests: 104.
- **6 Dec 2026 (evening, user away part of the time):**
  - Wink test settled L/R; reverted a wrong change to `EYE_LANDMARKS` and documented why.
  - Round trip through GAGAvatar and MediaPipe confirmed all pose signs.
  - Made PeizhiYan's map the GAGAvatar default (`_default_map` in `gagavatar.py`; FLAME 2020, so not for LAM).
  - Found the avatar's eyes half-closed and traced it to the user's resting blendshapes.
  - Added `semface/code/calibration.py` and wired it into the app sender (`--calibrate`, default on) and the demo.
  - Wrote `tools/demo_video.py`; rendered `outputs/demo/webcam0_on_s7.mp4`.
  - Tests: 94 → 102 (laptop).
- **6 Dec 2026 (afternoon):**
  - The user ran setup 0–6.
  - GAGAvatar benchmarked (10.1 fps fp16) after three Windows fixes (`_win_patches.py`, the importlib fix).
  - First webcam tracker run (4.6 kbps); profiled the refiner.
- **6–7 Dec 2026:**
  - Repo skeleton, design, README and interfaces.
  - Five parallel agents wrote stage 1 (renderer, tracker/code, baselines, relay server, app).
  - Merged the setup steps into `setup/README.md` and fixed the OpenCV conflict.
