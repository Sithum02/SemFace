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
| Renderers | `semface/render/` (gagavatar, lam, stub) + `bench/bench_renderer.py` | **GAGAvatar runs**: 10.1 fps fp16 on the RTX 2050 with its own refiner; **~20 ms a frame (≈50 fps) with the student** on a free 2050 since 8 Dec (never-drawn Gaussians pruned, bit-identical; camera math on the CPU; see `semface/app/README.md`, "Frame rate"). Default map: our own `weights/arkit_to_flame/gagavatar_synth.npz`, else PeizhiYan's |
| **Own ARKit→FLAME map** | `tools/fit_map_synth.py` → `weights/arkit_to_flame/gagavatar_synth.npz` (kept in git) | **Map v2 is the default from 8 Dec, with brow input gains ×1.4–1.5** (`gagavatar_synth_v2.npz`; plain v2 is `gagavatar_synth_v2raw.npz`; the previous map is `gagavatar_synth_v1final.npz`, = `_r1sym_blink14`). Fitted on **80,000 renders of 32 public faces** (Kaggle, `kaggle/semface_map_v2.ipynb`), no gain correction. Check 1, held-out faces, R²: jaw 0.89, eyes 0.53, expression 0.45 (the old map was fitted on 2 faces). Check 2, real codes → render → MediaPipe, 3 clips × 4 avatars: **mean corr 0.609 → 0.772**, mean |log2 gain| 1.98 → 0.80; blinks 0.74 → 0.97 corr, brows from ~0 to 0.6–0.8. End to end with student v3 (camera vs render, corr/gain): d11 0.772/0.832 → **0.909/0.927**, d13 0.662/0.650 → 0.680/0.697, s18 0.961/0.878 → 0.958/0.893, the user's clip 0.711/0.659 → 0.741/0.642. ArcFace identity up on 3 of 4. Visually, the old map's ×1.4 blink gain half-closed the eyes; v2 keeps them open (`outputs/demo/d11_mapv2_sheet.png` vs `d11_student_v3_sheet.png`). Brow gains (8 Dec, evening; closed loop on 4 held-out faces): browInnerUp 0.60/0.82 → 0.89/0.93, browOuterUp 0.68/0.69 → 1.00/0.80, mean corr 0.772 → 0.782, jaw unchanged. End to end on 4 clips, brow corr is up on every clip and eyes are flat to −0.02. A funnel gain raised the funnel but cost jaw corr (0.82 → 0.79), so it was not used. Under-expressed still: mouthFunnel (0.47), lower lip (0.43) |
| **Demo tool** (new) | `tools/demo_video.py` | done. Clip or codes → packet round trip → render → side-by-side mp4 (+ audio) + JSON + PNG sheet. It also prints an **expression-fidelity table** (MediaPipe on the camera vs on the render) |
| Baselines | `baselines/` | runs end to end with local ffmpeg. LPIPS, DISTS and FVD untested until installed |
| Speech + relay server | `semface/speech/`, `semface/server/`, `tools/send_wav_client.py` | **Runs on the GPU server** (7 Dec, 01:45). `~/semface` → `/mnt/pasindu_drive`; 140 tests pass. Relay on `127.0.0.1:8770` (ASR+MT on cuda:2, TTS fp32 on cuda:1), reached through the SSH tunnel `ssh -N -L 8770:localhost:8770 fyp-gpu`. JFK → correct Spanish from the laptop. Clause start delay 4.8–7.1 s (mean 6.3) because the TTS GPU is shared with teammates (TTS RTF 0.8–1.5), so run with `--delay 7`. `tools/call_host.ps1 -Relay -Hear es` sends a two-laptop call through it. Stop the relay when not in use (~8 GB on shared GPUs) |
| Conference app | `semface/app/` (README "Call controls") | **Real two-laptop calls run** (7–8 Dec, ~30 fps with the student). **Full feature set from 9 Dec:** green room, layouts and pinning, settings, eye contact, 60 fps smooth motion, studio backgrounds, expressiveness, idle presence, **echo cancellation + noise suppression** (`dsp.py`, 30–34 dB echo cut, 0.5 ms/chunk), "Create my avatar" wizard, chat with relay translation, transcript export, **recording** (`recording.py`, ~0.4 MB/min) + `tools/replay_call.py`, auto-reconnect, **Natural motion** (`motion.py`, dock `G`: faces never jump; bad network: largest jump 10.7° → 1.9°, no frozen frames) with a bad-network simulator for demos, **light mode by default with a dark mode** (lobby sun/moon button, More → Dark mode `B`, Settings → Theme; switches live, remembered). Scripted real-window smoke run passes |
| **Personal refiner** (new, 8 Dec) | `train/refiner/personalize.py`, `--my-refiner`, `fast_refiner.to_bytes` | The student fine-tuned on one face. Trial on unseen s5: **26.09 → 31.54 dB** vs the teacher, ArcFace 0.849 → 0.916 (1,500 steps, 8 min on the 2050); 300 steps already give 30.69 dB. It is sent once with the reference set (3.0 MB) and attached to that peer's avatar. Tested in a local call: "avatar ready … with their personal refiner", 29.5 fps. The author's portrait photo, a face the shared student draws badly: **25.04 → 29.42 dB**, ArcFace 0.891 → 0.951 (2,500 steps at lr 2e-4, 14 min; the 800-step default gives 28.60). Driven by a webcam clip end to end, expression corr is 0.678 (shared) → 0.724 (personal), against 0.733 for the teacher. The call scripts use `weights\personal\<name>\` automatically |
| **Fast refiner** (agent B, trained 7 Dec) | `semface/render/fast_refiner.py`, `train/refiner/`, **`weights/refiner/student_base.pt`** (1.5 M params) | Distilled on the laptop RTX 2050: 14,086 steps in ~1.5 h of training (it paused overnight). PSNR vs the teacher: **31.2 dB on seen identities, 26.2 dB on an unseen one** (s5). **v2 (7 Dec, now `student_base.pt`):** +3 h with 13 more public identities (36 avatars). On a fixed eval set (16 samples per ref) v1 → v2: **unseen 25.86 → 26.39 dB** (4 hold-outs), **seen 28.39 → 29.74 dB**; better on every reference. v1 is kept as `student_base_v1.pt` (see `train/refiner/README.md`). Visually close; slightly softer detail. **31.5 fps end to end on the RTX 2050** (teacher 9.7–10.1). Used by the app via `--refiner-ckpt` and by the call scripts automatically (`-Teacher` to disable). **v3 (8 Dec, now `student_base.pt`; v2 kept as `student_base_v2.pt`):** trained on the server from v2 with 224 HDTF identities added (256 avatars, 200k steps, LPIPS-Alex). Laptop eval: **unseen 26.39 → 27.12 dB** (better on all 4 hold-outs), seen 29.74 → 29.89. Server, all 19 held-out people: **27.34 → 29.61 dB**, LPIPS 0.088 → 0.039 (better on 18 of 19). Same architecture, so the speed is unchanged. Identity (ArcFace) vs the teacher's render: v2 0.859, v3 0.863. End to end vs the camera over 4 clips: teacher 0.783, v2 0.763, v3 0.745 (not significant, n = 4). **Student renders are only ~0.86 ArcFace-similar to the teacher's, the largest identity loss in the pipeline; an identity loss in distillation is the next lever.** **Identity loss** (`train/refiner/identity.py`, `--w-id`): the laptop trial raised it from 0.870 (control) to 0.889 at w 0.1 for −0.09 dB. v4 (v3 + identity loss) and a control are queued on the server after the base5 A/B (GPU1; results ~06:30 on 9 Dec) |
| **Training-data pipeline** (agent C, done 7 Dec) | `train/data/` (prepare, crop, records, track_refs, hdtf_download, video_io), `setup/server_training.md` | 28 tests pass. Smoke test on 3 clips is OK. All of HDTF ≈ 12.6 GB prepared, 0.5–1 h on 38 workers. `track_refs` is only tested with a fake tracker. The FLAME .pkl for SMIRK needs a one-time chumpy-free conversion |
| **Two-laptop call** (agent D, done 7 Dec) | `semface/app/` (DTLS 1.2 pin, `--avatar`, `--send-tracked`, `--ice-ip`, `--headless`), `semface/code/bundle.py`, `tools/call_host.ps1`, `tools/call_firewall.ps1`, `tools/call_guest.ps1` (the kit's `call_4060.ps1` forwards to it, so the guest updates with `git pull`) | **Real WebRTC call works** (one-laptop loopback; the kit-style guest built the host's face from 33 KB of tracked params, no tracker). Bundling N=3 with delta coding: payload 9.2 kbps, **25.4 kbps on the wire** incl. SACKs (N=1: 55.7). **Format 'R' (agent E, 7 Dec, now the default):** arithmetic-coded with frozen tables, N=3 payload **6.3 kbps** (22.4 on the wire); 'Q' is sent to peers without 'R', latency p50 90 ms (stub). GUI and audio path not run yet. **Live GAGAvatar receiver on the RTX 2050** (headless, sender at 25 codes/s, 7 Dec, after the render-aim fix below): student N=3 **24.9 fps, 0 codes skipped, latency p50 124 ms**; student N=1 25.0 fps, 44 ms; teacher N=3 9.6 fps (GPU-bound), 172 ms. **Final check, 12:45 (v2 student + blink map + 'R')**: 25.0 fps, 0 skipped, 0 lost, 119 ms, render 29 ms, payload 5.5 kbps, wire 13.7 kbps. **First real two-laptop call (7 Dec afternoon, the friend's RTX 4060): signaling worked, the direct WebRTC link failed** (cause unknown). Fixed with a fallback: `--transport auto` relays the call through the signaling server after 10 s. Tested with the link broken on purpose: 24.9 fps, 120 ms. The guest needs the new code (`outputs/kit_4060_update.zip`, 280 KB) |
| **RTX 4060 kit** (new) | `tools/make_4060_kit.py` → `outputs/kit_4060/` + `outputs/kit_4060.zip` (703 MB) | done; rehearsed here. Needs only Python 3.11 + pip there (prebuilt sm_89 rasterizer, pre-tracked s7/s42, bundled DINOv2 code). No user face inside |

**Agents (7 Dec, night; resumed after the 6 Dec usage limit):** each can be resumed with SendMessage to its id.
- **A** (`af1ee4bdc514ac41f`): **done**: the VVC equal-bitrate panel (see Key numbers).
- **B** (`ab6329c68b5f4a143`): **done**: the trained student `weights/refiner/student_base.pt` (see the table). Its run dir is `outputs/train/refiner/base_v1/`.
- **C** (`a6954b95ee7d79fc4`): **done**: the training-data pipeline (see the table).
- **D** (`a55c25c44676c41be`): **done**: the two-laptop call (see the table). Open: after `I` (change reference) mid-call, a sender without a tracker sends only images, which a receiver without a tracker cannot build.

Laptop tests: **237 pass** (7 Dec, 01:30).

## Key numbers so far
- **Baselines** (3 sample clips, 256², 25 fps, low delay). BD-rate vs VVC on PSNR-Y: SVT-AV1 **+10 %**, libaom **+26 %**, x265 **+45 %**, x264 **+159 %**.
  - VVC's lowest point is about **2.9 kbps**, with CSIM about 0.33 at 3.3 kbps. The others bottom out at 5–9 kbps.
- **RTX 4060 Laptop GPU** (the friend's laptop, Ryzen 7 7840HS, driver 591.44; kit `run_4060.ps1`, 300 frames at 512²; `outputs/bench/rtx4060/2026-12-07_kit/`; re-run 8 Dec with `tools/bench_receiver.ps1`, `outputs/bench/rtx4060/2026-12-08_receiver/`: same figures, and the wide5 refiner takes 4.9 ms with a CUDA graph, so it fits a 4060 at ~65 fps). Full GAGAvatar frame (FLAME → splat → refiner):

  | | ms mean / p95 | fps | VRAM | RTX 2050 |
  |---|---|---|---|---|
  | teacher fp32 (s7 / s42) | 41.3–42.5 / 49–52 | **23.5–24.2** | 1.09 GB | 9.0 fps |
  | teacher fp16 (s7 / s42) | 51.1–54.0 / 70–72 | 18.5–19.6 | 1.11 GB | 10.1 fps |
  | trained student fp16 (s42, + mp4 writing) | 17.2 / 22.2 | **58.0** | 0.83 GB | 31.5 fps |
  | student fp16, CUDA graph (s7) | 13.9 / 18.9 | 71.7 | 0.84 GB | – |

  - **The refiner alone:** teacher 28.3 ms fp32 / 31.2 ms fp16 autocast (78 ms on the RTX 2050); student "base" 3.8 ms fp32, 2.2 ms fp16 with a CUDA graph (7.9 ms on a free 2050, re-measured 8 Dec; the old 15.4 was taken with another job on the GPU).
  - On Ada, autocast fp16 is slower than fp32/TF32 for the teacher, so a 4060 running the teacher should use `--no-fp16`; the guest script `tools/call_guest.ps1 -Teacher` does this.
  - **For the demo:** the 4060 renders the student at 2–3× the camera rate. The full-quality teacher reaches ~24 fps, about the 25 codes/s the sender makes.
- **Live motion format 'R'** (agent E, 7 Dec; `semface/code/static_coder.py`, `semface/code/tables/motion_r1.npz`, `tools/fit_motion_tables.py`, `tests/test_code_bundle_r.py`):
  - Arithmetic coding with frozen tables (intra / delta / predicted pose, 5 context tables per blendshape). It decodes bit-exactly to the same packets as 'Q' and is never larger.
  - Bits per code, held-out data (incl. other people's clips), whole messages: N=1 592 → **303**, N=3 323 → **185**.
  - Two headless clients, 25 codes/s, stub renderers, payload / on-wire kbps:

    | N | 'Q' | 'R' |
    |---|---|---|
    | 1 | 14.8 / 56.1 | 9.0 / 50.1 |
    | 3 | 8.9 / 24.6 | **6.3 / 22.4** |
    | 5 | 8.1 / 19.2 | 5.7 / 16.8 |

  - On the wire the SCTP/DTLS headers and SACKs (~186 B per message) dominate. The offline 1.6–2.9 kbps figures leave out the 9 B header and the per-bundle intra code.
  - The tables were fitted on only 434 codes; a refit changes the tag, so both laptops need the same table file.
- **Reference image:** AVIF q80 is **0.55× the size of JPEG q90** at the same SSIM, with the same ArcFace score (9 frames from d11/d13/s18). WebP saves only ~10 %. AVIF is opt-in (`--reference-format avif`), because OpenCV and older clients, including the 4060 kit before 7 Dec, read only JPEG. With AVIF the 21 KB reference would be ~11.5 KB, which closes part of VVC's lead at equal total rate on short clips.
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

- **SemFace vs H.266/VVC on the user's clip** (agent A, 7 Dec; `tools/vvc_anchor.py`, `tools/compare_metrics.py`, `demo_video.py --vvc`). **Full-length rerun, all 346 frames (7 Dec, 09:20)** below; the first run rendered only 150 frames:

  | Matched on | VVC | SemFace | Verdict |
  |---|---|---|---|
  | **Total rate**, 34.5 s clip (6.65 kbps incl. the 21 KB reference) | QP 30 at 256² / QP 36 at 512²: clean, PSNR-Y 37.4–37.8, identity **0.86–0.87**, fidelity corr 0.68–0.69 | identity 0.796, fidelity corr 0.68 | **VVC wins** at this rate: the reference alone is 4.9 kbps on so short a clip. (The 150-frame run had SemFace 0.79 on fidelity) |
  | **Steady state** (long call: VVC P/B frames vs SemFace motion; VVC 1.82 kbps, SemFace 1.63) | QP 45–51: blocky, PSNR-Y 30.1–30.6, identity 0.46, fidelity 0.15–0.19; jaw and blinks collapse (corr ≈ 0) | identity **0.796**, fidelity **0.68** | **SemFace wins clearly** |

  - **SemFace's weak channels** (full clip): blinks corr 0.62–0.64 but gain only 0.34–0.47; browInnerUp 0.33; browDown −0.10; mouthPucker 0.20.
    - About a third of the blink loss is the clip's **10 fps**: the sender's One-Euro filter keeps 0.64–0.70 of a 1–2-frame blink. At 25 fps it keeps 0.93 (corr 0.97; measured on d11/d13/s18). So the live call loses less, and a 25–30 fps recording would score better.
    - The rest is the map/render chain. GAGAvatar can render full blinks (MediaPipe reads up to 0.87 on its renders) and brow raises (0.94), but brow-lowering barely (max 0.22).
    - **Done 7 Dec (12:40): blink input gain ×1.4** on the r1sym map. It is now the active `gagavatar_synth.npz`; `_r1sym.npz` is the old map and `_r1sym_blink14.npz` a copy of the new one.
      - Closed loop on the public 25 fps codes (`outputs/codes_public/`, 3 avatars): blink slope 0.79/0.71 → 0.90/0.80 at ×1.25, and nothing else moves.
      - End to end vs the camera: d11 blink corr 0.38/0.32 → 0.45/0.41, gain 0.53/0.54 → 0.65/0.73. d13 blink corr 0.93/0.92 → 0.95/0.93, gain 0.83/0.74 → 1.03/0.91. Means unchanged (d11 0.76 → 0.77, d13 0.66 → 0.65). Renders: `outputs/demo/d1{1,3}_map_*.mp4`.
      - **Brows rejected:** scaling the brow inputs (×1.5–3) does raise brow slopes (browInnerUp 0.09 → 0.56), but it halves blink correlation (0.65 → 0.31–0.44) and costs smile correlation. In the linear map the brow rows also move the eyelids. Brows need a refit (an MLP, or decorrelated eye/brow rows), not a gain.

  - **Claim to make:** at long-call bitrates (≤ 2 kbps), VVC breaks down while SemFace holds identity and expression. Do not claim a win on a 30 s clip that counts the reference.
  - **Levers:** a smaller reference (21 KB JPEG q90 → ~8 KB WebP/AVIF) and higher-fidelity rendering.
  - **LPIPS/DISTS** need the torchvision backbone weights, which the user downloads once: `python -c "import torchvision as tv; tv.models.alexnet(weights='DEFAULT'); tv.models.vgg16(weights='DEFAULT')"`.
  - **Rerun at full length** (VVC is cached) when the GPU is free: `tools\demo_video.py <clip> --vvc-jobs 3 --out outputs\demo\me_vs_vvc.mp4`, plus `--vvc-match steady`.
  - Outputs: `outputs/demo/me_vs_vvc{,_steady}.mp4/.json/_sheet.png`.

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
3. **Speed: solved for the demo.** RTX 2050: teacher 10 fps, trained student 31.5 fps (live 25 fps, camera-bound). **RTX 4060 Laptop (measured 7 Dec, kit):** teacher 24 fps in fp32 (fp16 is slower there: 19.6), student **58–72 fps**. See Key numbers.
4. **GAGAvatar has no alpha channel** (black background) and a weak mouth interior. Both are stage-2 work.
5. **Relay latency.** A clause is ready 3–5 s after its first word, so expect `--delay 4`. On the Turing server, Qwen3-TTS runs fp32 (no bf16; fp16 never stops generating).
6. **Shared server account** (`pasindu`): GPUs and port 8770 may be busy, and `~/semface` is readable by teammates.
   - Copy code to it only with the explicit-list `tar` in `setup/README.md` §7 (fixed 7 Dec). The old `tar … .` would have copied `06.12.2026/` (the personal clip).
   - Windows `tar` applies `--exclude=data` anywhere in a path, so exclude lists are unsafe.
   - `.gitignore` now ignores only `/data/`, so `train/data/` is kept.
7. **Voice-clone mode** for live: xvector (default) or ICL. Not decided.

## Next steps
*(Updated 7 Dec, 12:50. Done since 6 Dec: the VVC panel, the server relay, the fast refiner v1 → v2, live fps, the 'R' format, the blink gain.)*

1. **User, once:** `.\.venv\Scripts\python.exe -m pip install "librosa==0.11.0"` in `D:\FYP\New folder`. The local audio relay (`call_host.ps1 -Audio`) needs it.
2. **User:** the RTX 4060 run with the kit. **Use the zip from 7 Dec, 12:45 or later** (v2 student, blink map, 'R', playout fix). Copy `outputs/kit_4060.zip`, unzip, run `setup_4060.ps1` then `run_4060.ps1`, and bring back `results\`. Optionally hold the two-laptop call (`README_CALL.md`).
3. **User:** record a new clip in a **bright room at 25–30 fps**. The 10 fps clip halves blinks before they reach the map.
4. **Claude:** brows. Refit the map so the brow and eye rows don't interfere: an MLP, or a ridge with decorrelated eye and brow rows, on more identities (server).
5. **Claude:** more identities for the refiner (HDTF on the server or Kaggle). Unseen faces are still at 26.4 dB vs 29.7 dB seen.
6. **Decide:** voice bitrate. Opus at 24 kbps is now ~4× the motion stream. 12–16 kbps would cut the call's total far more than further motion coding would.
7. **Optional:** refit the 'R' tables on more codes (`tools/fit_motion_tables.py`; both laptops then need the same table file). Make the AVIF reference the default once every client decodes it.
8. HDTF baselines on the server with LPIPS, DISTS and FVD.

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
- **8 Dec (21:30) – 9 Dec (08:30):** the call app's whole feature list (see the Conference app row and PROJECT_LOG). Identity loss accepted (confirmed by an independent face net, glintr100); **v4_id is the default student** (`weights/refiner/student_base.pt`, v3 kept as `student_v3.pt`). Map curves failed on held-out faces (`tools/fit_map_curves.py` docstring). Tests: 538 pass, 4 skipped.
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
