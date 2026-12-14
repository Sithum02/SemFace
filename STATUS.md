# SemFace: status

11 December 2026. How to run a call, and how it works: [README.md](README.md). Earlier notes (6–9 December) are in this file's git history.

## Where things stand

The whole system works: face, voice, live translation and the app. Two laptops can call each other, with or without translation.

| Part | What is used now | Where |
|---|---|---|
| Face code | 52 face movements + head pose, relative to the resting face, arithmetic-coded (format 'R') | `semface/code/` |
| Face movements → 3D head | map v3c: fitted through the renderer, then its mouth on real lips and its blinks on real eyelids (the user's choice in live checks on 14 Dec, with the lip correction; v2 and the v2e hybrid are kept beside it) | `weights/arkit_to_flame/gagavatar_synth.npz` (in git) |
| Lip correction | the sender adjusts the mouth values it sends until the drawn lips go where its own lips are (on by default; `--no-lip-correction` turns it off) | `semface/code/lip_refine.py`, `weights/lip_refine.npz` (in git) |
| 3D head | GAGAvatar, from one photo | `semface/render/` |
| Refiner | our 3.1 M-parameter network ("base5"), distilled from GAGAvatar's 48.7 M. The average of two training runs, v5 and v6 | `weights/refiner/student_base.pt` (not in git) |
| Personal refiner | the same, fine-tuned on one person's photo (optional) | `weights/personal/` (private, never in git) |
| Speech → text | Whisper large-v3-turbo, streaming: a word counts after 3 readings agree, Silero decides the pauses | `semface/speech/live/` |
| Translation | NLLB-1.3B, fine-tuned and distilled by us (en, es, fr) | server, `weights/mt/nllb13_kd` |
| Cloned voice | Qwen3-TTS-1.7B | server |
| Voice → lips | our a2m v4 | `weights/mouth/a2m.pt` (in git) |
| Relay | all of the above speech parts; starts and stops with the call | `semface/server/`, `tools/relay_call.sh` |
| App | lobby, layouts, chat, recording, light and dark mode | `semface/app/` |

## Numbers

| | |
|---|---|
| Face data rate | 5.2 kbps at 25 fps, 5.7 at 30; about 15 kbps with all network headers. The photo (about 30 KB) goes once |
| Drawing a face | about 20 ms on an RTX 2050 (4 GB), about 14 ms on an RTX 4060 laptop |
| Face delay, no translation | about 110 ms. Real voice peer to peer with the face (`-Audio`, 15 Dec): voice ~130 ms, face ~115 ms on one laptop (before: through a relay, 0.56–1.66 s in the 14 Dec call) |
| Translated voice, heard after | about 6.5 s (one person talking), 7.5–8.5 s (both talking). The face waits for the voice |
| Refiner against GAGAvatar's own (PSNR / identity) | 31.2 dB / 0.93 on held-out test people, 29.0 / 0.92 on unseen faces |
| Blinks: avatar's eyelids against the real ones | correlation 0.93 |
| Lips: avatar's against the real ones | correlation 0.85 (0.74 without the lip correction), mouth opening 0.95 |
| Speech recognition, word errors | English 6.8 %, Spanish 5.4 %, French 11.6 % |
| Translation of live phrases, 6 directions | BLEU 27.0, chrF++ 54.4 |
| Relay GPU memory | about 17 GB since the language check (12 Dec): `relay_call.sh` reserves voice 8.8, translation and lips 4.6, listening and language check 4.0 GB; fits one 24 GB GPU or is split over two |
| Tests | 665 pass, 4 skipped |

Tested on 11 December:
- **Translation server lost for 15 s:** the voice came back 2–3 s after the server did.
- **Signaling lost for 8 s:** the face reconnected by itself.
- **Both people talking, both translated, 3.5 minutes on one GPU:** no voice dropouts.

## Left to do

1. A measured two-laptop translated call.
2. The paper (ICME 2027, due 30 December).

## Rules

- **Never in git, never on the server or Kaggle:** `weights/personal/`, recordings of people, `outputs/`.
- **The relay takes about 17 GB on shared GPUs.** `call_host.ps1 -Relay` stops it after the call. By hand, on the server: `bash ~/semface/tools/relay_call.sh stop`.
- **Keep the laptop's GPU free during a call.**
- **After changing server code:** copy the changed files to `~/semface` on the server, and restart the relay.
- **The motion tables must match on both laptops** (`semface/code/tables/`): both run `git pull` before a call.
