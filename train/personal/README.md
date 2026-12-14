# Learn your real mouth (personal map + personal refiner v2)

`real_face.py`, 14 Dec 2026. The personal refiner of `train/refiner/personalize.py` learns from GAGAvatar's own refiner
drawing one photo with the mouth closed: nobody ever sees the person's real teeth or the inside of their mouth, so
both are guesses. The map from MediaPipe's 52 scores to FLAME was fitted on 32 public faces. A ~2 minute video of the
person talking replaces both guesses:

| step | what | where |
|---|---|---|
| record | `tools/record_enroll.py`: 120 s with on-screen prompts (relax, read aloud, vowels, smile, talk, turn, blink) | laptop webcam |
| track | per frame (10 fps): GAGAvatar_track (FLAME expression, jaw, eyes, camera, the matted 512 crop), MediaPipe on the full frame (the app's 52 scores, calibrated on the relaxed start) and on the crop (lip and eye points); the photo = the most neutral frontal frame of the start | GPU |
| map | the app's ARKit->FLAME map (v3c) + a ridge step toward the person's tracked FLAME, fitted on the scores as the app sends them (sender lip correction on); eye and brow rows stay v3c's; lambda picked on held-out frames | GPU, seconds |
| base | `personalize.py` on the new photo: the current recipe, for comparison and as the start | GPU, ~10 min |
| train | the fast refiner: coarse render at each frame's tracked FLAME and camera -> the real crop (L1, SSIM, gradient, LPIPS; extra L1 + LPIPS on mouth and eyes; 0.25 x distillation from GAGAvatar's refiner on random expressions) | GPU, 3000 steps |
| check | held-out last 20 % of the video: real / current recipe / new, through the app's path (scores -> map) and with the tracked FLAME; PSNR, LPIPS, mouth and eye crops, ArcFace, mouth-opening r; `check.mp4` | GPU |

## Run it

```powershell
# 1. laptop: record (the window tells you what to do; Esc aborts)
.venv\Scripts\python.exe tools\record_enroll.py --name me
# 2. laptop -> server: upload and train on GPU 1 (tmux pf_me; the server deletes the video when done)
.venv\Scripts\python.exe tools\personal_real.py go --video outputs\personal_rec\me_YYYYMMDD_HHMM.mp4 --name me
.venv\Scripts\python.exe tools\personal_real.py status --name me
# 3. back to the laptop: weights\personal\me_real\{avatar.pt, refiner.pt, map.npz, check.json, check.mp4};
#    deletes the run folder (crops of your face) on the server
.venv\Scripts\python.exe tools\personal_real.py fetch --name me
```

Server side by hand: `bash tools/personal_real_run.sh VIDEO OUT NAME [GPU] [real_face all args]`.

The map has to travel with the avatar (the receiver draws the person): `semface/code/map_wire.py` packs it
(`b"SFMP"`, ~25 KB) and `GAGAvatarRenderer.attach_mapping(avatar, bytes)` uses it for that avatar only.

## Privacy

The video and the crops are the person's face: the recording stays in `outputs/personal_rec/` (git-ignored) on
the laptop, goes to the shared server only for the run (the user agreed, 14 Dec 2026), and is deleted there by
the run (video) and by `fetch` (crops and the rest). Only the weights come back, to `weights/personal/` (git-ignored).
