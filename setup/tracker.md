# Setup: sender tracker (MediaPipe Face Landmarker)

The laptop venv is `D:\FYP\New folder\.venv` (Python 3.11). Run everything in **PowerShell**, from the repo folder.

## 1. Create or activate the venv

Skip `py -3.11 -m venv .venv` if the venv already exists.

```powershell
cd "D:\FYP\New folder"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

## 2. Install MediaPipe (and, with it, OpenCV)

```powershell
python -m pip install "mediapipe==0.10.35"
python -c "import mediapipe as mp, cv2, numpy; print(mp.__version__, cv2.__version__, numpy.__version__)"
```

- **Why 0.10.35:**
  - It is the last 0.10.x release (27 Apr 2026). It ships a `py3-none-win_amd64` wheel, so it installs on Python 3.11.
  - Its dependencies are light: numpy (any version, 2.x is fine), `opencv-contrib-python`, matplotlib, absl-py, flatbuffers and sounddevice.
  - Its Tasks API (`FaceLandmarker`, `detect_for_video`, `detect_async`) is the one our code uses.
  - The 1.x line (1.0 in Jul 2026, 1.3.0 on 3 Dec 2026) renamed parts of the API. It keeps aliases, but it is untested here.
- **OpenCV:** MediaPipe already installs `opencv-contrib-python`, which provides `cv2`. **Do not also install `opencv-python`.** Both packages provide `cv2` and break each other. If another setup step installed `opencv-python`, fix it with:
  ```powershell
  python -m pip uninstall -y opencv-python opencv-contrib-python
  python -m pip install opencv-contrib-python
  ```
- **Fallback, only if 0.10.35 misbehaves:** `python -m pip install "mediapipe==0.10.21"`. This has a cp311 wheel, but it pins `numpy<2` and `protobuf<5` and pulls in jax.

## 3. Download the model (3.6 MB)

```powershell
New-Item -ItemType Directory -Force weights\mediapipe
curl.exe -L -o weights\mediapipe\face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
(Get-Item weights\mediapipe\face_landmarker.task).Length          # expect 3758596
Get-FileHash -Algorithm MD5 weights\mediapipe\face_landmarker.task  # expect B0E7274907A1644404FEF66B28DD6D85
```

- **Mirror (the same file):** `https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task`
- **Location:** the tracker looks for `weights/mediapipe/face_landmarker.task` by default. To use another path, pass `--model` to the tool, or `model_path=` in code.
- **Git:** `weights/` and `*.task` are in `.gitignore`.

## 4. Check it

```powershell
# numpy-only tests (also run in any venv with numpy)
python -m tests.test_code_packet
python -m tests.test_code_rate
python -m tests.test_code_arkit_to_flame
python -m tests.test_tracker_convert
python -m tests.test_tracker_fake_mediapipe

# webcam 0 for 20 s with a live overlay window (q quits); saves outputs\codes\webcam0.npz + .json
python tools\extract_code.py 0 --seconds 20 --show

# a video file, with an overlay video
python tools\extract_code.py path\to\clip.mp4 --overlay outputs\codes\clip_overlay.mp4
```

**Sign check, during the webcam run.** The window shows the camera image *un-mirrored*, so a head turn to your left moves towards the right of the screen.

| Do this | Expect |
|---|---|
| Turn your head to **your own left** | yaw > 0 |
| Look **down** | pitch > 0 |
| Tilt your head towards **your right shoulder** | roll > 0 |
| Close **your left eye** | the `eyeBlinkLeft` bar rises |
| Blink and wink a few times | the printed "L/R blink check" shows same-side > crossed, and L-R difference corr > 0 |

- **If an angle sign is wrong:** set `TrackerConfig(pose_signs=(...))` instead of changing the code, and tell Claude.
- **Feed the tracker the camera frame as captured,** not the mirrored selfie preview. If you must feed mirrored frames, use `--mirrored` or `mirrored_input=True`.

The tool also prints:
- tracker ms and fps;
- % of frames with no face;
- raw, entropy, arithmetic and zlib/lzma kbps;
- per-channel jitter.

## 5. Optional: ARKit → FLAME maps for the renderer

These are needed only by the FLAME renderers (GAGAvatar, LAM). They are not needed for the tracker. Both files are research-only.

```powershell
# PeizhiYan's MediaPipe -> FLAME 2020 maps (bs2exp/bs2jaw/bs2eye, ~23 kB); no licence file, research use only
git clone https://github.com/PeizhiYan/mediapipe-blendshapes-to-flame third_party\mediapipe-blendshapes-to-flame
python -c "from semface.code.arkit_to_flame import ArkitToFlame as A; print(A.load('third_party/mediapipe-blendshapes-to-flame/mappings'))"
```

**EMAGE's `mat_final.npy`** (ARKit 51 → FLAME 100 expression + 3 jaw):
- Download it by hand from the Google Drive folder `https://drive.google.com/drive/folders/1ukbifhHc85qWTzspEgvAxCXwn9mK4ifr`.
- Save it as `weights\arkit2flame\mat_final.npy`.
- Load it with `ArkitToFlame.load("weights/arkit2flame/mat_final.npy")`.
