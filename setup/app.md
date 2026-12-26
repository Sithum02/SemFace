# Setup: the SemFace conference app (laptop, Windows)

> **Laptop: use `setup/README.md` for the install order.** Do not install `opencv-python`. MediaPipe already provides `cv2` through `opencv-contrib-python`, and two OpenCV packages break each other. This file keeps the details and the server steps.

The app is `semface/app/`. It runs in its own venv at `D:\FYP\New folder\.venv`
(Python 3.11). Run these yourself in **PowerShell**. The folder name has a space,
so keep the quotes.

> **A guest laptop with only a git clone** (for example the friend's RTX 4060): GAGAvatar, its weights, the prebuilt rasterizer and `weights/refiner/student_base.pt` are not in git. Unzip the add-on pack (`tools/make_4060_job.py --zip` → `outputs/semface_4060_pack.zip`) into the clone, then run `powershell -ExecutionPolicy Bypass -File tools\setup_venv.ps1` there. It makes `.venv` with the pinned packages, and `tools\call_guest.ps1 -Server <host IP>` then works. A newer `student_base.pt` later comes by copy into `weights\refiner\`.

## 1. Create the venv (once)

```powershell
cd "D:\FYP\New folder"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If `Activate.ps1` is blocked, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## 2. Install the app's packages

These versions already run the same conference stack (aiortc, PySide6 and Opus)
on this laptop, in `D:\FYP\LivePortrait-encodec\.venv` (Python 3.11.3):

```powershell
pip install "aiortc==1.15.0" "cryptography<51" "aiohttp==3.14.3" "PySide6==6.12.0" "sounddevice==0.5.6" "soxr==1.2.0" "PyOgg==0.6.14a1" "numpy>=1.26" "Pillow>=10"
```

Notes:
- **PyOgg** must be pinned exactly (`==0.6.14a1`, a pre-release). It bundles
  `libopus` for Windows, so the voice path needs nothing else.
- aiortc pulls in `av`, `aioice`, `cryptography`, `pylibsrtp` and `pyOpenSSL` by itself. Keep
  **`cryptography<51`**: with 51.x aiortc 1.15's DTLS handshake never completes, so no datachannel opens
  (direct calls fall back to the TCP relay, and voice to the relay stays on the WebSocket). 50.0.2 with
  pyOpenSSL 26.5.1 works (25 Dec 2026; `tests/test_app_webrtc_stack.py` checks it).
- Install only **one** OpenCV package (`opencv-python`). Do not also install
  `opencv-python-headless`.
- The same list is in `semface/app/requirements.txt`, with lower bounds instead
  of pins: `pip install -r semface\app\requirements.txt`.
- The **local audio relay** (`python -m semface.server --fake-models`, which
  `tools\call_host.ps1 -Audio` starts) also needs librosa, on the host laptop only:
  `pip install "librosa==0.11.0"`. Without it the relay crashes at start-up.

## 3. Tracker and renderers (installed separately)

- `--tracker mediapipe` (the default) needs the MediaPipe tracker's packages.
  See the tracker's setup notes. Until they are installed, the app logs a
  warning and uses a synthetic face that moves by itself.
- `--renderer stub` (the default) needs nothing more. `--renderer gagavatar` and
  `--renderer lam` need torch, the third-party repos and the weights. See
  `setup/renderer.md`.

## 4. Check the install

```powershell
cd "D:\FYP\New folder"
.\.venv\Scripts\Activate.ps1
python -m semface.app.selftest
python -m pytest -q tests/test_app_codec.py tests/test_app_protocol.py tests/test_app_relay.py
python -m semface.app.client --list-devices
```

`selftest` should end with "All checks passed". Stage 3 (Opus) fails only if
PyOgg is missing. pytest is optional: `pip install pytest`. Each test file
also runs on its own, for example `python tests/test_app_codec.py`.

## 5. Reaching the GPU server (relay)

The relay (translation) server runs on the university GPU machine, which has a public address: connect to it
directly, with the token the relay was started with (25 Dec 2026: TCP and UDP both reach it from home networks):

```powershell
python -m semface.app.client ... --relay ws://192.248.10.120:8770/v1/conf --translate-token <token> --speaks en --hear es
```

The voice then moves from the WebSocket to a WebRTC (UDP) datachannel by itself ("Voice: WebRTC" in the call
window): a late packet is dropped instead of holding up the ones behind it. This needs `cryptography<51` (section
2); with 51.x no WebRTC channel ever opens and the voice silently stays on TCP.

Only if the port is blocked, use an SSH tunnel (TCP only, so add `--voice-transport ws`) in a separate window:

```powershell
ssh -N -L 8770:127.0.0.1:8770 <user>@<gpu-server>
```

and `--relay ws://127.0.0.1:8770/v1/conf`.

How to run a call: `semface/app/README.md`.
