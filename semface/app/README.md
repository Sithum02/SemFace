# SemFace conference app

Adapted from the team's fomm_conference app (`D:\FYP\FOMM\fomm_conference`).
The infrastructure is kept as it was: signaling, the WebRTC full mesh, Opus
through the relay server, the A/V-sync jitter buffer, captions, the lobby and
the call grid. The FOMM codec is removed. In its place:

| | fomm_conference | SemFace app |
|---|---|---|
| Sent once | 1 portrait JPEG | **3–5 reference frames** (enrollment), as JPEGs |
| Sent per frame | 130 B of FOMM keypoints + Jacobians | **74 B SemanticCode** (pose + 52 ARKit blendshapes; header only when there is no face) |
| Sender runs | InsightFace crop + FOMM keypoint detector | the MediaPipe tracker (`semface/tracker/`) |
| Receiver runs | FOMM generator | a `Renderer` (`--renderer stub/gagavatar/lam`) |
| Translated speech | voice only | voice **+ audio-driven mouth** ('M' packets) merged into the face |

Install: `setup/app.md`. All commands below are PowerShell, run from the repo root:

```powershell
cd "D:\FYP\New folder"
.\.venv\Scripts\Activate.ps1
```

## Files

| file | what it does |
|---|---|
| `client.py` | the participant: threads, peers, render loop, HUD, CLI |
| `codec.py` | `SenderCodec` (frame → tracker → packet) and `ReceiverCodec` (packets + mouth → renderer) |
| `protocol.py` | datachannel framing: the multi-frame reference set ('B' blobs) |
| `peer.py` | one WebRTC connection: datachannels ctrl / blob / motion |
| `signaling.py` | room signaling server and client (port 8765, `GET /rooms`) |
| `audio_relay.py` | Opus to and from the relay server; routes 'V' voice and 'M' mouth per speaker |
| `media.py` | camera, looping video file, mic, speaker mixer, A/V sync, jitter buffer |
| `opus_codec.py` | Opus 24 kHz / 20 ms |
| `ui.py` | lobby (with enrollment) and call window (PySide6) |
| `selftest.py` | offline checks |
| `_fallbacks.py` | stand-ins used **only** if `semface.code.packet`, `semface.render` or the tracker can't be imported |

## Run: two clients on one Windows machine, without the relay

Three PowerShell windows, each activated as above.

```powershell
# 1. signaling server
python -m semface.app.signaling

# 2. Alice: a looping video stands in for the webcam, frames of it are her reference
python -m semface.app.client --room demo --name Alice --video clip.mp4 --reference-from-video --no-audio --stun

# 3. Bob: no camera (listen-only), one or more photos as his reference
python -m semface.app.client --room demo --name Bob --camera -1 --reference me_neutral.jpg me_smile.jpg --no-audio --stun
```

- Bob's window shows Alice's face redrawn from her ~74-byte codes. Alice sees
  Bob's reference frame (he sends no motion).
- `--stun` with no value turns STUN off. That is right for two clients on one
  machine or one LAN. Leave it out across networks.
- Use the webcam instead of a file: drop `--video …` (`--camera 0` is the default).
- No MediaPipe yet? Add `--tracker synthetic` and the face moves by itself.
- Without `--reference` (or `--reference-from-video`) the **lobby** opens.

## Run: with the relay server (translation + mouth)

1. Open the SSH tunnel to the GPU server (`setup/app.md` §5) and start the relay
   server there.
2. Start the signaling server as above. Then:

```powershell
# Alice speaks English; her voice comes from the mic, her face from the clip
python -m semface.app.client --room demo --name Alice --video clip.mp4 --reference-from-video --speaks en --hear original --voice-transport ws --stun

# Bob hears everyone in Spanish
python -m semface.app.client --room demo --name Bob --camera -1 --reference me.jpg --speaks es --hear es --voice-transport ws --stun
```

- The relay URL defaults to `ws://127.0.0.1:8770/v1/conf` (the tunnel). Change
  it with `--relay ws://host:8770/v1/conf` or in the lobby.
- On one machine both clients open the same mic and speakers. Wear headphones,
  or the translated voice comes back into the mic.
- When Bob hears Alice translated, her tile shows the caption and
  `mouth from audio 100%`. The lips follow the translated voice, while her
  eyes, brows, head and smile still come from her video.

## Enrollment (lobby)

Press **Capture poses**. The preview shows one prompt at a time:

1. neutral face, look into the lens
2. smile showing your teeth
3. turn your head a little to your left
4. turn your head a little to your right
5. optional: open your mouth wide, "aah"

Press Space for the first pose; the next three follow by themselves after a
3-second countdown each. After pose 4 you can capture "aah" or press **Done**.
**Done** appears once 3 poses are captured; Esc cancels before that. The frames
are saved in `%USERPROFILE%\.semface_app\captures`. Instead of capturing, you
can use **Choose files…** (pick 1–5 images, neutral first) or an example.

With `--video`, the lobby captures the poses from the clip.

During the call, **I** picks a new set of image files. It is sent to everyone,
and to anyone who joins later.

## Call controls and HUD

`P` self preview (your face drawn by the renderer, as others see it) · `V` your camera
vs your avatar · `I` change reference · `R` send a keyframe · `S` snapshot to
`outputs/` · `Q` leave.

- **Header:** motion kbps **we send**, counted as our packets' bytes (header + payload,
  with the bytes per packet and packets per second) plus Opus kbps, once per
  stream.
- **Your tile:** fps sent, motion kbps, tracker ms, self-render fps and ms.
- **Each remote tile:** received motion and audio kbps, rendered fps, render ms,
  lost packets, **A/V drift** (rendered code's t_ms minus the audio playhead), and
  `mouth from audio N%` while translated mouth is in use.

## How the codec works (`codec.py`)

**Sender, per frame.** The tracker gives a `SemanticCode`; its `t_ms` is replaced
by the capture time on the clock the audio uses; then it goes into
`semface.code.packet.encode`. Flags:
- keyframe on the first packet, after the face comes back, when a peer joins, and on `R`;
- no-face: one header-only packet when the face is lost, then one per second.

**Receiver, per peer.**
- `set_reference(frames)` → `renderer.build` (one shared renderer and lock for all peers).
- Codes wait in the jitter buffer until the peer's **audio playhead** reaches their `t_ms`.
- `frame_for(t)` takes the newest code that is due and samples the 'M' mouth track at
  the same `t` (linear interpolation).
- It then replaces the 22 speech-articulation channels (`SemanticCode.with_mouth`).
  Mouth-emotion (smile, frown, dimple, cheek puff) and upper-face channels stay
  from the webcam.
- Mouth data **fades in over 50 ms**. When no mouth sample is newer than
  **150 ms**, the mouth **cross-fades back to the webcam mouth over 150 ms**.
- Mouth-only changes re-render at most every 33 ms.
- Without any audio from a peer, the newest code is drawn and the mouth is not merged.

## Wire formats

Peer-to-peer datachannels (`peer.py`):

| id | channel | delivery | carries |
|---|---|---|---|
| 1 | ctrl | reliable, ordered | JSON hello (name, renderer) / bye |
| 2 | blob | reliable, ordered | the reference set |
| 3 | motion | unreliable, unordered | 'S' SemanticCode packets |

Reference set, one chunk at a time (`protocol.py`):
`'B' | version 2 | set_id u8 | index u8 | count u8 | chunk u16 | total u16 | ≤8 KiB`.
A new `set_id` drops a half-received older set.

Relay voice channel (WebSocket, or WebRTC to the server). The format is defined by
`semface/server/protocol.py`:
- up: `'U' <BBHI` + Opus
- down 'V': `<BBBBHI` + speaker id + Opus, flag bit 0 = translated
- down 'M': the 30-byte mouth packet + speaker id + id_len (one byte)

'M' is stamped on the translated audio's `t_ms`, the same axis as the 'V'
packets it goes with.

## Tests

```powershell
python -m semface.app.selftest                    # wire, A/V sync, Opus, codec (stub)
python tests/test_app_codec.py                    # mouth merge + cross-fade, jitter, sender flags
python tests/test_app_protocol.py                 # multi-frame reference reassembly
python tests/test_app_relay.py                    # 'V'/'M' routing to the right speaker's face
```

The three test files need only numpy (and Pillow for the stub). They also run under pytest.

## Known limits

- With `--video`, the voice still comes from the microphone, not from the clip's
  soundtrack.
- Changing the reference mid-call takes image files; capturing new poses works
  only in the lobby.
- The renderer is shared and locked. While a newcomer's avatar is being built
  (about 1 s for neural renderers), the other tiles pause.
- `R` sends a keyframe. Nothing recalibrates on the receiver: SemanticCodes are
  absolute, not relative to a neutral frame as in FOMM.
