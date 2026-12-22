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
| `ui.py` | lobby (with enrollment and the avatar gallery), styles, saved preferences |
| `theme.py` | the light (default) and dark colours and the style sheet; `ui.apply_theme()` switches every open window at once |
| `callview.py` | the call window: tiles, layouts, floating self view, dock, stats, chat/transcript panel |
| `settings.py` | the settings dialog and device lists |
| `avatars.py` | the avatar gallery (your saved avatars and refiners) |
| `wizard.py` | "Create my avatar": photo, then `train.refiner.personalize` with progress |
| `expression.py` | expressiveness, eye contact, idle presence, code interpolation (smooth motion) |
| `backgrounds.py` | studio backgrounds, made procedurally; only the name is sent |
| `dsp.py` | echo cancellation and noise suppression (pure numpy, ~0.5 ms per 20 ms chunk) |
| `motion.py` | Natural motion (the displayed face follows the received one like a real head) and the bad-network simulator |
| `recording.py` | call recording (what crossed the wire) and its reader; `tools/replay_call.py` renders it |
| `selftest.py` | offline checks |
| `headless.py` | `--headless`: the call without a window; logs stats, saves frames, writes a JSON summary |
| `_fallbacks.py` | stand-ins used **only** if `semface.code.packet`, `semface.render` or the tracker can't be imported |

Motion bundling is in `semface/code/bundle.py`.

## Run: the real call on two laptops (RTX 2050 + RTX 4060)

Verified on one laptop on 7 Dec 2026, with the guest run exactly as the 4060 kit runs it (`outputs/app_smoke/kit_guest_loopback/`). The two-laptop call itself has not been run yet.

Scripts: `tools\call_host.ps1`, `tools\call_firewall.ps1`, and `tools\call_guest.ps1` (the guest, run from its SemFace folder: a git clone plus the add-on pack, see `setup/app.md`; the old kit's `call_4060.ps1` forwards to it). They do what is written below. Both pass an avatar, which skips the lobby: add `-Lobby` to open it first (name, room, avatar). The host's client always uses its own signaling server (`ws://127.0.0.1:8765/ws`), not a saved lobby choice.
The kit's `repo\` folder can be turned into a git checkout, so the guest gets code updates with `git pull` (steps in the kit's `README_CALL.md`).

**0. Same network.** Put both laptops on the same Wi-Fi or phone hotspot.
- On laptop 1, run `ipconfig` and note the Wi-Fi IPv4 address: `<L1_IP>`, e.g. `192.168.43.20`.
- Its first three parts are the prefix for `--ice-ip`, e.g. `192.168.43.`. Use the same prefix on both laptops.
- `--ice-ip` keeps ICE away from the VPN, Tailscale, Hyper-V and VMware adapters that laptop 1 has.

**1. Firewall.** Once, in an **administrator** PowerShell, on **both** laptops, in the folder that holds `.venv`:

```powershell
$base = & .\.venv\Scripts\python.exe -c "import sys; print(sys._base_executable)"
New-NetFirewallRule -DisplayName "SemFace venv python" -Direction Inbound -Action Allow -Profile Any -Program (Resolve-Path .\.venv\Scripts\python.exe).Path
New-NetFirewallRule -DisplayName "SemFace base python" -Direction Inbound -Action Allow -Profile Any -Program $base
# laptop 1 only: signaling 8765 and relay 8770
New-NetFirewallRule -DisplayName "SemFace ports" -Direction Inbound -Action Allow -Profile Any -Protocol TCP -LocalPort 8765,8770
# afterwards, on both:  Remove-NetFirewallRule -DisplayName "SemFace*"
```

- A Python 3.11 venv's `python.exe` re-launches the base interpreter, so both executables need the rule.
- Hotspots come up as "Public" networks, hence `-Profile Any`.
- To check from laptop 2: `Test-NetConnection <L1_IP> -Port 8765`.

**2. Laptop 1 (RTX 2050, this repo, the host).** Open three PowerShell windows in `D:\FYP\New folder`, each with `.\.venv\Scripts\Activate.ps1`:

```powershell
python -m semface.app.signaling                 # 1: signaling, 0.0.0.0:8765
python -m semface.server --fake-models          # 2: optional audio relay, 0.0.0.0:8770 (no GPU, no translation)
python -m semface.app.client --room fyp --name Sithum --renderer gagavatar --stun --ice-ip 192.168.43. `
    --relay ws://127.0.0.1:8770/v1/conf --voice-transport ws --hear original     # 3: the client
```

- The lobby opens for enrolment, with neutral calibration on the neutral pose.
- With `--renderer gagavatar` the client then **tracks your neutral frame itself** (`--send-tracked`, on by default). It sends the tracked parameters (~35 KB, once) with the JPEG, so laptop 2 needs no face tracker.
  - The first time this takes 1–3 minutes on the loading screen and needs ~2.8 GB of VRAM. After that it is cached.
- `P` toggles your self-preview. While a remote face is being drawn, it is limited to 4 fps and to a third of the GPU.
- `--no-preview-self` gives the whole GPU to laptop 2's face.

**3. Laptop 2 (RTX 4060, the kit).** It has no GAGAvatar_track, so it appears as a pre-tracked identity driven by its own webcam:

```powershell
cd C:\semface_kit\repo
$env:TORCH_HOME = "C:\semface_kit\torch_home"
..\.venv\Scripts\python.exe -m semface.app.client --room fyp --name Friend --renderer gagavatar `
    --avatar ..\refs\s42_tracked.pt --signaling ws://<L1_IP>:8765/ws --stun --ice-ip 192.168.43. `
    --relay ws://<L1_IP>:8770/v1/conf --voice-transport ws --hear original
```

- There is no lobby. The neutral face is measured on your first second of camera, so look at the screen with a relaxed face.
- Laptop 1 shows s42 moving like you, and laptop 2 shows laptop 1's real face.

**Without audio:** replace the last three flags with `--no-audio` on both laptops and skip window 2. Then nothing needs PyOgg, sounddevice or the relay. With audio, both people should wear headphones.

**Later, through the GPU server:** run the relay there (`setup/app.md` §5) and point `--relay` at it, with an SSH tunnel and `ws://127.0.0.1:8770/v1/conf`. Translation then works with `--hear es` and the like.

**The 4060 laptop's packages,** beyond torch/torchvision/numpy/pillow/av/tqdm, pinned to the RTX 2050 venv. All are prebuilt Windows wheels, so no build tools are needed. Never also install `opencv-python`.

```
pip install aiortc==1.15.0 aioice==0.15.1 aiohttp==3.14.3 cryptography==51.0.1 pyOpenSSL==26.5.1 pylibsrtp==1.1.0 PySide6==6.12.0 mediapipe==0.10.35 opencv-contrib-python==5.1.0.95 sounddevice==0.5.6 PyOgg==0.6.14a1 soxr==1.2.0
```

MediaPipe needs only that package and `weights/mediapipe/face_landmarker.task` (3.7 MB). PyOgg ships `opus.dll`.

**If the direct link fails, the call goes through the host (`--transport`, 7 Dec).**
- The first real two-laptop call (RTX 2050 + the friend's RTX 4060) failed: signaling worked and each side saw the other join, but the WebRTC link went to "failed". The cause on the guest's network or firewall is unknown; the console logs were not kept.
- Now, with `--transport auto` (the default), a peer whose channels are not open within 10 s, or whose connection fails, switches both sides to a relay. The same three channels go through the signaling websocket (TCP, via the host): `NeuralPeer.use_relay`.
  - The log says `relaying the call through the signaling server`.
  - The rest of the app does not change.
  - Measured on one laptop with the direct link broken on purpose (`--ice-ip 10.254.254.`): the switch came at 10 s, then 24.9 fps, 0 skipped, latency 120 ms, the same as direct.
- `--transport relay` skips the direct link (no 10 s wait). `--transport direct` never falls back.
- Both laptops need this `peer.py`. A peer with older code ignores the relay and stays unconnected.

**If the call stays at "connecting…" (with `--transport direct`):**
- Check the firewall rules first, then the `--ice-ip` prefix.
- Both laptops need this version of `peer.py`. With cryptography ≥ 46 (OpenSSL 3.5+) aiortc 1.15 offers DTLS 1.3, whose 1.6 KB ClientHello it truncates to 1500 bytes, so the handshake never finishes. `peer.py` pins DTLS 1.2.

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

Press **Take photo**, relax your face and look into the lens, then press Space:
one photo is taken after a 3-second countdown (Esc cancels). It is saved in
`%USERPROFILE%\.semface_app\captures`. Instead, you can use **Choose photo…** or
an example.

One photo, because that is all the face uses: GAGAvatar builds the 3D head from
one photo, and the neutral calibration reads the same photo. Until 14 Dec 2026
the lobby took five poses (neutral, smile, left, right, "aah"); the other four
were sent to every peer but never used.

With `--video`, the lobby takes the photo from the clip.

During the call, **I** picks a new set of image files. It is sent to everyone,
and to anyone who joins later.

## Call controls and HUD

**Green room.** The call window opens before you join: your own face (avatar or
camera), who is already in the room, and the dock with mic, camera, avatar,
Settings, **Join now** (`J` or Enter) and Leave. Nothing is sent until you join.
`--no-green-room` joins at once.

**Keys in the call** (each is also a dock button or a menu entry):

| key | does | key | does |
|---|---|---|---|
| `M` | mute / unmute | `T` | chat panel (badge: unread messages) |
| `C` | stop / start the camera (others see you idle: blinks, breathing) | `L` | layout: grid, spotlight, sidebar |
| `V` | your tile shows your avatar or your camera | `P` | settings (devices, mic meter, echo, noise, avatar, display) |
| `A` | change avatar: your saved avatars, **Create my avatar…**, or images | `D` | statistics panel (More) |
| `E` | reactions menu; `1`–`6` send one directly | `Y` | transcript panel (More) |
| `H` | raise / lower your hand | `R` | record the call / stop (More) |
| `K` | captions (with the relay) | `F` | full screen (More) |
| `N` | reset your neutral face: 3 s countdown, then measured (More) | `S` | snapshot to `outputs/` (More) |
| `G` | **Natural motion** on / off (dock button, blue = on) | `Esc` | leave the message box, or full screen |
| `Q` | leave | `B` | dark mode / light mode (More) |

Double-click a tile to pin it as the large face (spotlight and sidebar);
otherwise the large face follows whoever is speaking. Your own tile floats as a
picture-in-picture: drag it to any corner, and use its small button to switch
between your avatar and your camera.

**Settings** (`P`) apply while the call runs and are saved for next time:
camera, microphone (with a level meter), speaker (with a test sound), **echo
cancellation** and **noise suppression** (`dsp.py`), expressiveness (50–160 %),
background, eye contact, theme (light / dark), smooth motion (auto / 60 fps / off), idle presence
for cameras that are off, and join/leave sounds.

**Light and dark mode.** The app opens in light mode. Switch at any time with the sun / moon button at
the top right of the lobby, **More → Dark mode** (`B`) in a call, or Settings → Display → Theme; the
change applies at once and is remembered. `--theme dark|light` (or `SEMFACE_THEME`) overrides the saved
choice for one run. Names, captions and badges drawn over the video stay light on a dark band in
both themes, so they read on any face.

**Natural motion** (`G`, `motion.py`; on by default, saved). With it on, no face is drawn straight from the codes as they arrive. Each face is a displayed state that follows them like a real head: about 30 ms behind (the receiver reads 30 ms ahead in its buffer, so lips stay in sync), within human speed and acceleration limits. Through a short gap the motion carries on and slows down. A lost face, a long stall or a camera turned off is held in its last pose, alive: breathing, blinks, a slight sway, and the mouth moving with the voice. When the real face returns, the display glides to it (a 60 deg turn takes ~0.5 s, easing in and out) before showing it. With the camera off for over 5 s, the head settles to face the viewer. Off: codes are drawn as they arrive, with no delay. Measured with real recorded head motion through a simulated bad network (`tools/eval_natural_motion.py`): largest frame-to-frame jump 10.7 deg → 1.9 deg, frozen frames 4.6 % → 0, at a cost of 0.7 → 1.1 deg mean angle error. **Simulate a bad network** (Settings, Demo; `--netsim`) drops 20 % of the motion you receive and adds 0.3–0.6 s stalls, so the difference shows on a good network too.

**Chat and transcript** (`T`, `Y`). Chat goes peer to peer on the ctrl channel;
each receiver translates it into the language it hears through the relay (the
original is shown under it). The transcript collects the relay's captions and
the chat in time order; **Export…** saves it as Markdown.

**Recording** (`R`, or `--record [FILE]` from the moment you join). It records
what crossed the wire, not pixels: reference sets, motion messages, voices (Opus)
and mouth packets, about 0.4 MB a minute for two people
(`semface/app/recording.py`, `outputs/recordings/*.semrec`). Everyone in the
call sees the REC badge. `python tools/replay_call.py FILE` renders it as an MP4
with any renderer (`--info` shows what is in it and its size against 720p video).

**Header:** room chip (click to copy the invite), REC, the face bitrate badge
(our motion kbps against HD video), call timer and people count. **Tiles:** name,
mute, hand, signal bars, speaking glow, reactions, captions. **Statistics** (`D`):
for you, codes and messages per second, motion and audio kbps, the echo
canceller's state (echo cut in dB and the delay it locked on); for each peer,
received kbps, direct or relayed, render ms, latency, lost and skipped codes,
A/V drift and how much of the mouth comes from translated audio, each with a
60 s graph.

## Outfits

The **Outfit** button (shirt icon, beside Change avatar; also in Settings, under Your avatar) puts your avatar in another top, before or during a call. The tops are the photos in `weights/wardrobe/` (private, never in git); the file name is the menu name. Use a front-facing photo. If it shows the shoulders (a blazer: at least 3.5 face widths across), the avatar is framed wider to fit them, with a smaller head; a close crop gives a collar only. Only the laptop choosing the outfit needs the photos. Every laptop that draws the avatar needs `weights/mediapipe/selfie_multiclass_256x256.tflite` ([Google's multiclass selfie segmenter](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite)): the others receive the dressed picture like any change of avatar, and use the model to keep its clothes still while the head turns (without it, the collar and shoulders turn with the head). Code: `semface/render/wardrobe.py`.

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
| 3 | motion | unreliable, unordered | 'S' SemanticCode packets, or 'R' / 'Q' bundles of N of them (`--bundle N`, `--bundle-format`); with `--voice-path p2p`, the voice too ('O', below) |

### Peer-to-peer voice (`--voice-path p2p`, 15 Dec 2026)

Without translation the voice does not need the relay. With `--voice-path p2p` (what `call_host.ps1 -Audio` and
`call_guest.ps1 -Audio` use) it travels straight to the others on the motion channel, next to the face codes, stamped
with the same capture clock (`voice_p2p.py`):

- **Message:** `'O'` | version 1 | seq u16 | t_ms u32 | n u8 | n × (len u16 | Opus packet). Two 20 ms Opus frames
  per message (24 kbps); frame i is seq + i, captured at t_ms + 20 i.
- **Receiver:** reorders, waits for a missing frame up to the jitter allowance (or until the speaker is about to run
  dry), then conceals it with Opus PLC. The allowance (40–200 ms) covers the voice's arrival spread *and* how much
  later the face codes arrive (a bundle of 3 leaves ~80 ms after its first code): the face is drawn at the voice's
  playhead, so a voice played earlier would skip the codes still on their way. Silence is added at a talk spurt from
  an empty queue, or in a pause when the allowance grows; pause frames are left out when a late burst put the queue
  more than a message above it; a larger backlog is shed (`media.shed_backlog`).
- **Hello:** `"voice_p2p": 1` (can take 'O'), `"audio": "p2p-opus"` (sends it). Older clients ignore 'O' messages;
  a p2p client warns when a peer can't hear it, or sends its voice through a relay it does not use.
- **No translation, no relay:** `--hear` is ignored (original voices). Translation still needs the relay
  (`call_host.ps1 -Relay`). `-Audio -RelayVoice` keeps the old relay path. No new firewall rules: it is the same
  WebRTC link as the face.

Measured (`outputs/app_smoke/p2p_voice_15dec/`, two headless clients on one laptop, stub renderer, public clips and
FLEURS speech, 60 s): voice heard **127–139 ms** after capture (p50; p95 130–147), face drawn **113–121 ms** after
(p50), 1–2 % of the face codes skipped (42 % before the allowance waited for the face), 0 frames concealed. Wire per
direction ~75 kbps (DTLS counters): voice ~37 kbps with headers + ~19 kbps of SACKs for the other side's voice, face
~10–12 kbps. Offline, with the same receiver and playout on 60 s of speech (`tools/voice_p2p_sim.py`): Wi-Fi-like
jitter (5 ms + exp. 8 ms, 1 % loss) 117 ms p50 / 124 p95, 1.3 % concealed, no gaps; a bad hotspot (10 + exp. 20 ms,
3 % loss, 2 % spikes of 150 ms) 177 / 259 ms, 5 % concealed; 0.4 s stalls every 4 s with 5 % loss 270 / 480 ms.

The reference set may end with a **tracked-avatar item**:
- layout: `b"SFAV"` | version 1 | `.npz` with `image_jpeg`, `shapecode[300]` and `transform_matrix[3x4]`;
- it is GAGAvatar_track's output for the sender's neutral frame, so the receiver calls `build_from_tracked` and needs no tracker;
- it is loaded with `allow_pickle=False`, and receivers whose renderer cannot use it ignore it.

### Bundling and what goes on the wire

aiortc puts every datachannel message in its own SCTP packet, DTLS record and UDP datagram. Per message, on IPv4:
- forward: SCTP 12 + DATA chunk 16 (padded to 4) + DTLS 13 + AES-GCM 24 + UDP 8 + IP 20 = **93 B + the message**;
- back: a **93 B SACK** for every message.

The sources are in `semface/code/bundle.py`. A 74 B packet at 25 fps therefore costs about 3.7× its own size. `--bundle N` (default 3) sends N consecutive codes per message:
- the 'Q' format is a 9 B header, then for each code its dt, flags and a body;
- bodies after the first are delta-coded with Exp-Golomb, ~20 B instead of 64.
- **'R' (default since 7 Dec 2026)** has the same 9 B header, with a table tag in place of the version byte, then one range-coded stream (`semface/code/static_coder.py`):
  - the probabilities are **frozen tables** fitted by `tools/fit_motion_tables.py`. Since 10 Dec 2026 two sets ship, and a receiver decodes a bundle with whichever its tag names: `motion_r2.npz` (tag 167, the default; 6.7 KB; 1.08 M codes from 342 public HDTF train clips, −9.4 % bits at N=3 on the 54 HDTF test clips) and `motion_r1.npz` (tag 88; 5.6 KB; 1,313 webcam codes; what clients before 10 Dec hold);
  - nothing adapts across messages, so every bundle still decodes on its own;
  - there are separate tables for intra pose, intra blend, pose deltas (first and second order) and blend deltas (by the previous value);
  - decoding gives the same packets, byte for byte, as 'Q';
  - a lone code is wrapped too: about 38 B instead of 74.
- Peers announce `motion_formats`, `motion_tables_known` (every tag they decode, preferred first) and `motion_tables` (one tag, for clients before 10 Dec, which compare it with their own: newer clients announce the legacy tag 88 there, so an older peer still sends them 'R'). A sender codes with its default tables for peers that hold them, re-codes with tables both hold for the others (an older peer gets tag 88), and re-codes as 'Q' for peers without 'R' (the 4060 kit built before 7 Dec). `--bundle-format Q` turns 'R' off.

The receiver plays bundles out at their capture cadence (`media.VideoPlayout`). Every code therefore arrives **(N−1) × 40 ms later at 25 fps**, and no frame is skipped. Single 'S' packets are still accepted, so `--bundle 1` matches older clients.

Without audio the render loop aims at the playout playhead itself (`media.render_aim`). It looks ahead only by the part of a render that exceeds a frame period, so only a GPU that cannot keep up looks ahead. Before 7 Dec it looked a whole render time ahead (plus 10 ms of slack), which made each bundle's second code due the moment the bundle landed. The first code was then never drawn: 1 of 3 codes was lost with the student refiner and 2 of 3 with the teacher. Measured live on the RTX 2050 (GAGAvatar receiver, headless, 25 codes/s from `d11_512.y4m`, 60 s, `outputs/app_smoke/live_*`):

| receiver | before | after |
|---|---|---|
| student refiner, N=3 | 16.7 fps, 1/3 of codes skipped | **24.9 fps, 0 skipped**, latency p50 124 ms |
| student refiner, N=1 | – | 25.0 fps, 0 skipped, 44 ms |
| teacher, N=3 | 8.3 fps | 9.6 fps (GPU-bound), 172 ms |

Measured between two headless clients on one laptop, 25 codes/s from `d11_512.y4m`, stub renderers, 40 s windows (`outputs/app_smoke/wire_n*/`):
- "measured on wire" is the DTLS transport's own byte and datagram counters plus 28 B of UDP/IP per datagram;
- latency is from capture to rendered (same clock).

| N | msg/s | bytes/msg | packets kbps | payload kbps | on wire A→B | SACKs B→A | **total on wire** | latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| 1 | 24.8 | 74 | 14.7 | 14.7 | 35.4 | 20.3 | **55.7** | 36 / 65 ms |
| 2 | 12.5 | 107 | 14.8 | 10.7 | 21.9 | 11.2 | **33.1** | 60 / 79 ms |
| 3 | 8.3 | 138 | 14.8 | 9.2 | 17.4 | 8.0 | **25.4** | 90 / 117 ms |
| 5 | 5.0 | 202 | 14.8 | 8.1 | 13.7 | 5.6 | **19.3** | 165 / 197 ms |
| 3, no delta | 8.3 | 209 | 14.8 | 14.0 | 22.3 | 8.1 | **30.4** | 92 / 118 ms |

- The header model agrees with the counters: at N=1 it predicts 52.1 kbps against 55.7 measured. The rest is the ctrl channel's clock pings and SCTP heartbeats.
- Codec bitrates in the report count payload only, as codec bitstreams do. The arithmetic-coded rate (`semface/code/rate.py`) is lower still.

**'Q' against 'R'** (7 Dec 2026). Same set-up: 25 codes/s from `d11_512.y4m`, stub renderers, CPU only, 45 s windows (`outputs/app_smoke/rwire/`, N=1 re-run back to back in `rwire2/`). Another job was loading the machine, so latencies are noisier than above.

| format | N | msg/s | bytes/msg | payload kbps | on wire A→B | SACKs B→A | **total on wire** | latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| Q | 1 | 25.0 | 74 | 14.8 | 35.6 | 20.4 | **56.1** | 28 / 38 ms |
| R | 1 | 25.0 | 45 | **9.0** | 29.7 | 20.4 | **50.1** | 25 / 33 ms |
| Q | 2 | 12.4 | 107 | 10.6 | 21.8 | 11.1 | **32.9** | 80 / 115 ms |
| R | 2 | 12.3 | 71 | **7.0** | 18.1 | 11.0 | **29.0** | 75 / 101 ms |
| Q | 3 | 8.0 | 139 | 8.9 | 16.8 | 7.8 | **24.6** | 120 / 156 ms |
| R | 3 | 8.3 | 95 | **6.3** | 14.4 | 8.0 | **22.4** | 102 / 107 ms |
| Q | 5 | 5.0 | 202 | 8.1 | 13.7 | 5.6 | **19.2** | 189 / 201 ms |
| R | 5 | 5.0 | 142 | **5.7** | 11.3 | 5.5 | **16.8** | 183 / 189 ms |

- **10 Dec, default tables tag 167 (public HDTF fit), N=3, same set-up** (`outputs/app_smoke/rtables_10dec/`): 86.4 B per message, **payload 5.75 kbps** against 6.33 with tag 88 (−9 %), on wire A→B 13.9 kbps, 0 lost, latency p50 110 ms.
- 'R' cuts the payload by 29–39 %. The on-wire total falls by only 2–4 kbps, because the per-message headers and SACKs (~186 B) dominate.
- Coding costs ~0.2 ms per 3-code bundle each way in pure Python, so latency does not change.
- Offline, on held-out codes, 'R' needs 185 bits per code at N=3 against 323 for 'Q' (161 against 273 at N=5); `tools/fit_motion_tables.py` prints the table. Live d11 codes cost a little more than offline, because the app calibrates on one reference frame.

## Frame rate: where it is lost (measured 8 Dec 2026, RTX 2050 laptop)

- **The camera was the cap.** Through DirectShow, the backend used until 8 Dec, the laptop webcam delivered **16.7 fps** at 640×480, whatever was asked (fps 30, MJPG). In dim light it delivers less, and the user's evening recording is 10 fps. Through Media Foundation it delivers **30.1 fps** at the same brightness. Codes can only be sent as fast as the camera delivers, so this capped the whole call.
  - `CameraReader` now uses MSMF first (hardware transforms off: it opens in 0.9 s, against 2.8 s with them on and 1.6 s for DirectShow) and falls back to DirectShow. It asks for 30 fps.
  - Flags: `--camera-backend auto|msmf|dshow`, `--camera-fps`. The camera's delivered fps is in the HUD ("camera N fps") and in the headless JSON (`camera_fps`).
- **The renderer keeps up.** One process doing a real call's work (tracking its own 25 fps clip, sending, drawing the peer with GAGAvatar + the student, self-preview on) draws the peer at **25.0 fps**: render 30 ms p50 / 32 ms p95, 0 skipped, latency 121–132 ms (`outputs/app_smoke/fps_call_*`). The self-preview does not slow it.
- **Videos are not the call.** Until 8 Dec, `tools/demo_video.py` rendered with the teacher (~83 ms, "12 fps" on the frame). It now uses the student by default, like the call (`--refiner teacher` for the old behaviour).
- **Other GPU jobs** on the same laptop (training, evaluation) slow the render several-fold. Keep the GPU free during calls.
- **Capture pacing** (fixed 8 Dec, evening). The capture loop polled the camera on a fixed 1/`--fps` tick. Simulated against a 30 fps camera (`tests/test_app_frame_pacer.py` has the new behaviour), that sent **25/s with uneven gaps** at the old default `--fps 25`, and only **21.7/s at `--fps 30`**: a tick just before a frame arrives misses it. `FramePacer` now sends every new frame, at most `--fps` a second (a frame may go half a period early). Each code is stamped with its frame's arrival time, not the moment the loop read it. **`--fps` now defaults to 30.**
- **Receiver frame on a free RTX 2050** (student "base", 8 Dec; `semface/render/gagavatar.py`):

  | stage | before | now |
  |---|---|---|
  | FLAME + camera | ~3 ms | 2.5 ms |
  | Gaussian splat | ~12 ms | 7.9 ms |
  | student refiner | 8.5 ms | 8.5 ms |
  | copy to host | 0.4–1.1 ms | 0.4 ms |
  | **frame** | **24.6 ms** | **~20 ms** |

  - **Never-drawn Gaussians are dropped at build time** (`prune_invisible`, on by default). The rasterizer skips any Gaussian whose alpha is below 1/255, and alpha never exceeds opacity. So the 45–55 % of GAGAvatar's 180,255 Gaussians with opacity < 1/255 never touch a pixel. Frames are bit-identical (150 frames × 3 faces, max difference 0).
  - The head-rotation camera is built on the CPU. On the GPU it was ~20 tiny kernels for one 3×3. Frames differ by at most 1 level in 0.5 % of pixels (71 dB).
  - The student alone is 7.9 ms (base) / 8.4 ms (base5) on a free 2050. The older "15.4 ms" was measured with another job on the GPU. channels_last is slower (8.7 ms); a CUDA graph saves 0.3 ms.
  - In the one-process call load above (25 fps clips): render **24.2 ms p50 / 26.7 p95**, against 30 / 32 before.
  - **At 30 fps** (both sides fed 30 fps clips, `outputs/app_smoke/fps_call_30`): the 2050 draws the peer at **29.95 fps** from 30.0 codes/s. Render is 24.2 ms p50 / 26.2 p95, latency p50 124 ms, 5 codes skipped in the window. Payload goes from 4.57 kbps at 25 codes/s to **5.68 kbps** at 30 (on-wire estimate 10.5 → 13.2). `--fps 25` keeps the lower rate.

## Personal refiner (`--my-refiner`)

A student fine-tuned on your own face draws you much closer to GAGAvatar's full-quality refiner. Trial on an unseen face: 26.1 → 31.5 dB, ArcFace 0.85 → 0.92 (`train/refiner/README.md`, "Personal refiner").
- Make it once with `python -m train.refiner.personalize --reference me.jpg --name me` (~14 min on the RTX 2050). Use a sharp, well-lit, frontal photo with a relaxed mouth: the avatar keeps the photo's light and colours.
- Then call with `--avatar weights\personal\me\avatar.pt --my-refiner weights\personal\me\refiner.pt`.
- It is sent once with your reference set (~3 MB) and used for your face by every peer running GAGAvatar.
- The log says "avatar ready … with their personal refiner".
- The call scripts pick it up on their own. `tools\call_host.ps1` uses `weights\personal\me\` (`-Me NAME` for another folder). `tools\call_guest.ps1 -Avatar NAME` uses `weights\personal\NAME\` in a plain repo checkout, else the kit's `refs\NAME_tracked.pt` + `refs\NAME_refiner.pt`. `-NoPersonal` turns it off in both.
- To give someone a ready face, copy the whole `weights\personal\NAME\` folder (`avatar.pt` + `refiner.pt` belong together: the refiner was trained on that tracked avatar). `weights\` is git-ignored, so these never reach the repo.

## Headless runs and measurements

`--headless` runs the real app without any window, for tests, measurements or an unattended receiver. It needs `--reference`, `--reference-from-video` or `--avatar`.

```powershell
python -m semface.app.client --headless --room t --name B --renderer gagavatar --camera -1 --reference me.jpg `
    --no-audio --stun --duration 60 --frames-out outputs\app_smoke\run --stats-json outputs\app_smoke\run\B.json
```

- Every `--stats-every` seconds it prints one line per peer:
  - codes and messages per second, both ways;
  - payload and measured on-wire kbps;
  - render fps and ms;
  - latency p50;
  - skipped codes (received but never drawn, because a newer one was due) and lost codes.
- It saves every `--save-every`'th rendered frame (and, when sending, camera frame) as PNG, named by capture `t_ms`.
- The JSON summary covers a window that opens `--warmup` s after the peer's avatar is ready.
- **Latency** is capture to drawn. Each client pings the others on the ctrl channel every 2 s and keeps the clock offset of the shortest round trip, so the HUD's `latency` works across two laptops too. Add about 17 ms for the GUI's 30 fps refresh.

Reference set, one chunk at a time (`protocol.py`):
`'B' | version 2 | set_id u8 | index u8 | count u8 | chunk u16 | total u16 | ≤8 KiB`.
A new `set_id` drops a half-received older set.

Reference images are JPEG q90 by default. `--reference-format avif` sends AVIF q80 instead:
- on 9 lossless 512² test faces (d11, d13, s18) it is **~45 % smaller** at the same SSIM as JPEG q90 (19.5 KB against 36.5 KB on average), and ArcFace identity to the original is the same (0.996–0.998 for both); see `tools/ref_codecs.py`;
- WebP saves only ~10 % at equal SSIM, so it is not offered;
- receivers decode any format PIL opens (OpenCV first, then PIL). Clients older than 7 Dec 2026 read only JPEG, so use AVIF only when every peer is up to date.

Relay voice channel (WebSocket, or WebRTC to the server). The format is defined by
`semface/server/protocol.py`:
- up: `'U' <BBHI` + Opus
- down 'V': `<BBBBHI` + speaker id + Opus, flag bit 0 = translated
- down 'M': the 30-byte mouth packet + speaker id + id_len (one byte)

'M' is stamped on the translated audio's `t_ms`, the same axis as the 'V'
packets it goes with.

**Voice bitrate** (10 Dec). The uplink is Opus 24 kbps (`--opus-kbps`), except
while the relay is learning your voice: it starts at 64 kbps
(`--opus-enrol-kbps`, 0 = off) and drops to 24 kbps when the relay sends a JSON
`{"type": "voice", "final": true}` notice, after the first ~15 s of speech, or
after 60 s if it never does (an older relay). A new connection starts again at
64. The relay clones your voice from that audio, and Opus costs the clone:
ECAPA similarity to the real voice 0.485 uncoded, 0.448 from 24 kbps, 0.477
from 64 kbps (60 FLEURS speakers, `train/audio/opus_bitrate.py clone`). The
one-time cost is ~75 KB. For the relay's ASR, 16 kbps transcribes as well as
24 (WER 5.84 vs 5.61 %, within noise on 60 clips), but direct listeners hear
the difference (ECAPA to the original 0.939 vs 0.964), so 24 stays the default.

## Tests

```powershell
python -m semface.app.selftest                    # wire, A/V sync, Opus, codec (stub)
python tests/test_app_codec.py                    # mouth merge + cross-fade, jitter, sender flags
python tests/test_app_protocol.py                 # multi-frame reference reassembly
python tests/test_app_relay.py                    # 'V'/'M' routing to the right speaker's face
python tests/test_app_transport.py                # bundles in, playout, clock sync, tracked avatar, ICE filter, DTLS 1.2
python tests/test_code_bundle.py                  # the 'Q' bundle format, Bundler, wire model
python -m pytest tests/test_app_call_features.py  # layouts, meters, gallery, eye contact, smooth motion, settings,
                                                  # backgrounds, wizard, chat + translation, transcript, echo path
python -m pytest tests/test_app_signaling_resume.py   # signaling drops: grace period and resume
python -m pytest tests/test_dsp.py                # echo canceller and noise suppressor
python -m pytest tests/test_recording.py          # recording format, crash-safe reading, replay
python -m pytest tests/test_app_motion.py         # natural motion: lag, gaps, hold, glide back; network simulator
python tools/eval_natural_motion.py               # jumps and frozen frames, on vs off, good vs bad network
python tools/app_ui_smoke.py                      # the real window, scripted through every control (offscreen)
python tools/ui_preview.py                        # screenshots of made-up calls (public faces only)
```

The three test files need only numpy (and Pillow for the stub). They also run under pytest.

## Known limits

- With `--video`, the voice still comes from the microphone, not from the clip's
  soundtrack.
- Changing the reference mid-call takes image files; capturing new poses works
  only in the lobby.
- The renderer is shared and locked. While a newcomer's avatar is being built
  (about 1 s for neural renderers), the other tiles pause.
- Nothing recalibrates on the receiver: expression is sent relative to the
  sender's neutral face (calibrated at the sender; `N` measures it again).
- Echo cancellation assumes the mic and the speaker share a clock (a laptop's
  own mic and speakers do). A USB mic with the built-in speakers drifts: the
  echo cut falls from ~30 dB to 12–23 dB. Headphones avoid echo altogether.
- Chat translation and captions need the relay; without it chat arrives in the
  sender's language.
- **GAGAvatar with its own refiner (the teacher) at ~10 fps on the RTX 2050** draws
  the newest due code and skips the rest: about 15 of 25 codes/s are skipped, and
  nothing queues. With the trained fast refiner (`--refiner-ckpt`) it draws all 25.
  - The self-preview takes at most 4 fps and a third of the GPU while others' faces are drawn.
  - With another job on the GPU, renders took 250–280 ms (2–4 fps) and the latency was 300–460 ms.
- After `I` (change reference), a sender with GAGAvatar_track re-tracks; one without it (the 4060 kit) sends images only, which a tracker-less receiver cannot build.
