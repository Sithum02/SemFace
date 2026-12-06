# SemFace: design

A semantic video-conferencing pipeline.
- The sender transmits who the person is **once**, as a few reference frames.
- On every frame it transmits **how they move**, as a compact code of named face parameters.
- The server translates **what they say** and sends the listener translated speech in a cloned voice, together with mouth motion that matches it.
- The receiver redraws the face in real time from the reference, the code and the translated speech.

The reasons behind each choice are in `research/2026-12-06_semantic_face_codec_research.md`.

## Data flow

```
SENDER (laptop)                          SERVER (GPU)                         RECEIVER (laptop)
lobby: 3–5 reference frames ─── once ───────────────────────────────────→ Renderer.build() → Avatar (~1 s)
webcam → tracker → SemanticCode ─ predict/quantise/entropy-code ≈1–3 kbps → merge codes → Renderer.render()
mic → Opus 24 kHz ─────────────→ ASR → MT → voice-clone TTS                   → composite → display
                                  → audio→mouth ── translated Opus + MouthCode ─→ (mouth channels)
```

## Interfaces (every module must keep to these)

### SemanticCode: one per captured frame (`semface/code/`)
| field | type | meaning |
|---|---|---|
| `t_ms` | uint32 | the sender's capture clock, in ms |
| `pose` | float32[6] | yaw, pitch, roll in degrees; tx, ty = the face centre in normalised image coordinates [-1, 1]; s = face size relative to the image (log scale) |
| `blend` | float32[52] | ARKit blendshape weights in [0, 1], in **Apple ARKit order** (`semface/code/channels.py` is the one list everyone uses). Channels the tracker cannot produce are set to 0 |
| `residual` | float32[R] | a learned residual; R = 0 in stage 1 |
| `flags` | uint8 | bit 0 = no face, bit 1 = key/calibration frame |

Channel groups (defined in `channels.py`):
- **MOUTH_ARTICULATION:** jaw*, mouthClose, Funnel, Pucker, Roll*, Shrug*, Press*, LowerDown*, UpperUp*, Stretch*, mouthLeft/Right, tongueOut. When the listener hears a translation, these are driven by the translated audio.
- **MOUTH_EMOTION:** mouthSmile*, mouthFrown*, mouthDimple*, cheekPuff. These come from the video and are added to the audio-driven mouth.
- **UPPER:** eyes, brows, cheekSquint, noseSneer. These always come from the video.

### Renderer (`semface/render/`)
```python
class Renderer(Protocol):
    name: str
    def build(self, reference_frames: list[np.ndarray]) -> "Avatar": ...   # RGB uint8 HxWx3, done once per participant
    def render(self, avatar: "Avatar", code: SemanticCode) -> np.ndarray: ...  # RGB uint8 (+ alpha) at the renderer's resolution
```
Converting SemanticCode into the renderer's own parameters (for example ARKit → FLAME) happens inside the adapter, through `semface/code/arkit_to_flame.py`.

### Relay protocol (server ↔ clients)
This keeps the protocol of the existing conference app:
- upstream: 'U' packets = 20 ms Opus at 24 kHz, header `<BBHI` (magic, version, seq, t_ms);
- downstream: 'V' packets, with flag bit 0 = translated;
- captions: JSON `text` / `utterance_end` messages.

Our addition is an 'M' packet carrying the mouth-articulation channels predicted from the translated audio, time-stamped on the translated audio's t_ms.

## Stages
Dates revised on 6 Dec; `docs/PLAN.md` §4 has the current schedule.

1. **Working call (6–11 Dec):**
   - pretrained GAGAvatar renderer (LAM as backup);
   - MediaPipe code;
   - semcon_speech server with pretrained LAM_Audio2Expression;
   - VVC/AV1 baselines.
2. **Our own models (~9 Dec – 3 Jan; starts once the server is set up):**
   - renderer fine-tune: mouth interior, multi-frame enrollment, compositing;
   - a sender refinement network trained against a SMIRK teacher;
   - a rate model (prediction + FSQ + entropy coding).

   **fps decision by ~20 Dec; 10 Jan at the latest:** at least 20 fps on the RTX 4060. If not, use the fallback: a 2D warper distilled from IMTalker, driven by the same code.
3. **Distinguishing features (~4 – 24 Jan):** our own multilingual audio→mouth model (TalkVid); a JSCC variant over AWGN/Rayleigh.
4. **Evidence (Feb – Mar):**
   - BD-rate vs VVC and AV1 under JVET conditions;
   - LSE-C/D, CSIM, voice similarity;
   - fps on the RTX 2050 and 4060;
   - end-to-end delay;
   - a user study.

## Judging criteria (the final team comparison)
Visual quality, bandwidth, fps, and a live demo. These are weighted equally, so the pipeline must work end to end early.
