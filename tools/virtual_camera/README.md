# SemFace Virtual Camera

This standalone Windows tool uses SemFace's existing avatar renderer and publishes the local preview to **OBS Virtual Camera**. Run it from the project folder in the SemFace Python environment.

Install OBS Studio with its virtual camera component. Install the Python bridge once.

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\tools\virtual_camera\requirements.txt
```

Start the script and choose a saved avatar or one portrait image in the file picker.

```powershell
.\.venv\Scripts\python.exe .\tools\virtual_camera\run.py
```

To select a saved avatar without the file picker, pass its tracked file.

```powershell
.\.venv\Scripts\python.exe .\tools\virtual_camera\run.py --avatar .\weights\personal\s42\avatar.pt
```

When the SemFace preview appears, select **OBS Virtual Camera** in Zoom or Teams and choose your usual microphone there. Keep the preview window open. Its button stops or restarts the published video. If OBS Studio is already publishing to its virtual camera, stop that output first so the script can use the device.

Use **Render model** to switch between **Full (GAGAvatar)**, which uses the original StyleUNet, and **Distilled (FastRefiner)**, which uses the faster student. You can switch during a meeting with the same portrait. The script starts in Distilled mode when a checkpoint is available. Pass `--model full` or `--model distilled` to choose the startup mode.

Distilled mode uses the avatar's personal refiner when present. It otherwise uses `weights/refiner/student_base.pt` or the checkpoint selected with `--refiner-ckpt`.

Click **Change Portrait** in the preview to select a different image during a meeting. The current avatar stays visible while SemFace prepares the new portrait. Use a clear, front-facing image and allow time for first-time tracking. GAGAvatar uses its reference-image tracker for new photos. Its StyleMatte stage uses Transformers 4.x. [GAGAvatar setup](../../setup/renderer.md)

Choose a top under **Outfit**. The list holds the photos in `weights/wardrobe/` (private, never in git); the file name is the outfit's name. Use a front-facing photo of someone wearing the top. If it shows the shoulders, the avatar is framed wider to fit them; a close crop gives a collar only. The outfit needs `weights/mediapipe/selfie_multiclass_256x256.tflite`, [Google's MediaPipe multiclass selfie segmenter](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite). In a call, the same choice is in the app's settings under **Your avatar**.

The script uses a physical webcam by default. Pass `--camera 1` to select another device, or `--video clip.mp4` to drive the portrait from a recording. Output is 1280 × 720 at 30 fps using the most recent rendered frame.

## ElevenLabs cloned voice

Choose **ElevenLabs (cloud)** under **Voice provider**, then click **Set Up ElevenLabs**. Enter an API key in the masked field or set `ELEVENLABS_API_KEY` before starting the preview. The preview keeps the key in memory for the session.

- Paste a **Voice ID** from your ElevenLabs account and click **Use Voice** to reuse a clone.
- Under **New clone**, click **Choose Recording** to select a [bundled voice](reference_voices/README.md) or browse for your own WAV, FLAC, MP3, or M4A. Click **Upload and Clone** to send the recording to ElevenLabs and save the clone to your account. If ElevenLabs requires verification, complete it there and use the returned Voice ID. [Instant Voice Cloning guide](https://elevenlabs.io/docs/eleven-creative/voices/voice-cloning/instant-voice-cloning)

The API key needs **Speech to Speech** access and **Voices** write access when creating a clone. Feature availability depends on the account plan. ElevenLabs receives microphone chunks while this provider and the virtual camera are active, and conversion consumes API credits. Stop the virtual camera or select **Off** to pause conversion. [ElevenLabs Voice Changer](https://elevenlabs.io/docs/overview/capabilities/voice-changer)

The tool streams the converted voice back in one-second capture segments and schedules it with the corresponding avatar video. The default cloud playout delay is 2500 ms. If speech is arriving late, launch with `--elevenlabs-delay-ms 3500` to leave more time for conversion. For remaining lip-sync differences in the meeting app, use `--video-offset-ms 50` to delay video by another 50 ms, or a negative value to advance it.

Install [VB-CABLE](https://vb-audio.com/Cable/) on Windows to route voice to a meeting. Select **OBS Virtual Camera** for video and **CABLE Output** for the meeting microphone. Keep the meeting's speaker set to your headphones or speakers. When Windows has no VB-CABLE endpoint, the tool asks which device should receive the converted audio. Use `--list-audio-devices` to find device indices, `--audio-input` for a specific microphone, and `--audio-output` to select a different virtual cable or monitor the cloned voice through headphones.
