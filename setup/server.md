# Setup: translation relay server (GPU server `aberdeen`)

The relay is `semface/server/` (it uses the speech code in `semface/speech/`). It runs on the
university GPU server and listens on **port 8770** at `ws://<host>:8770/v1/conf`.

- **Server:** Ubuntu 24.04, `ssh pasindu@192.248.10.120`, no sudo, no conda, Python 3.12 only (we use a uv-managed 3.11).
- **GPUs:** 2× Quadro RTX 6000 24 GB + 1× Quadro RTX 5000 16 GB. All three are Turing (sm_75), so there are **no bf16 tensor cores** and no FlashAttention-2.
- **Shared account:** all four team members log in as `pasindu`. Everything below lives in its own folders (`~/semface`, `~/semface_hf`) so it does not touch teammates' files. Check `nvidia-smi` before choosing GPUs.
- **Disk:** about 134 GB free in `~`, shared. This setup needs about 16 GB: venv ~8 GB, models ~7 GB, LAM ~1.5 GB.
- **Storage: use `/mnt/pasindu_drive`**, as the team asked (7 Dec). The real folders live there, and `~/semface` and `~/semface_hf` are symlinks to them, so every command below works unchanged. Run this once:
  ```bash
  mkdir -p /mnt/pasindu_drive/semface/samples /mnt/pasindu_drive/semface_hf /mnt/pasindu_drive/uv_cache
  [ -e ~/semface ] || ln -s /mnt/pasindu_drive/semface ~/semface
  [ -e ~/semface_hf ] || ln -s /mnt/pasindu_drive/semface_hf ~/semface_hf
  ```
  In every server session, run `export UV_CACHE_DIR=/mnt/pasindu_drive/uv_cache` before any `uv` command. The cache must be on the same disk as the venv so uv hard-links instead of copying. Do not put this in `~/.bashrc`: the account is shared.

Run the laptop steps in **PowerShell** and the server steps in **bash** (over `ssh`). If your ssh config already uses the group key, drop `-i D:\FYP\pasidu_220424B`.

## 1. Copy the code to the server (laptop, PowerShell)

The repo is not on GitHub yet, so copy it as a tarball. Once it is, use `git clone <repo url> ~/semface` on the server instead.

```powershell
cd "D:\FYP\New folder"
tar -czf $env:TEMP\semface_src.tgz --exclude=__pycache__ --exclude=.venv --exclude=outputs --exclude=third_party --exclude=weights semface tools tests setup
scp -i D:\FYP\pasidu_220424B $env:TEMP\semface_src.tgz D:\FYP\SemCon\Speech\samples\jfk.flac pasindu@192.248.10.120:~/
ssh -i D:\FYP\pasidu_220424B pasindu@192.248.10.120
```

Then on the server:

```bash
mkdir -p ~/semface/samples && tar -xzf ~/semface_src.tgz -C ~/semface && mv ~/jfk.flac ~/semface/samples/ && rm ~/semface_src.tgz
```

To update the code later, repeat the `tar`/`scp`/`tar -xzf` steps. Extracting overwrites the code and leaves the venv and `outputs/` alone.

## 2. uv and Python 3.11 (server)

```bash
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh   # installs to ~/.local/bin
source $HOME/.local/bin/env                                          # or open a new shell
uv --version
cd ~/semface
uv venv --python 3.11 .venv          # downloads a uv-managed CPython 3.11 if needed
source .venv/bin/activate
python -V                            # expect 3.11.x
```

## 3. Packages (server, venv active)

First check the driver. The `nvidia-smi` header shows `CUDA Version: X`.

- **12.8 or newer** (driver ≥ 570): use the `cu128` wheels below.
- **12.2–12.7** (driver 525–569): use the same command with `cu126` in place of `cu128`.

Both builds include sm_75 kernels. The laptop's torch 2.8.0+cu128 lists `sm_61 … sm_75 … sm_120`.

```bash
nvidia-smi
uv pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install "faster-whisper==1.2.1" "ctranslate2==4.8.2" "transformers==4.57.3" "qwen-tts==0.1.1" \
    "accelerate==1.12.0" sentencepiece sacremoses soundfile "librosa==0.11.0" soxr scipy numpy hf_xet \
    "aiohttp==3.14.3" "aiortc==1.15.0" "cryptography<51" av pytest
```

These are the versions the speech code was tested with on the laptop. The 32 server tests and 111 speech tests pass with them.

- **Do not install `flash-attn`.** It does not support Turing, and the TTS uses `sdpa` attention.
- `qwen-tts` may log "SoX could not be found". That is harmless: only its 25 Hz tokenizer uses SoX, and we use the 12 Hz one.

## 4. Environment file (server)

CTranslate2, which runs Whisper and NLLB, needs cuBLAS 12 and cuDNN 9. torch already installed both as pip packages, but CTranslate2 only finds them through `LD_LIBRARY_PATH`. This is the faster-whisper README's recipe.

`CUDA_DEVICE_ORDER=PCI_BUS_ID` makes `cuda:N` match the `N` in `nvidia-smi`. Without it, CUDA numbers the fastest GPU first.

```bash
cat > ~/semface/env.sh <<'EOF'
cd ~/semface
source .venv/bin/activate
export HF_HOME=$HOME/semface_hf
export UV_CACHE_DIR=/mnt/pasindu_drive/uv_cache
export PATH=$HOME/.local/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="$(python -c 'import nvidia.cublas, nvidia.cudnn; print(list(nvidia.cublas.__path__)[0] + "/lib:" + list(nvidia.cudnn.__path__)[0] + "/lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
EOF
source ~/semface/env.sh
```

Run `source ~/semface/env.sh` in every new shell or tmux window.

If a teammate already has these models in `~/.cache/huggingface`, you can set `HF_HOME` to that folder instead to save disk.

## 5. Check GPUs, CTranslate2 and libopus (server)

```bash
python -c "import torch; print(torch.cuda.get_arch_list()); [print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]"
python -c "import ctranslate2; print(ctranslate2.get_cuda_device_count(), sorted(ctranslate2.get_supported_compute_types('cuda')))"   # expect int8_float16 in the list
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv   # who is using what
ldconfig -p | grep libopus || echo "no system libopus"
python -c "from semface.server import opus; print(opus.opus_source())"
```

**libopus.** The relay loads libopus with ctypes and looks for it in this order:

1. `$SEMFACE_LIBOPUS`
2. PyOgg
3. the system `libopus.so.0`
4. the copy bundled in the PyAV wheel (`site-packages/av.libs/libopus*`)

On the laptop it found PyOgg's copy, and PyAV's copy (libopus 1.6.1) also loads. If the last command above fails, get the library without sudo:

```bash
cd ~ && apt-get download libopus0 && dpkg -x libopus0_*.deb ~/semface_opus && rm libopus0_*.deb && cd ~/semface
echo 'export SEMFACE_LIBOPUS=$HOME/semface_opus/usr/lib/x86_64-linux-gnu/libopus.so.0' >> ~/semface/env.sh
source ~/semface/env.sh && python -c "from semface.server import opus; print(opus.opus_source())"
```

## 6. Download the models (server, ~11 GB into `$HF_HOME`)

```bash
hf download mobiuslabsgmbh/faster-whisper-large-v3-turbo      # ASR, 1.6 GB (what "large-v3-turbo" maps to)
hf download facebook/nllb-200-distilled-600M                  # MT, 2.4 GB
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base                     # voice-clone TTS (the relay's default since 10 Dec), 4.5 GB
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base                     # smaller TTS for a 4 GB laptop (--tts-model), 2.4 GB
python -c "from semface.speech.mt import ensure_ct2_model; print(ensure_ct2_model('facebook/nllb-200-distilled-600M', 'int8'))"   # converts NLLB to CTranslate2 once (~1 min, ~0.6 GB)
echo 'export HF_HUB_OFFLINE=1' >> ~/semface/env.sh            # after this, never call the Hub at start-up
```

## 7. Tests and a fake-model smoke test (server)

```bash
python -m pytest -q tests/test_server_*.py tests/test_speech_*.py     # expect all to pass (143)
tmux new -s relay                                                      # Ctrl-b d detaches, tmux attach -t relay returns
source ~/semface/env.sh
python -m semface.server --fake-models --port 8770
```

In a second tmux window (`Ctrl-b c`), run `source ~/semface/env.sh` and then:

```bash
curl -s localhost:8770/healthz; echo
python tools/send_wav_client.py --wav samples/jfk.flac --server ws://localhost:8770/v1/conf --hear es --out outputs/send_wav/fake
```

Expect `translated_packets` > 0 and `mouth_packets` > 0 in the printed summary. The fake models are an energy detector, a "[es] …" translator and tone "speech", so the content is meaningless.

## 8. Run the real relay (server)

**Port.** First check that nobody else is using it: `ss -ltnp | grep 8770`. If it is taken, add `--port 8771`.

**GPU layout.** Use the `nvidia-smi` indices; the commands below assume the RTX 5000 is 2.

- One Qwen3-TTS per RTX 6000.
- Whisper and NLLB (both CTranslate2 int8_float16, ~3 GB together) on the RTX 5000.
- The mouth model (`--mouth a2m`, the default; or LAM) also goes on the RTX 5000.

```bash
python -m semface.server --host 0.0.0.0 --port 8770 \
    --asr-device cuda:2 --mt-device cuda:2 --tts-devices cuda:0,cuda:1 \
    --mouth-device cuda:2
```

Start-up loads and warms every model (about 1–2 min) and then logs `engine ready`. Each clause is logged to `outputs/server/units.jsonl`, including its start delay, lateness, TTS start, first and last audio, and the speed-up used. Test it as in step 7, without `--fake-models`. On the laptop, JFK translated correctly into Spanish.

**TTS dtype on Turing.** `auto` picks **float32** on sm_75: bf16 is emulated there, and **plain float16 is refused** because Qwen3-TTS never emits its end code in fp16. On the laptop (sm_86), fp32 ran ~1.7× slower than bf16 (RTF 1.65 vs 0.95, with spill on 4 GB).

**fp16 talker (default since 10 Dec).** On Turing the 28-layer talker runs in float16 and the code predictor stays in float32 (`semface/speech/fast_tts.py: use_float16_talker`; the code predictor is what overflows in fp16). Quality is unchanged and it is ~20 % faster: Qwen3-TTS-1.7B on a T4 goes from RTF 1.01 to 0.82, first audio 0.51 → 0.32 s. `--no-tts-fp16-talker` turns it off. The start-up log says `Qwen3-TTS-12Hz-1.7B-Base on cuda:0, dtype torch.float32 (float16 talker), fast path True`.

**Models (10 Dec).** `--tts-model` defaults to Qwen3-TTS-1.7B: on 120 FLEURS sentences per language it beats 0.6B on UTMOS (3.59/3.53/3.10 vs 3.21/3.49/3.00, en/es/fr) and on WER in en and fr, for +40 ms first audio. It needs a GPU of its own to stay under real time (RTF ~1.0 on a GPU shared with training). `--mt-model` takes a Hub name or a fine-tuned folder; a folder gets its own CTranslate2 copy, named after the folder and its weights, so a retrained model is converted again. `--mt-compute-type float16` keeps the MT in fp16 instead of int8 weights.

**Delay, listening and clauses (defaults since 11 Dec).** `--delay 6 --keep-up-margin 0.3 --asr-step 0.3 --pause 0.5 --max-unit 3 --asr-silence silero --asr-agree 3 --asr-prompt-chars 0 --asr-idle-keep 2`. Measured with the real models on the deployment layout (TTS alone on an RTX 6000; ASR, MT and mouth on another GPU; `paper/results/07_speech.md` 7.12-7.14):

- A listener hears a clause **~6.4 s (p50) after its first word** (en to es; es to en 7.1 s), that is about 3 s after its last one. Most of it is the clause itself. Shorter clauses (`--max-unit 2`) save ~0.9 s and cost ~2.3 BLEU; longer ones (5) add ~0.5 s for ~1.1 BLEU.
- Live word error rate: 6.8 / 5.4 / 11.6 % (en / es / fr, 215 unseen FLEURS sentences each), against 5.4 / 3.7 / 9.3 % for Whisper on whole sentences.
- If `underruns` appear in `units.jsonl` (a slower or shared TTS GPU), raise `--keep-up-margin` or D.

**Our translator.** The relay uses `weights/mt/nllb13_kd` (NLLB-1.3B, fine-tuned and distilled by us) if that folder exists, else `facebook/nllb-200-distilled-1.3B`. It is 5 GB, so it is not in git; on the server it is a link: `mkdir -p weights/mt && ln -sfn ~/semface/outputs/audio/mt_ft/nllb13_kd/best weights/mt/nllb13_kd`.

**For a call, use the script:** `bash ~/semface/tools/relay_call.sh start` (about a minute; `stop` after the call, `status` any time). It pauses our own training, puts the voice on the least busy GPU and the rest on the next, and resumes the training on `stop`. `tools\call_host.ps1 -Relay` on the laptop runs both by itself.

## 9. Reaching the relay from the laptop

With the server running, test from PowerShell whether the port is open:

```powershell
Test-NetConnection 192.248.10.120 -Port 8770
```

**If `TcpTestSucceeded : True`:** clients use `ws://192.248.10.120:8770/v1/conf`.

- Start the server with a token so that strangers cannot use the GPUs. On the server, generate one with `export SEMFACE_TOKEN=$(openssl rand -hex 16); echo $SEMFACE_TOKEN`; the relay reads `SEMFACE_TOKEN` itself.
- Give each client the same value (`--token ...`).
- WebRTC voice then works if UDP is open too. If UDP is blocked, voice stays on the WebSocket by itself.

**If the port is firewalled:** open an SSH tunnel and leave it running.

```powershell
ssh -L 8770:localhost:8770 pasindu@192.248.10.120
# or, with the key and no remote shell:
ssh -i D:\FYP\pasidu_220424B -N -L 8770:localhost:8770 pasindu@192.248.10.120
```

- Clients then use `ws://localhost:8770/v1/conf`.
- The tunnel carries TCP only, so voice runs on the WebSocket. Start the server with `--no-rtc` to skip the pointless WebRTC attempt.

**Laptop test client.** Use the repo venv, and install `soundfile` once (`pip install soundfile`). Then:

```powershell
cd "D:\FYP\New folder"
.\.venv\Scripts\Activate.ps1
python tools\send_wav_client.py --wav D:\FYP\SemCon\Speech\samples\jfk.flac --server ws://localhost:8770/v1/conf --hear es --out outputs\send_wav\server_jfk
```

It writes these files to `outputs\send_wav\server_jfk\`:

- `translated_arrival.wav`: the audio as a listener would hear it;
- `mix_arrival.wav`: source on the left channel, translation on the right;
- `packets.csv`, `captions.jsonl` and `mouth.jsonl`;
- `summary.json`, with the clause start delays.

## 10. LAM_Audio2Expression mouth driver (optional; the default was LAM for part of 10 Dec, now our own model, §11)

The relay drives the avatar's mouth from the translated speech. LAM (Apache-2.0) predicts 52 ARKit blendshapes from the audio (`--mouth lam`); `--mouth null` uses the loudness instead. On the 54 HDTF test clips (32 unseen people) LAM's jawOpen follows the tracked real mouth at r = 0.37 (0.46 at its best lag, 40 ms early), the loudness driver at r = −0.03 (`train/audio/mouth_eval.py`, `outputs/audio/mouth_eval/summary.json` on the server). Our own model (§11) reaches 0.60 on the same measure, so LAM is no longer needed; this section stays for comparisons.

Its own `requirements.txt` pins transformers 4.36 and numpy 1.26, and would break the speech stack, so **do not install it**. Install only its four small extras.

```bash
source ~/semface/env.sh
mkdir -p third_party && git clone https://github.com/aigc3d/LAM_Audio2Expression third_party/LAM_Audio2Expression
cd third_party/LAM_Audio2Expression
hf download 3DAIGC/LAM_audio2exp --local-dir ./
tar -xzvf LAM_audio2exp_assets.tar && rm -f LAM_audio2exp_assets.tar
tar -xzvf LAM_audio2exp_streaming.tar && rm -f LAM_audio2exp_streaming.tar
ls pretrained_models/lam_audio2exp_streaming.tar          # the checkpoint the relay loads
hf download facebook/wav2vec2-base-960h                   # its audio encoder (in case it is fetched by name)
cd ~/semface
uv pip install addict "yapf==0.40.1" termcolor omegaconf
```

- **Device:** `--mouth-device cuda:2` (default `cuda:0`); LAM runs ~17× real time on a shared RTX 6000.
- **If LAM fails to load,** the relay logs it and falls back to `null`.
- **Fixed in `semface/server/mouth.py` (10 Dec):** LAM's checkpoint is loaded with `weights_only=False` only while LAM is built (torch ≥ 2.6 refuses it otherwise; no `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` needed), and its wav2vec2 encoder is switched to eager attention (with transformers 4.57 under SDPA every chunk failed with "faided to predict expression").
- **If the Hugging Face download fails,** use the mirrors on the LAM README: the `wget …oss-cn-hangzhou…/LAM_audio2exp_*.tar` URLs.

## 11. Our own audio → mouth model (`--mouth a2m`, the default since 10 Dec)

`semface/server/mouth_net.py` + `NetMouthDriver` in `mouth.py`: a frozen speech encoder (wav2vec2 / HuBERT family) and a small conv head (2.2 M parameters) trained on public HDTF (`train/audio/mouth_train.py`). Unlike LAM, it predicts the 22 mouth channels **relative to the speaker's neutral face**, the space webcam codes use and the receiver merges the mouth into.

- **Streaming:** 0.4 s chunks, each from a 2.2 s window (1.6 s before, 0.2 s after; silence outside the clause). A chunk's frames go out 0.2 s after its audio is complete; the TTS runs ahead of playout, so they still arrive before their audio plays.
- **Train** (HDTF prepared under `~/semface_data/hdtf/prep`; ~25 min on an RTX 6000), then **score** on the HDTF test people with the relay's own driver:

```bash
python -m train.audio.mouth_train --encoder facebook/wav2vec2-base-960h --out outputs/audio/a2m/w2v2
python -m train.audio.mouth_train calibrate --ckpt outputs/audio/a2m/w2v2/best.pt --out outputs/audio/a2m/w2v2/best_cal.pt
python -m train.audio.mouth_eval --drivers a2m --a2m outputs/audio/a2m/w2v2/best_cal.pt
```

- **Calibrate** (the middle line): L1 training damps the output (predicted spread 0.2–0.8× the real one), so `calibrate` fits a per-channel gain on the val people (least-squares slope, stored in the checkpoint) that restores the amplitude. On test (v1), RMSE 0.0552 → 0.0540 and jaw spread 0.78 → 0.91× the real one; correlations do not change. v2: RMSE 0.0550 → 0.0539, jaw spread 0.76 → 0.89×. The installed file is calibrated.

- **Results** (10 Dec; 54 HDTF test clips, 32 people unseen in training, through the relay's own driver; target = the webcam-code mouth, i.e. smoothed and relative to neutral):

| driver | jawOpen r | jawOpen r, best lag | mean r, 10 channel groups | MAE (22 ch.) | speed |
|---|---|---|---|---|---|
| loudness (`null`) | −0.01 | 0.12 | −0.00 | 0.043 | 553× RT |
| LAM (`lam`) | 0.33 | 0.45 | 0.16 | 0.097 | 34× RT |
| ours, wav2vec2-base-960h | 0.65 | 0.71 | 0.45 | 0.0176 | 29× RT |
| ours, mHuBERT-147 (v1) | 0.66 | 0.72 | 0.47 | 0.0175 | 30× RT |
| **ours, mHuBERT-147 v2, calibrated (installed)** | **0.68** | – | **0.47** | 0.0180 | 30× RT |

- **v2** (installed 10 Dec 17:23) also trains on sped-up copies (1.15×, 1.3×; the relay's catch-up rate), dropout 0.3: at 1.3× jaw r 0.65 / groups 0.44 (v1 0.59 / 0.40). Training command: add `--speeds 1 1.15 1.3 --dropout 0.3 --steps 10000`. v1 is kept as `weights/mouth/a2m_v1.pt` (server and laptop, not in git).

- **Run:** it is the default: `--mouth a2m --mouth-net weights/mouth/a2m.pt` (with `--mouth-device`). `weights/mouth/a2m.pt` (8.7 MB, md5 d55e457b, v2, calibrated) is in git; it holds only the head. The encoder comes from the Hugging Face cache: download `utter-project/mHuBERT-147` once (with `HF_HUB_OFFLINE=0`) and keep only `config.json`, `preprocessor_config.json` and `model.safetensors`; the rest of that repo is 7 GB.
- If the file or the encoder is missing, the relay logs it and falls back to `null`.

## Troubleshooting

| Symptom                                                                                    | Fix                                                                                         |
| ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| `Library libcublas.so.12 is not found` / `Unable to load any of {libcudnn_ops.so.9…}` | `source ~/semface/env.sh` (the `LD_LIBRARY_PATH` line)                                  |
| `Could not load libopus`                                                                 | step 5 (`SEMFACE_LIBOPUS`)                                                                |
| CUDA out of memory at start-up                                                             | a teammate is using that GPU: `nvidia-smi`, pick other `--*-device` values              |
| `address already in use`                                                                 | `ss -ltnp \| grep 8770`, then `--port 8771` (and in the tunnel/clients)                  |
| Start-up hangs or calls the Hub                                                            | `export HF_HUB_OFFLINE=1` after step 6                                                    |
| Clauses arrive late (`lateness` > 0 in `units.jsonl`)                                  | larger `--delay`, smaller `--max-unit`, TTS on a less-busy GPU, compare `--tts-dtype` |
