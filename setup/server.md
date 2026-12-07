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
    "aiohttp==3.14.3" "aiortc==1.15.0" av pytest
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

## 6. Download the models (server, ~7 GB into `$HF_HOME`)

```bash
hf download mobiuslabsgmbh/faster-whisper-large-v3-turbo      # ASR, 1.6 GB (what "large-v3-turbo" maps to)
hf download facebook/nllb-200-distilled-600M                  # MT, 2.4 GB
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base                     # voice-clone TTS, 2.4 GB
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
- LAM, if used, also goes on the RTX 5000.

```bash
python -m semface.server --host 0.0.0.0 --port 8770 \
    --asr-device cuda:2 --mt-device cuda:2 --tts-devices cuda:0,cuda:1 --tts-dtype auto \
    --delay 3 --mouth null
```

Start-up loads and warms every model (about 1–2 min) and then logs `engine ready`. Each clause is logged to `outputs/server/units.jsonl`, including its start delay, lateness, TTS start, first and last audio, and the speed-up used. Test it as in step 7, without `--fake-models`. On the laptop, JFK translated correctly into Spanish.

**TTS dtype on Turing.** `auto` picks **float32** on sm_75: bf16 is emulated there, and **float16 is refused** because Qwen3-TTS never emits its end code in fp16. On the laptop (sm_86), fp32 ran ~1.7× slower than bf16 (RTF 1.65 vs 0.95, with spill on 4 GB).

The RTX 6000 has 6× the laptop's memory bandwidth and no spill, so fp32 should be well under real time, but measure it. Run the WAV test once with `--tts-dtype float32` and once with `--tts-dtype bfloat16`, then compare `(last_audio_at - tts_started_at) / audio_s` in `units.jsonl`. Keep the faster one.

**Delay D.** On the laptop, `--delay 3` was too tight. A clause is only ready ~3–5 s after its first word (clause length + 0.7 s pause + ASR step), before any TTS runs. If `lateness` in `units.jsonl` stays above 0, try `--delay 4`, or shorter clauses with `--max-unit 2`.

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

## 10. Optional: LAM_Audio2Expression mouth driver (server)

Without LAM, the relay sends mouth packets from the loudness of the translated speech (`--mouth null`). LAM (Apache-2.0) predicts 52 ARKit blendshapes from the audio.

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

- **Run with LAM:** add `--mouth lam --mouth-device cuda:2`.
- **If LAM fails to load,** the relay logs it and falls back to `null`.
- **If the error mentions `weights_only`** (torch ≥ 2.6 refuses pickled checkpoints by default), the file is trusted, so add `export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` to `env.sh`.
- **If the Hugging Face download fails,** use the mirrors on the LAM README: the `wget …oss-cn-hangzhou…/LAM_audio2exp_*.tar` URLs.

## Troubleshooting

| Symptom                                                                                    | Fix                                                                                         |
| ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| `Library libcublas.so.12 is not found` / `Unable to load any of {libcudnn_ops.so.9…}` | `source ~/semface/env.sh` (the `LD_LIBRARY_PATH` line)                                  |
| `Could not load libopus`                                                                 | step 5 (`SEMFACE_LIBOPUS`)                                                                |
| CUDA out of memory at start-up                                                             | a teammate is using that GPU: `nvidia-smi`, pick other `--*-device` values              |
| `address already in use`                                                                 | `ss -ltnp \| grep 8770`, then `--port 8771` (and in the tunnel/clients)                  |
| Start-up hangs or calls the Hub                                                            | `export HF_HUB_OFFLINE=1` after step 6                                                    |
| Clauses arrive late (`lateness` > 0 in `units.jsonl`)                                  | larger `--delay`, smaller `--max-unit`, TTS on a less-busy GPU, compare `--tts-dtype` |
