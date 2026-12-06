# Semantic face codec: research notes (6 Dec 2026)

These notes condense three parallel web-research reports made for the new video design. All numbers are as reported by the authors unless stated otherwise. "Unverified" means the agent could not confirm the claim.

## 1. Receiver generators (one-shot, real-time)

| Candidate | Driving code | Speed (GPU) | Quality | Code · licence |
|---|---|---|---|---|
| **GAGAvatar** (NeurIPS'24), Gaussian head + StyleUNet refiner, 512 | FLAME + eyes | 67 FPS on A100 (2.5 GB); 58 FPS on RTX 3090 | VFHQ LPIPS 0.122, CSIM 0.816; independent re-evaluations rate it above LAM (CSIM 0.889 vs 0.754) | MIT; weights by script; trained on VFHQ in 46 A100-h |
| **LAM** (SIGGRAPH'25), pure Gaussian splats, 512 | FLAME (ARKit through LAM_Audio2Expression) | 281 FPS on A100; 232 FPS on RTX 3090; 110+ FPS on a phone; built in 1.4 s | HDTF LPIPS 0.097 (its own paper) | Apache-2.0 code; separate weight licence; about 2,600 GPU-h to train |
| OMG-Avatar (CVPR'26) | FLAME | 126–153 FPS on RTX 4090; built in 0.2 s; includes shoulders | HDTF LPIPS 0.061 | Not released |
| SpiD (Jul'26) | Own encoder; mouth-interior Gaussians; eyelids | 43 FPS with refiner, 154 FPS without (A100) | PSNR 24.31 vs GAGAvatar 23.08 | No code |
| FlexAvatar (CVPR'26) | FLAME UV; uses 1–N images | 22 ms per frame | LPIPS 0.219 vs 0.257 | Not stated |
| LivePortrait | ~70 implicit keypoints + pose | 12.8 ms on RTX 4090; 30+ FPS on RTX 3090 with TensorRT (FasterLivePortrait) | VFHQ LPIPS 0.080 | MIT; 69M frames, 8×A100 for 10 days |
| **IMTalker** (Nov'25), 2D implicit motion, 512 | Latent | 40 FPS on RTX 4090 | HDTF LPIPS 0.037 vs LivePortrait 0.043 | Apache-2.0, weights and training code |
| Ditto (MM'25) | Audio → 265-d LivePortrait-style motion | Renderer 15 ms on A100 (TensorRT) | HDTF FID 16.4 | Apache-2.0 |
| Diffusion real-time (PersonaLive, Hallo-Live, SoulX-FlashHead) | – | H100 or RTX 4090 class | – | Not viable on laptops |

Known Gaussian-head weaknesses:
- Inner mouth and teeth: GAGAvatar cannot reliably open a mouth from a closed-mouth source photo; LAM has teeth artifacts.
- FLAME has no tongue.
- Hair is rigid and lighting is baked in from the photo.
- Pose is limited to about ±60°.
- Backgrounds are removed, so the head has to be composited onto a background.

Sources:
- GAGAvatar: arxiv.org/html/2410.07971v1, github.com/xg-chu/GAGAvatar
- LAM: arxiv.org/html/2502.17796v2, github.com/aigc3d/LAM
- OMG-Avatar: arxiv.org/html/2603.01506v1
- SpiD: arxiv.org/html/2607.28032v1
- FlexAvatar: arxiv.org/html/2512.17717v1
- Independent re-evaluation: arxiv.org/html/2601.12770v1
- LivePortrait: arxiv.org/html/2407.03168v1
- FasterLivePortrait: github.com/warmshao/FasterLivePortrait
- IMTalker: arxiv.org/html/2511.22167v1, github.com/cbsjtu01/IMTalker
- Ditto: arxiv.org/html/2411.19509v3

## 2. Sender tracker and audio → face

**Trackers**
- **MediaPipe Face Landmarker:** 478 landmarks, 52 ARKit blendshapes and a head matrix; Apache-2.0.
  - The blendshape model sees only 146 2-D landmarks and was trained on synthetic faces.
  - tongueOut and cheekPuff are not produced by the model.
  - Mouth and gaze are the weak channels. Laptop fps is unverified.
  - Model card: storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf
- **Accurate FLAME trackers (to use as offline teachers):**
  - SMIRK (CVPR'24): MIT, MobileNetV3, 3.6 M params; 50 expression + 2 eyelid + 3 jaw values. github.com/georgeretsi/smirk
  - SPECTRE: lip-reading aware, temporal. github.com/filby89/spectre
  - TEASER: 20–30 fps on RTX 3090.
  - Pixel3DMM: about 30 s per image, CC BY-NC.
- **FLAME licence:** only **FLAME 2023 Open** is CC-BY-4.0 (flame.is.tue.mpg.de/modellicense.html).
- **FLAME vs blendshapes:** FLAME's expression basis is global PCA, so there is no separate "mouth subset" of coefficients. ARKit blendshapes are local, so the mouth channels can be swapped cleanly.

**Audio → face**

| Model | Output | Key facts | Licence |
|---|---|---|---|
| ARTalk (SA'25) | FLAME 100 expression + 6 pose | LVE 9.34; drives GAGAvatar directly | MIT, github.com/xg-chu/ARTalk |
| Fallingwater (Meta 2026) | FLAME | Zero lookahead, 104.8 ms end-to-end; 5-frame lookahead raises Sync 0.509 → 0.625 | Weights not released |
| LAM_Audio2Expression | ARKit blendshapes | Has a streaming config | Apache-2.0, github.com/aigc3d/LAM_Audio2Expression |
| NVIDIA Audio2Face-3D | 169 coefficients, ARKit via a solver | English + Mandarin; 0.52 s window; 453 fps on RTX 4090 (TensorRT) | NVIDIA Open Model License, huggingface.co/nvidia/Audio2Face-3D-v3.0 |
| MuseTalk 1.5 (pixel lip-sync) | 256 face | 30+ fps on V100 | MIT |
| LatentSync 1.6 (pixel lip-sync) | – | ≥18 GB VRAM, about 5.7 fps | – |

Multilingual evidence (MultiTalk, arxiv.org/html/2406.14272v1): English-trained models degrade in other languages, and multilingual training fixes this.

Multilingual audio encoders:
- Whisper: includes Sinhala and Tamil.
- XLS-R: 128 languages, including Sinhala.
- mHuBERT-147: 147 languages.

Training data for audio → mouth: **TalkVid** (1,244 h, 15 languages, CC BY-NC; huggingface.co/datasets/FreedomIntelligence/TalkVid).

Lip-sync metrics: LSE-C/D (SyncNet), LipScore (arxiv.org/pdf/2503.01715), LVE, AVLR.

## 3. Bitrate evidence, baselines and datasets

**Generative face video coding (GFVC) vs VVC**
- Status: the GFV/GFVE SEI messages are in H.274 V4 (Jan 2026) and H.266 V4.
- JVET test conditions (JVET-AJ2035): 256² and 512² face and head-and-shoulder sequences; anchor VTM-22.2 low-delay-B at QP 37–52; the key frame is coded with VTM and counted.
- BD-rate vs VVC at equal DISTS/LPIPS: FOMM about −41 to −45 %, FV2V about −47 to −52 %, CFTE about −49 to −56 %, DAC about −66 to −67 % (256²). That is roughly **1.7–4× fewer bits** (survey: arxiv.org/html/2506.07369).
- At about 3 kbps, 256²: VVC 3.50 kbps gives DISTS 0.36 / LPIPS 0.58 / FVD 3366; CFTE 2.88 kbps gives DISTS 0.16 / LPIPS 0.26 / FVD 548 (arxiv.org/html/2302.09919v2).
- These codecs lose on PSNR, and the gains hold only below about 10 kbps.
- In the JVET subjective tests, PSNR correlated poorly with MOS (PLCC 0.52); DISTS, LPIPS and FVD correlated well (0.85–0.86).

**Generic learned codecs (low delay, PSNR, 1080p)**
- DCVC-RT: −21 % (YUV) / −14 % (RGB) vs VTM, running at about 100 fps on RTX 4090 (arxiv.org/html/2502.20762v2).
- So a generic neural codec beats VVC by only about 14–21 %.

**Semantic-comm prior work**
- Jiang et al. (JSAC'22): keypoints over fading channels, 160 bits/frame (≈4 kbps), about 1/6 of H.264's bits.
- Wav2Vid: arxiv.org/html/2410.22112
- SyncSC: 3DMM + text (arxiv.org/abs/2408.04535).
- Possible gap (unverified): **no paper found applying deep JSCC to a 3DMM or blendshape stream over AWGN/Rayleigh with perceptual metrics.**

**Compressing the code stream**
- Temporal prediction + FSQ or VQ + learned entropy model (CompressAI), trained with R + λD.
- Group-VQ example: 160 bits/frame = 4 kbps (arxiv.org/html/2509.08376).

**Baseline commands** (low delay, 25 fps, sweep QP/CRF and compute BD-rate; count the I-frame):

```
VTM:     EncoderApp -c cfg/encoder_lowdelay_vtm.cfg -i in.yuv -wdt 256 -hgt 256 -fr 25 -f 250 -q 47
VVenC:   vvencFFapp -c cfg/experimental/lowdelay_medium.cfg --InputFile in.yuv -s 256x256 -fr 25 --QP 47
SVT-AV1: SvtAv1EncApp -i in.y4m --pred-struct 1 --rc 0 --crf 55 --keyint -1 --tune 0
libaom:  aomenc --rt --cpu-used=7 --end-usage=cbr --target-bitrate=8 --lag-in-frames=0 -o o.ivf in.y4m
x265:    x265 --input in.y4m --preset veryslow --tune zerolatency --keyint -1 --crf N
```

Metric tools:
- DISTS: `pip install dists-pytorch`
- LPIPS
- FVD: `pip install cd-fvd`
- ArcFace CSIM: insightface
- AKD/AED: github.com/AliaksandrSiarohin/pose-evaluation
- LSE-C/D: syncnet_python

**Datasets**

| Dataset | Size | Licence | How to get it |
|---|---|---|---|
| HDTF | 15.8 h, 362 ids | CC BY 4.0 | github.com/MRzzm/HDTF; preprocessed copy on HF |
| MEAD | 60 actors, ~40 h | Terms of use | Google Drive |
| VoxCeleb2 | ~2.4k h | – | Official site discontinued; gated HF mirror huggingface.co/datasets/ProgramComputer/voxceleb (768 GB) |
| CelebV-HQ | 35k clips | Non-commercial | 41 GB torrent on Academic Torrents |
| TalkVid | 1,244 h, 15 languages | CC BY-NC | HF; URLs only for verified researchers (unverified) |
| VFHQ | – | – | Used by GAGAvatar and LAM; **access not yet checked** |
| LRS3 | – | Licence conflicting | Mirrors only |
| NeRSemble | – | By request | Request form |

Realistic to obtain this week: HDTF, MEAD (frontal), a VoxCeleb2 subset, CelebV-HQ.
