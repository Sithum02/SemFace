# Conventional-codec baselines (stage 1)

Reproducible low-delay baselines for SemFace: H.264 (x264), HEVC (x265), AV1
(SVT-AV1 and libaom real-time) and VVC (VVenC), scored with the same metrics and
BD-rate code that SemFace's own results will use. Setup commands are in
`setup/baselines.md`.

## One command

```bash
# smoke test (laptop, ~15 s): 50 frames, 256x256, x264 + VVC, 2 points each, PSNR/SSIM at least
python -m baselines.run_all --inputs path/to/talking_head.mp4 --out outputs/baselines/smoke --quick

# full protocol (server): HDTF test clips, 256 and 512, 5 codecs x 6 points, all metrics + FVD
python -m baselines.run_all --inputs data/hdtf/raw --boxes-json data/hdtf/boxes.json \
    --out outputs/baselines/hdtf_v1 --jobs 32 --fvd
```

Set `FFMPEG` (or pass `--ffmpeg`) if ffmpeg is not on PATH. Everything is
resumable: finished encodes and metrics are reused unless `--force`.

## Protocol (JVET-AJ2035-like)

| Item | Setting |
|---|---|
| Content | talking-head clips, one fixed square crop per clip (HDTF crop windows, or the median face box over the first 50 frames x 1.9) |
| Resolution | 256x256 and 512x512 (lanczos), 25 fps, 250 frames (10 s) |
| Format | 8-bit YUV 4:2:0, BT.601 limited range, centre-sited chroma (`.y4m`); RGB<->YUV done in numpy (`common.py`), never by swscale |
| Structure | **low delay**: one intra frame (the first), no picture reordering, no lookahead, no scene-cut intra frames; checked per bitstream (`n_keyframes == 1`, decoded frame count) |
| Rate points | 6 QP/CRF points per codec (2–90 kbps at 256²; VVC reaches ~2.5 kbps) |
| Rate | `kbps` = decoder-needed payload bytes (NAL units / OBUs without start codes, size fields, AUD/TD, SEI/metadata, filler) x 8 / duration; **the I-frame is included**. `kbps_file` = raw file size, also reported |
| Anchor | VVC (VVenC preset slower, low-delay-B GOP 8, fixed QP, QPA off), as in the JVET GFVC CTC (VTM LDB is available as optional codec `vtm`) |
| Primary metrics | **DISTS, LPIPS (alex), FVD** (JVET subjective tests: PLCC 0.85–0.86 with MOS); BD-rate on these |
| Also reported | PSNR-Y / YUV / RGB, SSIM-Y / RGB, ArcFace identity similarity (CSIM). PSNR is reported but is **not** primary (PLCC 0.52) |
| BD-rate | PCHIP on log-rate vs quality, per clip, averaged over clips; lower-is-better metrics are negated; FVD is set-level (one curve per codec) |
| Reference | default `--ref yuv420`: the clip's own 4:2:0 frames converted to RGB, so codecs are not penalised for 4:2:0 itself (conservative for SemFace). `--ref rgb444` uses the RGB frames before subsampling |

### Codec settings (all through ffmpeg; see `encode.py`)

| name | encoder | key options |
|---|---|---|
| `x264` | libx264 | `-preset veryslow -tune zerolatency -crf N`, `keyint=infinite:scenecut=0:bframes=0:rc-lookahead=0:sliced-threads=0` |
| `x265` | libx265 | `-preset veryslow -tune zerolatency -crf N`, `keyint=-1:scenecut=0:bframes=0:rc-lookahead=0:frame-threads=1` |
| `svtav1` | libsvtav1 | `-preset 4 -crf N`, `pred-struct=1:keyint=-1:scd=0` (SVT forces tune=PSNR in low delay) |
| `aom_rt` | libaom-av1 | `-usage realtime -cpu-used 5 -lag-in-frames 0 -crf N -b:v 0` (speeds below 5 are clamped to 5 in rt mode) |
| `vvc` | libvvenc | `-preset slower -qp N -qpa 0`, `PicReordering=0:GOPSize=8:IntraPeriod=-1:DecodingRefreshType=0:MCTFFutureReference=0` (slower saves 7–9 % vs medium on our clips; `--quick` uses medium) |
| optional | `vvc_qpa` (QPA on), `aom_good` (usage good, lag 0, cpu-used 2), `vvc_cli` (vvencFFapp + `cfg/experimental/lowdelay_medium.cfg`), `vtm` (VTM EncoderApp + `encoder_lowdelay_vtm.cfg`, untested) |

Presets can be changed with `VVENC_PRESET=medium` and `SVTAV1_PRESET=2`; the
resolved arguments are saved in `run/run.json`. Default: 1 thread per encode
(deterministic) and many encodes in parallel (`--jobs`).

## Steps and files

| Step | Script | Output |
|---|---|---|
| 0. pick HDTF clips | `datasets/get_hdtf.py` | `selection.json`, `boxes.json`, yt-dlp scripts (see `datasets/README.md`) |
| 1. clips | `prepare_clips.py` | `clips/<seq>/<seq>_<size>.y4m`, `_rgb444.npz`, `crop_preview.png`, `clips/manifest.json` |
| 2. encode | `encode.py` | `run/bitstreams/...`, `run/encodes.jsonl` (bytes, kbps, time, keyframes, command) |
| 3. metrics | `metrics.py` | `run/metrics.jsonl`, tidy `run/metrics.csv`, `run/fvd.csv` |
| 4. BD-rate | `bdrate.py` | `run/bdrate_summary.csv`, `run/bdrate_per_clip.csv`, `run/bdrate.md` |
| 5. plots | `plot_rd.py` | `run/plots/rd_<size>_<metric>.png`, `rd_<size>_overview.png` |

Helpers: `common.py` (ffmpeg discovery, Y4M I/O, colour conversion, decoding),
`bitstream.py` (payload byte counting; `python -m baselines.bitstream file.266 vvc`).
`python -m baselines.bdrate --selftest` checks the BD-rate code.

## Comparing SemFace with the same code

1. Run SemFace on the clips of `clips/manifest.json` (use the `.y4m`, or the RGB
   from `metrics.load_reference(clip, "yuv420")`). Count **every** byte the receiver
   needs, including the reference/key frames and headers, but no transport headers.
2. Score with the same suite and reference:
   ```python
   from baselines.common import load_manifest
   from baselines.metrics import MetricSuite, load_reference
   clips = load_manifest("outputs/baselines/hdtf_v1/clips/manifest.json")["clips"]
   suite = MetricSuite(["psnr", "ssim", "lpips", "dists", "csim"])
   clip = clips[0]
   ref_yuv, ref_rgb = load_reference(clip, "yuv420")
   row = {"clip": clip["name"], "size": clip["size"], "codec": "semface", "q": point_id,
          "kbps": kbps, **suite.compute(ref_rgb, semface_rgb, ref_yuv=ref_yuv, cache_key=clip["name"])}
   ```
3. Write the rows to a CSV and compare:
   ```bash
   python -m baselines.bdrate --csv outputs/baselines/hdtf_v1/run/metrics.csv --extra-csv semface.csv --anchor vvc
   python -m baselines.plot_rd --csv outputs/baselines/hdtf_v1/run/metrics.csv --extra-csv semface.csv --out plots
   ```

## Caveats

- **Rate floors.** At 256², x264 cannot go below about 6–14 kbps, x265 about 5,
  AV1 about 7 (CRF 63) on our sample clips; only VVC reaches 2.5–3.5 kbps. BD-rate
  needs overlapping quality ranges: check the `overlap_*` columns in
  `bdrate_per_clip.csv`; SemFace's ~1–3 kbps points will mostly overlap only VVC at
  its lowest QPs. Report rate-matched comparisons (e.g. quality at VVC's lowest
  point) alongside BD-rate.
- **FVD** with 15 clips gives ~225 16-frame windows per point: usable for ranking,
  noisy in absolute value. Use the same clip set for every codec.
- **CSIM** aligns faces on the reference frame and applies the same alignment to
  the decoded frame (robust when the decoded face is too degraded to detect).
- Low-delay "fairness": each codec uses its own best constant-quality mode
  (CRF, or fixed QP for VVC) with its slowest sensible preset and no lookahead.
  Real-time conferencing encoders would use faster presets and CBR, which is worse
  for them; our baselines are therefore on the strong side.
