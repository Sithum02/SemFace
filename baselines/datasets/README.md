# Test clips: HDTF

HDTF (Zhang et al., CVPR 2021) is 15.8 h of high-resolution talking-head video
from YouTube (362 identities), released as a list of URLs plus clip time stamps
and crop windows, under CC BY 4.0. Repo: <https://github.com/MRzzm/HDTF>.

We use **15 test clips** (5 from each HDTF subset: RD, WDA, WRA;
one clip per person), 10 s each, plus 10 spares in case a video is no longer on
YouTube. Nothing is downloaded by our scripts; you run the commands below.

## Annotation format (`HDTF_dataset/`)

| file | line format |
|---|---|
| `{RD,WDA,WRA}_video_url.txt` | `<video> <youtube url>` |
| `*_annotion_time.txt` | `<video>.mp4 mm:ss-mm:ss [mm:ss-mm:ss ...]` (clip 0, clip 1, ...) |
| `*_crop_wh.txt` | `<video>_<clip>.mp4 <x> <w> <y> <h>` (square window, pixels at the resolution below) |
| `*_resolution.txt` | `<video>.mp4 <height>` (720 or 1080; a few lines say 0/360/700 and are not used) |
| `*_crop_ratio.txt` | window zoom for re-detecting the crop at another resolution (not needed here) |

## Steps (run from the repo root)

```bash
# 1. get the annotation files (text only, ~100 kB)
git clone --depth 1 https://github.com/MRzzm/HDTF third_party/HDTF

# 2. pick the clips and write the download commands
python baselines/datasets/get_hdtf.py --hdtf-dir third_party/HDTF/HDTF_dataset --out data/hdtf

# 3. download 12-second sections (needs yt-dlp and ffmpeg on PATH)
pip install -U yt-dlp
bash data/hdtf/download.sh          # Linux / Git Bash
#   or, in PowerShell:  .\data\hdtf\download.ps1

# 4. make the 256/512 clips with the HDTF crop windows, then run everything
python -m baselines.run_all --inputs data/hdtf/raw --boxes-json data/hdtf/boxes.json \
    --out outputs/baselines/hdtf_v1 --jobs 32 --fvd
```

Each download line looks like:

```
yt-dlp -f "bv*[height<=720]+ba/b[height<=720]" --merge-output-format mp4 \
  --download-sections "*00:00:07-00:00:19" --force-keyframes-at-cuts \
  -o "data/hdtf/raw/RD_Radio11_0.%(ext)s" "https://www.youtube.com/watch?v=..."
```

- The section starts 2 s after the annotated clip start (`--offset`) and is 12 s
  long (`--seconds`), enough for 250 frames at 25 fps.
- The height limit matches the resolution the crop window was annotated at. If
  YouTube serves a smaller size, `prepare_clips.py` rescales the window
  (`ref_height` in `boxes.json`).
- If a test clip fails ("FAILED ..."), delete its entry or let a spare take its
  place: `prepare_clips.py` uses whatever is in `data/hdtf/raw`, so download
  spares until there are 15 clips and remove extra files. Note in the report which
  clips were used (`clips/manifest.json` lists them).
- Check `outputs/baselines/hdtf_v1/clips/<seq>/crop_preview.png` once: the green
  square is the crop.
- Keep the data out of git (`data/` is git-ignored) and cite HDTF.

## Alternatives

- A preprocessed HDTF copy exists on Hugging Face (search "HDTF"); check its
  licence and crop before mixing it with these clips.
- Any other talking-head video works: `prepare_clips.py --inputs my.mp4` finds the
  face (OpenCV or mediapipe if installed), or pass `--box x,y,w,h`.
