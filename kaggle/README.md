# SemFace on Kaggle

Kaggle's free GPUs (2× T4 16 GB, about 30 GPU-hours a week) run GAGAvatar render jobs next to the server. The render path needs no face tracker and no pytorch3d. Avatars arrive pre-tracked (`train.refiner.export_tracked`), and `semface/render/_p3d_shim.py` covers the rest.

## What goes up (one private dataset)

`outputs/semface_kaggle.tgz`, built on the laptop from an explicit file list:

```powershell
cd "D:\FYP\New folder"
tar --exclude=__pycache__ --exclude=.pytest_cache -czf outputs\semface_kaggle.tgz semface train tools kaggle weights/arkit_to_flame/gagavatar_synth.npz weights/mediapipe/face_landmarker.task outputs/refiner/server_seed outputs/refiner/tracked_public outputs/refiner/tracked_public_holdout outputs/codes_public/d11.npz outputs/codes_public/d13.npz outputs/codes_public/s18.npz
```

- **In it:** code, 32 public avatars, the 4 public hold-outs, v2's training checkpoint with its arguments removed, FLAME rows only, and the public clips' codes.
- **Never in it:** the user's recordings, renders or codes (`06.12.2026/`, `outputs/codes/`, `outputs/demo/`), `outputs/refiner/tracked/` (3 of its files are the user's face), or the raw `gagavatar_synth_pairs.npz` (it names the user's clip).
- **From the internet inside the notebook:** GAGAvatar (GitHub + Hugging Face), the rasterizer, PeizhiYan's mapping and DINOv2's hub code. Nothing large is uploaded.

## Notebooks

| Notebook | Job | Time (T4 x2) | Output |
|---|---|---|---|
| `semface_map_v2.ipynb` | Map v2 pairs: sampled FLAME expressions rendered on 32 faces, read back by MediaPipe (2,500 per face) | ~1 h (est.) | `map_v2/gagavatar_synth_v2_pairs_*.npz`, a first ridge fit, logs |

`setup_env.sh` builds the environment in about 5–8 min (mostly the rasterizer, built for sm_75). Every notebook calls it.

## Running one

1. **Dataset:** kaggle.com → Datasets → New Dataset. Upload `semface_kaggle.tgz`, name it `semface-code`, and keep it **Private**.
2. **Notebook:** kaggle.com → Code → New Notebook → File → Import Notebook, then pick the `.ipynb` file from this folder.
3. **Session options** (right panel):
   - Accelerator: **GPU T4 x2**.
   - Internet: **On** (needs a phone-verified account).
   - Add Input → Your Datasets → `semface-code`.
4. **First time:** run cells 1–2 by hand and wait for `environment ready`. Then Save Version → **Save & Run All (Commit)**. The commit runs in the background, and the browser can be closed.
5. **Results:** the version's Output tab. Download the output folder into `D:\FYP\New folder\outputs\` on the laptop.
