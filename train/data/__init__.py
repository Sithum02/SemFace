"""Training data: source videos -> training-ready records (docs/PLAN.md, jobs T1-T7).

    python -m train.data.prepare --src RAW_DIR --out PREP_DIR --workers N     # CPU, resumable
    python -m train.data.track_refs --manifest PREP_DIR/manifest.jsonl --gpu 0  # GPU, once per reference
    python -m train.data.hdtf_download --hdtf-dir third_party/HDTF/HDTF_dataset --out RAW_DIR

Modules: video_io (PyAV decode at 25 fps, H.264 and wav writing), crop (the
stable head crop), records (identities, splits, meta.json, manifest, loaders),
prepare (the per-clip pipeline and CLI), track_refs (GAGAvatar_track on the
reference PNGs), hdtf_download (yt-dlp commands for every HDTF clip).
Server steps: setup/server_training.md.
"""
