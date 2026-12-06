# Adapted from the team's fomm_conference app (D:\FYP\FOMM\fomm_conference).
"""
SemFace conference app: a semantic, multilingual video call over aiortc.

Instead of shipping pixels, every participant transmits:

  * reference — 3–5 frames of their face, sent once over a reliable channel
                (and again if they change it mid-call);
  * motion    — one SemanticCode per captured frame (head pose + 52 ARKit
                blendshapes, see semface/code/), a few dozen bytes each;
  * audio     — Opus through the relay server, which forwards it untouched or
                translates it per listener, and for translated speech also
                sends audio-driven mouth motion ('M' packets).

Each receiver redraws every face with a Renderer (semface/render/), merging the
webcam code with the translated-speech mouth. Run it with:

    python -m semface.app.client --room demo --name Alice --renderer stub
"""

import os as _os

# onnxruntime / torch / mediapipe each ship their own Intel OpenMP runtime; on
# Windows the second one to load aborts the process. Must be set before either.
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"
