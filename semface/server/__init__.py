"""SemFace translation relay server.

A drop-in replacement for the team's translation server on port 8770, speaking the conference
app's relay protocol (protocol.py), with semface.speech underneath:

    'U' Opus in ─► Whisper (LocalAgreement streaming) ─► clauses ─► NLLB-200 ─► Qwen3-TTS in the
    speaker's own cloned voice ─► constant-delay player (D = 3 s) ─► 'V' Opus out (flags = 1)
                                                                 └► mouth driver ─► 'M' packets
    or, for listeners who hear the speaker's language, the original packets passed through (flags = 0).

Run:  python -m semface.server --port 8770       (setup/server.md)
Test: python tools/send_wav_client.py --wav speech.wav --hear es
"""
