"""Live (streaming) speech translation with a constant delay.

The offline pipeline translates a whole clip at once. Here speech is translated piece by piece as it
is heard, and every piece of translated speech is played a fixed delay D after the source speech it
translates started, so the listener hears a steady lag, as with a simultaneous interpreter, and the
video can be delayed by the same D to stay in sync.

    audio ─► streaming_asr ─► committed words ─► segmenter ─► units ─► MT ─► TTS ─► scheduler ─► output
                                                                                      (start = src_start + D)
"""
