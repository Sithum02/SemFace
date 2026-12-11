"""Stream time <-> sender t_ms mapping, gap filling, re-anchoring, and the stream clock; plus the
live constant-delay scheduler's start/speed-up decision.

Run: python -m pytest tests/test_server_timeline.py   or   python tests/test_server_timeline.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semface.server.stream import LiveDelayScheduler
from semface.server.timeline import StreamClock, UpstreamTimeline
from semface.speech.live.units import SourceUnit

SR = 24_000


def _feed(tl, seq, t_ms, n=480):
    acc = tl.accept(seq, t_ms)
    if acc.accept:
        if acc.silence:
            tl.advance(acc.silence)
        tl.advance(n, t_ms)
    return acc


def test_continuous_packets_map_linearly():
    tl = UpstreamTimeline(SR)
    for k in range(100):
        assert _feed(tl, k, 1000 + 20 * k).silence == 0
    assert tl.samples == 100 * 480
    assert tl.t_ms_at(0.0) == 1000 and tl.t_ms_at(0.5) == 1500 and tl.t_ms_at(1.234) == 2234


def test_lost_packets_are_filled_and_mapping_stays_linear():
    tl = UpstreamTimeline(SR)
    _feed(tl, 1, 1000)
    acc = _feed(tl, 5, 1080)  # packets 2-4 lost: 60 ms missing
    assert acc.silence == 1440 and not acc.reanchored
    assert tl.samples == 480 + 1440 + 480
    assert tl.t_ms_at(0.08) == 1080  # stream time 80 ms is the start of packet 5


def test_long_gap_inserts_a_pause_and_reanchors():
    tl = UpstreamTimeline(SR, long_gap_fill_ms=1000)
    for k in range(10):
        _feed(tl, k, 1000 + 20 * k)
    acc = _feed(tl, 10, 9000)  # 7.8 s of nothing (mic paused / reconnect)
    assert acc.reanchored and acc.silence == SR
    assert tl.t_ms_at(0.2 + 1.0) == 9000  # after the inserted second, the new stamps rule
    assert tl.t_ms_at(0.1) == 1100  # older stream times keep their old mapping


def test_backward_jump_reanchors_without_dropping_audio():
    tl = UpstreamTimeline(SR)
    for k in range(5):
        _feed(tl, k, 1000 + 20 * k)
    acc = _feed(tl, 5, 1060)  # the app re-anchored its mic clock 40 ms back
    assert acc.accept and acc.reanchored and acc.silence == 0
    assert tl.t_ms_at(0.1) == 1060 and tl.samples == 6 * 480


def test_duplicate_packet_is_dropped():
    tl = UpstreamTimeline(SR)
    _feed(tl, 7, 1000)
    assert not tl.accept(7, 1000).accept


def test_t_ms_wraps_at_2_32():
    tl = UpstreamTimeline(SR)
    start = 2**32 - 40
    for k in range(5):
        assert _feed(tl, k, (start + 20 * k) % 2**32).silence == 0
    assert tl.t_ms_at(0.0) == start and tl.t_ms_at(0.04) == 0 and tl.t_ms_at(0.08) == 40


def test_stream_clock_uses_fastest_arrivals():
    clock = StreamClock(window_s=10)
    base = 100.0
    jitter = [0.05, 0.0, 0.12, 0.03, 0.0, 0.2]
    for k, j in enumerate(jitter):
        end = (k + 1) * 0.02
        clock.on_packet(end, base + 0.03 + end + j)  # 30 ms network delay + jitter
    assert abs(clock.offset() - (base + 0.03)) < 1e-9
    assert abs(clock.now(base + 0.03 + 1.0) - 1.0) < 1e-9
    assert abs(clock.wall_at(2.0) - (base + 2.03)) < 1e-9


def _unit(i, start, end, pause_after=0.0, released=None):
    return SourceUnit(i, "hello there my friend", start, end, released if released is not None else end + 0.5,
                      "pause", pause_after)


def test_live_scheduler_starts_at_src_start_plus_delay():
    s = LiveDelayScheduler(3.0, max_speedup=1.3, min_gap_s=0.15, stream_rtf=0.3)
    start, speed, deadline = s.plan(_unit(0, 1.0, 2.5, pause_after=1.0), "hola amigo mio", [(2.9, 0.32)], None, False)
    assert start == 4.0 and speed == 1.0 and abs(deadline - (2.5 + 1.0 + 3.0 - 0.15)) < 1e-9


def test_live_scheduler_late_clause_starts_when_ready_and_speeds_up():
    s = LiveDelayScheduler(3.0, max_speedup=1.3, min_gap_s=0.15, stream_rtf=0.3)
    long_text = "una frase bastante larga que no cabe en su sitio " * 2
    start, speed, _ = s.plan(_unit(0, 1.0, 2.5), long_text, [(5.0, 0.32)], None, False)
    assert start >= 5.0 and speed > 1.0


def test_live_scheduler_does_not_hurry_into_silence():
    s = LiveDelayScheduler(6.0, max_speedup=1.3, min_gap_s=0.15)
    unit = _unit(0, 1.0, 1.5, pause_after=0.5)  # half a second of speech, 1.4 s of translation
    _, hurried, _ = s.plan(unit, "gracias", [(3.0, 1.4)], None, True)
    _, calm, _ = s.plan(unit, "gracias", [(3.0, 1.4)], None, True, quiet_until=3.0)
    _, spoke_on, _ = s.plan(unit, "gracias", [(3.0, 1.4)], _unit(1, 2.0, 3.0), True, quiet_until=3.0)
    assert hurried == 1.3 and calm == 1.0 and spoke_on == 1.3


def test_live_scheduler_waits_for_previous_clause():
    s = LiveDelayScheduler(3.0, stream_rtf=0.3)
    first = _unit(0, 1.0, 2.0)
    start, _, _ = s.plan(first, "hola", [(2.0, 1.0)], None, True)
    from semface.speech.live.units import TranslatedUnit
    import numpy as np

    s.finish(TranslatedUnit(first, "hola", np.zeros(24_000, np.float32), 24_000, 2.0,
                            chunk_ready=[2.0], chunk_seconds=[1.0]), start + 2.5)
    start2, _, _ = s.plan(_unit(1, 2.2, 3.0), "adios", [(3.0, 0.5)], None, True)
    assert start2 >= start + 2.5 + 0.15


def test_live_scheduler_replans_earlier_as_pieces_arrive():
    # A slow prior (3 s of generation per second of audio) makes the first plan wait for most of
    # the clause; the clause's own pieces then show it is fast, and the plan moves back to target.
    s = LiveDelayScheduler(3.0, stream_rtf=3.0)
    unit = _unit(0, 1.0, 3.5, pause_after=1.0)
    text = "una frase de prueba bastante larga"
    first, _, _ = s.plan(unit, text, [(3.0, 0.32)], None, False)
    later, _, _ = s.plan(unit, text, [(3.0, 0.32), (3.1, 0.64), (3.2, 0.64)], None, False)
    assert first > 5.0 and later == 4.0


if __name__ == "__main__":
    import traceback

    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception:
                failed += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if failed else 0)


def test_keep_up_margin_delays_only_stream_bound_starts():
    """The margin is added where the TTS stream decides the start (late clause), not where D does."""
    long_text = "una frase bastante larga que no cabe en su sitio " * 2
    starts = {}
    for margin in (0.0, 0.25):
        s = LiveDelayScheduler(3.0, max_speedup=1.3, min_gap_s=0.15, stream_rtf=0.9)
        s.keep_up_margin_s = margin
        late, _, _ = s.plan(_unit(0, 1.0, 2.5), long_text, [(5.0, 0.32)], None, False)
        on_time, _, _ = s.plan(_unit(0, 1.0, 2.5, pause_after=1.0), "hola amigo mio", [(2.9, 0.32)], None, False)
        starts[margin] = (late, on_time)
    assert abs(starts[0.25][0] - starts[0.0][0] - 0.25) < 1e-9
    assert starts[0.25][1] == starts[0.0][1] == 4.0
