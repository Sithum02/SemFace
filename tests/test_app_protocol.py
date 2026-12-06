"""SemFace app datachannel protocol: multi-frame reference set reassembly.

numpy-free. Run with pytest, or directly:

    python tests/test_app_protocol.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semface.app import protocol as P  # noqa: E402


def images(*sizes: int) -> list[bytes]:
    return [os.urandom(n) for n in sizes]


def feed_all(asm: P.ReferenceSetAssembler, chunks) -> list:
    """Every non-None result of feeding `chunks`."""
    out = []
    for c in chunks:
        r = asm.feed(c)
        if r is not None:
            out.append(r)
    return out


def test_round_trip_five_frames():
    imgs = images(30_000, 8 * 1024, 1, 0, 70_001)        # multi-chunk, exact, tiny, empty
    chunks = list(P.pack_reference_set(7, imgs))
    assert len(chunks) == 4 + 1 + 1 + 1 + 9
    done = feed_all(P.ReferenceSetAssembler(), chunks)
    assert done == [imgs]                                 # once, complete, in order


def test_nothing_until_the_last_chunk():
    imgs = images(20_000, 20_000, 20_000)
    chunks = list(P.pack_reference_set(1, imgs))
    asm = P.ReferenceSetAssembler()
    for c in chunks[:-1]:
        assert asm.feed(c) is None
    assert asm.pending == (2, 3)
    assert asm.feed(chunks[-1]) == imgs


def test_new_set_replaces_half_received_one():
    old = list(P.pack_reference_set(1, images(20_000, 20_000)))
    new_imgs = images(5_000, 9_000, 12_000)
    asm = P.ReferenceSetAssembler()
    assert feed_all(asm, old[:3]) == []                   # mid-call change cuts in
    assert feed_all(asm, P.pack_reference_set(2, new_imgs)) == [new_imgs]
    assert feed_all(asm, old[3:]) == []                   # stale tail never completes a set


def test_out_of_order_and_duplicate_chunks():
    imgs = images(25_000, 17_000, 3_000)
    chunks = list(P.pack_reference_set(9, imgs))
    shuffled = chunks[::-1] + [chunks[0]]                 # reversed, plus a duplicate
    done = feed_all(P.ReferenceSetAssembler(), shuffled)
    assert done[0] == imgs


def test_resending_the_same_set_completes_again():
    imgs = images(10_000)
    asm = P.ReferenceSetAssembler()
    assert feed_all(asm, P.pack_reference_set(3, imgs)) == [imgs]
    assert feed_all(asm, P.pack_reference_set(3, imgs)) == [imgs]   # greeting retried


def test_set_id_wraps():
    imgs = images(100)
    chunk = next(P.pack_reference_set(256 + 4, imgs))
    assert chunk[2] == 4


def test_malformed_chunks_rejected():
    good = next(P.pack_reference_set(1, images(100)))
    asm = P.ReferenceSetAssembler()
    for bad in (b"", b"B\x02", b"X" + good[1:], good[:1] + b"\x01" + good[2:],
                good[:3] + bytes([5, 3]) + good[5:]):       # index >= count
        try:
            asm.feed(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad[:9]!r}")


def test_set_size_limits():
    for n in (0, P.MAX_REFERENCE_FRAMES + 1):
        try:
            list(P.pack_reference_set(1, images(*([10] * n))))
        except ValueError:
            continue
        raise AssertionError(f"accepted a set of {n}")


def test_diff_t_ms_wrap():
    assert P.diff_t_ms(5, 0xFFFFFFFB) == 10
    assert P.diff_t_ms(0xFFFFFFFB, 5) == -10
    assert P.diff_t_ms(-3, 2) == -5                       # negative playheads too


def _run_all() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:                          # noqa: BLE001
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())
