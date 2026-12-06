"""Encode every clip x codec x QP/CRF point with LOW-DELAY settings.

Low delay here means: exactly one intra frame (the first), no picture reordering
(P or low-delay-B frames that only reference the past), no lookahead, no scene-cut
intra frames. Every bitstream is checked: keyframe count, decodable, frame count.

Codecs (name -> encoder):
  x264     libx264    -preset veryslow -tune zerolatency, CRF
  x265     libx265    -preset veryslow -tune zerolatency, CRF
  svtav1   libsvtav1  pred-struct=1 (low delay), keyint=-1, CRF
  aom_rt   libaom-av1 -usage realtime -cpu-used 5, lag-in-frames=0, CRF (end-usage=q)
  vvc      libvvenc   -preset slower, PicReordering=0, GOPSize=8 (low-delay B), IntraPeriod=-1,
                      fixed QP, QPA off (VVENC_PRESET=medium is ~5x faster, ~8 % more bits)
Optional: vvc_qpa (QPA on), aom_good (usage=good, lag 0), vvc_cli (vvencFFapp +
lowdelay cfg), vtm (VTM EncoderApp + encoder_lowdelay_vtm.cfg).

Usage:
  python -m baselines.encode --manifest outputs/baselines/clips/manifest.json \
      --run outputs/baselines/run1 --codecs x264 x265 svtav1 aom_rt vvc --jobs 8
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.bitstream import count_payload
from baselines.common import (DEFAULT_OUT, decode_to_yuv, find_ffmpeg, find_ffprobe, ffmpeg_has,
                              load_json, load_manifest, log, read_jsonl, read_y4m, run, save_json,
                              write_jsonl, write_raw_yuv, write_y4m)


@dataclass
class Job:
    clip: dict
    codec: "Codec"
    q: int
    frames: int
    threads: int
    out_path: Path


@dataclass
class Codec:
    name: str
    label: str                     # name used in plots/tables
    ext: str                       # bitstream file extension
    es_format: str                 # ffmpeg demuxer for decoding the elementary stream
    syntax: str                    # for payload counting: h264 | hevc | vvc | av1
    q_kind: str                    # "crf" or "qp"
    ten_bit: bool                  # decoder output is 10-bit (VVC main10)
    qps: dict[int, list[int]]      # default sweep per clip size (256, 512)
    backend: str = "ffmpeg"        # ffmpeg | vvencFFapp | vtm
    encoder: str = ""              # ffmpeg encoder name (ffmpeg backend)
    args: Callable[[int, int], list[str]] = field(default=lambda q, t: [])
    notes: str = ""


# Default sweeps (6 points each), calibrated on 3 talking-head sample clips at
# 256x256, 25 fps, ~10 s (payload kbps, I-frame included):
#   x264 CRF 26..51 -> ~70-85 .. 6-14 kbps   x265 CRF 26..51 -> ~70-90 .. 5-6 kbps
#   SVT-AV1 / libaom CRF 33..63 -> ~45-55 .. 7-9 kbps (CRF 63 is the AV1 floor)
#   VVC QP 27..52 -> ~30 .. 3-3.5 kbps (JVET GFVC anchors use QP 37-52)
# None of the conventional codecs can go much lower: x264/x265/AV1 bottom out at
# their maximum QP. The exact kbps depends on content; check encodes.jsonl and
# override with --qps if a curve does not overlap the range you care about.
# At 512x512 the same QPs give roughly 3-4x the rate.
def _x264(q: int, t: int) -> list[str]:
    return ["-c:v", "libx264", "-preset", "veryslow", "-tune", "zerolatency", "-crf", str(q),
            "-threads", str(t), "-x264-params",
            "keyint=infinite:scenecut=0:bframes=0:rc-lookahead=0:sync-lookahead=0:sliced-threads=0"]


def _x265(q: int, t: int) -> list[str]:
    pools = "none" if t <= 1 else str(t)
    return ["-c:v", "libx265", "-preset", "veryslow", "-tune", "zerolatency", "-crf", str(q),
            "-x265-params",
            f"keyint=-1:min-keyint=1:scenecut=0:bframes=0:rc-lookahead=0:frame-threads=1:"
            f"pools={pools}:info=0:log-level=error"]


def _svtav1(q: int, t: int) -> list[str]:
    # pred-struct=1 = low delay; keyint=-1 = only the first frame is a key frame.
    # SVT-AV1 forces tune=PSNR in low delay, so tune is not set.
    return ["-c:v", "libsvtav1", "-preset", os.environ.get("SVTAV1_PRESET", "4"), "-crf", str(q),
            "-svtav1-params", f"pred-struct=1:keyint=-1:scd=0:lp={max(t, 1)}"]


def _aom(usage: str, cpu: int) -> Callable[[int, int], list[str]]:
    def f(q: int, t: int) -> list[str]:
        return ["-c:v", "libaom-av1", "-usage", usage, "-cpu-used", str(cpu), "-lag-in-frames", "0",
                "-g", "1000000", "-keyint_min", "1000000", "-crf", str(q), "-b:v", "0",
                "-threads", str(t), "-row-mt", "1" if t > 1 else "0"]
    return f


def _vvenc(qpa: bool, preset: str | None = None) -> Callable[[int, int], list[str]]:
    """VVenC low-delay args. `preset` overrides $VVENC_PRESET (default slower); the demo's
    rate search uses a fast preset to find the QP region, then the real preset."""
    def f(q: int, t: int) -> list[str]:
        # GOPSize=8 + PicReordering=0 makes VVenC build its low-delay-B GOP (JVET LDB-like).
        # preset slower: about 7-9 % fewer bits than medium on our clips (closest to VTM), ~1-2 fps at 256x256
        return ["-c:v", "libvvenc", "-preset", preset or os.environ.get("VVENC_PRESET", "slower"), "-qp", str(q),
                "-qpa", "1" if qpa else "0", "-threads", str(t), "-vvenc-params",
                "PicReordering=0:GOPSize=8:IntraPeriod=-1:DecodingRefreshType=0:MCTFFutureReference=0"]
    return f


CODECS: dict[str, Codec] = {c.name: c for c in [
    Codec("x264", "H.264 (x264)", "h264", "h264", "h264", "crf", False,
          {256: [26, 31, 36, 41, 46, 51], 512: [26, 31, 36, 41, 46, 51]}, encoder="libx264", args=_x264),
    Codec("x265", "HEVC (x265)", "hevc", "hevc", "hevc", "crf", False,
          {256: [26, 31, 36, 41, 46, 51], 512: [26, 31, 36, 41, 46, 51]}, encoder="libx265", args=_x265),
    Codec("svtav1", "AV1 (SVT-AV1)", "obu", "obu", "av1", "crf", False,
          {256: [33, 40, 47, 53, 58, 63], 512: [33, 40, 47, 53, 58, 63]}, encoder="libsvtav1", args=_svtav1),
    Codec("aom_rt", "AV1 (libaom rt)", "obu", "obu", "av1", "crf", False,
          {256: [33, 40, 47, 53, 58, 63], 512: [33, 40, 47, 53, 58, 63]}, encoder="libaom-av1",
          args=_aom("realtime", 5)),
    Codec("aom_good", "AV1 (libaom good, lag 0)", "obu", "obu", "av1", "crf", False,
          {256: [33, 40, 47, 53, 58, 63], 512: [33, 40, 47, 53, 58, 63]}, encoder="libaom-av1",
          args=_aom("good", 2)),
    Codec("vvc", "VVC (VVenC LDB)", "266", "vvc", "vvc", "qp", True,
          {256: [27, 32, 37, 42, 47, 52], 512: [27, 32, 37, 42, 47, 52]}, encoder="libvvenc", args=_vvenc(False)),
    Codec("vvc_qpa", "VVC (VVenC LDB, QPA)", "266", "vvc", "vvc", "qp", True,
          {256: [27, 32, 37, 42, 47, 52], 512: [27, 32, 37, 42, 47, 52]}, encoder="libvvenc", args=_vvenc(True)),
    Codec("vvc_cli", "VVC (vvencFFapp lowdelay cfg)", "266", "vvc", "vvc", "qp", True,
          {256: [27, 32, 37, 42, 47, 52], 512: [27, 32, 37, 42, 47, 52]}, backend="vvencFFapp"),
    Codec("vtm", "VVC (VTM LDB)", "266", "vvc", "vvc", "qp", True,
          {256: [27, 32, 37, 42, 47, 52], 512: [27, 32, 37, 42, 47, 52]}, backend="vtm",
          notes="JVET anchor; slow; untested locally"),
]}
DEFAULT_CODECS = ["x264", "x265", "svtav1", "aom_rt", "vvc"]


# ------------------------------------------------------------ availability

def codec_available(c: Codec, ffmpeg: str) -> tuple[bool, str]:
    if c.backend == "ffmpeg":
        ok = ffmpeg_has(ffmpeg, "encoders", c.encoder)
        return ok, "" if ok else f"ffmpeg has no encoder '{c.encoder}'"
    if c.backend == "vvencFFapp":
        app = os.environ.get("VVENC_APP") or shutil.which("vvencFFapp")
        cfg = os.environ.get("VVENC_LOWDELAY_CFG")
        if not app:
            return False, "vvencFFapp not on PATH (or set VVENC_APP)"
        if not cfg or not Path(cfg).is_file():
            return False, "set VVENC_LOWDELAY_CFG to vvenc/cfg/experimental/lowdelay_medium.cfg"
        return True, ""
    if c.backend == "vtm":
        app = os.environ.get("VTM_ENCODER") or shutil.which("EncoderApp")
        cfg = os.environ.get("VTM_LOWDELAY_CFG")
        if not app:
            return False, "VTM EncoderApp not on PATH (or set VTM_ENCODER)"
        if not cfg or not Path(cfg).is_file():
            return False, "set VTM_LOWDELAY_CFG to VTM/cfg/encoder_lowdelay_vtm.cfg"
        return True, ""
    return False, f"unknown backend {c.backend}"


# ------------------------------------------------------------------ encoding

def _encode_cmd_ffmpeg(ffmpeg: str, job: Job) -> list[str]:
    c = job.codec
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", job.clip["y4m_abs"],
            "-frames:v", str(job.frames), *c.args(job.q, job.threads), "-f", c.es_format, str(job.out_path)]


def _encode_cli(job: Job, tmpdir: Path) -> list[str]:
    """Commands for the CLI backends (raw 8-bit YUV input written to tmpdir first)."""
    clip, c = job.clip, job.codec
    raw = tmpdir / "in.yuv"
    vid = read_y4m(clip["y4m_abs"], max_frames=job.frames)
    write_raw_yuv(raw, vid)
    w, h = vid.width, vid.height
    if c.backend == "vvencFFapp":
        app = os.environ.get("VVENC_APP") or shutil.which("vvencFFapp")
        return [app, "-c", os.environ["VVENC_LOWDELAY_CFG"], "--InputFile", str(raw), "--Size", f"{w}x{h}",
                "--InputBitDepth", "8", "--FrameRate", str(int(round(vid.fps))),
                "--FramesToBeEncoded", str(job.frames), "--QP", str(job.q), "--PerceptQPA", "0",
                "--Threads", str(job.threads), "--BitstreamFile", str(job.out_path),
                "--ReconFile", str(tmpdir / "rec.yuv")]
    if c.backend == "vtm":
        app = os.environ.get("VTM_ENCODER") or shutil.which("EncoderApp")
        return [app, "-c", os.environ["VTM_LOWDELAY_CFG"], "-i", str(raw), "-wdt", str(w), "-hgt", str(h),
                "-fr", str(int(round(vid.fps))), "-f", str(job.frames), "-q", str(job.q),
                "--InputBitDepth=8", "--InputChromaFormat=420", "-b", str(job.out_path)]
    raise ValueError(c.backend)


def count_keyframes(ffprobe: str, path: Path, es_format: str) -> int:
    out = run([ffprobe, "-v", "error", "-f", es_format, "-i", str(path), "-show_entries",
               "packet=flags", "-of", "csv=p=0"]).stdout
    return sum(1 for line in out.splitlines() if line.startswith("K"))


def encode_one(job: Job, ffmpeg: str, ffprobe: str, run_dir: Path, verify: bool,
               save_decoded: bool) -> dict:
    """Encode one point; return the record written to encodes.jsonl."""
    clip, c = job.clip, job.codec
    job.out_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"clip": clip["name"], "seq": clip["seq"], "size": clip["size"], "codec": c.name,
           "codec_label": c.label, "q_kind": c.q_kind, "q": job.q, "frames": job.frames,
           "fps": clip["fps"], "threads": job.threads, "es_format": c.es_format, "ten_bit": c.ten_bit,
           "bitstream": job.out_path.relative_to(run_dir).as_posix()}
    tmp = Path(tempfile.mkdtemp(prefix="semface_enc_"))
    try:
        cmd = (_encode_cmd_ffmpeg(ffmpeg, job) if c.backend == "ffmpeg" else _encode_cli(job, tmp))
        rec["cmd"] = " ".join(f'"{a}"' if " " in str(a) else str(a) for a in cmd)
        t0 = time.perf_counter()
        run(cmd, cwd=tmp)
        rec["enc_time_s"] = round(time.perf_counter() - t0, 3)
        rec["enc_fps"] = round(job.frames / max(rec["enc_time_s"], 1e-9), 2)
        sizes = count_payload(job.out_path, c.syntax)
        dur = job.frames / clip["fps"]
        rec["bytes_file"] = sizes["bytes_file"]
        rec["bytes_payload"] = sizes["bytes_payload"]
        rec["kbps"] = round(sizes["bytes_payload"] * 8 / dur / 1000, 4)
        rec["kbps_file"] = round(sizes["bytes_file"] * 8 / dur / 1000, 4)
        rec["bytes_by_unit_type"] = sizes["bytes_by_unit_type"]
        rec["n_keyframes"] = count_keyframes(ffprobe, job.out_path, c.es_format)
        if verify or save_decoded:
            dec = decode_to_yuv(ffmpeg, job.out_path, c.es_format, clip["width"], clip["height"],
                                c.ten_bit, clip["fps"])
            rec["decoded_frames"] = dec.frames
            if save_decoded:
                write_y4m(job.out_path.with_suffix(".dec.y4m"), dec)
        problems = []
        if rec["n_keyframes"] != 1:
            problems.append(f"{rec['n_keyframes']} keyframes (expected 1)")
        if "decoded_frames" in rec and rec["decoded_frames"] != job.frames:
            problems.append(f"decoded {rec['decoded_frames']} of {job.frames} frames")
        rec["status"] = "ok" if not problems else "warn: " + "; ".join(problems)
    except Exception as e:  # keep going; the failure is recorded
        rec["status"] = "error"
        rec["error"] = str(e)[-1500:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return rec


def parse_qps(items: list[str] | None) -> dict[str, list[int]]:
    """--qps x264=30,35,40 vvc=42,47 -> {codec: [q...]}"""
    out: dict[str, list[int]] = {}
    for it in items or []:
        name, vals = it.split("=", 1)
        out[name] = [int(v) for v in vals.split(",") if v]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(DEFAULT_OUT / "clips" / "manifest.json"))
    ap.add_argument("--run", default=str(DEFAULT_OUT / "run"), help="run folder (bitstreams + encodes.jsonl)")
    ap.add_argument("--codecs", nargs="+", default=DEFAULT_CODECS, help=f"any of: {', '.join(CODECS)}")
    ap.add_argument("--qps", nargs="*", help="override sweeps, e.g. x264=30,35,40 vvc=42,47,52")
    ap.add_argument("--max-points", type=int, default=0, help="use only the N lowest-rate points per codec (quick tests)")
    ap.add_argument("--clips", nargs="*", help="only these clip names (e.g. d11_256)")
    ap.add_argument("--sizes", nargs="*", type=int, help="only these sizes (256 512)")
    ap.add_argument("--frames", type=int, default=0, help="encode only the first N frames (default: all in clip)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="parallel encodes")
    ap.add_argument("--threads", type=int, default=1, help="threads per encoder (1 = deterministic, best throughput)")
    ap.add_argument("--ffmpeg", help="ffmpeg path (else $FFMPEG, else PATH)")
    ap.add_argument("--no-verify", action="store_true", help="skip the decode check")
    ap.add_argument("--save-decoded", action="store_true", help="also write decoded .dec.y4m files (large)")
    ap.add_argument("--force", action="store_true", help="re-encode points that already exist")
    a = ap.parse_args(argv)

    ffmpeg = find_ffmpeg(a.ffmpeg)
    ffprobe = find_ffprobe(ffmpeg)
    run_dir = Path(a.run).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    man = load_manifest(a.manifest)
    overrides = parse_qps(a.qps)

    codecs: list[Codec] = []
    for name in a.codecs:
        if name not in CODECS:
            raise SystemExit(f"unknown codec {name}; choose from {list(CODECS)}")
        ok, why = codec_available(CODECS[name], ffmpeg)
        if ok:
            codecs.append(CODECS[name])
        else:
            log(f"SKIP codec {name}: {why}")
    if not codecs:
        raise SystemExit("no codec available")

    clips = [c for c in man["clips"]
             if (not a.clips or c["name"] in a.clips) and (not a.sizes or c["size"] in a.sizes)]
    jobs: list[Job] = []
    for clip in clips:
        n = min(clip["frames"], a.frames) if a.frames else clip["frames"]
        for c in codecs:
            qs = overrides.get(c.name) or c.qps.get(clip["size"]) or c.qps[256]
            qs = sorted(qs, reverse=True)                     # highest QP = lowest rate first
            if a.max_points:
                qs = qs[: a.max_points]
            for q in qs:
                out = run_dir / "bitstreams" / clip["name"] / c.name / f"{c.name}_{c.q_kind}{q}.{c.ext}"
                jobs.append(Job(clip, c, q, n, a.threads, out))

    ver = run([ffmpeg, "-hide_banner", "-version"]).stdout.splitlines()[0]
    info_path = run_dir / "run.json"
    info = load_json(info_path) if info_path.is_file() else {}
    codec_info = info.get("codecs", {})                 # keep codecs from earlier calls
    codec_info.update({c.name: {"label": c.label, "q_kind": c.q_kind, "backend": c.backend,
                                "example_args": c.args(0, a.threads) if c.backend == "ffmpeg" else c.backend}
                       for c in codecs})
    info.update({"manifest": os.path.relpath(man["_path"], run_dir).replace("\\", "/"), "codecs": codec_info,
                 "ffmpeg": ver, "platform": platform.platform(), "python": sys.version.split()[0],
                 "threads_per_encode": a.threads, "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
    save_json(info_path, info)

    rec_path = run_dir / "encodes.jsonl"
    done = {(r["clip"], r["codec"], r["q"]): r for r in read_jsonl(rec_path)}
    todo = []
    for j in jobs:
        key = (j.clip["name"], j.codec.name, j.q)
        old = done.get(key)
        if (not a.force and old and old.get("status", "").startswith(("ok", "warn"))
                and old.get("frames") == j.frames and j.out_path.is_file()):
            continue
        todo.append(j)
    log(f"{len(jobs)} encode points, {len(todo)} to run, {a.jobs} in parallel "
        f"({len(clips)} clips x {[c.name for c in codecs]})")

    lock = threading.Lock()
    n_done = 0
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futs = {pool.submit(encode_one, j, ffmpeg, ffprobe, run_dir, not a.no_verify, a.save_decoded): j
                for j in todo}
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                done[(rec["clip"], rec["codec"], rec["q"])] = rec
                n_done += 1
                if n_done % 10 == 0 or n_done == len(todo):
                    write_jsonl(rec_path, sorted(done.values(), key=_sort_key))
            msg = (f"{rec['clip']:>16} {rec['codec']:>8} {rec['q_kind']}{rec['q']:<3} "
                   f"{rec.get('kbps', float('nan')):8.2f} kbps  {rec.get('enc_fps', 0):7.1f} fps  {rec['status']}")
            log(msg if rec["status"] != "error" else msg + "\n" + rec.get("error", ""))
    write_jsonl(rec_path, sorted(done.values(), key=_sort_key))
    bad = [r for r in done.values() if r["status"] != "ok"]
    log(f"done: {len(done)} records in {rec_path} ({len(bad)} not ok)")


def _sort_key(r: dict) -> tuple:
    return (r["size"], r["clip"], r["codec"], r["q"])


if __name__ == "__main__":
    main()
