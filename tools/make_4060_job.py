"""Build the add-on pack for the friend's RTX 4060 laptop: a personal-refiner study,
plus everything a plain SemFace checkout (git clone) lacks to run it and to join calls.

    python tools/make_4060_job.py --zip            # -> outputs/semface_4060_pack.zip

The friend unzips it INTO his checkout folder. It adds only git-ignored paths:
  third_party/GAGAvatar/          GAGAvatar's code and weights (742 MB)
  third_party/rasterizer/         the prebuilt Gaussian rasterizer (sm_86/sm_89, Python 3.11)
  third_party/torch_home/         DINOv2's hub code, so torch.hub downloads nothing
  weights/refiner/student_base.pt the fast refiner for calls (git-ignored, so it comes by copy)
  weights/mediapipe/              the face tracker model
  weights/personal/s42/           a public pre-tracked face and its personal refiner (the guest's default)
  outputs/job_4060/               the study: run_job.ps1, its own code snapshot, 5 public faces, ArcFace
run_job.ps1 makes <checkout>/.venv on first use (tools/setup_venv.ps1, ~3.5 GB of downloads), so the
same checkout then also runs tools/call_guest.ps1. The study runs unattended for ~3-4 h, can be stopped
and restarted at any time (finished runs are kept), and ends with results_4060.zip to send back.

The question (8-9 Dec): personal refiners are the largest quality gain we have
(the friend's face 26.7 -> 32.9 dB, ArcFace 0.880 -> 0.947), so what is the
best recipe before the demo avatars are remade?
  A  base student (v4_id), 2,500 steps          the current recipe
  B  base5 student, 2,500 steps                   a bigger start (same cost on the 2050 with CUDA graphs)
  C  base5, 2,500 steps + identity loss 0.1       does likeness gain more?
  E  base (v4_id), 2,500 steps + identity loss 0.1
  D  base5, 7,500 steps + identity loss 0.1       does longer pay?
on 5 public faces: the 4 public hold-outs (no student ever saw them) and s42.
Only public faces and model weights go in it, never the user's face.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "outputs" / "kit_4060"          # the vetted 7 Dec kit: GAGAvatar, rasterizer, DINOv2 code
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")

STUDENTS = {"student_v4_id.pt": ROOT / "weights/refiner/student_v4_id.pt",
            "student_v3_base5_183k.pt": ROOT / "weights/refiner/student_v3_base5_183k.pt"}
FACES = {**{f"public_holdout_{i + 1}": p for i, p in
            enumerate(sorted((ROOT / "outputs/refiner/tracked_public_holdout").glob("*.pt")))},
         "s42": KIT / "refs/s42_tracked.pt"}
POOL = ROOT / "outputs/refiner/server_seed/flame_codes_v2.npz"
MAP = ROOT / "weights/arkit_to_flame/gagavatar_synth.npz"
ARCFACE = Path(os.environ.get("INSIGHTFACE_HOME", Path.home() / ".insightface")) / "models/buffalo_l/w600k_r50.onnx"
# the checkout's git-ignored files: path in the checkout -> source
EXTRAS = {"third_party/GAGAvatar": KIT / "repo/third_party/GAGAvatar",
          "third_party/torch_home": KIT / "torch_home",
          "third_party/rasterizer/diff_gaussian_rasterization_32d": KIT / "site_extras/diff_gaussian_rasterization_32d",
          "weights/refiner/student_base.pt": ROOT / "weights/refiner/student_base.pt",
          "weights/mediapipe/face_landmarker.task": ROOT / "weights/mediapipe/face_landmarker.task",
          "weights/personal/s42/avatar.pt": ROOT / "weights/personal/s42/avatar.pt",
          "weights/personal/s42/refiner.pt": ROOT / "weights/personal/s42/refiner.pt"}
PRIVATE = ("me", "me_long", "friend", "WIN_2026", "Sithum")
# names that must never appear inside a shipped weight/data file (paths, the user's clip, names)
PRIVATE_BYTES = re.compile(rb"(Sithum|WIN_2026|me_long|personal[/\\\\]me\b|friend|D:[/\\\\]FYP|imansha)", re.I)
DATA = {".pt", ".pth", ".npz", ".npy", ".onnx", ".task", ".json", ".bin"}
STORED = {".pt", ".onnx", ".npz", ".task", ".pyd", ".zip"}        # already compressed: store, don't deflate

RUNNER = r'''"""Personal-refiner study (see README.txt). Resumable: finished runs are kept.

    python job_runner.py              # everything, in priority order
    python job_runner.py --quick      # a 30-step smoke test of every setting on one face
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
FACES = sorted((HERE / "data" / "faces").glob("*.pt"))
# name, starting student, steps, identity-loss weight; in priority order
CONFIGS = [("A_base_2500", "student_v4_id.pt", 2500, 0.0),
           ("B_base5_2500", "student_v3_base5_183k.pt", 2500, 0.0),
           ("C_base5_2500_id", "student_v3_base5_183k.pt", 2500, 0.1),
           ("E_base_2500_id", "student_v4_id.pt", 2500, 0.1),
           ("D_base5_7500_id", "student_v3_base5_183k.pt", 7500, 0.1)]
KEYS = ("student_psnr", "student_ssim", "student_csim")


def summarize(res: Path, started: float, done: int, total: int) -> None:
    rows = []
    for cfg, student, steps, w_id in CONFIGS:
        for face in FACES:
            rep = res / "cells" / cfg / face.stem / "report.json"
            if rep.is_file():
                r = json.loads(rep.read_text())
                sh, pe = r.get("shared") or {}, r.get("personal") or {}
                rows.append({"config": cfg, "face": face.stem, "student": student, "steps": steps, "w_id": w_id,
                             "minutes": r.get("minutes"),
                             **{f"shared_{k}": sh.get(k) for k in KEYS}, **{f"personal_{k}": pe.get(k) for k in KEYS}})
    if not rows:
        return
    with open(res / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# Personal-refiner study on this GPU", "",
             f"{done}/{total} runs, {(time.time() - started) / 60:.0f} min this session", "",
             "| setting | faces | PSNR vs teacher (dB) | SSIM | ArcFace | gain over the shared student (dB / ArcFace) | min per run |",
             "|---|---|---|---|---|---|---|"]
    for cfg, *_ in CONFIGS:
        rs = [r for r in rows if r["config"] == cfg and r["personal_student_psnr"] is not None]
        if not rs:
            continue
        m = lambda k: sum(r[k] for r in rs) / len(rs)
        lines.append(f"| {cfg} | {len(rs)} | {m('personal_student_psnr'):.2f} | {m('personal_student_ssim'):.4f} | "
                     f"{m('personal_student_csim'):.4f} | {m('personal_student_psnr') - m('shared_student_psnr'):+.2f} / "
                     f"{m('personal_student_csim') - m('shared_student_csim'):+.4f} | {m('minutes'):.1f} |")
    (res / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def pack(res: Path) -> Path:
    out = HERE / "results_4060.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in res.rglob("*"):
            keep = p.suffix in (".json", ".md", ".csv", ".log", ".txt", ".png") or \
                (p.name == "refiner.pt" and p.parent.name == "s42")
            if p.is_file() and keep and "run" not in p.relative_to(res).parts:
                z.write(p, p.relative_to(res))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="30 steps, one face, every setting (a smoke test)")
    ap.add_argument("--only", default="", help="comma-separated setting names")
    a = ap.parse_args()
    res = HERE / ("results_quick" if a.quick else "results")
    (res / "logs").mkdir(parents=True, exist_ok=True)
    import torch
    (res / "machine.txt").write_text(f"{torch.cuda.get_device_name(0)}\ntorch {torch.__version__}\n"
                                     f"python {sys.version.split()[0]}\n")
    faces = FACES[-1:] if a.quick else FACES
    todo = [(c, f) for c in CONFIGS for f in faces if not a.only or c[0] in a.only.split(",")]
    total, done, started = len(todo), 0, time.time()
    env = {**os.environ, "PYTHONPATH": str(CODE), "PYTHONWARNINGS": "ignore", "HF_HUB_OFFLINE": "1",
           "INSIGHTFACE_HOME": str(HERE / "insightface")}
    for (cfg, student, steps, w_id), face in todo:
        out = res / "cells" / cfg
        if (out / face.stem / "report.json").is_file():
            done += 1
            continue
        steps = 30 if a.quick else steps
        print(f"[{time.strftime('%H:%M')}] {cfg} on {face.stem} ({steps} steps)  run {done + 1}/{total}", flush=True)
        cmd = [sys.executable, "-u", "-m", "train.refiner.personalize", "--avatar", str(face), "--name", face.stem,
               "--student", str(CODE / "weights" / "refiner" / student), "--steps", str(steps),
               "--w-id", str(w_id), "--pairs", str(HERE / "data" / "flame_codes_v2.npz"), "--out-root", str(out)]
        t0 = time.time()
        with open(res / "logs" / f"{cfg}__{face.stem}.log", "w", encoding="utf-8") as log:
            rc = subprocess.call(cmd, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT)
        if rc != 0:
            print(f"   FAILED (exit {rc}); see {res / 'logs' / f'{cfg}__{face.stem}.log'}", flush=True)
            if a.quick:
                return rc
            continue
        shutil.rmtree(out / face.stem / "run", ignore_errors=True)      # training checkpoints
        done += 1
        r = json.loads((out / face.stem / "report.json").read_text())
        sh, pe = r.get("shared") or {}, r.get("personal") or {}
        left = (time.time() - started) / max(1, done) * (total - done) / 60
        print(f"   {(time.time() - t0) / 60:.1f} min: PSNR {sh.get('student_psnr', 0):.2f} -> {pe.get('student_psnr', 0):.2f} dB, "
              f"ArcFace {sh.get('student_csim', 0):.3f} -> {pe.get('student_csim', 0):.3f}   (about {left:.0f} min left)",
              flush=True)
        summarize(res, started, done, total)
    summarize(res, started, done, total)
    z = pack(res)
    print(f"\nDone: {done}/{total} runs. Send back this file: {z}")
    return 0 if done == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''

RUN_PS1 = r'''# SemFace personal-refiner study on this laptop's GPU. In PowerShell, from the SemFace checkout folder:
#   powershell -ExecutionPolicy Bypass -File .\outputs\job_4060\run_job.ps1 -Quick   (first: setup + a 5-minute check)
#   powershell -ExecutionPolicy Bypass -File .\outputs\job_4060\run_job.ps1          (the full study, ~3-4 h)
# It expects to sit in <checkout>\outputs\job_4060 next to the add-on pack's third_party\ (or pass -Repo).
# The first run makes <checkout>\.venv (setup_venv.ps1: Python 3.11, ~3.5 GB of downloads).
param([string]$Repo = "", [string]$Python = "", [switch]$Quick)
$ErrorActionPreference = "Continue"       # native tools write warnings to stderr; exit codes are checked
if (-not $Repo) { $Repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent }
$Repo = (Resolve-Path $Repo).Path
if (-not (Test-Path "$Repo\third_party\GAGAvatar\assets\GAGAvatar.pt")) {
  throw "No GAGAvatar in $Repo\third_party: unzip semface_4060_pack.zip into the SemFace checkout folder, or pass -Repo <checkout>"
}
$py = if ($Python) { $Python } else { "$Repo\.venv\Scripts\python.exe" }
$check = "import torch, cv2, onnx2torch, mediapipe, diff_gaussian_rasterization_32d; assert torch.cuda.is_available()"
$ok = $false
if (Test-Path $py) { & $py -c $check *> $null; $ok = ($LASTEXITCODE -eq 0) }
if (-not $ok) {
  if ($Python) { throw "The Python at $Python lacks a package: $check" }
  Write-Host "== first-time setup of $Repo\.venv (10-30 min, needs internet) =="
  & "$PSScriptRoot\setup_venv.ps1" -Repo $Repo
}
if (-not (Test-Path "$PSScriptRoot\code\third_party")) {
  cmd /c mklink /J "$PSScriptRoot\code\third_party" "$Repo\third_party" | Out-Null      # the checkout's GAGAvatar
}
$env:TORCH_HOME = "$Repo\third_party\torch_home"         # DINOv2's hub code, no download
$env:PYTHONWARNINGS = "ignore"
Set-Location $PSScriptRoot
& $py -c "import torch; print('GPU:', torch.cuda.get_device_name(0))"
Write-Host "== keep the laptop plugged in and awake; you can stop with Ctrl+C and run this again later =="
if ($Quick) { & $py -u job_runner.py --quick } else { & $py -u job_runner.py }
'''

README = """SemFace job for the RTX 4060: which recipe makes the best personal avatars?

This folder came in semface_4060_pack.zip, unzipped into your SemFace checkout (git clone).
Everything in the pack is git-ignored: git status stays clean.

1. Plug the laptop in, set it to never sleep while plugged in, and close games or other GPU programs.
   It needs Python 3.11 (winget install -e --id Python.Python.3.11) and internet for the first run.
2. Open PowerShell in the checkout folder (the one with semface\\ and tools\\ in it) and run:
       powershell -ExecutionPolicy Bypass -File .\\outputs\\job_4060\\run_job.ps1 -Quick
   The first time it sets up .venv (10-30 min, ~3.5 GB), then a 5-minute check.
   It should end with "Done: 5/5 runs".
3. Then the real job (~3-4 hours, unattended):
       powershell -ExecutionPolicy Bypass -File .\\outputs\\job_4060\\run_job.ps1
   You can stop it with Ctrl+C and run the same command later: finished runs are kept.
4. Send back  outputs\\job_4060\\results_4060.zip  (a few tens of MB).

It only fine-tunes small networks on 5 public faces; nothing is uploaded anywhere.
The same .venv, weights\\refiner\\student_base.pt and weights\\personal\\s42 also make calls
work from this checkout:  powershell -ExecutionPolicy Bypass -File .\\tools\\call_guest.ps1 -Server <host IP>
"""


def _private_hits(path: Path) -> set:
    """Private names inside a file (and inside a .pt's zip members)."""
    data = path.read_bytes()
    hits = {m.group(0) for m in PRIVATE_BYTES.finditer(data)}
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                hits |= {m.group(0) for m in PRIVATE_BYTES.finditer(z.read(n))}
    return hits


def build_job(out: Path) -> None:
    for name in PRIVATE:
        for p in list(FACES.values()) + list(STUDENTS.values()):
            assert name not in p.parts and name not in p.stem, f"private file in the job: {p}"
    if out.exists():
        shutil.rmtree(out)
    code = out / "code"
    shutil.copytree(ROOT / "semface", code / "semface", ignore=IGNORE)
    (code / "train").mkdir(parents=True)
    shutil.copy2(ROOT / "train" / "__init__.py", code / "train" / "__init__.py")
    shutil.copytree(ROOT / "train" / "refiner", code / "train" / "refiner",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.sh", "outputs"))
    (code / "tools").mkdir(parents=True)                  # the ArcFace measure (cv2.dnn) used by evaluate.py
    shutil.copy2(ROOT / "tools" / "compare_metrics.py", code / "tools" / "compare_metrics.py")
    (code / "weights" / "refiner").mkdir(parents=True)
    for name, src in STUDENTS.items():
        shutil.copy2(src, code / "weights" / "refiner" / name)
    (code / "weights" / "mediapipe").mkdir(parents=True)          # face points for the ArcFace crop
    shutil.copy2(ROOT / "weights" / "mediapipe" / "face_landmarker.task", code / "weights" / "mediapipe")
    (code / "weights" / "arkit_to_flame").mkdir(parents=True)
    shutil.copy2(MAP, code / "weights" / "arkit_to_flame" / MAP.name)
    (out / "data" / "faces").mkdir(parents=True)
    for name, src in FACES.items():
        shutil.copy2(src, out / "data" / "faces" / f"{name}.pt")
    shutil.copy2(POOL, out / "data" / "flame_codes_v2.npz")
    (out / "insightface" / "models" / "buffalo_l").mkdir(parents=True)
    shutil.copy2(ARCFACE, out / "insightface" / "models" / "buffalo_l" / ARCFACE.name)
    (out / "job_runner.py").write_text(RUNNER, encoding="utf-8")
    (out / "run_job.ps1").write_text(RUN_PS1, encoding="utf-8")
    shutil.copy2(ROOT / "tools" / "setup_venv.ps1", out / "setup_venv.ps1")
    (out / "README.txt").write_text(README, encoding="utf-8")


def pack_files(job: Path) -> dict:
    """{path inside the checkout: source file} for everything the pack carries."""
    files = {}
    for dest, src in EXTRAS.items():
        if not src.exists():
            raise SystemExit(f"missing {src}: rebuild the 4060 kit (tools/make_4060_kit.py) or fix EXTRAS")
        if src.is_file():
            files[dest] = src
        else:
            for p in sorted(src.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    files[f"{dest}/{p.relative_to(src).as_posix()}"] = p
    for p in sorted(job.rglob("*")):
        if p.is_file():
            files[f"outputs/job_4060/{p.relative_to(job).as_posix()}"] = p
    return files


def check_private(files: dict) -> None:
    for dest, src in files.items():
        parts = dest.lower().replace(".", "/").split("/")
        assert not any(n.lower() in parts for n in PRIVATE), f"private name in the pack: {dest}"
        # weights and data only: the code and docs are the repo's own git-tracked files, already in his clone
        if src.suffix.lower() in DATA and not dest.startswith("third_party/") and src.stat().st_size < 64 * 2**20:
            hits = _private_hits(src)
            assert not hits, f"private text {hits} inside {dest}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default=str(ROOT / "outputs" / "pack_4060" / "job_4060"),
                    help="where the job folder is assembled")
    ap.add_argument("--zip", action="store_true", help="also write outputs/semface_4060_pack.zip")
    a = ap.parse_args(argv)
    job = Path(a.stage)
    build_job(job)
    files = pack_files(job)
    check_private(files)
    size = sum(p.stat().st_size for p in files.values()) / 2**20
    print(f"{job}  ({len(files)} files in the pack, {size:.0f} MB)")
    if a.zip:
        out = ROOT / "outputs" / "semface_4060_pack.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for dest, src in files.items():
                z.write(src, dest, zipfile.ZIP_STORED if src.suffix.lower() in STORED else zipfile.ZIP_DEFLATED)
        print(f"{out}  ({out.stat().st_size / 2**20:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
