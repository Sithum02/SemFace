"""Build a job for the friend's RTX 4060 laptop: a personal-refiner study.

    python tools/make_4060_job.py --zip            # -> outputs/kit_4060_job/ (+ .zip)

The friend unzips it INSIDE his existing 4060 kit folder (next to repo/ and
.venv/) and runs one command. It reuses the kit's Python, GAGAvatar and DINOv2
files, so the download is small. It runs unattended for ~3-4 h, can be stopped
and restarted at any time (finished runs are kept), and ends with
results_4060.zip to send back.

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
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")

STUDENTS = {"student_v4_id.pt": ROOT / "weights/refiner/student_v4_id.pt",
            "student_v3_base5_183k.pt": ROOT / "weights/refiner/student_v3_base5_183k.pt"}
FACES = {**{f"public_holdout_{i + 1}": p for i, p in
            enumerate(sorted((ROOT / "outputs/refiner/tracked_public_holdout").glob("*.pt")))},
         "s42": ROOT / "outputs/kit_4060/refs/s42_tracked.pt"}
POOL = ROOT / "outputs/refiner/server_seed/flame_codes_v2.npz"
MAP = ROOT / "weights/arkit_to_flame/gagavatar_synth.npz"
ARCFACE = Path(os.environ.get("INSIGHTFACE_HOME", Path.home() / ".insightface")) / "models/buffalo_l/w600k_r50.onnx"
PRIVATE = ("me", "me_long", "friend", "WIN_2026", "Sithum")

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

RUN_PS1 = r'''# SemFace personal-refiner study on this RTX 4060. Run in PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\run_job.ps1           (the full study, ~3-4 h)
#   powershell -ExecutionPolicy Bypass -File .\run_job.ps1 -Quick    (a 2-minute check first)
# This folder must sit inside the 4060 kit folder (next to repo\ and .venv\), or pass -Kit <kit folder>.
param([string]$Kit = "", [string]$Python = "", [switch]$Quick)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not $Kit) { $Kit = Split-Path $PSScriptRoot -Parent }
$py = if ($Python) { $Python } else { "$Kit\.venv\Scripts\python.exe" }
if (-not (Test-Path "$Kit\repo\third_party\GAGAvatar")) { throw "No kit at $Kit (expected repo\third_party\GAGAvatar): put this folder inside the kit folder, or pass -Kit" }
if (-not (Test-Path $py)) { throw "No Python at ${py}. Run the kit's setup_4060.ps1 first, or pass -Python" }
if (-not (Test-Path code\third_party)) {
  cmd /c mklink /J "$PSScriptRoot\code\third_party" "$Kit\repo\third_party" | Out-Null      # reuse the kit's GAGAvatar
}
$env:TORCH_HOME = "$Kit\torch_home"                     # the kit's DINOv2 hub code, no download
$env:PYTHONWARNINGS = "ignore"
Write-Host "== packages for the identity measure (small) =="
& $py -m pip install --disable-pip-version-check -q __PINS__
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
& $py -c "import torch, cv2, onnx2torch, mediapipe, diff_gaussian_rasterization_32d; print('GPU:', torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "import check failed" }
Write-Host "== keep the laptop plugged in and awake; you can stop with Ctrl+C and run this again later =="
if ($Quick) { & $py -u job_runner.py --quick } else { & $py -u job_runner.py }
'''

README = """SemFace job for the RTX 4060: which recipe makes the best personal avatars?

1. Unzip this folder INSIDE the 4060 kit folder (the one with repo\\ and .venv\\ in it),
   so you get  <kit>\\job_4060\\run_job.ps1
2. Plug the laptop in, set it to never sleep while plugged in, and close games or other GPU programs.
3. Open PowerShell in job_4060 and run a 2-minute check:
       powershell -ExecutionPolicy Bypass -File .\\run_job.ps1 -Quick
   It should end with "Done: 5/5 runs".
4. Then the real job (~3-4 hours, unattended):
       powershell -ExecutionPolicy Bypass -File .\\run_job.ps1
   You can stop it with Ctrl+C and run the same command later: finished runs are kept.
5. Send back  job_4060\\results_4060.zip  (a few tens of MB).

It only fine-tunes small networks on 5 public faces; nothing is uploaded anywhere.
"""


def build(out: Path) -> None:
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
    pins = "onnx==1.23.2 onnx2torch==1.5.15 opencv-contrib-python==5.1.0.95 mediapipe==0.10.35"
    (out / "run_job.ps1").write_text(RUN_PS1.replace("__PINS__", pins), encoding="utf-8")
    (out / "README.txt").write_text(README, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "kit_4060_job" / "job_4060"))
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    build(out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 2**20
    print(f"{out}  ({size:.0f} MB)")
    if a.zip:
        z = shutil.make_archive(str(out.parent.parent / "kit_4060_job"), "zip", out.parent, out.name)
        print(f"{z}  ({Path(z).stat().st_size / 2**20:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
