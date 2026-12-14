"""Laptop side of "learn your real mouth": send the recording to the GPU server, train there, fetch the results.

    .venv\\Scripts\\python.exe tools\\personal_real.py go --video outputs\\personal_rec\\me_20261215_0900.mp4 --name me
    .venv\\Scripts\\python.exe tools\\personal_real.py status --name me
    .venv\\Scripts\\python.exe tools\\personal_real.py fetch --name me

go     copies the video to the server (ssh fyp-gpu) and starts tools/personal_real_run.sh in tmux `pf_<name>` on
       GPU 1 (checks its free memory first). The server deletes the video when the run ends.
status the last lines of the run's log.
fetch  copies avatar.pt, refiner.pt, map.npz and the check (json + side-by-side video) into
       weights/personal/<name>_real/ (git-ignored), then deletes the run's folder on the server (the crops of your
       face). Use the result in a call with --avatar .../avatar.pt --my-refiner .../refiner.pt.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "fyp-gpu"
REMOTE_ROOT = "/home/pasindu/semface_data/personal"
RESULTS = ["avatar.pt", "refiner.pt", "map.npz", "check.json", "check.mp4", "map.json", "track.json", "train.json",
           "run.log"]


def ssh(cmd: str, check: bool = True) -> str:
    r = subprocess.run(["ssh", HOST, cmd], capture_output=True, text=True, timeout=600)
    if check and r.returncode != 0:
        raise SystemExit(f"ssh failed: {cmd}\n{r.stderr.strip()}")
    return r.stdout


def remote_dir(name: str) -> str:
    return f"{REMOTE_ROOT}/{name}_run"


def go(args) -> int:
    video = Path(args.video)
    if not video.is_file():
        raise SystemExit(f"no such video: {video}")
    free = ssh(f"nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i {args.gpu}").split(",")
    free_mb = int(free[0]) - int(free[1])
    if free_mb < args.min_free_mb:
        raise SystemExit(f"GPU {args.gpu} has only {free_mb} MB free (needs ~{args.min_free_mb}); try later or --gpu")
    if ssh(f"tmux has-session -t =pf_{args.name} 2>/dev/null && echo yes || echo no").strip() == "yes":
        raise SystemExit(f"a run pf_{args.name} is already going (status / wait)")
    rd = remote_dir(args.name)
    ssh(f"mkdir -p {rd}")
    remote_video = f"{rd}/input{video.suffix}"
    print(f"uploading {video.stat().st_size / 1e6:.0f} MB ...")
    subprocess.run(["scp", "-q", str(video), f"{HOST}:{remote_video}"], check=True, timeout=3600)
    extra = " ".join(args.extra)
    ssh(f"tmux new-session -d -s pf_{args.name} 'bash ~/semface/tools/personal_real_run.sh {remote_video} {rd} "
        f"{args.name} {args.gpu} {extra}'")
    print(f"started on {HOST} GPU {args.gpu} (tmux pf_{args.name}); about 45-75 min. Then: fetch --name {args.name}")
    return 0


def status(args) -> int:
    print(ssh(f"tail -n {args.lines} {remote_dir(args.name)}/run.log 2>/dev/null; "
              f"tmux has-session -t =pf_{args.name} 2>/dev/null && echo '[running]' || echo '[not running]'",
              check=False))
    return 0


def fetch(args) -> int:
    rd = remote_dir(args.name)
    if ssh(f"tmux has-session -t =pf_{args.name} 2>/dev/null && echo yes || echo no").strip() == "yes":
        raise SystemExit("still running: wait for it (status)")
    dest = ROOT / "weights" / "personal" / f"{args.name}_real"
    dest.mkdir(parents=True, exist_ok=True)
    got = []
    for f in RESULTS:
        r = subprocess.run(["scp", "-q", f"{HOST}:{rd}/{f}", str(dest / f)], capture_output=True, timeout=1800)
        if r.returncode == 0:
            got.append(f)
    print(f"fetched into {dest}: {', '.join(got)}")
    if "refiner.pt" not in got or "avatar.pt" not in got:
        print("the run did not finish: the server folder is kept (status)")
        return 1
    if not args.keep_remote:
        ssh(f"rm -rf {rd}")
        print(f"deleted {rd} on the server (your crops and video)")
    print(f"call with: --avatar {dest / 'avatar.pt'} --my-refiner {dest / 'refiner.pt'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("go")
    p.add_argument("--video", required=True)
    p.add_argument("--name", default="me")
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--min-free-mb", type=int, default=8000)
    p.add_argument("extra", nargs="*", help="extra args for `real_face all` (after --)")
    p = sub.add_parser("status")
    p.add_argument("--name", default="me")
    p.add_argument("--lines", type=int, default=15)
    p = sub.add_parser("fetch")
    p.add_argument("--name", default="me")
    p.add_argument("--keep-remote", action="store_true")
    args = ap.parse_args(argv)
    return {"go": go, "status": status, "fetch": fetch}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
