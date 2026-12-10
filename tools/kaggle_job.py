"""Run one of our Python modules as a private Kaggle script kernel (T4, internet on) and fetch its output.
The module's source (and any --files) travels inside the kernel (base64); data comes from the account's
own private datasets (--datasets). The module's arguments follow "--"; "::" separates several runs.

    python tools/kaggle_job.py push --account 3 --slug semface-mt-nllb-3-3b --module train/audio/mt_bench.py \
        --pip sacrebleu sentencepiece transformers==4.57.3 --flores \
        -- --flores /kaggle/working/flores200_dataset --out /kaggle/working/mt_bench --models nllb-3.3b
    python tools/kaggle_job.py wait --account 3 --slug semface-mt-nllb-3-3b --out outputs/kaggle_mt/nllb-3.3b
"""
import argparse
import base64
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from push_tts_bench import KAGGLE, ROOT, kaggle_env, owner  # noqa: E402

TEMPLATE = '''import base64, os, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{pip!r}], check=False)
if {flores!r}:
    os.system("wget -q https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz -O /kaggle/working/f.tgz"
              " && tar -xzf /kaggle/working/f.tgz -C /kaggle/working && rm /kaggle/working/f.tgz")
for path, data in {files!r}.items():   # other repo files the module imports, at their repo paths
    os.makedirs(os.path.dirname("/kaggle/working/" + path), exist_ok=True)
    open("/kaggle/working/" + path, "wb").write(base64.b64decode(data))
open("/kaggle/working/{name}.py", "wb").write(base64.b64decode({code!r}))
import glob
for d in {datasets!r}:   # each attached dataset at /tmp/data/<slug>, wherever Kaggle mounted it
    hits = sorted((p for p in glob.glob("/kaggle/input/**/" + d, recursive=True) if os.path.isdir(p)), key=len)
    os.makedirs("/tmp/data", exist_ok=True)
    if hits and not os.path.exists("/tmp/data/" + d):
        os.symlink(hits[0], "/tmp/data/" + d)
    print("dataset", d, "->", hits[:1], flush=True)
sys.path.insert(0, "/kaggle/working")
if {ld_nvidia!r}:   # CTranslate2 (faster-whisper) dlopens libcublas.so.12 / cuDNN by name: put pip's CUDA libs on the path
    import site
    libs = sorted({{os.path.dirname(p) for sp in site.getsitepackages() for p in glob.glob(sp + "/nvidia/*/lib/lib*.so*")}})
    env = dict(os.environ, LD_LIBRARY_PATH=":".join([*libs, os.environ.get("LD_LIBRARY_PATH", "")]))
    print("LD_LIBRARY_PATH +", libs, flush=True)
    for argv in {runs!r}:   # each run in its own process, which reads LD_LIBRARY_PATH at start
        print("=== run:", " ".join(argv), flush=True)
        subprocess.run([sys.executable, "/kaggle/working/{name}.py", *argv], env=env, cwd="/kaggle/working")
    sys.exit(0)
import {name}
for argv in {runs!r}:   # one main() per argument set ("::" separates them on the command line)
    sys.argv = ["{name}", *argv]
    print("=== run:", " ".join(argv), flush=True)
    try:
        {name}.main()
    except Exception as e:   # one failing run must not stop the others
        import traceback
        traceback.print_exc()
'''


def push(args) -> None:
    src = (ROOT / args.module).read_bytes()
    name = Path(args.module).stem
    files = {f: base64.b64encode((ROOT / f).read_bytes()).decode() for f in args.files}
    runs, cur = [], []
    for a in args.rest:
        if a == "::":
            runs.append(cur)
            cur = []
        else:
            cur.append(a)
    runs.append(cur)
    code = TEMPLATE.format(pip=args.pip, flores=args.flores, name=name, code=base64.b64encode(src).decode(), runs=runs,
                           files=files, datasets=args.datasets, ld_nvidia=args.ld_nvidia)
    d = ROOT / "outputs" / "kaggle_jobs" / args.slug
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.py").write_text(code, encoding="utf-8")
    meta = {"id": f"{owner(args.account)}/{args.slug}", "title": args.slug, "code_file": "job.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{owner(args.account)}/{d}" for d in args.datasets],
            "competition_sources": [], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    r = subprocess.run([str(KAGGLE), "kernels", "push", "-p", str(d)], capture_output=True, text=True, env=kaggle_env(args.account))
    print(args.slug, "->", re.sub(r"https://www.kaggle.com/\S+", "<url>", (r.stdout + r.stderr).strip()[-300:]), flush=True)


def wait(args) -> None:
    ref = f"{owner(args.account)}/{args.slug}"
    while True:
        r = subprocess.run([str(KAGGLE), "kernels", "status", ref], capture_output=True, text=True, env=kaggle_env(args.account))
        m = re.search(r"KernelWorkerStatus\.(\w+)", r.stdout + r.stderr)
        s = m.group(1) if m else "UNKNOWN"
        if s in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
            Path(args.out).mkdir(parents=True, exist_ok=True)
            # The output listing is paged (20 files a page by default): without --page-size the fetch stops after the
            # first pages, which our copied FLEURS inputs fill. --pattern fetches only the results.
            cmd = [str(KAGGLE), "kernels", "output", ref, "-p", args.out, "-o", "--page-size", "200"]
            if args.pattern:
                cmd += ["--file-pattern", args.pattern]
            r = subprocess.run(cmd, capture_output=True, text=True, env=kaggle_env(args.account))
            if r.returncode:
                print("fetch failed:", (r.stdout + r.stderr).strip()[-400:], flush=True)
            print(f"{time.strftime('%H:%M')} {args.slug}: {s}, output in {args.out}", flush=True)
            return
        time.sleep(120)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("push", "wait"))
    ap.add_argument("--account", type=int, default=1)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--module", help="repo-relative .py with a main()")
    ap.add_argument("--pip", nargs="*", default=[])
    ap.add_argument("--flores", action="store_true", help="download FLORES-200 into /kaggle/working first")
    ap.add_argument("--ld-nvidia", action="store_true",
                    help="run each argument set as `python module.py ...` with pip's nvidia/*/lib on LD_LIBRARY_PATH "
                         "(faster-whisper on Kaggle: 'libcublas.so.12 is not found'); add nvidia-cublas-cu12 "
                         "nvidia-cudnn-cu12==9.* to --pip")
    ap.add_argument("--files", nargs="*", default=[], help="repo-relative files the module imports (kept at their paths)")
    ap.add_argument("--datasets", nargs="*", default=[],
                    help="the account's own private datasets to attach (slugs), mounted at /kaggle/input/<slug>")
    ap.add_argument("--out", default="")
    ap.add_argument("--pattern", default="", help="wait: fetch only output files matching this regex, e.g. '(s2st/|\\.log$)'")
    argv = sys.argv[1:]
    rest = argv[argv.index("--") + 1:] if "--" in argv else []   # the module's own arguments
    args = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    args.rest = rest
    push(args) if args.step == "push" else wait(args)


if __name__ == "__main__":
    main()
