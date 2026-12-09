"""Run TTS candidates on one Kaggle account two at a time (the free tier's limit): push queued ones when a
slot frees, download each finished kernel's output to outputs/kaggle_tts/<model>/out/.

    python tools/kaggle_tts_queue.py qwen3-1.7b qwen3-0.6b
    python tools/kaggle_tts_queue.py --account 2 chatterbox-mtl xtts-v2
"""
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from push_tts_bench import KAGGLE, ROOT, kaggle_env, owner, push, slug  # noqa: E402


def status(user: str, model: str, account: int) -> str:
    out = subprocess.run([str(KAGGLE), "kernels", "status", f"{user}/{slug(model)}"], capture_output=True, text=True,
                         env=kaggle_env(account))
    m = re.search(r"KernelWorkerStatus\.(\w+)", out.stdout + out.stderr)
    return m.group(1) if m else "MISSING"


def main() -> None:
    args = sys.argv[1:]
    account = 1
    if args[:1] == ["--account"]:
        account, args = int(args[1]), args[2:]
    user = owner(account)
    todo, done, pushed = args, set(), set()
    while len(done) < len(todo):
        states = {m: status(user, m, account) for m in todo if m not in done}
        for m, s in states.items():
            if s in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED") and (m in pushed or s == "COMPLETE"):
                out = ROOT / "outputs" / "kaggle_tts" / m / "out"
                out.mkdir(parents=True, exist_ok=True)
                subprocess.run([str(KAGGLE), "kernels", "output", f"{user}/{slug(m)}", "-p", str(out), "-o"],
                               capture_output=True, text=True, env=kaggle_env(account))
                print(f"{time.strftime('%H:%M')} {m}: {s}, output in {out}", flush=True)
                done.add(m)
        running = sum(1 for s in states.values() if s in ("RUNNING", "QUEUED"))
        for m, s in states.items():
            if m not in pushed and s not in ("RUNNING", "QUEUED", "COMPLETE") and running < 2:
                r = push(m, account)
                print(f"{time.strftime('%H:%M')} {m}: pushed to account {account} ({r[-60:]})", flush=True)
                pushed.add(m)
                running += 1
        time.sleep(120)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
