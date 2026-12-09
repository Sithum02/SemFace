"""Push one Kaggle script kernel per TTS candidate (train/audio/tts_bench.py with KAGGLE_MODEL set),
private, on a T4 with internet. Results: `kaggle kernels output <owner>/semface-tts-<model> -p <dir>`.

    python tools/push_tts_bench.py qwen3-1.7b chatterbox-mtl
    python tools/push_tts_bench.py --account 2 xtts-v2      # the second account (token in ~/.kaggle2/access_token)
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / ".venv" / "Scripts" / "kaggle.exe"


def kaggle_env(account: int) -> dict:
    """Account 1 uses ~/.kaggle as usual; account N >= 2 passes ~/.kaggleN/access_token as KAGGLE_API_TOKEN
    (2: a teammate's, 3: a family member's; each shared by its owner)."""
    env = dict(os.environ)
    if account >= 2:
        env["KAGGLE_API_TOKEN"] = (Path.home() / f".kaggle{account}" / "access_token").read_text().strip()
    return env


def owner(account: int) -> str:
    """The account's username (the SDK introspects the token; works for an account with no kernels yet)."""
    code = ("from kaggle.api.kaggle_api_extended import KaggleApi\n"
            "a = KaggleApi(); a.authenticate(); print(a.config_values.get('username'))")
    out = subprocess.run([str(KAGGLE.with_name("python.exe")), "-c", code], capture_output=True, text=True,
                         check=True, env=kaggle_env(account)).stdout.split()
    return out[-1]


def slug(model: str) -> str:
    return "semface-tts-" + re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def push(model: str, account: int = 1) -> str:
    src = (ROOT / "train" / "audio" / "tts_bench.py").read_text(encoding="utf-8")
    user = owner(account)
    d = ROOT / "outputs" / "kaggle_tts" / model
    d.mkdir(parents=True, exist_ok=True)
    code = src.replace('KAGGLE_MODEL = ""  # set in the pushed copy', f'KAGGLE_MODEL = "{model}"')
    assert f'KAGGLE_MODEL = "{model}"' in code
    (d / "tts_bench.py").write_text(code, encoding="utf-8")
    meta = {"id": f"{user}/{slug(model)}", "title": slug(model), "code_file": "tts_bench.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    r = subprocess.run([str(KAGGLE), "kernels", "push", "-p", str(d)], capture_output=True, text=True, env=kaggle_env(account))
    return (r.stdout + r.stderr).strip()[-300:]


def main() -> None:
    args = sys.argv[1:]
    account = 1
    if args[:1] == ["--account"]:
        account, args = int(args[1]), args[2:]
    for model in args:
        print(model, "->", re.sub(r"https://www.kaggle.com/\S+", "<url>", push(model, account)))


if __name__ == "__main__":
    main()
