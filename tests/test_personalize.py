"""personalize.py hands its recipe to the trainer and records it (no GPU:
tracking, training and the held-out check are stubbed)."""

import json

import numpy as np


def _run(monkeypatch, tmp_path, *extra):
    from train.refiner import evaluate as E
    from train.refiner import personalize as P
    from train.refiner import train as T
    calls = {}

    def fake_eval(argv):
        out = argv[argv.index("--out") + 1]
        with open(out + ".json", "w") as f:
            json.dump({"overall": {"student_psnr": 30.0, "student_ssim": 0.95, "student_csim": 0.9}}, f)
        return 0

    def fake_train(argv):
        calls["train"] = argv
        return 0

    monkeypatch.setattr(P, "tracked_reference", lambda a: {"image": np.zeros((8, 8, 3), np.uint8),
                                                          "shapecode": np.zeros(3), "transform_matrix": np.eye(4)})
    monkeypatch.setattr(P, "preset_of", lambda p: "base5")
    monkeypatch.setattr(E, "main", fake_eval)
    monkeypatch.setattr(T, "main", fake_train)
    assert P.main(["--avatar", "face.pt", "--name", "f", "--student", "s.pt", "--steps", "30",
                   "--pairs", "", "--out-root", str(tmp_path), *extra]) == 0
    return calls["train"], json.loads((tmp_path / "f" / "report.json").read_text())


def test_identity_weight_reaches_the_trainer(monkeypatch, tmp_path):
    argv, report = _run(monkeypatch, tmp_path, "--w-id", "0.1")
    assert argv[argv.index("--w-id") + 1] == "0.1" and argv[argv.index("--preset") + 1] == "base5"
    assert report["w_id"] == 0.1 and report["lr"] == 2e-4 and report["steps"] == 30
    assert report["personal"]["student_psnr"] == 30.0


def test_no_identity_loss_by_default(monkeypatch, tmp_path):
    argv, report = _run(monkeypatch, tmp_path)
    assert "--w-id" not in argv and report["w_id"] == 0.0
