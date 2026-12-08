import numpy as np
import pytest

torch = pytest.importorskip("torch")

from semface.render.base import Avatar  # noqa: E402
from train.refiner import data as D  # noqa: E402


class FakeRenderer:
    device = torch.device("cpu")

    def __init__(self):
        self.built = 0

    def build_from_tracked(self, tracked):
        if tracked.get("bad"):
            raise ValueError("cannot build")
        self.built += 1
        return Avatar("fake", 512, np.zeros((2, 2, 3), np.uint8), {"gs": {"xyz": torch.zeros(1, 3, 3)}},
                      meta={"n_gaussians": 3})


def _tracked_folder(tmp_path, n, bad=()):
    folder = tmp_path / "tracked"
    folder.mkdir()
    for i in range(n):
        torch.save({"spec": f"ffhq/ffhq_{i:05d}/ref_0", "bad": i in bad}, folder / f"{i:03d}.pt")
    return folder


def test_bank_holds_capacity_and_rotates_through_the_rest(tmp_path):
    folder = _tracked_folder(tmp_path, 10, bad={7})
    refs = D.expand_refs([], None, 0, 0, [folder])
    assert len(refs) == 10
    r = FakeRenderer()
    bank = D.AvatarBank(r, refs, tracked_dir=tmp_path / "cache", shared_cache=None, capacity=4, seed=0,
                        echo=lambda s: None)
    assert len(bank) == 4 and r.built == 4
    assert len(bank.pool) + len(bank) + len(bank.skipped) == 10
    held = {e.avatar.meta["source_spec"] for e in bank.entries}
    rng = np.random.default_rng(0)
    for _ in range(20):
        bank.rotate(rng, 2)
        names = [e.avatar.meta["source_spec"] for e in bank.entries]
        assert len(bank) == 4 and len(set(names)) == 4                # no duplicates held
        assert not set(names) & set(bank.pool)                         # held ones are not waiting too
    assert len(bank.seen) == 9 and set(bank.skipped) == {refs[7]}     # everything usable got its turn
    assert held <= bank.seen


def test_bank_without_capacity_builds_everything(tmp_path):
    folder = _tracked_folder(tmp_path, 3)
    bank = D.AvatarBank(FakeRenderer(), D.expand_refs([], None, 0, 0, str(folder)), shared_cache=None,
                        tracked_dir=tmp_path / "cache", echo=lambda s: None)
    assert len(bank) == 3 and bank.pool == [] and bank.rotate(np.random.default_rng(0), 2) == 0
