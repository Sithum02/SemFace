import numpy as np
import pytest

torch = pytest.importorskip("torch")

from semface.app import codec as C  # noqa: E402
from semface.render import fast_refiner as FR  # noqa: E402


def _small():
    torch.manual_seed(0)
    return FR.FastRefiner(FR.FastRefinerConfig(widths=(8, 16), enc_blocks=(1, 1), dec_blocks=(1,))).eval()


def test_wire_round_trip_is_fp16_exact():
    m = _small()
    data = FR.to_bytes(m)
    assert FR.is_wire_refiner(data) and C.is_refiner_item(data)
    back = FR.from_bytes(data, half=False)
    assert back.config == m.config
    x = torch.rand(1, 32, 32, 32)
    ref = m.half().float()                                   # what fp16 storage keeps
    with torch.no_grad():
        assert torch.allclose(back(x), ref(x), atol=1e-5)


@pytest.mark.parametrize("bad", [b"SFRF\x02" + b"x" * 20, b"SFRF\x01not an npz", b"SFAV\x01..."])
def test_wire_rejects_malformed_items(bad):
    with pytest.raises(ValueError):
        FR.from_bytes(bad)


def test_wire_rejects_oversized_configs_before_building():
    import io
    import json
    buf = io.BytesIO()
    cfg = FR.FastRefinerConfig(widths=(8, 4096), enc_blocks=(1, 1), dec_blocks=(1,)).to_dict()
    np.savez(buf, config_json=np.frombuffer(json.dumps(cfg).encode(), np.uint8))
    with pytest.raises(ValueError, match="does not fit"):
        FR.from_bytes(b"SFRF\x01" + buf.getvalue())


def test_reference_set_carries_the_refiner_and_old_split_still_works():
    jpeg = C.encode_reference_jpeg(np.zeros((16, 16, 3), np.uint8))
    item = FR.to_bytes(_small())
    jpegs, tracked, refiner = C.split_reference_items([jpeg, item])
    assert jpegs == [jpeg] and tracked is None and refiner == item
    assert C.split_reference_set([jpeg, item]) == ([jpeg], None)


def test_receiver_attaches_a_good_refiner_and_ignores_a_bad_one():
    class R:
        name = "fake"

        def build(self, frames):
            from semface.render.base import Avatar
            return Avatar("fake", 64, frames[0], {})

        def attach_student(self, avatar, student):
            avatar.state["student"] = FR.from_bytes(student)
            avatar.meta["personal_refiner"] = True

    rc = C.ReceiverCodec(R())
    frame = np.zeros((16, 16, 3), np.uint8)
    rc.set_reference([frame], refiner=FR.to_bytes(_small()))
    assert rc.avatar.meta.get("personal_refiner") is True
    rc.set_reference([frame], refiner=b"SFRF\x01broken")       # warns, keeps going without it
    assert rc.ready and not rc.avatar.meta.get("personal_refiner")
    stub = C.ReceiverCodec(C.make_renderer("stub"))             # renderers without attach_student ignore it
    stub.set_reference([frame], refiner=FR.to_bytes(_small()))
    assert stub.ready
