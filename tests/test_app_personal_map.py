"""A personal ARKit->FLAME map rides in the reference set (b"SFMP", semface.code.map_wire) and is attached to the
sender's avatar on the receiver; JPEG decoding never sees it."""
import argparse

import numpy as np

from semface.app.codec import ReceiverCodec, map_item_of, split_reference_items
from semface.code.arkit_to_flame import ArkitToFlame
from semface.code.map_wire import to_bytes


def _map_bytes():
    return to_bytes(ArkitToFlame(np.zeros((52, 109), np.float32), np.zeros(109, np.float32)))


def test_map_item_is_found_and_not_a_jpeg():
    m = _map_bytes()
    items = [b"\xff\xd8jpeg", m]
    jpegs, tracked, refiner = split_reference_items(items)
    assert jpegs == [b"\xff\xd8jpeg"] and tracked is None and refiner is None
    assert map_item_of(items) == m
    assert map_item_of([b"\xff\xd8jpeg"]) is None


class _Renderer:
    def __init__(self):
        self.attached = None

    def build(self, frames):
        return {"who": "x"}

    def attach_mapping(self, avatar, mapping):
        self.attached = mapping

    def render(self, avatar, code):
        return np.zeros((4, 4, 3), np.uint8)


def test_receiver_attaches_the_map():
    r = _Renderer()
    codec = ReceiverCodec(r)
    m = _map_bytes()
    codec.set_reference([np.zeros((8, 8, 3), np.uint8)], mapping=m)
    assert r.attached == m


def test_client_finds_map_beside_the_avatar(tmp_path):
    from semface.app.client import ConferenceApp
    ArkitToFlame(np.zeros((52, 109), np.float32), np.zeros(109, np.float32)).save(tmp_path / "map.npz")
    (tmp_path / "avatar.pt").write_bytes(b"")
    got = ConferenceApp._load_my_map(argparse.Namespace(my_map="auto", avatar=str(tmp_path / "avatar.pt")))
    assert got is not None and got[:4] == b"SFMP"
    assert ConferenceApp._load_my_map(argparse.Namespace(my_map="none", avatar=str(tmp_path / "avatar.pt"))) is None
    assert ConferenceApp._load_my_map(argparse.Namespace(my_map="auto", avatar=None)) is None
