"""Outfits (semface/render/wardrobe.py) with a stand-in for the MediaPipe models."""
import numpy as np
import pytest

from semface.render import wardrobe

pytest.importorskip("cv2")


class _Models:
    """Face skin on top, clothes below, the same chin and face width for both."""

    def face(self, rgb):
        return np.array([255, 320], np.float32), 190.0

    def read(self, rgb):
        prob = np.zeros((512, 512, 6), np.float32)
        prob[80:320, 160:350, wardrobe.FACE_SKIN] = 1
        prob[360:, 60:450, wardrobe.CLOTHES] = 1
        prob[..., 0] = 1 - prob[..., 1:].sum(-1)
        return prob, np.array([255, 320], np.float32), 190.0


def test_dress_keeps_the_face_and_takes_the_top(monkeypatch):
    monkeypatch.setattr(wardrobe, "_models", _Models())
    person = np.full((512, 512, 3), 100, np.uint8)
    outfit = np.full((512, 512, 3), 200, np.uint8)
    out = wardrobe.dress(person, outfit)
    assert out[200, 255].tolist() == [100] * 3          # face: the person's
    assert out[450, 255].tolist() == [200] * 3          # top: the outfit's
    assert out[20, 20].tolist() == [0] * 3              # background stays black


def test_glasses_do_not_cut_the_hair_off(monkeypatch):
    class Glasses(_Models):
        def read(self, rgb):
            prob, chin, width = super().read(rgb)
            prob[150:170, 140:370] = 0
            prob[150:170, 140:370, wardrobe.OTHER] = 1
            return prob, chin, width

    monkeypatch.setattr(wardrobe, "_models", Glasses())
    out = wardrobe.dress(np.full((512, 512, 3), 100, np.uint8), np.full((512, 512, 3), 200, np.uint8))
    assert out[100, 255].tolist() == [100] * 3          # above the glasses
    assert out[250, 255].tolist() == [100] * 3          # below them


def test_list_outfits(tmp_path):
    for name in ("blazer.jpg", "polo.PNG", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    assert list(wardrobe.list_outfits(tmp_path)) == ["blazer", "polo"]
    assert wardrobe.list_outfits(tmp_path / "missing") == {}


def test_follow_map_moves_the_head_and_leaves_the_clothes(monkeypatch):
    monkeypatch.setattr(wardrobe, "_models", _Models())
    follow = wardrobe.follow_map(np.zeros((512, 512, 3), np.uint8))
    assert follow[200, 255] > 0.99                      # face
    assert follow[450, 255] < 0.01                      # top
    assert follow[340, 60] < 0.01                       # beside the neck, at shoulder height
    assert 0.1 < follow[340, 255] < 0.9                 # neck: part of the way


def test_a_photo_with_shoulders_frames_the_avatar_wider(monkeypatch, tmp_path):
    from PIL import Image
    monkeypatch.setattr(wardrobe, "_models", _Models())
    person = {"image": np.full((512, 512, 3), 100, np.uint8),
              "transform_matrix": np.hstack([np.eye(3), [[0], [0], [10]]]).astype(np.float32)}
    for name, width in (("collar", 512), ("blazer", 900)):
        Image.fromarray(np.full((512, width, 3), 200, np.uint8)).save(tmp_path / f"{name}.png")
    close = wardrobe.dressed(None, person, tmp_path / "collar.png")
    wide = wardrobe.dressed(None, person, tmp_path / "blazer.png")
    assert close["transform_matrix"][2, 3] == 10
    assert wide["transform_matrix"][2, 3] == pytest.approx(10 / wardrobe.WIDE_ZOOM)
    assert person["transform_matrix"][2, 3] == 10       # the undressed avatar is untouched
    assert wide["zoom"] == wardrobe.WIDE_ZOOM and "zoom" not in close


def test_wide_framing_reaches_the_other_side():
    from semface.app.codec import pack_tracked_avatar, unpack_tracked_avatar
    tracked = {"image": np.zeros((64, 64, 3), np.uint8), "shapecode": np.zeros(300),
               "transform_matrix": np.zeros((3, 4))}
    assert "zoom" not in unpack_tracked_avatar(pack_tracked_avatar(tracked))
    assert unpack_tracked_avatar(pack_tracked_avatar(dict(tracked, zoom=0.8)))["zoom"] == pytest.approx(0.8)
