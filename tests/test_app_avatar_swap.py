"""A new reference that has to be tracked here must not stop the drawing: the old avatar keeps moving until the
new one is ready (14 Dec 2026 call: tracking under the render lock froze the other side for ~6 min)."""
import threading

import numpy as np

from semface.app.codec import ReceiverCodec


class _SlowTracker:
    """A renderer whose tracking blocks until released, and which records renders."""

    def __init__(self):
        self.tracking = threading.Event()
        self.release = threading.Event()
        self.renders = []

    def track(self, rgb):
        self.tracking.set()
        assert self.release.wait(5)
        return {"image": rgb, "who": "new"}, 0.1, False

    def build_from_tracked(self, tracked):
        return {"who": tracked.get("who", "old")}

    def build(self, frames):
        return {"who": "old"}

    def render(self, avatar, code):
        self.renders.append(avatar["who"])
        return np.zeros((8, 8, 3), np.uint8)


def test_old_avatar_draws_while_the_new_one_is_tracked():
    r = _SlowTracker()
    codec = ReceiverCodec(r)
    codec.set_reference([np.zeros((8, 8, 3), np.uint8)], tracked={"image": np.zeros((8, 8, 3)), "who": "old"})
    t = threading.Thread(target=codec.set_reference, args=([np.ones((8, 8, 3), np.uint8)],))
    t.start()
    assert r.tracking.wait(5)
    # tracking is running: the render lock is free, and the old face is drawn
    assert codec.render_lock.acquire(timeout=1)
    codec.render_lock.release()
    codec.render_code(object())
    assert r.renders[-1] == "old"
    r.release.set()
    t.join(5)
    codec.render_code(object())
    assert r.renders[-1] == "new"
