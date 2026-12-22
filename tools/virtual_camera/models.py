"""Switch the refiner used by the standalone GAGAvatar preview."""

from dataclasses import replace
from pathlib import Path

from semface.app.codec import ReceiverCodec


class ModelSelection:
    def __init__(self, codec: ReceiverCodec, checkpoint: Path, personal: Path | None):
        self.checkpoint = checkpoint
        self._personal_checkpoint = personal
        self._shared = codec.renderer.student
        self._personal = codec.avatar.state.get("student")
        self.mode = "distilled" if self._shared is not None or self._personal is not None else "full"

    def switch(self, codec: ReceiverCodec, mode: str) -> None:
        """Update the refiner without rebuilding the portrait or losing its motion."""
        if mode == self.mode:
            return
        renderer = codec.renderer
        with codec.render_lock:
            original = codec.avatar
            # A new avatar identity invalidates the codec's last-rendered
            # frame, including when the face holds the same pose.
            avatar = replace(original, state=original.state.copy(), meta=original.meta.copy())
            if mode == "distilled":
                shared = self._shared
                if shared is None and self.checkpoint.is_file():
                    from semface.render.fast_refiner import load_student
                    shared = load_student(self.checkpoint, device=renderer.device, half=True)
                personal = self._personal if self._personal is not None else self._personal_checkpoint
                if shared is None and personal is None:
                    raise FileNotFoundError(f"Distilled mode needs a refiner checkpoint at {self.checkpoint}.")
                renderer.attach_student(avatar, personal)
                self._shared, self._personal = shared, avatar.state.get("student")
                renderer.student = shared
            else:
                renderer.attach_student(avatar, None)
                renderer.student = None
            codec.avatar = avatar
            self.mode = mode

    def reapply(self, codec: ReceiverCodec) -> None:
        """The codec built a new avatar of the same face (an outfit change)."""
        mode, self.mode = self.mode, ""
        self.switch(codec, mode)

    def portrait_replaced(self) -> None:
        """Keep the shared refiner and discard personalization for the old face."""
        self._personal = self._personal_checkpoint = None
        if self._shared is None:
            self.mode = "full"
