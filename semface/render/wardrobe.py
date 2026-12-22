"""Change the top an avatar wears.

An outfit is a photo of someone wearing it. Both that photo and the avatar's
reference are GAGAvatar_track crops (512x512, black background, faces at about
the same place and size), so the clothes move across with a small scale and
shift that lines up the two chins. The dressed image replaces 'image' in the
tracked dict and the avatar is built from it as usual, so nothing changes per
frame:

    tracked = dressed(renderer, tracked, outfit_path)
    avatar = renderer.build_from_tracked(tracked)

A tracked crop is tight around the head, with room for a collar and little
else. When the outfit's photo shows shoulders (a blazer), the avatar is framed
wider: the head is drawn smaller in the reference and the camera is moved back
to match, so the whole width of the top fits.

Needs weights/mediapipe/selfie_multiclass_256x256.tflite (Google's MediaPipe
image segmenter) besides the face landmarker.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

MODELS = Path(__file__).resolve().parents[2] / "weights" / "mediapipe"
SIZE = 512
WARDROBE = MODELS.parent / "wardrobe"      # outfit photos; private, never in git
# the segmenter's classes
HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHER = 1, 2, 3, 4, 5     # OTHER: glasses and the like
# face landmarks: chin and the two sides of the face
CHIN, SIDE_A, SIDE_B = 152, 234, 454
# a photo at least this many face widths across shows shoulders, not just a collar
WIDE_PHOTO = 3.5
WIDE_ZOOM = 0.8                             # the head's size then, against the tight crop
FOCAL = 12.0                                # GAGAvatar's, as in gagavatar.py


def as_hwc_uint8(image) -> np.ndarray:
    """A tracked 'image' (3xHxW or HxWx3, 0..1 or 0..255) -> 512x512x3 uint8."""
    import cv2
    a = np.asarray(image)
    if a.shape[0] == 3:
        a = a.transpose(1, 2, 0)
    a = a.astype(np.float32)
    if a.max() <= 1.5:
        a = a * 255.0
    return cv2.resize(a.round().clip(0, 255).astype(np.uint8), (SIZE, SIZE))


class _Models:
    def __init__(self, directory: Path) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as tasks
        from mediapipe.tasks.python import vision

        for name in ("selfie_multiclass_256x256.tflite", "face_landmarker.task"):
            if not (directory / name).is_file():
                raise FileNotFoundError(f"{directory / name} is missing")
        self.mp = mp
        # model bytes rather than a path: MediaPipe cannot open Windows paths with non-ASCII characters
        base = lambda name: tasks.BaseOptions(model_asset_buffer=(directory / name).read_bytes())
        self.segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=base("selfie_multiclass_256x256.tflite"), output_confidence_masks=True))
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=base("face_landmarker.task"), num_faces=1))

    def face(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        """-> (chin (x, y), face width) in pixels of a photo of any shape."""
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        faces = self.landmarker.detect(image).face_landmarks
        if not faces:
            raise ValueError("no face found")
        size = np.array([rgb.shape[1], rgb.shape[0]], np.float32)
        point = lambda i: np.array([faces[0][i].x, faces[0][i].y], np.float32) * size
        return point(CHIN), float(np.linalg.norm(point(SIDE_A) - point(SIDE_B)))

    def read(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """-> (class probabilities 512x512x6, chin (x, y), face width) in pixels."""
        import cv2
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        masks = self.segmenter.segment(image).confidence_masks
        prob = np.stack([cv2.resize(np.squeeze(m.numpy_view()), (SIZE, SIZE)) for m in masks], -1)
        faces = self.landmarker.detect(image).face_landmarks
        if not faces:
            raise ValueError("no face found")
        point = lambda i: np.array([faces[0][i].x, faces[0][i].y], np.float32) * SIZE
        return prob, point(CHIN), float(np.linalg.norm(point(SIDE_A) - point(SIDE_B)))


_models: Optional[_Models] = None


def _load(directory: Path = MODELS) -> _Models:
    global _models
    if _models is None:
        _models = _Models(Path(directory))
    return _models


def _sharpen(p: np.ndarray) -> np.ndarray:
    """A soft probability mask -> a matte with a narrow edge."""
    return np.clip((p - 0.3) / 0.4, 0.0, 1.0)


def still_layer(image, models_dir: Path = MODELS) -> Optional[np.ndarray]:
    """What never moves in a reference image, 512x512 in 0..1: the clothes, and
    the skin below the chin that shows in the collar. None when the models are
    not there or no face is found."""
    try:
        prob, chin, width = _load(models_dir).read(as_hwc_uint8(image))
    except (ImportError, FileNotFoundError, ValueError):
        return None
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    # the neck from just below the chin down: skin kept higher or further out
    # would stay behind as a flap when the head tilts
    below = np.clip((y - chin[1]) / (0.1 * width), 0.0, 1.0)
    below *= np.clip((0.55 * width - np.abs(x - chin[0])) / (0.1 * width), 0.0, 1.0)
    return _sharpen(prob[..., CLOTHES] + prob[..., BODY_SKIN] * below).astype(np.float32)


def follow_map(image, models_dir: Path = MODELS) -> Optional[np.ndarray]:
    """For the renderer's still body: how much of the head's rotation each
    pixel of a reference image takes, 512x512 float32: 1 on the face and hair,
    0 on the clothes and shoulders, blending over the neck between them.
    None when the models are not there or no face is found."""
    import cv2
    try:
        prob, chin, width = _load(models_dir).read(as_hwc_uint8(image))
    except (ImportError, FileNotFoundError, ValueError):
        return None
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    clothes = prob[..., CLOTHES] > 0.5
    worn = prob[..., OTHER] * (y < chin[1])
    head = (prob[..., HAIR] + prob[..., FACE_SKIN] + worn > 0.5).astype(np.uint8)
    head = (cv2.dilate(head, np.ones((11, 11), np.uint8)) > 0) & ~clothes
    # what stays put: the clothes, everything well below the chin, and whatever
    # lies beside the neck (bare shoulders, a chair)
    beside = (y > chin[1] - 0.2 * width) & (np.abs(x - chin[0]) > 0.45 * width)
    fixed = (clothes | beside | (y > chin[1] + 0.4 * width)) & ~head
    if not head.any() or not fixed.any():
        return None
    far = lambda m: cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    to_head, to_fixed = far(head), far(fixed)
    t = to_fixed / np.maximum(to_fixed + to_head, 1e-6)
    return cv2.GaussianBlur((t * t * (3 - 2 * t)).astype(np.float32), (0, 0), 3.0)


def list_outfits(directory: Path = WARDROBE) -> dict[str, Path]:
    """{name: photo} of the outfits in `directory` (the file name is the name)."""
    if not Path(directory).is_dir():
        return {}
    return {p.stem: p for p in sorted(Path(directory).iterdir())
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")}


def zoom_out(person: dict, zoom: float) -> dict:
    """The tracked dict `person` with the head `zoom` (below 1) times its size,
    the top of the picture staying put: the image is shrunk onto black and the
    camera moved back by the same amount. Below the old bottom edge its last row
    is repeated, so the neck runs on into the top."""
    import cv2
    image = as_hwc_uint8(person["image"])
    side = round(SIZE * zoom)
    left = (SIZE - side) // 2
    small = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
    small = cv2.copyMakeBorder(small, 0, SIZE - side, 0, 0, cv2.BORDER_REPLICATE)
    small = cv2.copyMakeBorder(small, 0, 0, left, SIZE - side - left, cv2.BORDER_CONSTANT)
    camera = np.array(person["transform_matrix"], np.float32).reshape(3, 4).copy()
    depth = float(camera[2, 3])
    camera[1, 3] += (1 - zoom) * depth / (zoom * FOCAL)
    camera[2, 3] = depth / zoom
    return dict(person, image=small, transform_matrix=camera, zoom=zoom)


def dressed(renderer, person: dict, outfit: Path, models_dir: Path = MODELS) -> dict:
    """The tracked dict `person` wearing the top in the photo `outfit`, framed
    wider when that photo shows shoulders (see WIDE_PHOTO)."""
    from PIL import Image, ImageOps
    with Image.open(outfit) as photo:
        rgb = np.array(ImageOps.exif_transpose(photo).convert("RGB"))
    _, width = _load(models_dir).face(rgb)
    if rgb.shape[1] >= WIDE_PHOTO * width:
        person = zoom_out(person, WIDE_ZOOM)
    return dict(person, image=dress(person["image"], rgb, models_dir))


def _largest_part(matte: np.ndarray) -> np.ndarray:
    """The matte without loose pieces (a sofa or a hand the segmenter took for skin)."""
    import cv2
    n, labels, stats, _ = cv2.connectedComponentsWithStats((matte > 0.5).astype(np.uint8))
    if n <= 2:
        return matte
    keep = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return matte * cv2.dilate(keep, np.ones((9, 9), np.uint8))


def dress(person, outfit: np.ndarray, models_dir: Path = MODELS) -> np.ndarray:
    """`person` wearing `outfit`'s top -> 512x512x3 uint8 on black. `person` is a
    tracked reference image (see as_hwc_uint8), `outfit` an RGB uint8 photo of
    any shape. The face and hair stay the person's."""
    import cv2
    models = _load(models_dir)
    person, outfit = as_hwc_uint8(person), np.ascontiguousarray(outfit)
    p_prob, p_chin, p_width = models.read(person)

    # bring the photo to the person's frame: chin on chin, faces the same width
    o_chin, o_width = models.face(outfit)
    scale = p_width / o_width
    if scale < 1:                                       # shrink first, so it does not alias
        outfit = cv2.resize(outfit, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        o_chin, scale = o_chin * scale, 1.0
    move = np.float32([[scale, 0, p_chin[0] - scale * o_chin[0]],
                       [0, scale, p_chin[1] - scale * o_chin[1]]])
    outfit = cv2.warpAffine(outfit, move, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    o_prob = models.read(outfit)[0]

    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    ramp = lambda v, start, length: np.clip((v - start) / length, 0.0, 1.0)

    # The person's head and neck. Below the chin their skin is kept only in a
    # column as wide as the neck, so bare shoulders do not show around the top.
    # glasses count as head, or they cut the hair off from the face
    worn = p_prob[..., OTHER] * (y < p_chin[1])
    head = _largest_part(_sharpen(p_prob[..., HAIR] + p_prob[..., FACE_SKIN] + worn))
    skin = _sharpen(p_prob[..., BODY_SKIN])
    column = 1.0 - ramp(np.abs(x - p_chin[0]), 0.36 * p_width, 0.14 * p_width)
    neck = skin * np.where(y < p_chin[1], 1.0, column * (1.0 - ramp(y, p_chin[1] + 0.45 * p_width, 30.0)))
    own = _largest_part(np.maximum(head, neck))

    # Under an open collar the outfit's photo shows its wearer's skin: recolour
    # it to this person's and use it wherever theirs does not reach.
    o_skin = cv2.erode(_sharpen(o_prob[..., BODY_SKIN]), np.ones((5, 5), np.uint8))
    under = np.zeros((SIZE, SIZE, 3), np.float32)
    mine, theirs = p_prob[..., BODY_SKIN] > 0.8, o_prob[..., BODY_SKIN] > 0.8
    if mine.sum() > 100 and theirs.sum() > 100:
        light = outfit.astype(np.float32).mean(-1)
        shade = np.clip(light / max(float(np.median(light[theirs])), 1.0), 0.6, 1.2)
        under = np.median(person[mine], 0) * (shade * o_skin)[..., None]

    out = under * (1.0 - own[..., None]) + person.astype(np.float32) * own[..., None]
    top = _sharpen(o_prob[..., CLOTHES])
    out = out * (1.0 - top[..., None]) + outfit.astype(np.float32) * top[..., None]
    # hair and chin fall over the collar, not under it
    front = head * np.maximum(1.0 - ramp(y, p_chin[1] - 10.0, 20.0), _sharpen(p_prob[..., HAIR]))
    out = out * (1.0 - front[..., None]) + person.astype(np.float32) * front[..., None]
    out = out.round().clip(0, 255).astype(np.uint8)

    # close the notches left where the neck and the collar do not quite meet
    covered = (np.maximum.reduce([own, top, front, under.any(-1) * o_skin]) > 0.5).astype(np.uint8)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    closed = cv2.morphologyEx(cv2.copyMakeBorder(covered, 45, 45, 45, 45, cv2.BORDER_REPLICATE),
                              cv2.MORPH_CLOSE, disc)[45:-45, 45:-45]
    holes = ((closed > 0) & (covered == 0) & (y > p_chin[1] - 0.3 * p_width)).astype(np.uint8)
    if holes.any():
        out = cv2.inpaint(out, cv2.dilate(holes, np.ones((3, 3), np.uint8)), 7, cv2.INPAINT_TELEA)
    return out


__all__ = ["dress", "dressed", "zoom_out", "still_layer", "follow_map", "list_outfits", "as_hwc_uint8"]
