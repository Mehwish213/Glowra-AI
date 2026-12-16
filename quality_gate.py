"""Local (no-network) image quality checks and face detection / cropping."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import logging

import cv2
import numpy as np
from PIL import Image

import config

log = logging.getLogger(__name__)
_FACE_CASCADES: list[cv2.CascadeClassifier] | None = None


@dataclass
class QualityResult:
    passed: bool
    message: str = ""
    blur_score: float = 0.0
    brightness: float = 0.0


@dataclass
class FaceCropResult:
    image: Image.Image          # image to feed forward (cropped face or original)
    face_found: bool
    box: Optional[tuple[int, int, int, int]] = None  # x, y, w, h in original pixels


def _to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def assess_quality(img: Image.Image) -> QualityResult:
    """Blur (Laplacian variance) and exposure (mean luminance) checks."""
    w, h = img.size
    if min(w, h) < config.MIN_IMAGE_SIDE:
        return QualityResult(False, "The uploaded image is too small. Please upload a larger, clearer photo.")

    gray = cv2.cvtColor(_to_bgr(img), cv2.COLOR_BGR2GRAY)

    # Normalise resolution so the blur threshold means the same thing for a 640px
    # selfie and a 4000px camera photo.
    if w != config.QUALITY_REF_WIDTH:
        scale = config.QUALITY_REF_WIDTH / w
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        gray_ref = cv2.resize(gray, (config.QUALITY_REF_WIDTH, max(1, int(h * scale))), interpolation=interp)
    else:
        gray_ref = gray

    blur = float(cv2.Laplacian(gray_ref, cv2.CV_64F).var())
    brightness = float(gray.mean())

    # Exposure is checked first: very dark / blown-out images also have low Laplacian
    # variance, and "too dark" is the more useful message for the user.
    if brightness < config.DARK_THRESHOLD:
        return QualityResult(False, "The uploaded image is too dark. Please upload a well-lit photo.", blur, brightness)
    if brightness > config.BRIGHT_THRESHOLD:
        return QualityResult(
            False,
            "The uploaded image is overexposed. Please upload a photo with balanced lighting and without harsh glare.",
            blur, brightness,
        )
    if blur < config.BLUR_THRESHOLD:
        return QualityResult(False, "The uploaded image is too blurry. Please upload a sharp, clear photo.", blur, brightness)
    return QualityResult(True, "OK", blur, brightness)


def _cascades() -> list[cv2.CascadeClassifier]:
    """Haar cascades ship inside opencv-python-headless, so nothing is downloaded at runtime."""
    global _FACE_CASCADES
    if _FACE_CASCADES is None:
        names = ["haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"]
        loaded = [cv2.CascadeClassifier(cv2.data.haarcascades + n) for n in names]
        _FACE_CASCADES = [c for c in loaded if not c.empty()]
        if not _FACE_CASCADES:
            log.warning("No Haar cascades found (need opencv-python-headless<5); skipping face crop.")
    return _FACE_CASCADES


def detect_and_crop_face(img: Image.Image) -> FaceCropResult:
    """Crop to the largest detected face (with padding). If none is found - e.g. a valid close-up
    of a cheek, nose or ear - return the original image unchanged for the multimodal gate."""
    rgb = img.convert("RGB")
    W, H = rgb.size
    gray = cv2.cvtColor(_to_bgr(rgb), cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    # Detect on a downscaled copy for speed / stability
    scale = min(1.0, 800.0 / max(W, H))
    small = cv2.resize(gray, (int(W * scale), int(H * scale))) if scale < 1 else gray

    best = None
    for cascade in _cascades():
        faces = cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=6,
                                         minSize=(max(40, int(0.1 * min(small.shape))),) * 2)
        if len(faces):
            best = max(faces, key=lambda f: f[2] * f[3])
            break

    if best is None:
        return FaceCropResult(rgb, False)

    x, y, w, h = [int(v / scale) for v in best]
    if (w * h) / float(W * H) < config.MIN_FACE_FRACTION:
        # Tiny face in a big scene (or a false positive on a close-up) - don't crop.
        return FaceCropResult(rgb, False)

    pad_x, pad_y = int(w * config.FACE_PADDING), int(h * config.FACE_PADDING)
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(W, x + w + pad_x), min(H, y + h + pad_y)
    return FaceCropResult(rgb.crop((x0, y0, x1, y1)), True, (x0, y0, x1 - x0, y1 - y0))
