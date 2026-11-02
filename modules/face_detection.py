"""
face_detection.py - Face detection with OpenCV's YuNet model.

YuNet returns, per face, a row of 15 numbers:
    [x, y, w, h, 5 landmark (x, y) pairs..., score]
SFace needs the full row (landmarks are used to align the face), so the rows are
passed unchanged to face_recognition.py.
"""

import threading
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config


class ModelError(RuntimeError):
    """Raised when a model file is missing, corrupt or cannot be loaded."""


def validate_model_file(path: Path) -> None:
    """Raise ModelError with a helpful message if `path` is not a usable model."""
    if not path.exists():
        raise ModelError(
            f"Model file not found: {path.name}. Run `python download_models.py` "
            f"(see README, 'Model download')."
        )
    size = path.stat().st_size
    if size < config.MIN_MODEL_BYTES:
        raise ModelError(
            f"{path.name} is only {size} bytes - it is not a real ONNX model. This usually "
            f"means a Git LFS pointer or a failed download was saved instead. "
            f"Delete it and run `python download_models.py`."
        )


class FaceDetector:
    """Wrapper around cv2.FaceDetectorYN."""

    def __init__(self) -> None:
        errors: List[str] = []
        # The detector is shared by all browser sessions and setInputSize() changes its
        # state, so detection is serialised with a lock.
        self._lock = threading.Lock()
        self._detector = None
        self.model_name = ""
        for candidate in config.YUNET_CANDIDATES:
            try:
                validate_model_file(candidate)
                self._detector = cv2.FaceDetectorYN.create(
                    str(candidate), "", (320, 320),
                    config.DETECT_SCORE_THRESHOLD,
                    config.DETECT_NMS_THRESHOLD,
                    config.DETECT_TOP_K,
                )
                self.model_name = candidate.name
                break
            except (ModelError, cv2.error) as exc:
                errors.append(f"{candidate.name}: {exc}")
        if self._detector is None:
            raise ModelError("Could not load a YuNet face detector.\n" + "\n".join(errors))

    def detect(self, image_bgr: np.ndarray) -> List[np.ndarray]:
        """Detect faces. Returns rows in the ORIGINAL image's pixel coordinates,
        largest face first. Faces smaller than MIN_FACE_SIZE_PX are dropped."""
        if image_bgr is None or image_bgr.size == 0:
            return []
        h, w = image_bgr.shape[:2]
        scale = 1.0
        work = image_bgr
        longest = max(h, w)
        if longest > config.MAX_DETECT_SIDE:
            scale = config.MAX_DETECT_SIDE / longest
            work = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        wh, ww = work.shape[:2]
        with self._lock:
            self._detector.setInputSize((ww, wh))
            _, faces = self._detector.detect(work)
        if faces is None:
            return []

        results: List[np.ndarray] = []
        for face in faces:
            row = face.astype(np.float32).copy()
            row[:14] = row[:14] / scale          # scale box and landmarks back up
            if row[2] < config.MIN_FACE_SIZE_PX or row[3] < config.MIN_FACE_SIZE_PX:
                continue
            results.append(row)
        results.sort(key=lambda r: float(r[2] * r[3]), reverse=True)
        return results


def largest_face(faces: List[np.ndarray]) -> Optional[np.ndarray]:
    return faces[0] if faces else None


def draw_face(image_bgr: np.ndarray, face: np.ndarray, label: str,
              color: Tuple[int, int, int]) -> None:
    """Draw a bounding box and a label above it (in place)."""
    x, y, w, h = [int(round(v)) for v in face[:4]]
    thickness = max(2, image_bgr.shape[1] // 400)
    cv2.rectangle(image_bgr, (x, y), (x + w, y + h), color, thickness)

    font_scale = max(0.5, image_bgr.shape[1] / 1100)
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    top = max(0, y - th - baseline - 6)
    cv2.rectangle(image_bgr, (x, top), (x + tw + 8, top + th + baseline + 6), color, -1)
    cv2.putText(image_bgr, label, (x + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (255, 255, 255), 2, cv2.LINE_AA)
