"""
antispoof.py - Anti-spoofing (liveness) classifier: real face vs phone screen / printed photo.

The model is a MobileNetV3-small that was fine-tuned on Google Colab on the public
LCC-FASD dataset (see the training/ folder). It was exported to ONNX and runs with
plain OpenCV (cv2.dnn), so no extra library is needed.

Input : the face region (YuNet box + a small margin), resized to 224x224, RGB,
        scaled to 0..1 and normalised with the ImageNet mean/std.
Output: two logits [real, spoof]; softmax turns them into P(spoof).
"""

import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SPOOF_INDEX = 1          # class order used in training: real = 0, spoof = 1


class AntiSpoofModel:
    def __init__(self, model_path: Path) -> None:
        self._net = cv2.dnn.readNetFromONNX(str(model_path))
        self._lock = threading.Lock()      # one model shared by all browser sessions

    def crop_face(self, image_bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        """Face box grown by ANTISPOOF_CROP_MARGIN and clipped to the image."""
        h, w = image_bgr.shape[:2]
        x, y, bw, bh = (float(v) for v in face_row[:4])
        mx, my = bw * config.ANTISPOOF_CROP_MARGIN, bh * config.ANTISPOOF_CROP_MARGIN
        x0, y0 = max(0, int(round(x - mx))), max(0, int(round(y - my)))
        x1, y1 = min(w, int(round(x + bw + mx))), min(h, int(round(y + bh + my)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return image_bgr
        return image_bgr[y0:y1, x0:x1]

    def spoof_probability(self, image_bgr: np.ndarray, face_row: np.ndarray) -> float:
        """P(spoof) between 0 (real) and 1 (screen / print)."""
        crop = self.crop_face(image_bgr, face_row)
        size = config.ANTISPOOF_INPUT_SIZE
        rgb = cv2.cvtColor(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        blob = ((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)[None]
        with self._lock:
            self._net.setInput(np.ascontiguousarray(blob))
            logits = self._net.forward().reshape(-1).astype(np.float64)
        logits -= logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
        return float(probs[SPOOF_INDEX])


def load() -> Optional[AntiSpoofModel]:
    """Load the model, or return None when it is disabled or the file is missing/invalid.

    Returning None (instead of raising) keeps the app working with the head-turn
    check alone.
    """
    path = Path(config.ANTISPOOF_MODEL_PATH)
    if not config.ANTISPOOF_ENABLED or not path.is_file() or path.stat().st_size < config.MIN_MODEL_BYTES:
        return None
    try:
        return AntiSpoofModel(path)
    except cv2.error:
        return None
