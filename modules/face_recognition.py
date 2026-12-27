"""
face_recognition.py - Feature extraction (SFace) and cosine-similarity matching.

Pipeline for one face:
    YuNet row -> alignCrop (112x112, uses the 5 landmarks) -> SFace feature (128-D)
    -> L2-normalise -> cosine similarity against every stored embedding.

Because features are L2-normalised, cosine similarity is just a dot product.
"""

import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from modules import database
from modules.face_detection import ModelError, validate_model_file

# Match outcomes
MATCH = "MATCH"
UNKNOWN = "UNKNOWN"
AMBIGUOUS = "AMBIGUOUS"
LOW_QUALITY = "LOW_QUALITY"
SPOOF = "SPOOF"                  # anti-spoofing model says: phone screen / printed photo


@dataclass
class MatchResult:
    status: str                       # MATCH / UNKNOWN / AMBIGUOUS / LOW_QUALITY / SPOOF
    student_id: Optional[int] = None
    roll_no: Optional[str] = None
    name: Optional[str] = None
    score: float = 0.0                # best cosine similarity found
    runner_up: float = 0.0            # best score of a DIFFERENT student
    sharpness: float = 0.0
    reason: str = ""

    @property
    def label(self) -> str:
        if self.status == MATCH:
            return f"{self.name} ({self.roll_no}) {self.score:.2f}"
        if self.status == AMBIGUOUS:
            return "AMBIGUOUS"
        if self.status == LOW_QUALITY:
            return "LOW QUALITY"
        if self.status == SPOOF:
            return "SPOOF DETECTED"
        return "UNKNOWN - NOT REGISTERED"


def _normalise(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class FaceRecognizer:
    """Wrapper around cv2.FaceRecognizerSF."""

    def __init__(self) -> None:
        validate_model_file(config.SFACE_MODEL_PATH)
        self._lock = threading.Lock()    # the model is shared by all browser sessions
        try:
            self._recognizer = cv2.FaceRecognizerSF.create(str(config.SFACE_MODEL_PATH), "")
        except cv2.error as exc:
            raise ModelError(f"Could not load SFace model: {exc}") from exc

    def align(self, image_bgr: np.ndarray, face: np.ndarray) -> np.ndarray:
        return self._recognizer.alignCrop(image_bgr, face)

    def extract(self, image_bgr: np.ndarray, face: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (L2-normalised 128-D feature, sharpness of the aligned crop)."""
        with self._lock:
            aligned = self.align(image_bgr, face)
            feature = self._recognizer.feature(aligned)
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return _normalise(feature), sharpness


class Gallery:
    """All registered embeddings held in memory for fast matching."""

    def __init__(self, entries: List[Tuple[int, str, str, np.ndarray]]):
        self.entries = entries
        if entries:
            self.matrix = np.vstack([_normalise(e[3]) for e in entries]).astype(np.float32)
            self.student_ids = np.array([e[0] for e in entries])
        else:
            self.matrix = np.empty((0, database.EMBEDDING_DIM), dtype=np.float32)
            self.student_ids = np.array([], dtype=int)
        self._info = {e[0]: (e[1], e[2]) for e in entries}   # id -> (roll_no, name)

    @classmethod
    def from_database(cls) -> "Gallery":
        return cls(database.load_gallery())

    def __len__(self) -> int:
        return len(self.entries)

    def identify(self, feature: np.ndarray, sharpness: float = 1e9,
                 threshold: Optional[float] = None) -> MatchResult:
        """Match one feature against the gallery.

        A face is accepted (MATCH) only if
          1. its crop is sharp enough,
          2. the best cosine similarity >= threshold, and
          3. the best student beats the runner-up student by AMBIGUITY_MARGIN.
        """
        threshold = config.COSINE_THRESHOLD if threshold is None else threshold

        if sharpness < config.MIN_SHARPNESS:
            return MatchResult(LOW_QUALITY, sharpness=sharpness,
                               reason="Image too blurry. Use a sharper, live camera image.")
        if len(self) == 0:
            return MatchResult(UNKNOWN, sharpness=sharpness, reason="No students registered yet.")

        scores = self.matrix @ _normalise(feature)            # cosine similarities
        # Best score per student (a student has several stored faces).
        best_per_student = {}
        for sid, sc in zip(self.student_ids, scores):
            sid = int(sid)
            if sc > best_per_student.get(sid, -2.0):
                best_per_student[sid] = float(sc)

        ranked = sorted(best_per_student.items(), key=lambda kv: kv[1], reverse=True)
        best_id, best_score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else -1.0

        if best_score < threshold:
            return MatchResult(UNKNOWN, score=best_score, runner_up=runner_up,
                               sharpness=sharpness, reason="Similarity below threshold.")
        if best_score - runner_up < config.AMBIGUITY_MARGIN:
            return MatchResult(AMBIGUOUS, score=best_score, runner_up=runner_up,
                               sharpness=sharpness,
                               reason="Two students scored too similarly; not marked.")
        roll_no, name = self._info[best_id]
        return MatchResult(MATCH, student_id=best_id, roll_no=roll_no, name=name,
                           score=best_score, runner_up=runner_up, sharpness=sharpness)
