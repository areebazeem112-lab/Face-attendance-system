"""
student_manager.py - Registering, extending and deleting students.

Registration flow
-----------------
  validate name / roll -> for each image: decode, detect exactly one face,
  check sharpness, extract an SFace embedding -> reject if the face already
  belongs to another student -> save images -> store student + embeddings in
  one database transaction.
"""

import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from modules import database
from modules.face_detection import FaceDetector
from modules.face_recognition import MATCH, FaceRecognizer, Gallery

ImageInput = Tuple[str, bytes]   # (file name, raw encoded image bytes)


class RegistrationError(ValueError):
    """A problem the administrator can fix (bad input, no face found, duplicate...)."""


@dataclass
class RegistrationResult:
    student_id: int
    accepted: int
    rejected: List[Tuple[str, str]] = field(default_factory=list)   # (file name, reason)


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------
def clean_name(name: str) -> str:
    name = re.sub(r"\s+", " ", (name or "").strip())
    if not name:
        raise RegistrationError("Student name is required.")
    if len(name) > config.MAX_NAME_LENGTH:
        raise RegistrationError(f"Name must be at most {config.MAX_NAME_LENGTH} characters.")
    if not re.fullmatch(r"[A-Za-z .'\-]+", name):
        raise RegistrationError("Name may contain only letters, spaces, dots, apostrophes and hyphens.")
    return name


def clean_roll_no(roll_no: str) -> str:
    roll_no = (roll_no or "").strip()
    if not roll_no:
        raise RegistrationError("Roll number is required.")
    if len(roll_no) > config.ROLL_NO_MAX_LENGTH:
        raise RegistrationError(f"Roll number must be at most {config.ROLL_NO_MAX_LENGTH} characters.")
    if not re.fullmatch(r"[A-Za-z0-9_\-/]+", roll_no):
        raise RegistrationError("Roll number may contain only letters, digits, '-', '_' and '/'.")
    return roll_no


def decode_image(data: bytes) -> Optional[np.ndarray]:
    """Decode encoded image bytes (jpg/png/...) to a BGR array, or None if invalid."""
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _folder_for(roll_no: str) -> Path:
    """A unique, filesystem-safe folder under data/students for this roll number."""
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", roll_no)
    folder = config.STUDENTS_DIR / safe
    counter = 1
    while folder.exists():
        counter += 1
        folder = config.STUDENTS_DIR / f"{safe}_{counter}"
    return folder


# --------------------------------------------------------------------------
# Core: turn raw images into embeddings
# --------------------------------------------------------------------------
def _extract_embeddings(images: List[ImageInput], detector: FaceDetector,
                        recognizer: FaceRecognizer) -> Tuple[List[Tuple[np.ndarray, np.ndarray, str]],
                                                             List[Tuple[str, str]]]:
    """Return ([(embedding, image_bgr, file_name)], [(file_name, reason)])."""
    good: List[Tuple[np.ndarray, np.ndarray, str]] = []
    rejected: List[Tuple[str, str]] = []
    for file_name, data in images:
        image = decode_image(data)
        if image is None:
            rejected.append((file_name, "Not a valid image file."))
            continue
        faces = detector.detect(image)
        if len(faces) == 0:
            rejected.append((file_name, f"No clear face found (faces under {config.MIN_FACE_SIZE_PX}px are ignored)."))
            continue
        if len(faces) > 1:
            rejected.append((file_name, "More than one face in the image. Use one person per photo."))
            continue
        embedding, sharpness = recognizer.extract(image, faces[0])
        if sharpness < config.MIN_SHARPNESS:
            rejected.append((file_name, "Face is too blurry."))
            continue
        good.append((embedding, image, file_name))
    return good, rejected


def _check_not_already_registered(embeddings: List[np.ndarray], exclude_student_id: Optional[int] = None) -> None:
    """Refuse a face that already matches a DIFFERENT registered student."""
    gallery = Gallery.from_database()
    if len(gallery) == 0:
        return
    for emb in embeddings:
        result = gallery.identify(emb)
        if result.status == MATCH and result.student_id != exclude_student_id:
            raise RegistrationError(
                f"This face already matches {result.name} ({result.roll_no}) "
                f"with similarity {result.score:.2f}. One person cannot be registered twice."
            )


def _save_images(folder: Path, accepted: List[Tuple[np.ndarray, np.ndarray, str]],
                 start_index: int = 1) -> List[str]:
    """Write images as JPEG; return their paths relative to BASE_DIR."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for offset, (_, image, _name) in enumerate(accepted):
        file_path = folder / f"face_{start_index + offset:02d}.jpg"
        if not cv2.imwrite(str(file_path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RegistrationError("Could not save an image to disk.")
        paths.append(file_path.relative_to(config.BASE_DIR).as_posix())
    return paths


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def register_student(name: str, roll_no: str, images: List[ImageInput],
                     detector: FaceDetector, recognizer: FaceRecognizer) -> RegistrationResult:
    name = clean_name(name)
    roll_no = clean_roll_no(roll_no)

    if database.roll_exists(roll_no):
        raise RegistrationError(f"Roll number {roll_no} is already registered.")
    if not images:
        raise RegistrationError("Provide at least one face image.")
    if len(images) > config.MAX_IMAGES_PER_STUDENT:
        raise RegistrationError(f"At most {config.MAX_IMAGES_PER_STUDENT} images can be registered at once.")

    good, rejected = _extract_embeddings(images, detector, recognizer)
    if len(good) < config.MIN_IMAGES_PER_STUDENT:
        details = "; ".join(f"{n}: {r}" for n, r in rejected) or "none"
        raise RegistrationError(
            f"Only {len(good)} usable image(s); at least {config.MIN_IMAGES_PER_STUDENT} are required "
            f"for reliable recognition. Rejected: {details}"
        )

    _check_not_already_registered([g[0] for g in good])

    folder = _folder_for(roll_no)
    paths = _save_images(folder, good)
    try:
        student_id = database.insert_student(
            roll_no, name, [(g[0], p) for g, p in zip(good, paths)]
        )
    except sqlite3.IntegrityError as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise RegistrationError(f"Roll number {roll_no} is already registered.") from exc
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return RegistrationResult(student_id=student_id, accepted=len(good), rejected=rejected)


def add_images_to_student(student_id: int, images: List[ImageInput],
                          detector: FaceDetector, recognizer: FaceRecognizer) -> RegistrationResult:
    """Add more face images to an existing student (improves accuracy)."""
    student = database.get_student_by_id(student_id)
    if student is None:
        raise RegistrationError("Student not found.")
    if student["face_count"] + len(images) > config.MAX_IMAGES_PER_STUDENT * 3:
        raise RegistrationError("This student already has many stored images.")

    good, rejected = _extract_embeddings(images, detector, recognizer)
    if not good:
        details = "; ".join(f"{n}: {r}" for n, r in rejected) or "none"
        raise RegistrationError(f"No usable images. Rejected: {details}")

    _check_not_already_registered([g[0] for g in good], exclude_student_id=student_id)

    existing = database.get_student_images(student_id)
    if existing:
        folder = (config.BASE_DIR / existing[0]).parent
    else:
        folder = _folder_for(student["roll_no"])
    start = len(list(folder.glob("face_*.jpg"))) + 1 if folder.exists() else 1
    paths = _save_images(folder, good, start_index=start)
    database.add_embeddings(student_id, [(g[0], p) for g, p in zip(good, paths)])
    return RegistrationResult(student_id=student_id, accepted=len(good), rejected=rejected)


def delete_student(student_id: int) -> None:
    """Delete the student, their embeddings, attendance rows and image folder."""
    images = database.get_student_images(student_id)
    database.delete_student(student_id)
    students_root = config.STUDENTS_DIR.resolve()
    folders = {(config.BASE_DIR / p).parent.resolve() for p in images}
    for folder in folders:
        # Only ever delete inside data/students.
        if students_root in folder.parents and folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
