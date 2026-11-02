"""
attendance_manager.py - Recognise faces in an image and record attendance.

Duplicate protection is enforced twice:
  1. mark_attendance() checks the database before inserting, and
  2. the attendance table has UNIQUE(student_id, date), so even concurrent
     sessions cannot create two rows for the same student on the same day.
"""

import io
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd

import config
from modules import database
from modules.face_detection import FaceDetector, draw_face
from modules.face_recognition import (AMBIGUOUS, LOW_QUALITY, MATCH, UNKNOWN,
                                      FaceRecognizer, Gallery, MatchResult)

# Events returned for each processed face
MARKED = "MARKED"            # new attendance row created
ALREADY = "ALREADY_MARKED"   # student already present today

# BGR colours
GREEN = (60, 160, 40)
RED = (40, 40, 200)
ORANGE = (30, 140, 240)
GREY = (120, 120, 120)


def now_local() -> datetime:
    """Current time in the configured timezone (falls back to system time)."""
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(config.TIMEZONE_NAME))
    except Exception:
        return datetime.now()


def today_str() -> str:
    return now_local().strftime("%Y-%m-%d")


@dataclass
class FaceOutcome:
    face: np.ndarray
    match: MatchResult
    event: Optional[str] = None       # MARKED / ALREADY_MARKED / None
    marked_time: Optional[str] = None


def mark_attendance(match: MatchResult) -> tuple:
    """Record PRESENT for a matched student. Returns (event, time_string)."""
    if match.status != MATCH or match.student_id is None:
        raise ValueError("Can only mark attendance for a MATCH result.")
    now = now_local()
    date, time = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
    created = database.insert_attendance(match.student_id, match.roll_no, match.name,
                                         date, time, match.score)
    if created:
        return MARKED, time
    existing = database.get_attendance_for_student_on(match.student_id, date)
    return ALREADY, (existing["time"] if existing else time)


def recognise_faces(image_bgr: np.ndarray, detector: FaceDetector, recognizer: FaceRecognizer,
                    gallery: Gallery, threshold: Optional[float] = None) -> List[FaceOutcome]:
    """Detect and identify every face. Does NOT touch the database."""
    outcomes = []
    for face in detector.detect(image_bgr):
        feature, sharpness = recognizer.extract(image_bgr, face)
        outcomes.append(FaceOutcome(face=face, match=gallery.identify(feature, sharpness, threshold)))
    return outcomes


def annotate(image_bgr: np.ndarray, outcomes: List[FaceOutcome]) -> np.ndarray:
    """Return a copy of the image with boxes and labels drawn."""
    canvas = image_bgr.copy()
    for o in outcomes:
        status = o.match.status
        if status == MATCH:
            color = GREEN
            label = f"{o.match.name} | {o.match.roll_no}"
        elif status == UNKNOWN:
            color, label = RED, "UNKNOWN - NOT REGISTERED"
        elif status == AMBIGUOUS:
            color, label = ORANGE, "AMBIGUOUS"
        else:
            color, label = GREY, "LOW QUALITY"
        draw_face(canvas, o.face, label, color)
    return canvas


def process_image(image_bgr: np.ndarray, detector: FaceDetector, recognizer: FaceRecognizer,
                  gallery: Gallery, threshold: Optional[float] = None,
                  mark: bool = True, log_unknown: bool = True) -> List[FaceOutcome]:
    """Recognise all faces in a still image; mark attendance and log unknown faces."""
    outcomes = recognise_faces(image_bgr, detector, recognizer, gallery, threshold)
    seen_today = set()
    for o in outcomes:
        if o.match.status == MATCH and mark:
            if o.match.student_id in seen_today:       # same student twice in one photo
                o.event = ALREADY
                continue
            seen_today.add(o.match.student_id)
            o.event, o.marked_time = mark_attendance(o.match)
        elif o.match.status in (UNKNOWN, AMBIGUOUS) and log_unknown:
            database.insert_unknown(o.match.score, o.match.reason or o.match.status)
    return outcomes


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
COLUMNS = ["Roll No", "Name", "Date", "Time", "Status", "Match Score"]


def attendance_dataframe(date_from: Optional[str] = None, date_to: Optional[str] = None,
                         search: Optional[str] = None) -> pd.DataFrame:
    rows = database.query_attendance(date_from, date_to, search)
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame([dict(r) for r in rows])
    df = df.rename(columns={"roll_no": "Roll No", "name": "Name", "date": "Date",
                            "time": "Time", "status": "Status", "score": "Match Score"})
    df["Match Score"] = df["Match Score"].round(3)
    return df[COLUMNS]


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8-sig")     # BOM so Excel opens it correctly
