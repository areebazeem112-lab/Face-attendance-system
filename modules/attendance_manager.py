"""
attendance_manager.py - Recognise faces in an image and record attendance.

Duplicate protection is enforced twice:
  1. mark_attendance() checks the database before inserting, and
  2. the attendance table has UNIQUE(student_id, date), so even concurrent
     sessions cannot create two rows for the same student on the same day.
"""

import io
from dataclasses import dataclass
from datetime import date as date_type
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

import config
from modules import database
from modules.face_detection import FaceDetector, draw_face
from modules.face_recognition import (AMBIGUOUS, LOW_QUALITY, MATCH, SPOOF, UNKNOWN,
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
    status: Optional[str] = None      # PRESENT / LATE (of the saved row)


def status_for(now: datetime) -> str:
    """PRESENT, or LATE when `now` is after CLASS_START_TIME + LATE_GRACE_MINUTES."""
    start = (config.CLASS_START_TIME or "").strip()
    if not start:
        return "PRESENT"
    try:
        hour, minute = (int(part) for part in start.split(":"))
        limit = now.replace(hour=hour, minute=minute, second=0, microsecond=0) \
            + timedelta(minutes=config.LATE_GRACE_MINUTES)
    except ValueError:
        return "PRESENT"
    return "LATE" if now > limit else "PRESENT"


def mark_attendance(match: MatchResult, now: Optional[datetime] = None) -> Tuple[str, str, str]:
    """Record attendance for a matched student.

    Returns (event, time_string, status): event is MARKED or ALREADY_MARKED,
    status is the PRESENT/LATE value stored for today.
    """
    if match.status != MATCH or match.student_id is None:
        raise ValueError("Can only mark attendance for a MATCH result.")
    now = now or now_local()
    date, time = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
    status = status_for(now)
    created = database.insert_attendance(match.student_id, match.roll_no, match.name,
                                         date, time, match.score, status)
    if created:
        return MARKED, time, status
    existing = database.get_attendance_for_student_on(match.student_id, date)
    if existing:
        return ALREADY, existing["time"], existing["status"]
    return ALREADY, time, status


def spoof_outcome(face: np.ndarray, spoof_prob: float) -> FaceOutcome:
    """Outcome for a face the anti-spoofing model rejected (never matched, never marked)."""
    reason = f"Anti-spoof model: looks like a phone screen or printed photo (spoof probability {spoof_prob:.2f})."
    return FaceOutcome(face=face, match=MatchResult(SPOOF, score=spoof_prob, reason=reason))


def recognise_faces(image_bgr: np.ndarray, detector: FaceDetector, recognizer: FaceRecognizer,
                    gallery: Gallery, threshold: Optional[float] = None,
                    antispoof=None) -> List[FaceOutcome]:
    """Detect and identify every face. Does NOT touch the database.

    `antispoof` is an optional modules.antispoof.AntiSpoofModel. When given, a face it
    calls a spoof is returned as SPOOF and is NOT matched against the students.
    """
    outcomes = []
    for face in detector.detect(image_bgr):
        if antispoof is not None:
            spoof_prob = antispoof.spoof_probability(image_bgr, face)
            if spoof_prob >= config.ANTISPOOF_SPOOF_THRESHOLD:
                outcomes.append(spoof_outcome(face, spoof_prob))
                continue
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
        elif status == SPOOF:
            color, label = RED, "SPOOF DETECTED"
        elif status == AMBIGUOUS:
            color, label = ORANGE, "AMBIGUOUS"
        else:
            color, label = GREY, "LOW QUALITY"
        draw_face(canvas, o.face, label, color)
    return canvas


def process_image(image_bgr: np.ndarray, detector: FaceDetector, recognizer: FaceRecognizer,
                  gallery: Gallery, threshold: Optional[float] = None,
                  mark: bool = True, log_unknown: bool = True, antispoof=None) -> List[FaceOutcome]:
    """Recognise all faces in a still image; mark attendance and log unknown faces."""
    outcomes = recognise_faces(image_bgr, detector, recognizer, gallery, threshold, antispoof)
    seen_today = set()
    for o in outcomes:
        if o.match.status == MATCH and mark:
            if o.match.student_id in seen_today:       # same student twice in one photo
                o.event = ALREADY
                continue
            seen_today.add(o.match.student_id)
            o.event, o.marked_time, o.status = mark_attendance(o.match)
        elif o.match.status == SPOOF and log_unknown:
            # Counted on the dashboard as "Proxy blocked", like a failed head-turn.
            database.insert_unknown(o.match.score, f"{database.LIVENESS_REASON_PREFIX}: {o.match.reason}")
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


REPORT_COLUMNS = ["Roll No", "Name", "Class days", "Present", "Late", "Absent",
                  "Attendance %", "Status"]


def month_bounds(year: int, month: int) -> Tuple[str, str]:
    first = date_type(year, month, 1)
    nxt = date_type(year + (month == 12), month % 12 + 1, 1)
    return first.isoformat(), (nxt - timedelta(days=1)).isoformat()


def monthly_report(year: int, month: int) -> Tuple[pd.DataFrame, int]:
    """Per-student attendance for one month.

    A CLASS DAY is any date on which at least one student was marked (the system
    has no timetable). LATE counts as attended. A student is only counted
    absent for class days on or after their registration date.

    Status: SHORTAGE (< SHORTAGE_PERCENT), AT RISK (within SHORTAGE_WARNING_MARGIN
    above it), OK, or NO CLASS DAYS.
    Returns (dataframe sorted worst-first, number of class days).
    """
    first, last = month_bounds(year, month)
    rows = database.query_attendance(first, last, None)
    class_days = sorted({r["date"] for r in rows})

    per_roll: dict = {}
    for r in rows:
        per_roll.setdefault(r["roll_no"], {})[r["date"]] = r["status"]

    records = []
    for student in database.list_students():
        registered_on = (student["created_at"] or "")[:10]
        days = [d for d in class_days if d >= registered_on]
        marked = {d: s for d, s in per_roll.get(student["roll_no"], {}).items() if d in days}
        late = sum(1 for s in marked.values() if s == "LATE")
        attended = len(marked)
        present = attended - late
        absent = len(days) - attended
        if days:
            pct = round(100.0 * attended / len(days), 1)
            if pct < config.SHORTAGE_PERCENT:
                status = "SHORTAGE"
            elif pct < config.SHORTAGE_PERCENT + config.SHORTAGE_WARNING_MARGIN:
                status = "AT RISK"
            else:
                status = "OK"
        else:
            pct, status = None, "NO CLASS DAYS"
        records.append({"Roll No": student["roll_no"], "Name": student["name"],
                        "Class days": len(days), "Present": present, "Late": late,
                        "Absent": absent, "Attendance %": pct, "Status": status})

    if not records:
        return pd.DataFrame(columns=REPORT_COLUMNS), len(class_days)
    df = pd.DataFrame(records)[REPORT_COLUMNS]
    df = df.sort_values("Attendance %", na_position="last", kind="stable").reset_index(drop=True)
    return df, len(class_days)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8-sig")     # BOM so Excel opens it correctly
