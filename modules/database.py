"""
database.py - SQLite storage layer.

All SQL lives here. Other modules call these functions and never open the
database themselves. A fresh connection is opened per call (SQLite connections
must not be shared across Streamlit's script threads).

Tables
------
students         one row per registered student (roll_no is UNIQUE)
face_embeddings  many 128-D SFace feature vectors per student
attendance       one row per student per day (UNIQUE(student_id, date))
unknown_log      one row per unrecognised face event
"""

import sqlite3
from contextlib import contextmanager
from typing import Iterator, List, Optional, Tuple

import numpy as np

import config

EMBEDDING_DIM = 128  # SFace output size

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_no    TEXT    NOT NULL UNIQUE,
    name       TEXT    NOT NULL,
    created_at TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    embedding  BLOB    NOT NULL,
    image_path TEXT,
    created_at TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_embeddings_student ON face_embeddings(student_id);

CREATE TABLE IF NOT EXISTS attendance (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    roll_no    TEXT    NOT NULL,
    name       TEXT    NOT NULL,
    date       TEXT    NOT NULL,          -- YYYY-MM-DD
    time       TEXT    NOT NULL,          -- HH:MM:SS
    status     TEXT    NOT NULL DEFAULT 'PRESENT',
    score      REAL,                      -- cosine similarity of the match
    UNIQUE(student_id, date)
);
CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date);

CREATE TABLE IF NOT EXISTS unknown_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    detected_at TEXT   NOT NULL DEFAULT (datetime('now', 'localtime')),
    best_score REAL,
    reason     TEXT
);
"""


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Open a connection with foreign keys on; commit on success, roll back on error."""
    config.ensure_directories()
    conn = sqlite3.connect(str(config.DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create all tables if they do not exist. Safe to call on every start."""
    with get_connection() as conn:
        conn.executescript(SCHEMA)


# --------------------------------------------------------------------------
# Embedding (de)serialisation
# --------------------------------------------------------------------------
def embedding_to_blob(embedding: np.ndarray) -> bytes:
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if arr.size != EMBEDDING_DIM:
        raise ValueError(f"Embedding must have {EMBEDDING_DIM} values, got {arr.size}.")
    return arr.tobytes()


def blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


# --------------------------------------------------------------------------
# Students
# --------------------------------------------------------------------------
def roll_exists(roll_no: str) -> bool:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM students WHERE roll_no = ? COLLATE NOCASE", (roll_no,)
        ).fetchone()
    return row is not None


def insert_student(roll_no: str, name: str, embeddings: List[Tuple[np.ndarray, Optional[str]]]) -> int:
    """Insert a student and all of their embeddings in ONE transaction.

    embeddings: list of (embedding, image_path). Raises sqlite3.IntegrityError
    on a duplicate roll number, in which case nothing is saved.
    """
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO students (roll_no, name) VALUES (?, ?)", (roll_no, name)
        )
        student_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO face_embeddings (student_id, embedding, image_path) VALUES (?, ?, ?)",
            [(student_id, embedding_to_blob(e), path) for e, path in embeddings],
        )
    return int(student_id)


def add_embeddings(student_id: int, embeddings: List[Tuple[np.ndarray, Optional[str]]]) -> None:
    with get_connection() as conn:
        conn.executemany(
            "INSERT INTO face_embeddings (student_id, embedding, image_path) VALUES (?, ?, ?)",
            [(student_id, embedding_to_blob(e), path) for e, path in embeddings],
        )


def get_student_by_id(student_id: int) -> Optional[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            """SELECT s.*, (SELECT COUNT(*) FROM face_embeddings f WHERE f.student_id = s.id) AS face_count
               FROM students s WHERE s.id = ?""",
            (student_id,),
        ).fetchone()


def list_students() -> List[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            """SELECT s.id, s.roll_no, s.name, s.created_at,
                      (SELECT COUNT(*) FROM face_embeddings f WHERE f.student_id = s.id) AS face_count
               FROM students s ORDER BY s.roll_no COLLATE NOCASE"""
        ).fetchall()


def get_student_images(student_id: int) -> List[str]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT image_path FROM face_embeddings WHERE student_id = ? AND image_path IS NOT NULL ORDER BY id",
            (student_id,),
        ).fetchall()
    return [r["image_path"] for r in rows]


def delete_student(student_id: int) -> None:
    """Delete a student; embeddings and attendance rows are removed by CASCADE."""
    with get_connection() as conn:
        conn.execute("DELETE FROM students WHERE id = ?", (student_id,))


def count_students() -> int:
    with get_connection() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM students").fetchone()[0])


def load_gallery() -> List[Tuple[int, str, str, np.ndarray]]:
    """Return every stored embedding as (student_id, roll_no, name, embedding)."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT s.id, s.roll_no, s.name, f.embedding
               FROM face_embeddings f JOIN students s ON s.id = f.student_id"""
        ).fetchall()
    return [(r["id"], r["roll_no"], r["name"], blob_to_embedding(r["embedding"])) for r in rows]


# --------------------------------------------------------------------------
# Attendance
# --------------------------------------------------------------------------
def insert_attendance(student_id: int, roll_no: str, name: str, date: str, time: str,
                      score: Optional[float], status: str = "PRESENT") -> bool:
    """Insert today's attendance row. Returns True if a NEW row was created,
    False if the student was already marked for that date (UNIQUE constraint)."""
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT OR IGNORE INTO attendance (student_id, roll_no, name, date, time, status, score)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (student_id, roll_no, name, date, time, status, score),
        )
        return cur.rowcount == 1


def get_attendance_for_student_on(student_id: int, date: str) -> Optional[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM attendance WHERE student_id = ? AND date = ?", (student_id, date)
        ).fetchone()


def query_attendance(date_from: Optional[str] = None, date_to: Optional[str] = None,
                     search: Optional[str] = None) -> List[sqlite3.Row]:
    sql = "SELECT id, roll_no, name, date, time, status, score FROM attendance WHERE 1=1"
    params: list = []
    if date_from:
        sql += " AND date >= ?"
        params.append(date_from)
    if date_to:
        sql += " AND date <= ?"
        params.append(date_to)
    if search:
        sql += " AND (name LIKE ? OR roll_no LIKE ?)"
        like = f"%{search.strip()}%"
        params.extend([like, like])
    sql += " ORDER BY date DESC, time DESC"
    with get_connection() as conn:
        return conn.execute(sql, params).fetchall()


def delete_attendance_record(record_id: int) -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM attendance WHERE id = ?", (record_id,))


def count_attendance() -> int:
    with get_connection() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0])


def count_present_on(date: str) -> int:
    with get_connection() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (date,)).fetchone()[0])


def attendance_counts_by_day(limit_days: int = 14) -> List[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            """SELECT date, COUNT(*) AS present FROM attendance
               GROUP BY date ORDER BY date DESC LIMIT ?""",
            (limit_days,),
        ).fetchall()


# --------------------------------------------------------------------------
# Unknown faces
# --------------------------------------------------------------------------
def insert_unknown(best_score: Optional[float], reason: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO unknown_log (best_score, reason) VALUES (?, ?)", (best_score, reason)
        )


LIVENESS_REASON_PREFIX = "Liveness failed"


def count_unknown() -> int:
    """Unknown/ambiguous faces (liveness failures are counted separately)."""
    with get_connection() as conn:
        return int(conn.execute(
            "SELECT COUNT(*) FROM unknown_log WHERE reason IS NULL OR reason NOT LIKE ?",
            (LIVENESS_REASON_PREFIX + "%",),
        ).fetchone()[0])


def count_liveness_failures() -> int:
    """Check-in attempts blocked because the head-turn challenge failed."""
    with get_connection() as conn:
        return int(conn.execute(
            "SELECT COUNT(*) FROM unknown_log WHERE reason LIKE ?",
            (LIVENESS_REASON_PREFIX + "%",),
        ).fetchone()[0])
