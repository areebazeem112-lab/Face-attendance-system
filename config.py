"""
config.py - Central configuration for the Face Recognition Attendance System.

Every tunable value lives here so the rest of the code has no magic numbers.
All paths are relative to this file, so the project runs the same on a local
machine and on Streamlit Community Cloud.

Secrets (such as the admin password) are NEVER stored in this file. They are
read from Streamlit secrets or environment variables - see get_admin_password().
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
STUDENTS_DIR = DATA_DIR / "students"
ASSETS_DIR = BASE_DIR / "assets"
DB_PATH = DATA_DIR / "attendance.db"

# YuNet detector candidates, tried in order. The 2026may file has dynamic input
# shape and targets OpenCV 5.x; the 2023mar file works on OpenCV 4.x.
YUNET_CANDIDATES = [
    MODELS_DIR / "face_detection_yunet_2026may.onnx",
    MODELS_DIR / "face_detection_yunet_2023mar.onnx",
]
SFACE_MODEL_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

# Real model files are large. A tiny file is almost certainly a Git LFS pointer
# or an HTML error page from a failed download, not an ONNX model.
MIN_MODEL_BYTES = 100_000

# --------------------------------------------------------------------------
# Face detection (YuNet)
# --------------------------------------------------------------------------
DETECT_SCORE_THRESHOLD = 0.85   # minimum detector confidence
DETECT_NMS_THRESHOLD = 0.3
DETECT_TOP_K = 50
MIN_FACE_SIZE_PX = 80           # faces smaller than this (width or height) are rejected
MAX_DETECT_SIDE = 960           # large images are downscaled to this before detection

# --------------------------------------------------------------------------
# Face recognition (SFace + cosine similarity)
# --------------------------------------------------------------------------
# Cosine similarity at or above this value counts as "same person".
# 0.363 is the value recommended by the OpenCV SFace authors; tune it on YOUR
# camera and students (see README "Tuning the threshold").
COSINE_THRESHOLD = 0.363

# The best match must beat the runner-up (a different student) by at least this
# much, otherwise the face is treated as ambiguous and NOT marked present.
AMBIGUITY_MARGIN = 0.05

# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------
MIN_IMAGES_PER_STUDENT = 3
MAX_IMAGES_PER_STUDENT = 10
MAX_NAME_LENGTH = 60
ROLL_NO_MAX_LENGTH = 30

# --------------------------------------------------------------------------
# Presentation-attack safeguards (NOT real liveness detection)
# --------------------------------------------------------------------------
# Printed photos and phone screens are usually softer or show moire patterns.
# A low Laplacian-variance means a blurry crop. This is a weak heuristic.
MIN_SHARPNESS = 40.0
# Live webcam mode only marks attendance after the same student is recognised in
# this many consecutive frames. This removes one-frame glitches.
LIVE_CONFIRM_FRAMES = 4
LIVE_MAX_SECONDS = 120          # live loop stops by itself after this long

# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------
APP_TITLE = "AI Face Recognition Attendance System"
UNIVERSITY = "Superior University Lahore - Gold Campus"
TIMEZONE_NAME = "Asia/Karachi"
IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp"]


def get_admin_password() -> str:
    """Return the admin password, or '' if none is configured.

    Looked up in this order:
      1. Streamlit secrets  (.streamlit/secrets.toml or the Cloud 'Secrets' box)
      2. The ADMIN_PASSWORD environment variable
    When empty, the app runs without a login screen (fine for a local demo).
    """
    try:
        import streamlit as st  # imported lazily so modules work without Streamlit
        if "ADMIN_PASSWORD" in st.secrets:
            return str(st.secrets["ADMIN_PASSWORD"])
    except Exception:
        pass
    return os.environ.get("ADMIN_PASSWORD", "")


def ensure_directories() -> None:
    """Create the data folders if they do not exist yet."""
    for folder in (MODELS_DIR, DATA_DIR, STUDENTS_DIR, ASSETS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
