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
# Secure check-in: head-turn liveness (anti-proxy attendance)
# --------------------------------------------------------------------------
# The student takes 3 photos: look straight, then turn the head one way, then
# the other way (the order is random each time). The head turn is measured from
# the YuNet landmarks as   yaw = (nose_x - eye_midpoint_x) / eye_distance.
# These numbers are STARTING VALUES: calibrate them on your own camera (the app
# shows the measured yaw after every photo).
LIVENESS_ENABLED = True
YAW_CENTER_MAX = 0.15           # |yaw| at or below this counts as "looking straight"
YAW_TURN_THRESHOLD = 0.25       # yaw magnitude needed to count as a head turn
LIVENESS_SAME_PERSON_MIN = 0.25 # turned faces must still match the straight photo
LIVENESS_TIME_LIMIT_SECONDS = 120
LIVENESS_MAX_POSE_FAILURES = 4  # rejected photos allowed before the check-in is blocked
# If "turn LEFT" feels reversed on your camera, set True (or tick the box in the app).
CAMERA_IS_MIRRORED = False

# --------------------------------------------------------------------------
# Class timing and attendance-shortage rule
# --------------------------------------------------------------------------
CLASS_START_TIME = "09:00"      # 24h HH:MM, local time; "" disables LATE marking
LATE_GRACE_MINUTES = 10         # arriving after start + grace is marked LATE
# Many universities require a minimum attendance percentage (75% is common).
# CHECK YOUR OWN UNIVERSITY'S RULE and set it here.
SHORTAGE_PERCENT = 75.0
SHORTAGE_WARNING_MARGIN = 5.0   # within this many points above the limit = AT RISK

# --------------------------------------------------------------------------
# Anti-spoofing model (trained on Google Colab, see training/ folder)
# --------------------------------------------------------------------------
# A small MobileNetV3 classifier that looks at the face crop and says
# "real" or "spoof" (phone screen / printed photo). If the file is missing the
# app simply runs without it.
ANTISPOOF_ENABLED = True
ANTISPOOF_MODEL_PATH = MODELS_DIR / "liveness_detector.onnx"
ANTISPOOF_INPUT_SIZE = 224
ANTISPOOF_CROP_MARGIN = 0.15      # grow the YuNet box by this fraction on each side
# A face is blocked when P(spoof) >= this value. 0.5 is the point at which the
# model was tested (88% test accuracy). Raise it to block fewer real students,
# lower it to catch more spoofs. Tune it on YOUR camera.
ANTISPOOF_SPOOF_THRESHOLD = 0.5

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
