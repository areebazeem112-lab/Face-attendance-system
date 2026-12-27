"""
app.py - Streamlit front end for the AI Face Recognition Attendance System.

Run locally:   streamlit run app.py

Pages: Dashboard, Student Registration, Face Recognition, Attendance Records,
Monthly Report, Student Management, About Project. All business logic lives in modules/.
"""

import hmac
import hashlib
import time
from datetime import timedelta
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config
import download_models
from modules import attendance_manager as am
from modules import database
from modules import liveness
from modules import student_manager as sm
from modules import antispoof, ui
from modules.face_detection import FaceDetector, ModelError
from modules.face_recognition import (AMBIGUOUS, LOW_QUALITY, MATCH, SPOOF, UNKNOWN,
                                      FaceRecognizer, Gallery)

st.set_page_config(page_title=config.APP_TITLE, page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")

PAGES = ["Dashboard", "Student Registration", "Face Recognition",
         "Attendance Records", "Monthly Report", "Student Management", "About Project"]

NAV_ICONS = {"Dashboard": "📊", "Student Registration": "🧑‍🎓", "Face Recognition": "🎥",
             "Attendance Records": "🗂️", "Monthly Report": "📅", "Student Management": "👥",
             "About Project": "ℹ️"}


# ==========================================================================
# Start-up: database, models, login
# ==========================================================================
@st.cache_resource
def init_app() -> bool:
    config.ensure_directories()
    database.init_db()
    return True


@st.cache_resource(show_spinner="Loading face detection and recognition models...")
def load_models() -> Tuple[FaceDetector, FaceRecognizer]:
    download_models.ensure_models()          # no-op when the files are already there
    return FaceDetector(), FaceRecognizer()


@st.cache_resource(show_spinner=False)
def load_antispoof():
    """The trained anti-spoofing model, or None when its file is missing."""
    return antispoof.load()


def active_antispoof():
    """The anti-spoofing model if it exists and the sidebar switch is on, else None."""
    if not st.session_state.get("antispoof_on", True):
        return None
    return load_antispoof()


def get_models() -> Optional[Tuple[FaceDetector, FaceRecognizer]]:
    """Return (detector, recognizer) or show a helpful error and return None."""
    try:
        return load_models()
    except ModelError as exc:
        st.error("Face models are not available.")
        st.code(str(exc))
        st.markdown(
            "**Fix:** run `python download_models.py` in the project folder (or download the "
            "files manually into `models/`), then reload this page. See README → *Model download*."
        )
    except Exception as exc:  # unexpected OpenCV / ONNX problem
        st.error(f"Could not start the face models: {exc}")
    return None


def require_login() -> None:
    password = config.get_admin_password()
    if not password or st.session_state.get("authed"):
        return
    st.markdown(f"<div class='login-wrap'><div class='logo'>🎓</div><h1>{ui.esc(config.APP_TITLE)}</h1>"
                f"<p>{ui.esc(config.UNIVERSITY)} · Admin sign in</p></div>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        _login_form(password)
    st.stop()


def _login_form(password: str) -> None:
    with st.form("login_form"):
        entered = st.text_input("Admin password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if hmac.compare_digest(entered.encode("utf-8"), password.encode("utf-8")):
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")


# ==========================================================================
# Small helpers
# ==========================================================================
def hero(title: str, subtitle: str) -> None:
    """Page header. `title` starts with an emoji icon, e.g. '📊 Admin Dashboard'."""
    icon, _, text = title.partition(" ")
    ui.page_header(icon, text, subtitle)


def show_bgr(image_bgr: np.ndarray, caption: Optional[str] = None) -> None:
    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption=caption)


def flash(scope: str, kind: str, message: str) -> None:
    """Remember a message across st.rerun(); `scope` keeps different tabs apart."""
    st.session_state[f"_flash_{scope}"] = (kind, message)


def show_flash(scope: str) -> None:
    item = st.session_state.pop(f"_flash_{scope}", None)
    if item:
        getattr(st, item[0])(item[1])


def report_outcomes(outcomes: List[am.FaceOutcome], saved: bool) -> None:
    if not outcomes:
        ui.callout("warn", f"<b>No usable face detected.</b> Faces smaller than {config.MIN_FACE_SIZE_PX}px are "
                           "ignored. Move closer, face the camera and improve the lighting.")
        return
    for i, o in enumerate(outcomes, start=1):
        m = o.match
        tag = f"Face {i} · " if len(outcomes) > 1 else ""
        if m.status == MATCH:
            who = f"{m.roll_no} · similarity {m.score:.2f}"
            if not saved:
                ui.result_card("blue", ui.initials(m.name), f"{tag}{m.name}",
                               f"{who} · recognised (test mode, attendance NOT saved)", "TEST MODE")
            elif o.event == am.MARKED:
                status = o.status or "PRESENT"
                ui.result_card("amber" if status == "LATE" else "green", ui.initials(m.name), f"{tag}{m.name}",
                               f"{who} · marked {status} at {o.marked_time}", status, f"at {o.marked_time}")
            else:
                status = (o.status or "PRESENT").lower()
                ui.result_card("blue", ui.initials(m.name), f"{tag}{m.name}",
                               f"{who} · was already marked {status} today at {o.marked_time}. "
                               "No duplicate entry created.", "ALREADY MARKED")
        elif m.status == UNKNOWN:
            ui.result_card("red", "?", f"{tag}UNKNOWN / NOT REGISTERED",
                           f"Best similarity {m.score:.2f}, below the threshold", "UNKNOWN")
        elif m.status == SPOOF:
            ui.result_card("red", "!", f"{tag}SPOOF DETECTED", str(m.reason), "SPOOF")
        elif m.status == AMBIGUOUS:
            ui.result_card("amber", "?", f"{tag}Ambiguous match", str(m.reason), "AMBIGUOUS")
        elif m.status == LOW_QUALITY:
            ui.result_card("amber", "!", f"{tag}Low quality face", str(m.reason), "LOW QUALITY")


def details_table(outcomes: List[am.FaceOutcome]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Face": i, "Result": o.match.status, "Name": o.match.name or "-",
        "Roll No": o.match.roll_no or "-", "Best similarity": round(o.match.score, 3),
        "Runner-up": round(o.match.runner_up, 3), "Sharpness": round(o.match.sharpness, 1),
    } for i, o in enumerate(outcomes, start=1)])


# ==========================================================================
# Page: Dashboard
# ==========================================================================
def page_dashboard() -> None:
    hero("📊 Admin Dashboard", f"{config.UNIVERSITY} · Computer Vision Project")
    today = am.today_str()
    total_students = database.count_students()
    present_today = database.count_present_on(today)

    cards = st.columns(5)
    with cards[0]:
        ui.kpi_card("Students", total_students, "🧑‍🎓", "blue")
    with cards[1]:
        ui.kpi_card("Records", database.count_attendance(), "🗂️", "violet")
    with cards[2]:
        ui.kpi_card("Present today", f"{present_today} / {total_students}" if total_students else present_today,
                    "✅", "green", today)
    with cards[3]:
        ui.kpi_card("Unknown faces", database.count_unknown(), "❓", "amber", "not registered")
    with cards[4]:
        ui.kpi_card("Proxy blocked", database.count_liveness_failures(), "🛡️", "red",
                    "failed head-turn")
    st.write("")

    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            ui.section_title("Attendance - last 14 days", "Students marked present per day")
            rows = database.attendance_counts_by_day(14)
            if rows:
                chart = pd.DataFrame([dict(r) for r in rows]).sort_values("date")
                chart["date"] = pd.to_datetime(chart["date"])
                st.bar_chart(chart.set_index("date")["present"], color="#2563EB", height=300)
            else:
                ui.empty_state("📈", "No attendance yet", "The chart appears after the first check-in.")
    with right:
        with st.container(border=True):
            ui.section_title(f"Present today", today)
            df = am.attendance_dataframe(today, today)
            if df.empty:
                ui.empty_state("🕘", "Nobody yet", "Marked students will be listed here.")
            else:
                cols = [c for c in ["Roll No", "Name", "Time", "Status"] if c in df.columns]
                ui.show_table(df[cols], status_cols=["Status"], height=300)

    if total_students == 0:
        ui.callout("info", "<b>Get started:</b> open <b>Student Registration</b> and register at least one student.")


# ==========================================================================
# Registration form (used by the Registration page AND Student Management)
# ==========================================================================
def render_registration(prefix: str) -> None:
    show_flash(prefix)
    models = get_models()
    if models is None:
        return
    detector, recognizer = models

    nonce = st.session_state.setdefault(f"{prefix}_nonce", 0)
    cam_n = st.session_state.setdefault(f"{prefix}_cam_n", 0)
    captures: List[bytes] = st.session_state.setdefault(f"{prefix}_captures", [])

    c1, c2 = st.columns(2)
    name = c1.text_input("Student name", key=f"{prefix}_name_{nonce}", max_chars=config.MAX_NAME_LENGTH)
    roll = c2.text_input("Roll number", key=f"{prefix}_roll_{nonce}", max_chars=config.ROLL_NO_MAX_LENGTH,
                         help="Must be unique, e.g. BSCS-5-021")

    ui.section_title("Face photos")
    st.markdown(
        f"Provide **{config.MIN_IMAGES_PER_STUDENT}-{config.MAX_IMAGES_PER_STUDENT} clear photos** of one face: "
        "front view, slight left/right turns, different lighting, with and without glasses if worn."
    )
    tab_upload, tab_camera = st.tabs(["📁 Upload images", "📷 Capture with camera"])
    with tab_upload:
        uploads = st.file_uploader("Face images (JPG / PNG)", type=config.IMAGE_EXTENSIONS,
                                   accept_multiple_files=True, key=f"{prefix}_up_{nonce}")
    with tab_camera:
        st.caption("Your browser will ask for camera permission - click **Allow**. Take a photo, "
                   "press **Add this photo**, and repeat with a slightly different pose.")
        photo = st.camera_input("Take a photo", key=f"{prefix}_cam_{nonce}_{cam_n}")
        b1, b2 = st.columns(2)
        if photo is not None and b1.button("➕ Add this photo", key=f"{prefix}_add_{nonce}_{cam_n}"):
            captures.append(photo.getvalue())
            st.session_state[f"{prefix}_cam_n"] = cam_n + 1
            st.rerun()
        if captures and b2.button("🗑️ Clear captured photos", key=f"{prefix}_clr_{nonce}_{cam_n}"):
            st.session_state[f"{prefix}_captures"] = []
            st.session_state[f"{prefix}_cam_n"] = cam_n + 1
            st.rerun()
        if captures:
            st.write(f"Captured photos: **{len(captures)}**")
            cols = st.columns(min(len(captures), 5))
            for i, data in enumerate(captures):
                img = sm.decode_image(data)
                if img is not None:
                    cols[i % len(cols)].image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width=110)

    total = len(uploads or []) + len(captures)
    st.caption(f"Images ready: {total}")

    if st.button("✅ Register student", type="primary", key=f"{prefix}_submit_{nonce}"):
        images = [(f.name, f.getvalue()) for f in (uploads or [])]
        images += [(f"camera_{i + 1}.jpg", data) for i, data in enumerate(captures)]
        try:
            with st.spinner("Detecting faces and extracting features..."):
                result = sm.register_student(name, roll, images, detector, recognizer)
        except sm.RegistrationError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"Registration failed: {exc}")
            return
        msg = f"Registered **{sm.clean_name(name)}** ({sm.clean_roll_no(roll)}) with {result.accepted} face image(s)."
        if result.rejected:
            msg += " Skipped: " + "; ".join(f"{n} ({r})" for n, r in result.rejected)
        flash(prefix, "success", msg)
        st.session_state[f"{prefix}_nonce"] = nonce + 1
        st.session_state[f"{prefix}_captures"] = []
        st.session_state[f"{prefix}_cam_n"] = 0
        st.rerun()


def page_registration() -> None:
    hero("🧑‍🎓 Student Registration", "Register a student's face so attendance can be marked automatically")
    with st.container(border=True):
        render_registration("reg")


# ==========================================================================
# Page: Face Recognition
# ==========================================================================
def process_and_show(image_bgr: np.ndarray, detector: FaceDetector, recognizer: FaceRecognizer,
                     threshold: float, save: bool) -> None:
    gallery = Gallery.from_database()
    if len(gallery) == 0:
        st.warning("No students are registered yet. Register a student first.")
        return
    with st.spinner("Recognising..."):
        outcomes = am.process_image(image_bgr, detector, recognizer, gallery, threshold,
                                    mark=save, log_unknown=save, antispoof=active_antispoof())
    show_bgr(am.annotate(image_bgr, outcomes))
    report_outcomes(outcomes, saved=save)
    if outcomes:
        with st.expander("Match details (useful for tuning the threshold)"):
            st.dataframe(details_table(outcomes), hide_index=True)


def run_live(detector: FaceDetector, recognizer: FaceRecognizer, threshold: float, save: bool) -> None:
    """Real-time recognition from the webcam of the machine running Streamlit."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Could not open a webcam on the machine running this app. Live mode only works when the "
                 "app runs locally. On a cloud deployment use **Camera snapshot** instead.")
        st.session_state["live"] = False
        return
    gallery = Gallery.from_database()
    if len(gallery) == 0:
        cap.release()
        st.warning("No students are registered yet.")
        st.session_state["live"] = False
        return

    frame_slot, status_slot = st.empty(), st.empty()
    spoof_model = active_antispoof()
    streaks: dict = {}
    marked: set = set()
    last_unknown_log = 0.0
    started = time.time()
    try:
        while st.session_state.get("live") and time.time() - started < config.LIVE_MAX_SECONDS:
            ok, frame = cap.read()
            if not ok:
                st.error("The webcam stopped delivering frames.")
                break
            if frame.shape[1] > 640:
                scale = 640 / frame.shape[1]
                frame = cv2.resize(frame, (640, int(frame.shape[0] * scale)))

            outcomes = am.recognise_faces(frame, detector, recognizer, gallery, threshold, spoof_model)
            seen = set()
            now = time.time()
            for o in outcomes:
                m = o.match
                if m.status == MATCH:
                    seen.add(m.student_id)
                    streaks[m.student_id] = streaks.get(m.student_id, 0) + 1
                    if save and streaks[m.student_id] >= config.LIVE_CONFIRM_FRAMES and m.student_id not in marked:
                        o.event, o.marked_time, o.status = am.mark_attendance(m)
                        marked.add(m.student_id)
                        if o.event == am.MARKED:
                            st.toast(f"✅ {m.name} ({m.roll_no}) marked {o.status} at {o.marked_time}")
                        else:
                            st.toast(f"ℹ️ {m.name} was already marked today")
                elif m.status == SPOOF and save and now - last_unknown_log > 10:
                    database.insert_unknown(m.score, f"{database.LIVENESS_REASON_PREFIX}: {m.reason}")
                    last_unknown_log = now
                elif m.status in (UNKNOWN, AMBIGUOUS) and save and now - last_unknown_log > 10:
                    database.insert_unknown(m.score, m.reason or m.status)
                    last_unknown_log = now
            for sid in [s for s in streaks if s not in seen]:
                del streaks[sid]                         # streak broken

            frame_slot.image(cv2.cvtColor(am.annotate(frame, outcomes), cv2.COLOR_BGR2RGB))
            remaining = int(config.LIVE_MAX_SECONDS - (now - started))
            status_slot.caption(f"Live · faces: {len(outcomes)} · marked this session: {len(marked)} · "
                                f"auto-stops in {remaining}s")
    finally:
        cap.release()
    if st.session_state.get("live"):
        st.info("Live session ended (time limit). Press Start to continue.")
    st.session_state["live"] = False


def _capture_features(photo, detector: FaceDetector, recognizer: FaceRecognizer):
    """Decode one camera photo -> (dict with feature/yaw/face/jpeg, None) or (None, error text)."""
    data = photo.getvalue()
    image = sm.decode_image(data)
    if image is None:
        return None, "Could not read the photo."
    faces = detector.detect(image)
    if not faces:
        return None, (f"No clear face found (faces under {config.MIN_FACE_SIZE_PX}px are ignored). "
                      "Move closer and improve the lighting.")
    if len(faces) > 1:
        return None, "More than one face in the photo. Only the student should be in front of the camera."
    feature, sharpness = recognizer.extract(image, faces[0])
    model = active_antispoof()
    spoof = model.spoof_probability(image, faces[0]) if model is not None else None
    return {"feature": feature, "sharp": sharpness, "yaw": liveness.yaw_ratio(faces[0]),
            "face": faces[0], "jpeg": data, "spoof": spoof}, None


def _reset_liveness() -> None:
    for key in ("liv_challenge", "liv_data", "liv_started", "liv_final", "liv_bad_hash", "liv_failures"):
        st.session_state.pop(key, None)


def _finish_liveness(steps: List[str], data: list, flip: bool, threshold: float, save: bool) -> None:
    """Judge a completed challenge ONCE and keep the outcome in session state."""
    ss = st.session_state
    if "liv_final" not in ss:
        result = liveness.verify_sequence(steps, [d["yaw"] for d in data],
                                          [d["feature"] for d in data], flip)
        center = data[0]
        passed, reason = result.passed, result.reason
        spoof_probs = [d["spoof"] for d in data if d.get("spoof") is not None]
        if passed and spoof_probs:
            mean_spoof = sum(spoof_probs) / len(spoof_probs)      # average of the 3 photos
            if mean_spoof >= config.ANTISPOOF_SPOOF_THRESHOLD:
                passed = False
                reason = ("Anti-spoof model: the photos look like a phone screen or printed photo "
                          f"(average spoof probability {mean_spoof:.2f}).")
        final = {"passed": passed, "reason": reason, "jpeg": center["jpeg"]}
        if not passed:
            if save:
                database.insert_unknown(None, f"{database.LIVENESS_REASON_PREFIX}: {reason}")
        else:
            gallery = Gallery.from_database()
            match = gallery.identify(center["feature"], center["sharp"], threshold)
            outcome = am.FaceOutcome(face=center["face"], match=match)
            if save and match.status == MATCH:
                outcome.event, outcome.marked_time, outcome.status = am.mark_attendance(match)
            elif save and match.status in (UNKNOWN, AMBIGUOUS):
                database.insert_unknown(match.score, match.reason or match.status)
            final["outcome"] = outcome
            final["empty_gallery"] = len(gallery) == 0
        ss["liv_final"] = final

    final = ss["liv_final"]
    if not final["passed"]:
        ui.callout("danger", f"<b>🚫 Check-in blocked</b><br>{ui.esc(final['reason'])}")
    elif final.get("empty_gallery"):
        st.warning("No students are registered yet. Register a student first.")
    else:
        image = sm.decode_image(final["jpeg"])
        if image is not None:
            show_bgr(am.annotate(image, [final["outcome"]]))
        ui.callout("good", "<b>✅ Liveness check passed</b> - the head turn was verified.")
        report_outcomes([final["outcome"]], saved=save)
    if st.button("➕ New check-in", key="liv_new"):
        _reset_liveness()
        st.rerun()


def render_secure_checkin(detector: FaceDetector, recognizer: FaceRecognizer,
                          threshold: float, save: bool) -> None:
    """Three photos: look straight, then turn the head both ways in random order."""
    ss = st.session_state
    st.caption("Use this for real attendance. You will take 3 photos: look straight, then turn your head "
               "one way and then the other (the order is random each time). A printed photo or a phone "
               "screen cannot do this. Click **Allow** when the browser asks for the camera.")
    flip = st.checkbox("Left/right feels reversed on my camera", value=bool(config.CAMERA_IS_MIRRORED),
                       key="liv_flip", help="Tick this if 'turn left' is being rejected when you turn the right way.")

    steps = ss.get("liv_challenge")
    if steps is None:
        if st.button("🛡️ Start secure check-in", type="primary", key="liv_start"):
            ss["liv_challenge"] = liveness.new_challenge()
            ss["liv_data"] = []
            ss["liv_started"] = time.time()
            ss["liv_failures"] = 0
            ss["liv_nonce"] = ss.get("liv_nonce", 0) + 1
            st.rerun()
        return

    data = ss["liv_data"]
    if len(data) == len(steps):                       # all photos taken
        _finish_liveness(steps, data, flip, threshold, save)
        return

    nonce = ss["liv_nonce"]
    if time.time() - ss["liv_started"] > config.LIVENESS_TIME_LIMIT_SECONDS:
        _reset_liveness()
        st.error(f"Time limit of {config.LIVENESS_TIME_LIMIT_SECONDS}s passed. Press Start to try again.")
        return
    if st.button("Cancel", key=f"liv_cancel_{nonce}"):
        _reset_liveness()
        st.rerun()

    index = len(data)
    st.progress(index / len(steps), text=f"Step {index + 1} of {len(steps)}")
    ui.callout("info", f"<b>👉 {ui.esc(liveness.instruction(steps[index]))}</b>")
    photo = st.camera_input("Take the photo", key=f"liv_cam_{nonce}_{index}")
    if photo is None:
        return

    captured, error = _capture_features(photo, detector, recognizer)
    if error:
        st.error(error + " Press the camera's clear/retake button and try again.")
        return
    yaw = captured["yaw"]
    if liveness.pose_matches(steps[index], yaw, flip):
        data.append(captured)
        st.rerun()
        return

    # Wrong pose. Count each DIFFERENT rejected photo once (reruns re-show the same one).
    photo_hash = hashlib.sha1(captured["jpeg"]).hexdigest()
    if ss.get("liv_bad_hash") != photo_hash:
        ss["liv_bad_hash"] = photo_hash
        ss["liv_failures"] = ss.get("liv_failures", 0) + 1
    left = config.LIVENESS_MAX_POSE_FAILURES - ss["liv_failures"]
    if left <= 0:
        reason = f"could not perform the requested head turn ({config.LIVENESS_MAX_POSE_FAILURES} photos rejected)"
        if save:
            database.insert_unknown(None, f"{database.LIVENESS_REASON_PREFIX}: {reason}")
        _reset_liveness()
        st.error(f"🚫 Check-in blocked: {reason}.")
        return
    st.warning(f"Pose not accepted. Measured head turn {yaw:+.2f} ({liveness.describe_pose(yaw)}). "
               f"Retake the photo and: {liveness.instruction(steps[index]).lower()}. "
               f"Attempts left: {left}.")


def page_recognition() -> None:
    hero("🎥 Face Recognition", "Recognise registered students and mark attendance automatically")
    models = get_models()
    if models is None:
        return
    detector, recognizer = models

    with st.sidebar.expander("Recognition settings", expanded=True):
        threshold = st.slider("Cosine similarity threshold", 0.20, 0.80, float(config.COSINE_THRESHOLD), 0.01,
                              help="Higher = stricter (fewer false accepts, more false rejects).")
        test_mode = st.checkbox("Test mode (do not save attendance)", value=False,
                                help="Use this while tuning the threshold with test images.")
        if load_antispoof() is not None:
            st.checkbox("Anti-spoofing model (real vs phone/photo)", value=True, key="antispoof_on",
                        help="A trained CNN that blocks faces that look like a phone screen or a printed photo. "
                             "Switch it off to test with uploaded photos.")
        else:
            st.caption("Anti-spoofing model not found. Put liveness_detector.onnx in the models folder to enable it.")
    save = not test_mode

    ui.callout("warn", "<b>Which tab to use:</b> <b>Secure check-in</b> asks for a random head turn, so a printed "
                       "photo or a single phone-screen photo should be refused. <b>Quick snapshot, Upload photo and "
                       "Live webcam have no head-turn check</b>; they rely only on the trained anti-spoofing model "
                       "(about 88% accurate on its test set), so use them for testing and demos.<br>"
                       "<b>Limits:</b> a person holding photos of the student taken at the right angles, or a "
                       "recorded video played in time with the challenge, may still pass. Other safeguards "
                       "(sharpness, minimum face size, ambiguity check, one entry per student per day) reduce, "
                       "but do not remove, cheating. Supervise important check-ins.")
    tab_labels = ["📷 Quick snapshot (no liveness)", "📁 Upload photo", "🔴 Live webcam (local only)"]
    if config.LIVENESS_ENABLED:
        secure_tab, tab_snap, tab_upload, tab_live = st.tabs(["🛡️ Secure check-in (head-turn)"] + tab_labels)
        with secure_tab:
            render_secure_checkin(detector, recognizer, threshold, save)
    else:
        tab_snap, tab_upload, tab_live = st.tabs(tab_labels)

    with tab_snap:
        st.caption("Works locally and on the cloud. Click **Allow** when the browser asks for camera access.")
        snap = st.camera_input("Take a photo to mark attendance", key="rec_snap")
        if snap is not None:
            image = sm.decode_image(snap.getvalue())
            if image is None:
                st.error("Could not read the photo.")
            else:
                process_and_show(image, detector, recognizer, threshold, save)

    with tab_upload:
        up = st.file_uploader("Upload a photo (one or more faces)", type=config.IMAGE_EXTENSIONS, key="rec_upload")
        if up is not None:
            image = sm.decode_image(up.getvalue())
            if image is None:
                st.error("That file is not a valid image.")
            else:
                process_and_show(image, detector, recognizer, threshold, save)

    with tab_live:
        st.caption("Uses the webcam of the computer running this app, so it works only when you run the app "
                   "locally. Faces must be recognised in several consecutive frames before attendance is saved.")
        st.session_state.setdefault("live", False)
        b1, b2 = st.columns(2)
        if b1.button("▶️ Start live recognition", key="live_start"):
            st.session_state["live"] = True
        if b2.button("⏹️ Stop", key="live_stop"):
            st.session_state["live"] = False
        if st.session_state["live"]:
            run_live(detector, recognizer, threshold, save)


# ==========================================================================
# Page: Attendance Records
# ==========================================================================
def page_attendance() -> None:
    hero("🗂️ Attendance Records", "Search, filter and export attendance")
    today = am.today_str()

    with st.container(border=True):
        c1, c2 = st.columns([1, 2])
        view = c1.radio("Show", ["Today", "Complete history", "Custom date range"], key="att_view")
        search = c2.text_input("Search by student name or roll number", key="att_search")

    date_from = date_to = None
    if view == "Today":
        date_from = date_to = today
    elif view == "Custom date range":
        default_start = am.now_local().date() - timedelta(days=7)
        picked = st.date_input("Date range", value=(default_start, am.now_local().date()), key="att_dates")
        if isinstance(picked, (tuple, list)) and len(picked) == 2:
            date_from, date_to = picked[0].strftime("%Y-%m-%d"), picked[1].strftime("%Y-%m-%d")
        else:
            st.info("Pick both a start and an end date.")
            return

    df = am.attendance_dataframe(date_from, date_to, search or None)
    k1, k2, _ = st.columns([1, 1, 2])
    with k1:
        ui.kpi_card("Records shown", len(df), "🗂️", "blue")
    with k2:
        ui.kpi_card("Distinct students", df["Roll No"].nunique() if not df.empty else 0, "🧑‍🎓", "violet")
    st.write("")

    if df.empty:
        ui.empty_state("🔎", "No records found", "Try another date range or search text.")
        return
    ui.show_table(df, status_cols=["Status"])
    label = {"Today": f"today_{today}", "Complete history": "history"}.get(view, f"{date_from}_to_{date_to}")
    st.download_button("⬇️ Download CSV report", data=am.dataframe_to_csv_bytes(df),
                       file_name=f"attendance_{label}.csv", mime="text/csv")


# ==========================================================================
# Page: Monthly Report
# ==========================================================================
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]


def page_monthly_report() -> None:
    hero("📅 Monthly Report", "Who attended, who was late, who is absent, and who is near the attendance limit")
    today = am.now_local().date()
    f1, f2, _ = st.columns([1, 1, 2])
    c1, c2 = f1, f2
    month = c1.selectbox("Month", list(range(1, 13)), index=today.month - 1,
                         format_func=lambda m: MONTH_NAMES[m - 1], key="rep_month")
    years = list(range(today.year - 2, today.year + 1))
    year = c2.selectbox("Year", years, index=len(years) - 1, key="rep_year")

    report, class_days = am.monthly_report(int(year), int(month))
    if report.empty:
        ui.empty_state("🧑‍🎓", "No students registered yet", "Register students first to see the report.")
        return

    shortage = int((report["Status"] == "SHORTAGE").sum())
    at_risk = int((report["Status"] == "AT RISK").sum())
    cards = st.columns(4)
    with cards[0]:
        ui.kpi_card("Class days", class_days, "📆", "blue", "this month")
    with cards[1]:
        ui.kpi_card("Students", len(report), "🧑‍🎓", "violet")
    with cards[2]:
        ui.kpi_card("Shortage", shortage, "🚨", "red", f"below {config.SHORTAGE_PERCENT:g}%")
    with cards[3]:
        ui.kpi_card("At risk", at_risk, "⚠️", "amber", "close to the limit")
    st.write("")
    st.caption(
        f"A **class day** is any day on which at least one student was marked present (there is no timetable in "
        f"this system). **Late** (arriving after {config.CLASS_START_TIME or 'n/a'} + {config.LATE_GRACE_MINUTES} min) "
        f"counts as attended. The shortage limit is **{config.SHORTAGE_PERCENT:g}%** - set the limit your own "
        f"university uses in `config.py`.")

    if class_days == 0:
        st.info("No attendance was recorded in this month.")
        return
    if shortage or at_risk:
        warn = report[report["Status"].isin(["SHORTAGE", "AT RISK"])]
        items = "".join(f"<li><b>{ui.esc(r['Name'])}</b> ({ui.esc(r['Roll No'])}) - {r['Attendance %']:g}% - "
                        f"{ui.badge(r['Status'], 'red' if r['Status'] == 'SHORTAGE' else 'amber')}</li>"
                        for _, r in warn.iterrows())
        ui.callout("warn", f"<b>Students needing attention</b><ul>{items}</ul>")
    ui.show_table(report, status_cols=["Status"], percent_col="Attendance %")
    st.download_button("⬇️ Download monthly report (CSV)", data=am.dataframe_to_csv_bytes(report),
                       file_name=f"monthly_report_{int(year)}-{int(month):02d}.csv", mime="text/csv")


# ==========================================================================
# Page: Student Management
# ==========================================================================
def page_students() -> None:
    hero("👥 Student Management", "View, extend, add and delete registered students")
    tab_list, tab_add = st.tabs(["📋 Registered students", "➕ Add new student"])

    with tab_add:
        with st.container(border=True):
            render_registration("mgmt")

    with tab_list:
        show_flash("list")
        students = database.list_students()
        if not students:
            ui.empty_state("🧑‍🎓", "No students registered yet", "Use the 'Add new student' tab.")
            return
        table = pd.DataFrame([{"Roll No": s["roll_no"], "Name": s["name"], "Face images": s["face_count"],
                               "Registered": s["created_at"]} for s in students])
        ui.show_table(table)

        ui.section_title("Student details")
        by_id = {s["id"]: s for s in students}
        chosen = st.selectbox("Select a student", list(by_id.keys()),
                              format_func=lambda i: f"{by_id[i]['roll_no']} - {by_id[i]['name']}", key="mgmt_pick")
        student = database.get_student_by_id(chosen)
        if student is None:
            st.warning("That student no longer exists.")
            return

        history = am.attendance_dataframe(search=student["roll_no"])
        history = history[history["Roll No"] == student["roll_no"]] if not history.empty else history
        d1, d2, d3 = st.columns(3)
        with d1:
            ui.kpi_card("Roll number", student["roll_no"], "🪪", "blue")
        with d2:
            ui.kpi_card("Face images", student["face_count"], "🖼️", "violet")
        with d3:
            ui.kpi_card("Days present", len(history), "✅", "green")
        st.write("")
        st.write(f"**Name:** {student['name']}  ·  **Registered:** {student['created_at']}")

        paths = [config.BASE_DIR / p for p in database.get_student_images(chosen)]
        paths = [p for p in paths if p.exists()]
        if paths:
            cols = st.columns(min(len(paths), 6))
            for i, p in enumerate(paths):
                cols[i % len(cols)].image(str(p), width=110)
        if not history.empty:
            with st.expander("Attendance history of this student"):
                st.dataframe(history, hide_index=True)

        with st.expander("Add more face images (improves accuracy)"):
            models = get_models()
            more = st.file_uploader("Extra face images", type=config.IMAGE_EXTENSIONS,
                                    accept_multiple_files=True, key=f"mgmt_more_{chosen}")
            if models and st.button("Add images", key=f"mgmt_more_btn_{chosen}"):
                try:
                    res = sm.add_images_to_student(chosen, [(f.name, f.getvalue()) for f in (more or [])], *models)
                    note = f"Added {res.accepted} image(s) to {student['name']}."
                    if res.rejected:
                        note += " Skipped: " + "; ".join(f"{n} ({r})" for n, r in res.rejected)
                    flash("list", "success", note)
                    st.rerun()
                except sm.RegistrationError as exc:
                    st.error(str(exc))

        with st.expander("🗑️ Delete this student", expanded=False):
            st.warning("This permanently deletes the student, their face images, face features and ALL "
                       "of their attendance records.")
            confirm = st.checkbox(f"Yes, delete {student['name']} ({student['roll_no']})", key=f"mgmt_del_ok_{chosen}")
            if st.button("Delete student", type="primary", disabled=not confirm, key=f"mgmt_del_{chosen}"):
                sm.delete_student(chosen)
                flash("list", "success", f"Deleted {student['name']} ({student['roll_no']}).")
                st.rerun()


# ==========================================================================
# Page: About
# ==========================================================================
def page_about() -> None:
    hero("ℹ️ About Project", f"{config.UNIVERSITY} · BS Computer Science · Computer Vision")
    st.markdown(f"""
### The problem it addresses
Manual and photo-only attendance is easy to cheat: a friend can answer for an absent student ("proxy attendance"),
and a photo can stand in for a face. Students also often learn about an attendance **shortage** only when it is too
late - for example, NUML Islamabad students asked for relief
after being barred from final exams for short attendance (Express Tribune, January 2025). This system
(1) makes proxy check-ins harder with a **random head-turn liveness check**, and (2) gives a **monthly report**
that flags students who are below, or close to, the attendance limit while there is still time to act.

### What it does
Registered students check in by face and are marked **PRESENT** (or **LATE** after the grace period) - one record per
student per day. Unregistered people are shown as **UNKNOWN - NOT REGISTERED** and counted on the dashboard.
Check-ins that fail the head-turn challenge are counted as **proxy attempts blocked**.

### Pipeline
1. **YuNet** (OpenCV `FaceDetectorYN`) finds faces and 5 landmarks.
2. The face is **aligned** to 112×112 using the landmarks.
3. **SFace** (OpenCV `FaceRecognizerSF`) converts it to a 128-number feature vector.
4. The vector is compared with every stored vector using **cosine similarity**.
5. A match is accepted only if similarity ≥ threshold (**{config.COSINE_THRESHOLD}** by default), the crop is sharp
   enough, and the best student clearly beats the runner-up (margin {config.AMBIGUITY_MARGIN}).
6. The attendance row is saved in **SQLite**; a `UNIQUE(student_id, date)` rule blocks duplicates.

### Technology
Python · Streamlit · OpenCV (YuNet + SFace) · NumPy · Pandas · SQLite

### Accuracy and limitations
- A threshold trades **false accepts** (a stranger accepted) against **false rejects** (a student missed). No
  threshold removes both; tune it on your own camera and students (see README).
- **Liveness is a head-turn challenge, not a guarantee.** It should stop a single printed photo or a single
  phone-screen photo. It does not stop photos taken at the right angles, or a recorded video played in time
  with the challenge. Quick snapshot, Upload and Live webcam have no liveness check at all.
- The head-turn thresholds are starting values and must be calibrated on your camera (see README).
- Accuracy drops with poor light, extreme angles, masks and low-resolution cameras.

### Privacy
Face images and features are biometric data. Register only people who gave consent, protect the admin
password, and delete students (which removes their images) when they leave.
""")


# ==========================================================================
# Main
# ==========================================================================
def main() -> None:
    init_app()
    ui.inject_css()
    require_login()

    with st.sidebar:
        st.markdown(f"<div class='brand'><div class='logo'>🎓</div><div><div class='t1'>"
                    f"{ui.esc(config.APP_TITLE)}</div><div class='t2'>{ui.esc(config.UNIVERSITY)}</div></div></div>"
                    "<div class='nav-caption'>Menu</div>", unsafe_allow_html=True)
        page = st.radio("Navigation", PAGES, label_visibility="collapsed", key="nav",
                        format_func=lambda p: f"{NAV_ICONS[p]}   {p}")
        st.divider()
        if config.get_admin_password() and st.button("Sign out"):
            st.session_state["authed"] = False
            st.rerun()
        st.markdown("<div class='side-foot'>Computer Vision project<br>YuNet + SFace · SQLite</div>",
                    unsafe_allow_html=True)

    {
        "Dashboard": page_dashboard,
        "Student Registration": page_registration,
        "Face Recognition": page_recognition,
        "Attendance Records": page_attendance,
        "Monthly Report": page_monthly_report,
        "Student Management": page_students,
        "About Project": page_about,
    }[page]()


main()
