"""
app.py - Streamlit front end for the AI Face Recognition Attendance System.

Run locally:   streamlit run app.py

Pages: Dashboard, Student Registration, Face Recognition, Attendance Records,
Student Management, About Project. All business logic lives in modules/.
"""

import hmac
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
from modules import student_manager as sm
from modules.face_detection import FaceDetector, ModelError
from modules.face_recognition import (AMBIGUOUS, LOW_QUALITY, MATCH, UNKNOWN,
                                      FaceRecognizer, Gallery)

st.set_page_config(page_title=config.APP_TITLE, page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")

PAGES = ["Dashboard", "Student Registration", "Face Recognition",
         "Attendance Records", "Student Management", "About Project"]

CSS = """
<style>
.hero {background: linear-gradient(120deg, #0b3d91 0%, #1565c0 60%, #1e88e5 100%);
       padding: 1.3rem 1.6rem; border-radius: 14px; color: #fff; margin-bottom: 1.2rem;}
.hero h1 {color: #fff; font-size: 1.7rem; margin: 0; padding: 0;}
.hero p {color: #dbe9ff; margin: .25rem 0 0 0; font-size: .95rem;}
div[data-testid="stMetric"] {background: #f4f7fc; border: 1px solid #dfe7f5;
       border-left: 5px solid #1565c0; padding: .8rem 1rem; border-radius: 10px;}
div[data-testid="stMetric"] label {color: #3c4a63;}
.note {background:#fff8e1; border-left:5px solid #f9a825; padding:.7rem 1rem;
       border-radius:8px; color:#5d4400; font-size:.92rem;}
</style>
"""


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
    st.markdown(f"<div class='hero'><h1>🎓 {config.APP_TITLE}</h1><p>{config.UNIVERSITY}</p></div>",
                unsafe_allow_html=True)
    with st.form("login_form"):
        entered = st.text_input("Admin password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if hmac.compare_digest(entered.encode("utf-8"), password.encode("utf-8")):
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()


# ==========================================================================
# Small helpers
# ==========================================================================
def hero(title: str, subtitle: str) -> None:
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p></div>", unsafe_allow_html=True)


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
        st.warning(f"No usable face detected (faces smaller than {config.MIN_FACE_SIZE_PX}px are ignored). "
                   "Move closer, face the camera and improve the lighting.")
        return
    for i, o in enumerate(outcomes, start=1):
        m = o.match
        prefix = f"Face {i}: " if len(outcomes) > 1 else ""
        if m.status == MATCH:
            if not saved:
                st.success(f"{prefix}✅ {m.name} ({m.roll_no}) recognised - similarity {m.score:.2f} "
                           "(test mode, attendance NOT saved)")
            elif o.event == am.MARKED:
                st.success(f"{prefix}✅ {m.name} ({m.roll_no}) marked PRESENT at {o.marked_time} "
                           f"- similarity {m.score:.2f}")
            else:
                st.info(f"{prefix}ℹ️ {m.name} ({m.roll_no}) was already marked present today "
                        f"at {o.marked_time}. No duplicate entry created.")
        elif m.status == UNKNOWN:
            st.error(f"{prefix}❌ UNKNOWN / NOT REGISTERED (best similarity {m.score:.2f})")
        elif m.status == AMBIGUOUS:
            st.warning(f"{prefix}⚠️ Ambiguous match - {m.reason}")
        elif m.status == LOW_QUALITY:
            st.warning(f"{prefix}⚠️ {m.reason}")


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

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registered students", total_students)
    c2.metric("Total attendance records", database.count_attendance())
    c3.metric("Present today", f"{present_today} / {total_students}" if total_students else present_today)
    c4.metric("Unknown faces detected", database.count_unknown())

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Attendance - last 14 days")
        rows = database.attendance_counts_by_day(14)
        if rows:
            chart = pd.DataFrame([dict(r) for r in rows]).sort_values("date").set_index("date")
            st.bar_chart(chart["present"])
        else:
            st.info("No attendance has been recorded yet.")
    with right:
        st.subheader(f"Present today ({today})")
        df = am.attendance_dataframe(today, today)
        if df.empty:
            st.info("Nobody has been marked present today.")
        else:
            st.dataframe(df[["Roll No", "Name", "Time"]], hide_index=True)

    if total_students == 0:
        st.markdown("<div class='note'>Start by opening <b>Student Registration</b> and registering "
                    "at least one student.</div>", unsafe_allow_html=True)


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
                                    mark=save, log_unknown=save)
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

            outcomes = am.recognise_faces(frame, detector, recognizer, gallery, threshold)
            seen = set()
            now = time.time()
            for o in outcomes:
                m = o.match
                if m.status == MATCH:
                    seen.add(m.student_id)
                    streaks[m.student_id] = streaks.get(m.student_id, 0) + 1
                    if save and streaks[m.student_id] >= config.LIVE_CONFIRM_FRAMES and m.student_id not in marked:
                        o.event, o.marked_time = am.mark_attendance(m)
                        marked.add(m.student_id)
                        if o.event == am.MARKED:
                            st.toast(f"✅ {m.name} ({m.roll_no}) marked PRESENT at {o.marked_time}")
                        else:
                            st.toast(f"ℹ️ {m.name} was already marked today")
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
    save = not test_mode

    st.markdown(
        "<div class='note'><b>Limitation:</b> this system has <b>no true liveness detection</b>. A good "
        "printed photo or a phone/tablet screen showing a student's face may still be accepted. Safeguards "
        "that ARE active: sharpness check, minimum face size, ambiguity check, "
        f"{config.LIVE_CONFIRM_FRAMES}-frame confirmation in live mode, and one entry per student per day. "
        "For real exams or payroll, supervise the camera.</div>", unsafe_allow_html=True)
    st.write("")

    tab_snap, tab_upload, tab_live = st.tabs(["📷 Camera snapshot", "📁 Upload photo", "🔴 Live webcam (local only)"])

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
    m1, m2 = st.columns(2)
    m1.metric("Records shown", len(df))
    m2.metric("Distinct students", df["Roll No"].nunique() if not df.empty else 0)

    if df.empty:
        st.info("No attendance records match these filters.")
        return
    st.dataframe(df, hide_index=True)
    label = {"Today": f"today_{today}", "Complete history": "history"}.get(view, f"{date_from}_to_{date_to}")
    st.download_button("⬇️ Download CSV report", data=am.dataframe_to_csv_bytes(df),
                       file_name=f"attendance_{label}.csv", mime="text/csv")


# ==========================================================================
# Page: Student Management
# ==========================================================================
def page_students() -> None:
    hero("👥 Student Management", "View, extend, add and delete registered students")
    tab_list, tab_add = st.tabs(["📋 Registered students", "➕ Add new student"])

    with tab_add:
        render_registration("mgmt")

    with tab_list:
        show_flash("list")
        students = database.list_students()
        if not students:
            st.info("No students registered yet. Use the **Add new student** tab.")
            return
        table = pd.DataFrame([{"Roll No": s["roll_no"], "Name": s["name"], "Face images": s["face_count"],
                               "Registered": s["created_at"]} for s in students])
        st.dataframe(table, hide_index=True)

        st.subheader("Student details")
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
        d1.metric("Roll number", student["roll_no"])
        d2.metric("Face images", student["face_count"])
        d3.metric("Days present", len(history))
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
### What it does
Registered students are recognised from their face and marked **PRESENT** automatically - one record per student per day.
Unregistered people are shown as **UNKNOWN - NOT REGISTERED** and counted on the dashboard.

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
- **No liveness detection.** A printed photo or a screen replay can fool face recognition. Partial safeguards are
  listed on the Face Recognition page; they reduce, but do not eliminate, this risk.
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
    st.markdown(CSS, unsafe_allow_html=True)
    require_login()

    st.sidebar.markdown(f"### 🎓 {config.APP_TITLE}")
    st.sidebar.caption(config.UNIVERSITY)
    page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed", key="nav")
    if config.get_admin_password() and st.sidebar.button("Sign out"):
        st.session_state["authed"] = False
        st.rerun()
    st.sidebar.divider()

    {
        "Dashboard": page_dashboard,
        "Student Registration": page_registration,
        "Face Recognition": page_recognition,
        "Attendance Records": page_attendance,
        "Student Management": page_students,
        "About Project": page_about,
    }[page]()


main()
