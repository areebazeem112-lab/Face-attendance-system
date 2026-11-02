# 🎓 AI-Based Face Recognition Attendance System

Computer Vision project · Superior University Lahore, Gold Campus

Registered students are recognised from their face and marked **PRESENT** automatically.
Built with **Python · Streamlit · OpenCV (YuNet detection + SFace recognition) · NumPy · Pandas · SQLite**.

---

## 1. Architecture

```
                        ┌──────────────────────────┐
   Browser / webcam ──► │  app.py  (Streamlit UI)  │
                        └────────────┬─────────────┘
                                     │ calls
        ┌───────────────┬────────────┼──────────────────┬───────────────┐
        ▼               ▼            ▼                  ▼               ▼
 student_manager  attendance_manager  face_detection  face_recognition  database
 (register/delete) (recognise + mark)  (YuNet)        (SFace + cosine)  (SQLite)
        │               │                 ▲                 ▲              ▲
        └───────────────┴─────────────────┴─────────────────┴──────────────┘
                              all read settings from config.py
```

**How the modules communicate**

| Module | Responsibility | Talks to |
|---|---|---|
| `config.py` | All paths, thresholds, limits (no secrets) | read by everything |
| `modules/database.py` | The only place with SQL; one connection per call | SQLite file |
| `modules/face_detection.py` | YuNet → face boxes + 5 landmarks; drawing helper | OpenCV |
| `modules/face_recognition.py` | Align + SFace feature; `Gallery.identify()` cosine matching | `database` (gallery load) |
| `modules/student_manager.py` | Validate, extract embeddings, save images, delete | detection, recognition, database |
| `modules/attendance_manager.py` | Recognise faces in an image, mark attendance, reports/CSV | detection, recognition, database |
| `app.py` | Six Streamlit pages; no business logic | all modules above |
| `download_models.py` | Verified download of the ONNX models | internet (GitHub) |

**Recognition flow:** image → YuNet (face + landmarks) → align to 112×112 → SFace 128-D vector → L2-normalise →
dot product with every stored vector (= cosine similarity) → accept only if above the threshold **and** sharp
enough **and** clearly better than the runner-up student → insert one attendance row (blocked if one exists today).

## 2. Folder structure

```
face_attendance_system/
├── app.py                    Streamlit application (all pages)
├── config.py                 Settings (threshold, limits, paths)
├── download_models.py        Downloads + verifies the models
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   ├── config.toml           Theme and upload limit
│   └── secrets.toml.example  Template for the admin password
├── models/                   face_detection_yunet_2026may.onnx (+ 2023mar fallback),
│                             face_recognition_sface_2021dec.onnx
├── modules/
│   ├── face_detection.py
│   ├── face_recognition.py
│   ├── student_manager.py
│   ├── attendance_manager.py
│   └── database.py
├── data/
│   ├── students/             One folder of face photos per student
│   └── attendance.db         Created automatically on first run
└── assets/
```

## 3. Database design (SQLite)

| Table | Columns | Rules |
|---|---|---|
| `students` | `id`, `roll_no`, `name`, `created_at` | `roll_no` **UNIQUE** (duplicate roll numbers impossible) |
| `face_embeddings` | `id`, `student_id`, `embedding` (128 float32 BLOB), `image_path`, `created_at` | FK → students, `ON DELETE CASCADE` |
| `attendance` | `id`, `student_id`, `roll_no`, `name`, `date`, `time`, `status`, `score` | FK → students (cascade), **`UNIQUE(student_id, date)`** |
| `unknown_log` | `id`, `detected_at`, `best_score`, `reason` | one row per unrecognised-face event |

One student has many embeddings (several photos). One student has at most one attendance row per day, enforced by the
database itself, so even two browsers marking at the same moment cannot create a duplicate.
Attendance stores name and roll number as a snapshot so reports stay readable.

## 4. Installation and local run

Requires Python 3.10+.

```bash
cd face_attendance_system
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python download_models.py          # downloads and verifies the models (also runs automatically on first start)
streamlit run app.py
```

Open http://localhost:8501. Optional admin login: copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and set `ADMIN_PASSWORD`.

### Model download
`download_models.py` fetches from the OpenCV Zoo repository and checks every file's size and SHA-256:

- `face_detection_yunet_2026may.onnx` (YuNet, OpenCV 5.x, dynamic input shape)
- `face_detection_yunet_2023mar.onnx` (YuNet, works on OpenCV 4.x - **automatic fallback**)
- `face_recognition_sface_2021dec.onnx` (SFace)

If the download is blocked, open the URLs listed in `download_models.py` in a browser and save the files into
`models/`. Do **not** use "Save page as" on a GitHub page (that saves HTML); use the raw/download link.
A file of only a few hundred bytes is a Git LFS pointer or error page, and the app will tell you so.

## 5. Using the app

1. **Student Registration** - name, unique roll number, then upload or capture 3-10 photos (front, slight turns,
   different light). Photos with no face, several faces, or blur are rejected with a reason. A face that already
   belongs to another student is refused, so one person cannot be registered twice.
2. **Face Recognition** - three modes: *Camera snapshot* (works everywhere), *Upload photo*, and *Live webcam*
   (local only). Result shows name + roll number, or **UNKNOWN - NOT REGISTERED**, with a bounding box.
3. **Attendance Records** - Today / complete history / custom date range, search by name or roll number, CSV download.
4. **Student Management** - list, details, extra photos, add, delete (removes photos, features and attendance).

### Camera permissions
Browsers allow camera access only on **https** pages or `localhost`. Click **Allow** when asked. If you clicked
Block: click the camera/lock icon in the address bar → allow camera → reload. Another app (Zoom, Teams) may be
holding the camera. Streamlit's camera widget uses the *browser's* camera, so it works on cloud deployments;
OpenCV's `VideoCapture(0)` (Live webcam tab) reads a camera on the *server* machine, so it works only locally.

## 6. Deployment (Streamlit Community Cloud)

1. Push the project to a **private** GitHub repository (`.gitignore` already excludes the database, student
   photos, secrets and model files).
2. On https://share.streamlit.io choose **Create app**, select the repo, branch and `app.py`.
3. In **Advanced settings → Secrets** paste `ADMIN_PASSWORD = "..."` (never put it in the code).
4. Deploy. On first start the app downloads the models automatically (about 40 MB).
5. Open the app over https and allow the camera.

**Important limits of free cloud hosting**
- The cloud filesystem is **not permanent**. The SQLite database and student photos can be wiped when the app
  restarts, is redeployed or goes to sleep. For a lasting record use the app locally, download CSV reports
  regularly, or move storage to an external database.
- Face photos are biometric data. Keep the repository private, set an admin password, register only people who
  consent.
- Use `opencv-python-headless` (already in `requirements.txt`); regular `opencv-python` fails on the server.

## 7. Recognition accuracy

### How the threshold works
SFace turns each face into 128 numbers. **Cosine similarity** measures how closely two vectors point the same way:
1.0 identical direction, 0 unrelated. The app accepts a match when the best similarity is **≥ `COSINE_THRESHOLD`**
(default **0.363**, the value suggested by the SFace authors; change it in `config.py` or with the slider on the
Face Recognition page).

Two extra rules protect against wrong matches: the best student must beat the second-best student by
`AMBIGUITY_MARGIN` (0.05) or the result is *Ambiguous* and nothing is saved, and a face crop below
`MIN_SHARPNESS` is rejected as *Low quality*.

### Tuning it with your own images
1. Register a few students normally.
2. Tick **Test mode** (nothing is saved) on the Face Recognition page.
3. **Genuine tests:** take 10-20 new photos of each registered student (different days, light, angles). Note how
   often the correct name appears and the *Best similarity* values in "Match details".
4. **Impostor tests:** photograph 10-20 people who are *not* registered. Note the highest *Best similarity* any of
   them reaches.
5. Choose a threshold above the highest impostor score but below most genuine scores. If the two ranges
   overlap, no threshold is perfect: prefer a higher threshold (stricter) for attendance, and register more
   photos for students who are missed.
6. Set the final value in `config.py` (`COSINE_THRESHOLD`) and re-test on the real classroom camera.

### Why mistakes happen
- **False acceptance** (stranger or look-alike accepted): threshold too low, similar faces, too few stored
  photos, very low-quality images.
- **False rejection** (student not recognised): threshold too high, poor light, strong head angle, glasses/mask/new
  beard compared with the registration photos, blurry or tiny faces.
- A threshold only sets the balance between these two errors. It does **not** guarantee perfect recognition.

### Printed-photo / replay attacks - limitation
**This project does not implement true liveness detection**, so a printed photo or a phone/tablet screen showing a
student's face can still be accepted. Safeguards that are implemented reduce casual cheating only: minimum face size,
sharpness check, ambiguity check, 4-frame confirmation in live mode, and one record per student per day. If
attendance matters (exams, payroll), have a person supervise the camera or add a dedicated liveness model.

## 8. Testing checklist

Tick each item on the machine you will present with.

- [ ] **Start-up:** `streamlit run app.py` opens; first run creates `data/attendance.db`; no red errors.
- [ ] **New student registration:** register one student with 3+ photos → success message; student appears in
      Student Management.
- [ ] **Multiple face images:** the student detail view shows all saved photos; face-image count matches.
- [ ] **Bad input handling:** a photo with no face, with two people, a blurry photo, and a non-image file are each
      rejected with a clear reason; fewer than 3 usable photos is refused.
- [ ] **Duplicate roll number:** registering the same roll number again is refused.
- [ ] **Same face, new roll number:** registering an already-registered face under another roll is refused.
- [ ] **Recognition of registered students:** snapshot/upload of a registered student shows the correct name,
      roll number and a green box.
- [ ] **Unknown people:** someone not registered shows **UNKNOWN - NOT REGISTERED** (red) and the dashboard
      "Unknown faces" counter increases; no attendance is saved.
- [ ] **Attendance recording:** recognised student appears in *Today* with name, roll no, date, time, PRESENT.
- [ ] **Duplicate attendance prevention:** recognise the same student again → "already marked present", still one row.
- [ ] **Test mode:** with *Test mode* ticked, recognition works but no row is added.
- [ ] **Attendance filtering:** search by name, by roll number, Today, Complete history, custom date range.
- [ ] **CSV export:** download opens in Excel with the same rows and columns.
- [ ] **Live webcam (local):** Start → face recognised after a few frames → toast; Stop works.
- [ ] **Delete student:** removes the student, their photos folder, and their attendance rows.
- [ ] **Restart persistence:** stop the app (Ctrl+C), start again → students and attendance are still there.
- [ ] **Admin password (if set):** wrong password rejected, correct one opens the app, Sign out works.
- [ ] **Cloud deployment:** the deployed https app loads, models download, the browser camera permission prompt
      appears, snapshot recognition works. Remember cloud storage may be reset (see section 6).

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| "is only 131 bytes - not a real ONNX model" | A Git LFS pointer was saved. Delete it, run `python download_models.py`. |
| Detector fails to load on its first candidate | Normal on OpenCV 4.x; the 2023mar fallback is used automatically. |
| `libGL.so.1` error on a server | Use `opencv-python-headless`, not `opencv-python`. |
| Camera widget shows nothing | Use https or localhost, allow camera permission, close other apps using the camera. |
| Live webcam "could not open" | Live mode needs a camera on the server machine; use *Camera snapshot* online. |
| Student keeps showing UNKNOWN | Add more photos in different light; check the similarity in "Match details"; lower threshold slightly. |
| Wrong person accepted | Raise the threshold; register more photos of look-alike students. |
