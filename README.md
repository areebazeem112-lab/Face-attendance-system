# 🎓 AI-Based Face Recognition Attendance System

Computer Vision project · Superior University Lahore, Gold Campus

Registered students check in by face and are marked **PRESENT** (or **LATE**) automatically.
Built with **Python · Streamlit · OpenCV (YuNet detection + SFace recognition) · NumPy · Pandas · SQLite**.

## The problem this project addresses

Attendance is only useful if it is honest and if students learn about a problem early.

1. **Proxy attendance.** Roll calls and photo-only systems are easy to cheat: a friend answers for an absent
   student, or a photo is held up to the camera. This project adds a **random head-turn liveness check** (look
   straight, then turn the head both ways in random order). A flat photo cannot do this, and a printed photo
   rotated like a card keeps the same nose-to-eye proportions, so it should not pass. Failed check-ins are counted
   on the dashboard as **proxy attempts blocked**.
2. **Late discovery of short attendance.** Students are barred from exams when attendance falls short, often
   discovered only at the end. For example, [NUML Islamabad students asked for relief](https://tribune.com.pk/story/2523177/entertainment)
   after being barred from final exams (Express Tribune, 20 January 2025). The **Monthly Report** shows every
   student's attendance %, late and absent days, and flags **SHORTAGE** and **AT RISK** students while there is
   still time to act.

**Evidence to collect for your report (do not invent numbers):** a short survey of classmates (e.g. "Have you seen
proxy attendance in class?", "How many minutes does roll call take?"), a stopwatch timing of one roll call, and
your own attack test results from section 7.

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
| `modules/attendance_manager.py` | Recognise faces, mark PRESENT/LATE, monthly report, CSV | detection, recognition, database |
| `modules/liveness.py` | Head-turn challenge: yaw from landmarks, random order, same-person check (no camera/model code) | config |
| `app.py` | Seven Streamlit pages; no business logic | all modules above |
| `modules/ui.py` | Look and feel: CSS, page header, KPI cards, badges, result cards, styled tables | streamlit, pandas |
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
│   ├── liveness.py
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
2. **Face Recognition** - four tabs. **🛡️ Secure check-in (head-turn)** is the mode for real attendance: take 3
   photos (look straight, then turn your head the two requested ways, order random). *Quick snapshot*, *Upload
   photo* and *Live webcam* (local only) have **no liveness check** - use them for testing and demos. Result shows
   name + roll number, or **UNKNOWN - NOT REGISTERED**, with a bounding box. Arriving after the class start time
   plus the grace period is saved as **LATE** (set `CLASS_START_TIME` and `LATE_GRACE_MINUTES` in `config.py`).
3. **Attendance Records** - Today / complete history / custom date range, search by name or roll number, CSV download.
4. **Monthly Report** - per student: class days, present, late, absent, attendance %, and status
   (**OK / AT RISK / SHORTAGE**), sorted worst first, with CSV download. A *class day* is any day on which at least
   one student was marked (there is no timetable). Set `SHORTAGE_PERCENT` in `config.py` to **your university's
   own rule** (75% is common but check yours).
5. **Student Management** - list, details, extra photos, add, delete (removes photos, features and attendance).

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

### Liveness (head-turn check): what it does and does NOT do
The Secure check-in measures head turn from YuNet's 5 landmarks:
`yaw = (nose_x − midpoint_of_eyes_x) / eye_distance`. It is about 0 for a straight face and grows as the head
turns, because the nose is in front of the face plane. Three photos are requested (straight, then left and right in
random order). Each must show its pose, and the turned photos must still match the straight one
(`LIVENESS_SAME_PERSON_MIN`). After `LIVENESS_MAX_POSE_FAILURES` rejected photos the attempt is blocked and counted.

*Why it should stop a flat photo:* tilting or rotating a flat picture scales the nose offset and the eye distance
by the same factor, so the ratio barely changes. This is the reasoning, **not a measured result: test it (below)**.

**It does NOT stop:** a person holding photos of the student taken at the required angles, a recorded video played
in time with the challenge, or a 3D mask. The random order only makes this harder, not impossible. It also does
not stop a student from lending their face in person. For high-stakes use, supervise the camera.
The other safeguards (minimum face size, sharpness, ambiguity check, one record per student per day) reduce casual
cheating only.

### Calibrating the head-turn check (do this once on your own camera)
The thresholds in `config.py` are starting values (`YAW_CENTER_MAX = 0.15`, `YAW_TURN_THRESHOLD = 0.25`).
1. Open **Face Recognition → Secure check-in**, tick nothing, and do a genuine check-in with **Test mode** on.
2. When a pose is rejected the app shows the measured head turn, e.g. `+0.18`. If you turn clearly but the value stays
   below 0.25, lower `YAW_TURN_THRESHOLD` a little. If a "straight" photo is rejected, raise `YAW_CENTER_MAX`.
3. If "turn LEFT" is accepted when you turn RIGHT, your camera saves a mirrored picture: tick **Left/right feels
   reversed** (or set `CAMERA_IS_MIRRORED = True`).
4. Do 10 genuine check-ins; they should nearly all pass. Then run the attack tests below.

### Evaluation: measure the attacks (this is your project's result)
Run each test about 10 times, in **Quick snapshot** (no liveness) and in **Secure check-in**, with Test mode off on a
fresh registered student. Record counts, and report them exactly as measured, including failures.

| Attack | Quick snapshot: accepted / 10 | Secure check-in: accepted / 10 |
|---|---|---|
| Genuine student (baseline, should pass) | | |
| Printed photo of the student | | |
| Photo of the student on a phone screen | | |
| Several photos of the student at different angles | | |
| Recorded video of the student turning their head | | |
| Unregistered person (should be UNKNOWN) | | |

Also record: genuine-student pass rate in different light, and the dashboard's *Proxy attempts blocked* count.
Expect the last two attack rows to be the weak points; say so in your report.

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
- [ ] **Secure check-in (genuine):** start, follow the 3 instructions → "Liveness check passed", name shown, attendance saved.
- [ ] **Secure check-in (photo attack):** hold a printed photo/phone photo for every step → pose rejected, blocked after
      the allowed attempts, no attendance saved, dashboard *Proxy attempts blocked* increases.
- [ ] **Secure check-in (stranger):** an unregistered person who turns their head → UNKNOWN - NOT REGISTERED.
- [ ] **LATE status:** temporarily set `CLASS_START_TIME` to a time in the past with `LATE_GRACE_MINUTES = 0` →
      check-in is saved as LATE (restore the real time afterwards).
- [ ] **Monthly Report:** shows class days, present/late/absent, attendance %, SHORTAGE / AT RISK flags, and CSV downloads.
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

## Anti-spoofing model (trained by the student)

Besides the head-turn challenge, the app can use a small CNN that looks at the face crop and says
**real** or **spoof** (phone screen / printed photo).

| Item | Value |
|---|---|
| Model | MobileNetV3-small, fine-tuned from ImageNet weights, exported to ONNX (`models/liveness_detector.onnx`, about 6 MB) |
| Runs with | plain OpenCV (`cv2.dnn`), no extra library |
| Data | LCC-FASD (Kaggle `faber24/lcc-fasd`), license "Unknown", academic use only; images are not in this repo |
| Split | dataset's own train / development / evaluation folders; balanced to 1223 / 405 / 314 images per class |
| Training | 8 epochs on a free Colab T4 GPU; code in `training/train_antispoof_colab.py` |
| Test accuracy | **88%** (precision 0.88, recall 0.88) |
| Real called spoof | 57 of 314 (18%) |
| Spoof accepted as real | 21 of 314 (6.7%) |

Flow: `Camera -> YuNet (find face) -> anti-spoof model -> if real: SFace (match student) -> mark attendance`.
A face called spoof is never matched or marked; it shows `SPOOF DETECTED` and is counted under
"Proxy blocked" on the dashboard.

**Honest limits.** These numbers are for the dataset, not for this project's camera. The training set has many
near-identical frames of the same person (train accuracy 99.5% vs validation 90.7%, i.e. overfitting). About 1 real
face in 5 may be wrongly refused, and about 1 spoof in 15 may pass, so the model is an extra layer next to the
head-turn challenge, not a replacement. Measure it on your own camera and put the result below.

Settings are in `config.py` (`ANTISPOOF_ENABLED`, `ANTISPOOF_SPOOF_THRESHOLD`). A sidebar switch on the Face
Recognition page turns the model off for testing with uploaded photos.

| Own-camera test | Tries | Result |
|---|---|---|
| Real student accepted | [__] | [__] |
| Phone-screen photo blocked | [__] | [__] |
| Printed photo blocked | [__] | [__] |
