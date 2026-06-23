# CV Project

Small computer vision project with four modes:

- `motion`: frame differencing for motion detection
- `object`: Haar cascade detection using `haarcascade_fullbody.xml`
- `yolo`: YOLO detection using a pinned local model path
- `face`: Haar-based face detection with OpenCV LBPH recognition and whitelist/blacklist support

## Project Layout

```text
CV/
├── cv_project/
│   ├── __init__.py
│   ├── cv_utils.py
│   ├── dashboard.py
│   ├── detectors.py
│   ├── face_recognition_utils.py
│   └── templates/
│       └── dashboard.html
├── face_data/
│   ├── blacklist/
│   ├── whitelist/
│   ├── face_labels.json
│   └── face_lbph_model.yml
├── scripts/
│   ├── run_dashboard.py
│   ├── run_face.py
│   ├── run_motion.py
│   ├── run_object.py
│   └── run_yolo.py
├── tests/
│   └── test_main.py
├── main.py
├── requirements.txt
├── yolov8n.pt
├── haarcascade_fullbody.xml
└── haarcascade_frontalface_default.xml
```

## Setup

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Activate it on Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Note: face recognition uses OpenCV LBPH, which requires `opencv-contrib-python`. The `requirements.txt` file already pins that package for you.

## PostgreSQL Logging

Event logging now writes to PostgreSQL instead of `logs/events.csv`.

Create a database first, for example:

```sql
CREATE DATABASE cv_project;
```

Set connection details before running the app.

Windows PowerShell:

```powershell
$env:CV_POSTGRES_HOST = "localhost"
$env:CV_POSTGRES_PORT = "5432"
$env:CV_POSTGRES_DB = "cv_project"
$env:CV_POSTGRES_USER = "postgres"
$env:CV_POSTGRES_PASSWORD = "postgres"
$env:CV_POSTGRES_TABLE = "cv_events"
```

Or use a DSN instead:

```powershell
$env:CV_POSTGRES_DSN = "postgresql://postgres:postgres@localhost:5432/cv_project"
```

On first event write, the app automatically creates the event table if it does not already exist.

The event table now stores a dedicated `label` column so dashboard queries can be filtered by object type, for example `person`.

## Email Alerts

After-hours email alerts can be enabled for specific detection labels, such as `person`.

PowerShell example:

```powershell
$env:CV_ALERT_LABEL = "person"
$env:CV_ALERT_START_HOUR = "8"
$env:CV_ALERT_END_HOUR = "18"
$env:CV_ALERT_EMAIL_TO = "security@example.com"
$env:CV_ALERT_EMAIL_FROM = "cv-alerts@example.com"
$env:CV_ALERT_SMTP_HOST = "smtp.example.com"
$env:CV_ALERT_SMTP_PORT = "587"
$env:CV_ALERT_SMTP_USERNAME = "smtp-user"
$env:CV_ALERT_SMTP_PASSWORD = "smtp-password"
$env:CV_ALERT_USE_TLS = "true"
```

With those settings, detections logged with label `person` outside the configured hours send an email notification.

## Dashboard

A simple Flask dashboard is included for:

- live camera feed with bounding boxes
- mode switching between `motion`, `object`, `yolo`, and `face`
- recent detection logs loaded from PostgreSQL

Start the dashboard with:

```bash
python scripts/run_dashboard.py
```

Then open:

```text
http://127.0.0.1:8501/
```

Notes:

- The video panel streams directly from your default camera.
- The logs panel refreshes automatically every few seconds.
- You can filter logs by label, for example `person`, directly in the dashboard.
- The dashboard reuses the same PostgreSQL event table as the CLI detectors.
- `face` mode still requires a trained LBPH model or training images under `face_data/`.

## Running

Run the unified CLI:

```bash
python main.py --mode motion
python main.py --mode object
python main.py --mode yolo
python main.py --mode face
```

Example threshold overrides:

```bash
python main.py --mode motion --motion-min-area 900 --motion-threshold 25
python main.py --mode object --object-min-neighbors 6 --object-scale-factor 1.2
python main.py --mode yolo --confidence-threshold 0.7 --allowed-classes 0 2 3
python main.py --mode face --face-unknown-threshold 60 --face-log-interval 45
```

## Face Recognition

Face recognition uses:

- Haar cascade detection with `haarcascade_frontalface_default.xml`
- OpenCV LBPH recognition for known identities
- A folder-based whitelist/blacklist

Create the dataset like this:

```text
face_data/
├── whitelist/
│   ├── Alice/
│   │   ├── alice_1.jpg
│   │   └── alice_2.jpg
│   └── Bob/
│       └── bob_1.jpg
└── blacklist/
    └── UnknownVisitor/
        ├── visitor_1.jpg
        └── visitor_2.jpg
```

Behavior:

- Faces recognized from `whitelist/` are labeled as approved known individuals
- Faces recognized from `blacklist/` are labeled as blocked individuals
- Faces above the unknown-confidence threshold are labeled `Unknown`

Train the face model only:

```bash
python main.py --mode face --face-train
```

Train from a custom dataset path:

```bash
python main.py --mode face --face-train --face-dataset-dir D:/datasets/company_faces
```

Run live face recognition with automatic training when the saved model is missing:

```bash
python main.py --mode face --face-auto-train
```

Useful face options:

```bash
python main.py --mode face --face-auto-train --face-unknown-threshold 58
python main.py --mode face --face-scale-factor 1.05 --face-min-neighbors 6
python main.py --mode face --face-model-path D:/models/face_lbph_model.yml --face-labels-path D:/models/face_labels.json
```

Runner scripts are also available:

```bash
python scripts/run_dashboard.py
python scripts/run_face.py
python scripts/run_motion.py
python scripts/run_object.py
python scripts/run_yolo.py
```

## YOLO Model Path

By default, YOLO mode uses the project-local model path:

```text
./yolov8n.pt
```

The code pins this through `cv_project.cv_utils.DEFAULT_YOLO_MODEL_PATH`, which resolves to the repository root. If your model lives elsewhere, pass an override:

```bash
python main.py --mode yolo --model-path D:/models/yolov8n.pt
```

## Output

- Snapshots are written to `snapshots/`
- Event logs are inserted into PostgreSQL table `cv_events` by default
- Face recognition training data lives under `face_data/whitelist/` and `face_data/blacklist/`
- Press `q` in the OpenCV window to stop a running mode gracefully

## Tests

Run the minimal test suite with:

```bash
python -m unittest discover -s tests
```
