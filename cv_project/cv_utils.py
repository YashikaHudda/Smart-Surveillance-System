from __future__ import annotations

import os
import re
import smtplib
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
SNAPSHOTS_DIR = PROJECT_ROOT / "snapshots"
DEFAULT_YOLO_MODEL_PATH = PROJECT_ROOT / "yolov8n.pt"
FACE_DATA_DIR = PROJECT_ROOT / "face_data"
DEFAULT_FACE_DATASET_DIR = FACE_DATA_DIR
DEFAULT_FACE_MODEL_PATH = FACE_DATA_DIR / "face_lbph_model.yml"
DEFAULT_FACE_LABELS_PATH = FACE_DATA_DIR / "face_labels.json"
DEFAULT_FACE_CASCADE_PATH = PROJECT_ROOT / "haarcascade_frontalface_default.xml"
DEFAULT_POSTGRES_HOST = os.getenv("CV_POSTGRES_HOST", "localhost")
DEFAULT_POSTGRES_PORT = int(os.getenv("CV_POSTGRES_PORT", "5432"))
DEFAULT_POSTGRES_DB = os.getenv("CV_POSTGRES_DB", "cv_project")
DEFAULT_POSTGRES_USER = os.getenv("CV_POSTGRES_USER", "postgres")
DEFAULT_POSTGRES_PASSWORD = os.getenv("CV_POSTGRES_PASSWORD", "Hello@@HPE2025")
DEFAULT_POSTGRES_TABLE = os.getenv("CV_POSTGRES_TABLE", "cv_events")
DEFAULT_ALERT_LABEL = os.getenv("CV_ALERT_LABEL", "person")
DEFAULT_ALERT_START_HOUR = int(os.getenv("CV_ALERT_START_HOUR", "8"))
DEFAULT_ALERT_END_HOUR = int(os.getenv("CV_ALERT_END_HOUR", "18"))
DEFAULT_ALERT_EMAIL_TO = os.getenv("CV_ALERT_EMAIL_TO", "")
DEFAULT_ALERT_EMAIL_FROM = os.getenv("CV_ALERT_EMAIL_FROM", "")
DEFAULT_ALERT_SMTP_HOST = os.getenv("CV_ALERT_SMTP_HOST", "")
DEFAULT_ALERT_SMTP_PORT = int(os.getenv("CV_ALERT_SMTP_PORT", "587"))
DEFAULT_ALERT_SMTP_USERNAME = os.getenv("CV_ALERT_SMTP_USERNAME", "")
DEFAULT_ALERT_SMTP_PASSWORD = os.getenv("CV_ALERT_SMTP_PASSWORD", "")
DEFAULT_ALERT_USE_TLS = os.getenv("CV_ALERT_USE_TLS", "true").lower() == "true"


class CVProjectError(RuntimeError):
    """Raised when project resources cannot be initialized."""


def initialize_project() -> None:
    """Create required runtime directories."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    (FACE_DATA_DIR / "whitelist").mkdir(parents=True, exist_ok=True)
    (FACE_DATA_DIR / "blacklist").mkdir(parents=True, exist_ok=True)


def format_detection_message(identity: str, timestamp: datetime | None = None) -> str:
    """Create a human-readable detection message."""
    detected_at = (timestamp or datetime.now()).strftime("%H:%M")
    return f"{identity} detected at {detected_at}"


def get_postgres_connection_settings() -> dict[str, object]:
    """Resolve PostgreSQL connection settings from environment variables."""
    dsn = os.getenv("CV_POSTGRES_DSN") or os.getenv("DATABASE_URL")
    if dsn:
        return {"dsn": dsn, "table": os.getenv("CV_POSTGRES_TABLE", DEFAULT_POSTGRES_TABLE)}

    return {
        "host": os.getenv("CV_POSTGRES_HOST", DEFAULT_POSTGRES_HOST),
        "port": int(os.getenv("CV_POSTGRES_PORT", str(DEFAULT_POSTGRES_PORT))),
        "dbname": os.getenv("CV_POSTGRES_DB", DEFAULT_POSTGRES_DB),
        "user": os.getenv("CV_POSTGRES_USER", DEFAULT_POSTGRES_USER),
        "password": os.getenv("CV_POSTGRES_PASSWORD", DEFAULT_POSTGRES_PASSWORD),
        "table": os.getenv("CV_POSTGRES_TABLE", DEFAULT_POSTGRES_TABLE),
    }


def get_alert_settings() -> dict[str, object]:
    """Resolve after-hours alert settings from environment variables."""
    return {
        "label": os.getenv("CV_ALERT_LABEL", DEFAULT_ALERT_LABEL).strip().lower(),
        "start_hour": int(os.getenv("CV_ALERT_START_HOUR", str(DEFAULT_ALERT_START_HOUR))),
        "end_hour": int(os.getenv("CV_ALERT_END_HOUR", str(DEFAULT_ALERT_END_HOUR))),
        "email_to": os.getenv("CV_ALERT_EMAIL_TO", DEFAULT_ALERT_EMAIL_TO).strip(),
        "email_from": os.getenv("CV_ALERT_EMAIL_FROM", DEFAULT_ALERT_EMAIL_FROM).strip(),
        "smtp_host": os.getenv("CV_ALERT_SMTP_HOST", DEFAULT_ALERT_SMTP_HOST).strip(),
        "smtp_port": int(os.getenv("CV_ALERT_SMTP_PORT", str(DEFAULT_ALERT_SMTP_PORT))),
        "smtp_username": os.getenv("CV_ALERT_SMTP_USERNAME", DEFAULT_ALERT_SMTP_USERNAME).strip(),
        "smtp_password": os.getenv("CV_ALERT_SMTP_PASSWORD", DEFAULT_ALERT_SMTP_PASSWORD),
        "use_tls": os.getenv("CV_ALERT_USE_TLS", str(DEFAULT_ALERT_USE_TLS).lower()).lower() == "true",
    }


def _is_after_hours(event_time: datetime, start_hour: int, end_hour: int) -> bool:
    hour = event_time.hour
    if start_hour == end_hour:
        return False
    if start_hour < end_hour:
        return hour < start_hour or hour >= end_hour
    return end_hour <= hour < start_hour


def _should_send_after_hours_alert(label: str, event_time: datetime) -> bool:
    settings = get_alert_settings()
    if not settings["email_to"] or not settings["email_from"] or not settings["smtp_host"]:
        return False
    if label.strip().lower() != str(settings["label"]):
        return False
    return _is_after_hours(
        event_time,
        int(settings["start_hour"]),
        int(settings["end_hour"]),
    )


def send_after_hours_alert(
    event_time: datetime,
    mode: str,
    label: str,
    identity: str,
    snapshot_path: Path,
    message: str,
) -> None:
    """Send an email alert for after-hours detections when configured."""
    settings = get_alert_settings()
    email = EmailMessage()
    email["Subject"] = f"CV Alert: {label} detected after hours"
    email["From"] = settings["email_from"]
    email["To"] = settings["email_to"]
    email.set_content(
        "\n".join(
            [
                "A detection was recorded after hours.",
                f"Time: {event_time:%Y-%m-%d %H:%M:%S}",
                f"Mode: {mode}",
                f"Label: {label}",
                f"Identity: {identity or 'Unknown'}",
                f"Snapshot: {snapshot_path}",
                f"Details: {message or 'N/A'}",
            ]
        )
    )

    with smtplib.SMTP(str(settings["smtp_host"]), int(settings["smtp_port"])) as server:
        if settings["use_tls"]:
            server.starttls()
        if settings["smtp_username"]:
            server.login(str(settings["smtp_username"]), str(settings["smtp_password"]))
        server.send_message(email)


def _get_validated_table_name() -> str:
    table_name = str(get_postgres_connection_settings()["table"])
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
        raise CVProjectError(
            f"Invalid PostgreSQL table name '{table_name}'. Use letters, numbers, and underscores only."
        )
    return table_name


def _get_postgres_connection():
    settings = get_postgres_connection_settings()

    try:
        import psycopg
    except ImportError as exc:
        raise CVProjectError(
            "PostgreSQL logging requires the 'psycopg' package. Install dependencies from requirements.txt."
        ) from exc

    try:
        if "dsn" in settings:
            return psycopg.connect(settings["dsn"])
        return psycopg.connect(
            host=settings["host"],
            port=settings["port"],
            dbname=settings["dbname"],
            user=settings["user"],
            password=settings["password"],
        )
    except Exception as exc:
        raise CVProjectError(f"Unable to connect to PostgreSQL: {exc}") from exc


def ensure_events_table(connection) -> None:
    """Create or upgrade the events table used by the dashboard and detectors."""
    table_name = _get_validated_table_name()
    statements = [
        f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            id SERIAL PRIMARY KEY
        )
        """,
        f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS event_time TIMESTAMP",
        f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS mode VARCHAR(50)",
        f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS label VARCHAR(255)",
        f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS identity VARCHAR(255)",
        f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS snapshot_path TEXT",
        f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS message TEXT",
        (
            f"ALTER TABLE {table_name} "
            "ADD COLUMN IF NOT EXISTS created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP"
        ),
    ]
    with connection.cursor() as cursor:
        for statement in statements:
            cursor.execute(statement)


def fetch_recent_events(limit: int = 20, label_filter: str | None = None) -> list[dict[str, object]]:
    """Return the most recent logged events from PostgreSQL."""
    table_name = _get_validated_table_name()
    where_clause = ""
    params: list[object] = []
    if label_filter:
        where_clause = "WHERE LOWER(COALESCE(label, '')) = LOWER(%s)"
        params.append(label_filter)
    query = f"""
        SELECT
            COALESCE(event_time, created_at) AS event_time,
            mode,
            label,
            identity,
            snapshot_path,
            message,
            created_at
        FROM {table_name}
        {where_clause}
        ORDER BY COALESCE(event_time, created_at) DESC, id DESC
        LIMIT %s
    """
    params.append(limit)

    with _get_postgres_connection() as connection:
        ensure_events_table(connection)
        with connection.cursor() as cursor:
            cursor.execute(query, params)
            rows = cursor.fetchall()
            column_names = [column.name for column in cursor.description]

    return [dict(zip(column_names, row)) for row in rows]


def log_event(
    mode: str,
    snapshot_path: Path,
    details: str = "",
    identity: str = "",
    label: str = "",
) -> None:
    """Persist an event row to PostgreSQL."""
    initialize_project()
    event_time = datetime.now()
    message = details or (format_detection_message(identity, event_time) if identity else "")
    table_name = _get_validated_table_name()
    normalized_label = label.strip() or mode.strip()

    with _get_postgres_connection() as connection:
        ensure_events_table(connection)
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                INSERT INTO {table_name} (event_time, mode, label, identity, snapshot_path, message)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (event_time, mode, normalized_label, identity or None, str(snapshot_path), message),
            )
        connection.commit()

    if _should_send_after_hours_alert(normalized_label, event_time):
        try:
            send_after_hours_alert(
                event_time=event_time,
                mode=mode,
                label=normalized_label,
                identity=identity,
                snapshot_path=snapshot_path,
                message=message,
            )
        except Exception:
            pass


def save_snapshot(frame, prefix: str, event_count: int) -> Path:
    """Persist a frame and return the absolute snapshot path."""
    import cv2

    initialize_project()
    snapshot_path = SNAPSHOTS_DIR / f"{prefix}_{event_count}.jpg"
    if not cv2.imwrite(str(snapshot_path), frame):
        raise CVProjectError(f"Unable to write snapshot to '{snapshot_path}'.")
    return snapshot_path


def open_camera(camera_index: int = 0):
    """Open the requested camera and validate that it is usable."""
    import cv2

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise CVProjectError(
            f"Unable to open camera index {camera_index}. Check camera permissions and availability."
        )
    return cap


def load_cascade(cascade_path: str | Path):
    """Load a Haar cascade classifier from disk."""
    import cv2

    cascade_file = Path(cascade_path)
    if not cascade_file.is_absolute():
        cascade_file = PROJECT_ROOT / cascade_file
    if not cascade_file.exists():
        raise CVProjectError(f"Cascade file not found: '{cascade_file}'.")

    cascade = cv2.CascadeClassifier(str(cascade_file))
    if cascade.empty():
        raise CVProjectError(f"Unable to load cascade from '{cascade_file}'.")
    return cascade


def load_yolo_model(model_path: str | Path | None = None) -> tuple["YOLO", Path]:
    """Load the YOLO model from a pinned project-relative path by default."""
    resolved_path = Path(model_path) if model_path else DEFAULT_YOLO_MODEL_PATH
    if not resolved_path.is_absolute():
        resolved_path = PROJECT_ROOT / resolved_path
    resolved_path = resolved_path.resolve()
    if not resolved_path.exists():
        raise CVProjectError(
            f"YOLO model file not found at '{resolved_path}'. Place the model there or pass --model-path."
        )

    try:
        from ultralytics import YOLO

        model = YOLO(str(resolved_path))
    except Exception as exc:  # pragma: no cover - depends on local runtime/model state
        raise CVProjectError(f"Unable to load YOLO model from '{resolved_path}': {exc}") from exc
    return model, resolved_path


def shutdown_camera(cap) -> None:
    """Release OpenCV resources without raising during shutdown."""
    import cv2

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
