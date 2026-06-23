from __future__ import annotations

from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request, send_file, url_for

from .cv_utils import (
    CVProjectError,
    DEFAULT_FACE_CASCADE_PATH,
    DEFAULT_FACE_DATASET_DIR,
    DEFAULT_FACE_LABELS_PATH,
    DEFAULT_FACE_MODEL_PATH,
    DEFAULT_YOLO_MODEL_PATH,
    SNAPSHOTS_DIR,
    fetch_recent_events,
    load_cascade,
    load_yolo_model,
    log_event,
    open_camera,
    save_snapshot,
)
from .face_recognition_utils import classify_prediction, load_face_recognizer


AVAILABLE_DASHBOARD_MODES = ("motion", "object", "yolo", "face")


def _event_label(event: dict[str, object]) -> str:
    label = str(event.get("label") or "").strip()
    if label:
        return label
    identity = str(event.get("identity") or "").strip()
    if identity:
        return identity
    mode = str(event.get("mode") or "").strip()
    return mode.title() if mode else "Unknown"


def _build_snapshot_thumbnail_url(snapshot_path: str | None) -> str | None:
    if not snapshot_path:
        return None

    path = Path(snapshot_path)
    if not path.exists():
        return None
    try:
        if not path.resolve().is_relative_to(SNAPSHOTS_DIR.resolve()):
            return None
    except ValueError:
        return None
    return url_for("snapshot_file", filename=path.name)


def _serialize_event(event: dict[str, object]) -> dict[str, object]:
    serialized = dict(event)
    serialized["label"] = _event_label(event)
    serialized["thumbnail_url"] = _build_snapshot_thumbnail_url(
        str(event.get("snapshot_path") or "")
    )
    return serialized


def _encode_frame(frame) -> bytes:
    import cv2

    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        raise CVProjectError("Unable to encode the camera frame for dashboard streaming.")
    return buffer.tobytes()


def _render_error_frame(message: str):
    import cv2
    import numpy as np

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, "Dashboard Error", (25, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    lines = [message[i : i + 55] for i in range(0, len(message), 55)] or ["Unknown error"]
    for index, line in enumerate(lines[:6]):
        cv2.putText(
            frame,
            line,
            (25, 120 + (index * 40)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
    return frame


class MotionDashboardProcessor:
    def __init__(self, min_area: int = 500, threshold: int = 20, dilate_iterations: int = 3):
        self.min_area = min_area
        self.threshold = threshold
        self.dilate_iterations = dilate_iterations
        self.previous_frame = None
        self.event_count = 0

    def process(self, frame):
        import cv2

        display_frame = frame.copy()
        if self.previous_frame is None:
            self.previous_frame = frame.copy()
            return display_frame

        diff = cv2.absdiff(self.previous_frame, frame)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, self.threshold, 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(thresh, None, iterations=self.dilate_iterations)
        contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            self.event_count += 1
            snapshot_path = save_snapshot(display_frame, "motion_dashboard", self.event_count)
            log_event("motion", snapshot_path, f"area={area:.2f}", label="motion")

        self.previous_frame = frame.copy()
        return display_frame


class ObjectDashboardProcessor:
    def __init__(
        self,
        cascade_path: str | Path = "haarcascade_fullbody.xml",
        scale_factor: float = 1.1,
        min_neighbors: int = 4,
    ):
        self.cascade = load_cascade(cascade_path)
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.event_count = 0

    def process(self, frame):
        import cv2

        display_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        objects = self.cascade.detectMultiScale(gray, self.scale_factor, self.min_neighbors)

        for x, y, w, h in objects:
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            self.event_count += 1
            snapshot_path = save_snapshot(display_frame, "object_dashboard", self.event_count)
            log_event("object", snapshot_path, f"bbox=({x},{y},{w},{h})", label="object")

        return display_frame


class YoloDashboardProcessor:
    def __init__(
        self,
        model_path: str | Path | None = None,
        confidence_threshold: float = 0.6,
        allowed_classes: tuple[int, ...] = (0, 2, 3, 5, 7),
    ):
        self.model, self.model_file = load_yolo_model(model_path or DEFAULT_YOLO_MODEL_PATH)
        self.confidence_threshold = confidence_threshold
        self.allowed_classes = allowed_classes
        self.event_count = 0

    def process(self, frame):
        import cv2

        display_frame = frame.copy()
        results = self.model(frame)

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls not in self.allowed_classes:
                    continue

                confidence = float(box.conf[0])
                if confidence < self.confidence_threshold:
                    continue

                x1, y1, x2, y2 = box.xyxy[0]
                label = self.model.names[cls]
                cv2.rectangle(
                    display_frame,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    display_frame,
                    f"{label} {confidence:.2f}",
                    (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                self.event_count += 1
                snapshot_path = save_snapshot(display_frame, "yolo_dashboard", self.event_count)
                log_event(
                    "yolo",
                    snapshot_path,
                    f"label={label}, confidence={confidence:.2f}, model={self.model_file.name}",
                    identity=label,
                    label=label,
                )

        return display_frame


class FaceDashboardProcessor:
    def __init__(
        self,
        cascade_path: str | Path = DEFAULT_FACE_CASCADE_PATH,
        dataset_dir: str | Path | None = None,
        model_path: str | Path | None = None,
        labels_path: str | Path | None = None,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        unknown_threshold: float = 65.0,
        log_interval_frames: int = 30,
    ):
        self.face_cascade = load_cascade(cascade_path)
        self.recognizer, self.labels, self.model_file, _ = load_face_recognizer(
            dataset_dir=dataset_dir or DEFAULT_FACE_DATASET_DIR,
            cascade_path=cascade_path,
            model_path=model_path or DEFAULT_FACE_MODEL_PATH,
            labels_path=labels_path or DEFAULT_FACE_LABELS_PATH,
            auto_train=True,
        )
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.unknown_threshold = unknown_threshold
        self.log_interval_frames = log_interval_frames
        self.frame_index = 0
        self.event_count = 0
        self.last_logged_frame: dict[str, int] = {}
        self.colors = {
            "whitelist": (0, 255, 0),
            "blacklist": (0, 0, 255),
            "unknown": (0, 255, 255),
        }

    def process(self, frame):
        import cv2

        display_frame = frame.copy()
        self.frame_index += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(80, 80),
        )

        for x, y, w, h in faces:
            face_roi = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
            label_id, confidence = self.recognizer.predict(face_roi)
            identity = classify_prediction(label_id, confidence, self.labels, self.unknown_threshold)
            color = self.colors[identity["role"]]

            cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                display_frame,
                identity["display"],
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

            log_key = f'{identity["role"]}:{identity["name"]}'
            if self.frame_index - self.last_logged_frame.get(log_key, -self.log_interval_frames) >= self.log_interval_frames:
                self.event_count += 1
                snapshot_path = save_snapshot(display_frame, "face_dashboard", self.event_count)
                log_event(
                    "face",
                    snapshot_path,
                    (
                        f'name={identity["name"]}, role={identity["role"]}, '
                        f"confidence={confidence:.1f}, model={self.model_file.name}"
                    ),
                    identity=identity["name"],
                    label="person",
                )
                self.last_logged_frame[log_key] = self.frame_index

        return display_frame


def _build_processor(mode: str):
    if mode == "motion":
        return MotionDashboardProcessor()
    if mode == "object":
        return ObjectDashboardProcessor()
    if mode == "yolo":
        return YoloDashboardProcessor()
    if mode == "face":
        return FaceDashboardProcessor()
    raise CVProjectError(f"Unsupported dashboard mode '{mode}'.")


def _stream_frames(mode: str, camera_index: int = 0):
    cap = open_camera(camera_index)
    try:
        processor = _build_processor(mode)
        while True:
            ok, frame = cap.read()
            if not ok:
                raise CVProjectError("Unable to read a frame from the camera.")
            display_frame = processor.process(frame)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + _encode_frame(display_frame) + b"\r\n"
            )
    except CVProjectError as exc:
        error_frame = _render_error_frame(str(exc))
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + _encode_frame(error_frame) + b"\r\n"
        )
    finally:
        cap.release()


def create_dashboard_app() -> Flask:
    app = Flask(__name__, template_folder="templates")

    @app.get("/")
    def dashboard_index():
        mode = request.args.get("mode", "motion")
        label_filter = request.args.get("label", "").strip()
        if mode not in AVAILABLE_DASHBOARD_MODES:
            mode = "motion"
        return render_template(
            "dashboard.html",
            mode=mode,
            modes=AVAILABLE_DASHBOARD_MODES,
            label_filter=label_filter,
        )

    @app.get("/video_feed")
    def video_feed():
        mode = request.args.get("mode", "motion")
        if mode not in AVAILABLE_DASHBOARD_MODES:
            mode = "motion"
        camera_index = int(request.args.get("camera_index", "0"))
        return Response(
            _stream_frames(mode=mode, camera_index=camera_index),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/snapshots/<path:filename>")
    def snapshot_file(filename: str):
        snapshot_path = (SNAPSHOTS_DIR / Path(filename).name).resolve()
        try:
            if not snapshot_path.is_relative_to(SNAPSHOTS_DIR.resolve()) or not snapshot_path.exists():
                abort(404)
        except ValueError:
            abort(404)
        return send_file(snapshot_path)

    @app.get("/api/logs")
    def recent_logs():
        try:
            rows = fetch_recent_events(
                limit=int(request.args.get("limit", "10")),
                label_filter=request.args.get("label", "").strip() or None,
            )
            return jsonify({"events": [_serialize_event(row) for row in rows]})
        except CVProjectError as exc:
            return jsonify({"events": [], "error": str(exc)}), 500

    return app
