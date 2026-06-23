from __future__ import annotations

from pathlib import Path

from .face_recognition_utils import (
    classify_prediction,
    load_face_recognizer,
    train_face_recognizer,
)
from .cv_utils import (
    CVProjectError,
    DEFAULT_FACE_CASCADE_PATH,
    load_cascade,
    load_yolo_model,
    log_event,
    open_camera,
    save_snapshot,
    shutdown_camera,
)


def run_motion_detection(
    camera_index: int = 0,
    min_area: int = 500,
    delta_threshold: int = 20,
    dilate_iterations: int = 3,
) -> None:
    import cv2

    cap = open_camera(camera_index)
    event_count = 0

    try:
        ok1, frame1 = cap.read()
        ok2, frame2 = cap.read()
        if not ok1 or not ok2:
            raise CVProjectError("Unable to read initial frames from the camera.")

        while cap.isOpened():
            diff = cv2.absdiff(frame1, frame2)
            gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            _, thresh = cv2.threshold(blur, delta_threshold, 255, cv2.THRESH_BINARY)
            dilated = cv2.dilate(thresh, None, iterations=dilate_iterations)
            contours, _ = cv2.findContours(
                dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:
                if cv2.contourArea(contour) < min_area:
                    continue

                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 255, 0), 2)

                event_count += 1
                snapshot_path = save_snapshot(frame1, "motion_event", event_count)
                log_event(
                    "motion",
                    snapshot_path,
                    f"area={cv2.contourArea(contour):.2f}",
                    label="motion",
                )

            cv2.imshow("Motion Detection", frame1)
            frame1 = frame2
            ok2, frame2 = cap.read()
            if not ok2:
                raise CVProjectError("Camera stream ended unexpectedly during motion detection.")

            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
    finally:
        shutdown_camera(cap)


def run_object_detection(
    camera_index: int = 0,
    cascade_path: str | Path = "haarcascade_fullbody.xml",
    scale_factor: float = 1.1,
    min_neighbors: int = 4,
) -> None:
    import cv2

    cascade = load_cascade(cascade_path)
    cap = open_camera(camera_index)
    event_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise CVProjectError("Unable to read a frame from the camera.")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            objects = cascade.detectMultiScale(gray, scale_factor, min_neighbors)

            for x, y, w, h in objects:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

                event_count += 1
                snapshot_path = save_snapshot(frame, "object_event", event_count)
                log_event(
                    "object",
                    snapshot_path,
                    f"bbox=({x},{y},{w},{h})",
                    label="object",
                )

            cv2.imshow("Object Detection", frame)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
    finally:
        shutdown_camera(cap)


def run_yolo_detection(
    camera_index: int = 0,
    confidence_threshold: float = 0.6,
    allowed_classes: tuple[int, ...] = (0, 2, 3, 5, 7),
    model_path: str | Path | None = None,
) -> None:
    import cv2

    model, resolved_model_path = load_yolo_model(model_path)
    cap = open_camera(camera_index)
    event_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise CVProjectError("Unable to read a frame from the camera.")

            results = model(frame)
            for result in results:
                for box in result.boxes:
                    cls = int(box.cls[0])
                    if cls not in allowed_classes:
                        continue

                    confidence = float(box.conf[0])
                    if confidence < confidence_threshold:
                        continue

                    x1, y1, x2, y2 = box.xyxy[0]
                    label = model.names[cls]

                    cv2.rectangle(
                        frame,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        (0, 255, 0),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"{label} {confidence:.2f}",
                        (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

                    event_count += 1
                    snapshot_path = save_snapshot(frame, "yolo_event", event_count)
                    log_event(
                        "yolo",
                        snapshot_path,
                        f"label={label}, confidence={confidence:.2f}, model={resolved_model_path.name}",
                        label=label,
                    )

            cv2.imshow("YOLO Detection", frame)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
    finally:
        shutdown_camera(cap)


def run_face_recognition(
    camera_index: int = 0,
    face_cascade_path: str | Path = DEFAULT_FACE_CASCADE_PATH,
    dataset_dir: str | Path | None = None,
    model_path: str | Path | None = None,
    labels_path: str | Path | None = None,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    unknown_threshold: float = 65.0,
    auto_train: bool = True,
    train_only: bool = False,
    log_interval_frames: int = 30,
) -> None:
    import cv2

    if train_only:
        train_face_recognizer(
            dataset_dir=dataset_dir,
            cascade_path=face_cascade_path,
            model_path=model_path,
            labels_path=labels_path,
        )
        return

    face_cascade = load_cascade(face_cascade_path)
    recognizer, labels, model_file, _ = load_face_recognizer(
        dataset_dir=dataset_dir,
        cascade_path=face_cascade_path,
        model_path=model_path,
        labels_path=labels_path,
        auto_train=auto_train,
    )
    cap = open_camera(camera_index)
    event_count = 0
    frame_index = 0
    last_logged_frame: dict[str, int] = {}
    colors = {
        "whitelist": (0, 255, 0),
        "blacklist": (0, 0, 255),
        "unknown": (0, 255, 255),
    }

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise CVProjectError("Unable to read a frame from the camera.")

            frame_index += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=(80, 80),
            )

            for x, y, w, h in faces:
                face_roi = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
                label_id, confidence = recognizer.predict(face_roi)
                identity = classify_prediction(label_id, confidence, labels, unknown_threshold)

                color = colors[identity["role"]]
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    identity["display"],
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

                log_key = f'{identity["role"]}:{identity["name"]}'
                if frame_index - last_logged_frame.get(log_key, -log_interval_frames) >= log_interval_frames:
                    event_count += 1
                    snapshot_path = save_snapshot(frame, "face_event", event_count)
                    log_event(
                        "face",
                        snapshot_path,
                        (
                            f'name={identity["name"]}, role={identity["role"]}, '
                            f"confidence={confidence:.1f}, model={model_file.name}"
                        ),
                        identity=identity["name"],
                        label="person",
                    )
                    last_logged_frame[log_key] = frame_index

            cv2.imshow("Face Recognition", frame)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
    finally:
        shutdown_camera(cap)
