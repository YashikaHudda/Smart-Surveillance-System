from __future__ import annotations

import json
from pathlib import Path

from .cv_utils import (
    CVProjectError,
    DEFAULT_FACE_CASCADE_PATH,
    DEFAULT_FACE_DATASET_DIR,
    DEFAULT_FACE_LABELS_PATH,
    DEFAULT_FACE_MODEL_PATH,
    PROJECT_ROOT,
    initialize_project,
    load_cascade,
)


def ensure_lbph_available():
    import cv2

    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise CVProjectError(
            "OpenCV LBPH face recognition is unavailable. Install 'opencv-contrib-python' "
            "instead of 'opencv-python' to enable face recognition."
        )
    return cv2


def get_face_dataset_root(dataset_dir: str | Path | None = None) -> Path:
    dataset_root = Path(dataset_dir) if dataset_dir else DEFAULT_FACE_DATASET_DIR
    if not dataset_root.is_absolute():
        dataset_root = PROJECT_ROOT / dataset_root
    return dataset_root.resolve()


def get_model_path(model_path: str | Path | None = None) -> Path:
    path = Path(model_path) if model_path else DEFAULT_FACE_MODEL_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def get_labels_path(labels_path: str | Path | None = None) -> Path:
    path = Path(labels_path) if labels_path else DEFAULT_FACE_LABELS_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _iter_person_directories(dataset_root: Path):
    for role in ("whitelist", "blacklist"):
        role_dir = dataset_root / role
        if not role_dir.exists():
            continue

        for person_dir in sorted(path for path in role_dir.iterdir() if path.is_dir()):
            yield role, person_dir


def _collect_training_samples(dataset_root: Path, cascade_path: str | Path):
    cv2 = ensure_lbph_available()
    face_cascade = load_cascade(cascade_path)

    images = []
    labels = []
    label_map = {}
    next_label_id = 0
    image_patterns = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")

    for role, person_dir in _iter_person_directories(dataset_root):
        person_name = person_dir.name
        person_images = []
        for pattern in image_patterns:
            person_images.extend(sorted(person_dir.glob(pattern)))

        for image_path in person_images:
            image = cv2.imread(str(image_path))
            if image is None:
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            if len(faces) == 0:
                continue

            x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
            face_roi = cv2.resize(gray[y : y + h, x : x + w], (200, 200))

            label_key = f"{role}:{person_name}"
            if label_key not in label_map:
                label_map[label_key] = {
                    "id": next_label_id,
                    "name": person_name,
                    "role": role,
                }
                next_label_id += 1

            images.append(face_roi)
            labels.append(label_map[label_key]["id"])

    if not images:
        raise CVProjectError(
            "No usable face training images were found. Add images under "
            "'face_data/whitelist/<name>/' or 'face_data/blacklist/<name>/'."
        )

    return images, labels, label_map


def train_face_recognizer(
    dataset_dir: str | Path | None = None,
    cascade_path: str | Path = DEFAULT_FACE_CASCADE_PATH,
    model_path: str | Path | None = None,
    labels_path: str | Path | None = None,
) -> tuple[Path, Path]:
    initialize_project()
    dataset_root = get_face_dataset_root(dataset_dir)
    model_file = get_model_path(model_path)
    labels_file = get_labels_path(labels_path)

    if not dataset_root.exists():
        raise CVProjectError(f"Face dataset directory not found: '{dataset_root}'.")

    images, labels, label_map = _collect_training_samples(dataset_root, cascade_path)

    import numpy as np

    cv2 = ensure_lbph_available()
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.array(labels))

    model_file.parent.mkdir(parents=True, exist_ok=True)
    recognizer.write(str(model_file))

    labels_payload = {
        "dataset_root": str(dataset_root),
        "cascade_path": str(Path(cascade_path)),
        "labels": {str(metadata["id"]): metadata for metadata in label_map.values()},
    }
    labels_file.parent.mkdir(parents=True, exist_ok=True)
    labels_file.write_text(json.dumps(labels_payload, indent=2), encoding="utf-8")
    return model_file, labels_file


def load_face_recognizer(
    dataset_dir: str | Path | None = None,
    cascade_path: str | Path = DEFAULT_FACE_CASCADE_PATH,
    model_path: str | Path | None = None,
    labels_path: str | Path | None = None,
    auto_train: bool = True,
):
    model_file = get_model_path(model_path)
    labels_file = get_labels_path(labels_path)

    if auto_train and (not model_file.exists() or not labels_file.exists()):
        train_face_recognizer(
            dataset_dir=dataset_dir,
            cascade_path=cascade_path,
            model_path=model_file,
            labels_path=labels_file,
        )

    if not model_file.exists():
        raise CVProjectError(
            f"Trained face model not found at '{model_file}'. Run with '--face-train' or add '--face-auto-train'."
        )
    if not labels_file.exists():
        raise CVProjectError(
            f"Face label metadata not found at '{labels_file}'. Run with '--face-train' or add '--face-auto-train'."
        )

    cv2 = ensure_lbph_available()
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(model_file))

    try:
        labels_payload = json.loads(labels_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CVProjectError(f"Unable to parse face labels file '{labels_file}': {exc}") from exc

    labels = labels_payload.get("labels", {})
    if not labels:
        raise CVProjectError(f"Face labels file '{labels_file}' does not contain any identities.")

    return recognizer, labels, model_file, labels_file


def classify_prediction(label_id: int, confidence: float, labels: dict, unknown_threshold: float):
    label_metadata = labels.get(str(label_id))
    if label_metadata is None or confidence > unknown_threshold:
        return {
            "name": "Unknown",
            "role": "unknown",
            "display": f"Unknown ({confidence:.1f})",
        }

    name = label_metadata["name"]
    role = label_metadata["role"]
    display_role = role.capitalize()
    return {
        "name": name,
        "role": role,
        "display": f"{name} [{display_role}] ({confidence:.1f})",
    }
