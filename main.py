from __future__ import annotations

import argparse
import sys

from cv_project import (
    CVProjectError,
    DEFAULT_FACE_CASCADE_PATH,
    DEFAULT_FACE_DATASET_DIR,
    DEFAULT_FACE_LABELS_PATH,
    DEFAULT_FACE_MODEL_PATH,
    DEFAULT_YOLO_MODEL_PATH,
    run_face_recognition,
    run_motion_detection,
    run_object_detection,
    run_yolo_detection,
)
from cv_project.cv_utils import initialize_project


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Computer vision demo CLI for motion, object, YOLO, and face recognition modes."
    )
    parser.add_argument(
        "--mode",
        choices=("motion", "object", "yolo", "face"),
        required=True,
        help="Detection mode to run.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV camera index to use.",
    )
    parser.add_argument(
        "--motion-min-area",
        type=int,
        default=500,
        help="Minimum contour area to consider motion.",
    )
    parser.add_argument(
        "--motion-threshold",
        type=int,
        default=20,
        help="Pixel delta threshold used for motion detection.",
    )
    parser.add_argument(
        "--motion-dilate-iterations",
        type=int,
        default=3,
        help="Dilation iterations applied to the motion mask.",
    )
    parser.add_argument(
        "--cascade-path",
        default="haarcascade_fullbody.xml",
        help="Path to the Haar cascade XML used in object mode.",
    )
    parser.add_argument(
        "--object-scale-factor",
        type=float,
        default=1.1,
        help="Scale factor passed to detectMultiScale in object mode.",
    )
    parser.add_argument(
        "--object-min-neighbors",
        type=int,
        default=4,
        help="Minimum neighbors passed to detectMultiScale in object mode.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.6,
        help="Minimum YOLO confidence required to log a detection.",
    )
    parser.add_argument(
        "--allowed-classes",
        type=int,
        nargs="+",
        default=[0, 2, 3, 5, 7],
        help="YOLO class IDs that should be drawn and logged.",
    )
    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_YOLO_MODEL_PATH),
        help="Pinned YOLO model path. Defaults to the project-local yolov8n.pt file.",
    )
    parser.add_argument(
        "--face-cascade-path",
        default=str(DEFAULT_FACE_CASCADE_PATH),
        help="Path to the Haar cascade XML used for face detection.",
    )
    parser.add_argument(
        "--face-dataset-dir",
        default=str(DEFAULT_FACE_DATASET_DIR),
        help="Directory containing whitelist/ and blacklist/ face image folders.",
    )
    parser.add_argument(
        "--face-model-path",
        default=str(DEFAULT_FACE_MODEL_PATH),
        help="Path to the trained LBPH face model file.",
    )
    parser.add_argument(
        "--face-labels-path",
        default=str(DEFAULT_FACE_LABELS_PATH),
        help="Path to the saved face label metadata JSON file.",
    )
    parser.add_argument(
        "--face-scale-factor",
        type=float,
        default=1.1,
        help="Scale factor passed to face detectMultiScale.",
    )
    parser.add_argument(
        "--face-min-neighbors",
        type=int,
        default=5,
        help="Minimum neighbors passed to face detectMultiScale.",
    )
    parser.add_argument(
        "--face-unknown-threshold",
        type=float,
        default=65.0,
        help="LBPH confidence threshold above which a face is treated as unknown.",
    )
    parser.add_argument(
        "--face-log-interval",
        type=int,
        default=30,
        help="Minimum number of frames between repeated face log events for the same identity.",
    )
    parser.add_argument(
        "--face-auto-train",
        action="store_true",
        help="Automatically train the LBPH face model if the saved model files are missing.",
    )
    parser.add_argument(
        "--face-train",
        action="store_true",
        help="Train the LBPH face model from the dataset and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    initialize_project()

    try:
        if args.mode == "motion":
            run_motion_detection(
                camera_index=args.camera_index,
                min_area=args.motion_min_area,
                delta_threshold=args.motion_threshold,
                dilate_iterations=args.motion_dilate_iterations,
            )
        elif args.mode == "object":
            run_object_detection(
                camera_index=args.camera_index,
                cascade_path=args.cascade_path,
                scale_factor=args.object_scale_factor,
                min_neighbors=args.object_min_neighbors,
            )
        elif args.mode == "face":
            run_face_recognition(
                camera_index=args.camera_index,
                face_cascade_path=args.face_cascade_path,
                dataset_dir=args.face_dataset_dir,
                model_path=args.face_model_path,
                labels_path=args.face_labels_path,
                scale_factor=args.face_scale_factor,
                min_neighbors=args.face_min_neighbors,
                unknown_threshold=args.face_unknown_threshold,
                auto_train=args.face_auto_train,
                train_only=args.face_train,
                log_interval_frames=args.face_log_interval,
            )
        else:
            run_yolo_detection(
                camera_index=args.camera_index,
                confidence_threshold=args.confidence_threshold,
                allowed_classes=tuple(args.allowed_classes),
                model_path=args.model_path,
            )
    except CVProjectError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nShutting down cleanly.")
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
