import io
import unittest
from unittest.mock import patch

import main


class MainCliTests(unittest.TestCase):
    def test_build_parser_accepts_motion_mode(self):
        args = main.build_parser().parse_args(["--mode", "motion"])
        self.assertEqual(args.mode, "motion")
        self.assertEqual(args.motion_min_area, 500)

    def test_build_parser_accepts_face_mode(self):
        args = main.build_parser().parse_args(
            ["--mode", "face", "--face-auto-train", "--face-unknown-threshold", "58"]
        )
        self.assertEqual(args.mode, "face")
        self.assertTrue(args.face_auto_train)
        self.assertEqual(args.face_unknown_threshold, 58.0)

    def test_main_dispatches_object_mode(self):
        with patch("main.initialize_project"), patch("main.run_object_detection") as run_object:
            exit_code = main.main(["--mode", "object", "--object-min-neighbors", "6"])

        self.assertEqual(exit_code, 0)
        run_object.assert_called_once_with(
            camera_index=0,
            cascade_path="haarcascade_fullbody.xml",
            scale_factor=1.1,
            min_neighbors=6,
        )

    def test_main_returns_error_code_for_project_error(self):
        with patch("main.initialize_project"), patch(
            "main.run_motion_detection",
            side_effect=main.CVProjectError("camera unavailable"),
        ), patch("sys.stderr", new_callable=io.StringIO):
            exit_code = main.main(["--mode", "motion"])

        self.assertEqual(exit_code, 1)

    def test_main_dispatches_face_mode(self):
        with patch("main.initialize_project"), patch("main.run_face_recognition") as run_face:
            exit_code = main.main(
                [
                    "--mode",
                    "face",
                    "--face-train",
                    "--face-auto-train",
                    "--face-log-interval",
                    "45",
                ]
            )

        self.assertEqual(exit_code, 0)
        run_face.assert_called_once_with(
            camera_index=0,
            face_cascade_path=str(main.DEFAULT_FACE_CASCADE_PATH),
            dataset_dir=str(main.DEFAULT_FACE_DATASET_DIR),
            model_path=str(main.DEFAULT_FACE_MODEL_PATH),
            labels_path=str(main.DEFAULT_FACE_LABELS_PATH),
            scale_factor=1.1,
            min_neighbors=5,
            unknown_threshold=65.0,
            auto_train=True,
            train_only=True,
            log_interval_frames=45,
        )


if __name__ == "__main__":
    unittest.main()
