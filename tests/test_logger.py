import unittest
from datetime import datetime
from unittest.mock import patch

from cv_project import cv_utils
import logger


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, query, params=None):
        self.connection.executed.append((query, params))


class FakeConnection:
    def __init__(self):
        self.executed = []
        self.committed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.committed = True


class LoggerTests(unittest.TestCase):
    def test_logger_records_identity_and_snapshot(self):
        with patch("logger._log_event") as shared_log_event:
            logger.log_event("snapshots/face_event_1.jpg", identity="Yashika Hudda")

        shared_log_event.assert_called_once()
        args, kwargs = shared_log_event.call_args
        self.assertEqual(args[0], "legacy")
        self.assertEqual(str(args[1]).replace("\\", "/"), "snapshots/face_event_1.jpg")
        self.assertEqual(kwargs["identity"], "Yashika Hudda")
        self.assertIn("Yashika Hudda detected at", kwargs["details"])

    def test_shared_logger_inserts_into_postgres(self):
        fake_connection = FakeConnection()
        with patch("cv_project.cv_utils.initialize_project"), patch(
            "cv_project.cv_utils._get_postgres_connection",
            return_value=fake_connection,
        ), patch(
            "cv_project.cv_utils.get_postgres_connection_settings",
            return_value={"table": "cv_events"},
        ):
            cv_utils.log_event(
                "face",
                cv_utils.PROJECT_ROOT / "snapshots" / "face_event_1.jpg",
                identity="Yashika Hudda",
            )

        self.assertTrue(fake_connection.committed)
        self.assertGreaterEqual(len(fake_connection.executed), 2)
        create_query, create_params = fake_connection.executed[0]
        insert_query, insert_params = fake_connection.executed[-1]
        self.assertIn("CREATE TABLE IF NOT EXISTS cv_events", create_query)
        self.assertIsNone(create_params)
        self.assertIn("INSERT INTO cv_events", insert_query)
        self.assertEqual(insert_params[1], "face")
        self.assertEqual(insert_params[2], "face")
        self.assertEqual(insert_params[3], "Yashika Hudda")
        self.assertIn("Yashika Hudda detected at", insert_params[5])

    def test_person_alert_is_triggered_after_hours(self):
        fake_connection = FakeConnection()
        with patch("cv_project.cv_utils.initialize_project"), patch(
            "cv_project.cv_utils._get_postgres_connection",
            return_value=fake_connection,
        ), patch(
            "cv_project.cv_utils.get_postgres_connection_settings",
            return_value={"table": "cv_events"},
        ), patch(
            "cv_project.cv_utils.send_after_hours_alert"
        ) as send_alert, patch(
            "cv_project.cv_utils._should_send_after_hours_alert",
            return_value=True,
        ):
            cv_utils.log_event(
                "yolo",
                cv_utils.PROJECT_ROOT / "snapshots" / "person_event_1.jpg",
                details="label=person, confidence=0.91",
                label="person",
            )

        send_alert.assert_called_once()

    def test_should_send_after_hours_alert_checks_label_and_hours(self):
        with patch(
            "cv_project.cv_utils.get_alert_settings",
            return_value={
                "label": "person",
                "start_hour": 8,
                "end_hour": 18,
                "email_to": "ops@example.com",
                "email_from": "alerts@example.com",
                "smtp_host": "smtp.example.com",
                "smtp_port": 587,
                "smtp_username": "",
                "smtp_password": "",
                "use_tls": True,
            },
        ):
            self.assertTrue(cv_utils._should_send_after_hours_alert("person", datetime(2026, 5, 29, 21, 15)))
            self.assertFalse(cv_utils._should_send_after_hours_alert("person", datetime(2026, 5, 29, 10, 15)))
            self.assertFalse(cv_utils._should_send_after_hours_alert("car", datetime(2026, 5, 29, 21, 15)))


if __name__ == "__main__":
    unittest.main()
