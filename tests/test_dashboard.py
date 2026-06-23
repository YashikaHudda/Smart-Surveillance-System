import unittest
from unittest.mock import patch

from cv_project import CVProjectError
from cv_project.dashboard import create_dashboard_app


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.app = create_dashboard_app()
        self.client = self.app.test_client()

    def test_index_defaults_to_motion_mode(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn("Real-time CV Dashboard", page)
        self.assertIn("/video_feed?mode=motion", page)

    def test_logs_api_returns_recent_events(self):
        from cv_project.cv_utils import SNAPSHOTS_DIR

        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_path = SNAPSHOTS_DIR / "face_dashboard_test.jpg"
        snapshot_path.write_bytes(b"fake image bytes")

        sample_rows = [
            {
                "event_time": "2026-05-29 17:15:00",
                "mode": "face",
                "label": "person",
                "identity": "Yashika Hudda",
                "snapshot_path": str(snapshot_path),
                "message": "Yashika Hudda detected at 17:15",
                "created_at": "2026-05-29 17:15:00",
            }
        ]
        try:
            with patch("cv_project.dashboard.fetch_recent_events", return_value=sample_rows):
                response = self.client.get("/api/logs?limit=5")
        finally:
            snapshot_path.unlink(missing_ok=True)

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(len(payload["events"]), 1)
        self.assertEqual(payload["events"][0]["identity"], "Yashika Hudda")
        self.assertEqual(payload["events"][0]["label"], "person")
        self.assertTrue(payload["events"][0]["thumbnail_url"].endswith("/snapshots/face_dashboard_test.jpg"))

    def test_logs_api_passes_label_filter_to_query(self):
        with patch("cv_project.dashboard.fetch_recent_events", return_value=[]) as fetch_events:
            response = self.client.get("/api/logs?limit=5&label=person")

        self.assertEqual(response.status_code, 200)
        fetch_events.assert_called_once_with(limit=5, label_filter="person")

    def test_logs_api_returns_error_payload_on_database_failure(self):
        with patch(
            "cv_project.dashboard.fetch_recent_events",
            side_effect=CVProjectError("db unavailable"),
        ):
            response = self.client.get("/api/logs")

        self.assertEqual(response.status_code, 500)
        payload = response.get_json()
        self.assertEqual(payload["events"], [])
        self.assertIn("db unavailable", payload["error"])

    def test_snapshot_route_serves_snapshot_file(self):
        from cv_project.cv_utils import SNAPSHOTS_DIR

        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_path = SNAPSHOTS_DIR / "served_snapshot.jpg"
        snapshot_path.write_bytes(b"fake image bytes")
        response = None
        try:
            response = self.client.get("/snapshots/served_snapshot.jpg")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.data, b"fake image bytes")
        finally:
            if response is not None:
                response.close()
            snapshot_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
