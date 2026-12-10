"""Unit and integration tests for the FastAPI backend."""

import os
import unittest

from fastapi.testclient import TestClient

from backend.api.app import create_app


class TestBackendAPI(unittest.TestCase):
    """Tests for REST endpoints, WebSocket streaming, and stream isolation."""

    def setUp(self) -> None:
        os.environ["DISABLE_CAMERA_PROBE"] = "1"
        self.app = create_app()
        self.client_ctx = TestClient(self.app)
        self.client = self.client_ctx.__enter__()

    def tearDown(self) -> None:
        self.client_ctx.__exit__(None, None, None)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn(body["mode"], ("mock", "live"))
        self.assertIsInstance(body["cuda"], bool)

    def test_infer_window_persistence_alerts_and_reset(self) -> None:
        # 2 hits -> not yet confirmed (3-of-5 required)
        for idx in range(2):
            resp = self.client.post(
                "/api/v1/infer/window",
                json={
                    "stream_id": "cam_01",
                    "window_index": idx,
                    "frame_index": idx * 2,
                    "timestamp_sec": idx * 1.0,
                    "fire_score": 0.05,
                    "smoke_score": 0.80,
                },
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["decision"]["state"], "no_event")
            self.assertFalse(data["decision"]["alert_active"])
            self.assertEqual(data["decision"]["window_hits"], idx + 1)

        # 3rd hit -> confirmed SMOKE alert
        r3 = self.client.post(
            "/api/v1/infer/window",
            json={
                "stream_id": "cam_01",
                "window_index": 2,
                "frame_index": 4,
                "timestamp_sec": 2.0,
                "fire_score": 0.05,
                "smoke_score": 0.82,
            },
        )
        self.assertEqual(r3.status_code, 200)
        d3 = r3.json()
        self.assertEqual(d3["decision"]["state"], "smoke")
        self.assertTrue(d3["decision"]["alert_active"])
        self.assertEqual(d3["decision"]["alarm_duration_sec"], 5)
        self.assertEqual(d3["spatial_detections"][0]["class_name"], "smoke")
        self.assertIsNone(d3["temporal_scores"]["sigma"])

        # Isolated second stream stays NO_EVENT
        other = self.client.post(
            "/api/v1/infer/window",
            json={
                "stream_id": "cam_02",
                "window_index": 0,
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "fire_score": 0.05,
                "smoke_score": 0.10,
            },
        )
        self.assertEqual(other.status_code, 200)
        self.assertEqual(other.json()["decision"]["state"], "no_event")

        # Alerts endpoint filters cleanly
        alerts = self.client.get("/api/v1/alerts?stream_id=cam_01")
        self.assertEqual(alerts.status_code, 200)
        self.assertEqual(len(alerts.json()), 1)
        self.assertEqual(alerts.json()[0]["state"], "smoke")

        # Reset stream gate
        reset_resp = self.client.post("/api/v1/streams/cam_01/reset")
        self.assertEqual(reset_resp.status_code, 200)
        self.assertEqual(reset_resp.json()["state"], "no_event")

    def test_metrics_summary_and_validation(self) -> None:
        summary = self.client.get("/api/v1/metrics/summary")
        self.assertEqual(summary.status_code, 200)
        body = summary.json()
        self.assertIn("fah_ci_95", body)
        self.assertEqual(len(body["fah_ci_95"]), 2)

        bad = self.client.post(
            "/api/v1/infer/window",
            json={"stream_id": "cam_01", "fire_score": 1.5},
        )
        self.assertEqual(bad.status_code, 422)

    def test_websocket_stream_events(self) -> None:
        with self.client.websocket_connect(
            "/api/v1/streams/cam_ws/events"
        ) as ws:
            ws.send_json({"window_index": 0, "fire_score": 0.85, "smoke_score": 0.1})
            msg = ws.receive_json()
            self.assertEqual(msg["stream_id"], "cam_ws")
            self.assertEqual(msg["decision"]["window_hits"], 1)

            ws.send_json({"fire_score": 2.0})
            err = ws.receive_json()
            self.assertEqual(err["error"], "validation_error")


    def test_dynamic_streams_list_and_invalid_connect(self) -> None:
        streams = self.client.get("/api/v1/streams")
        self.assertEqual(streams.status_code, 200)
        self.assertEqual(streams.json(), [])

        scan = self.client.post("/api/v1/streams/scan")
        self.assertEqual(scan.status_code, 200)
        self.assertEqual(scan.json()["connected_count"], 0)

        bad_src = self.client.post(
            "/api/v1/streams/connect",
            json={"source": "nonexistent_video_file_12345.mp4"},
        )
        self.assertEqual(bad_src.status_code, 400)


if __name__ == "__main__":
    unittest.main()
