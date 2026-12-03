import unittest
from fastapi.testclient import TestClient

from ml.aqi_calculator import compute_cpcb_aqi
from backend.main import app


class TestAeroNetANN(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_cpcb_good_and_severe(self):
        good = compute_cpcb_aqi({"pm25": 18, "pm10": 35, "no2": 20, "so2": 10, "co": 0.6, "o3": 30})
        self.assertEqual(good["category"], "Good")
        self.assertLessEqual(good["cpcb_aqi"], 50)

        severe = compute_cpcb_aqi({"pm25": 310, "pm10": 460, "no2": 190, "so2": 90, "co": 4.5, "o3": 60})
        self.assertEqual(severe["category"], "Severe")
        self.assertGreaterEqual(severe["cpcb_aqi"], 401)

    def test_health_and_metrics(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["model_loaded"])

        m = self.client.get("/api/metrics")
        self.assertEqual(m.status_code, 200)
        self.assertIn("test_metrics", m.json())

    def test_predict_valid_and_invalid_bounds(self):
        payload = {
            "pm25": 115, "pm10": 210, "no2": 68, "so2": 22, "co": 1.8, "o3": 48,
            "temp_c": 19, "humidity_pct": 78, "wind_kmh": 3.5, "hour": 22
        }
        r = self.client.post("/api/predict", json=payload)
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertGreaterEqual(body["ann_predicted_aqi"], 0.0)
        self.assertLessEqual(body["ann_predicted_aqi"], 500.0)
        self.assertEqual(len(body["ann_class_probabilities"]), 6)

        bad = dict(payload, pm25=-10)
        r_bad = self.client.post("/api/predict", json=bad)
        self.assertEqual(r_bad.status_code, 422)


if __name__ == "__main__":
    unittest.main()
