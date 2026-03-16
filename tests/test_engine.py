"""Tests for the anomaly detection engine."""
import numpy as np
import pytest
from src.detection.engine import (
    AnomalyDetectionEngine, AnomalyMethod, DetectorConfig,
    IsolationForestDetector, StatisticalDetector,
)


@pytest.fixture
def normal_data():
    rng = np.random.default_rng(42)
    return rng.normal(0, 1, (500, 10)).astype(np.float32)


@pytest.fixture
def data_with_anomalies(normal_data):
    rng = np.random.default_rng(99)
    anomalies = rng.normal(10, 1, (25, 10)).astype(np.float32)   # 5% contamination
    return np.vstack([normal_data, anomalies])


class TestIsolationForestDetector:
    def test_scores_in_range(self, normal_data):
        det = IsolationForestDetector(DetectorConfig())
        det.fit(normal_data)
        scores = det.score(normal_data)
        assert scores.min() >= 0.0
        assert scores.max() <= 1.0

    def test_anomalies_score_higher(self, normal_data):
        rng = np.random.default_rng(0)
        anomalies = rng.normal(15, 0.1, (10, 10)).astype(np.float32)
        det = IsolationForestDetector(DetectorConfig())
        det.fit(normal_data)
        norm_mean = det.score(normal_data).mean()
        anom_mean = det.score(anomalies).mean()
        assert anom_mean > norm_mean, "Anomalies should score higher"


class TestStatisticalDetector:
    def test_fit_stores_stats(self, normal_data):
        det = StatisticalDetector(DetectorConfig())
        det.fit(normal_data)
        assert det._means is not None
        assert det._stds is not None

    def test_extreme_values_flagged(self, normal_data):
        det = StatisticalDetector(DetectorConfig())
        det.fit(normal_data)
        extreme = np.full((5, 10), 100.0, dtype=np.float32)
        scores = det.score(extreme)
        assert scores.mean() > 0.8


class TestAnomalyDetectionEngine:
    def test_fit_and_detect(self, data_with_anomalies):
        engine = AnomalyDetectionEngine(DetectorConfig(anomaly_threshold=0.7))
        engine.fit(data_with_anomalies[:500])
        result = engine.detect(data_with_anomalies)
        assert result.n_anomalies > 0
        assert 0 < result.anomaly_rate < 1.0
        assert result.latency_ms > 0

    def test_known_anomalies_detected(self, normal_data):
        rng = np.random.default_rng(7)
        anomalies = rng.normal(20, 0.1, (10, 10)).astype(np.float32)
        engine = AnomalyDetectionEngine(DetectorConfig(
            method=AnomalyMethod.ISOLATION_FOREST,
            anomaly_threshold=0.7,
        ))
        engine.fit(normal_data)
        result = engine.detect(anomalies)
        detection_rate = result.n_anomalies / len(anomalies)
        assert detection_rate >= 0.8, f"Detection rate {detection_rate:.0%} below 80%"

    def test_save_load_roundtrip(self, normal_data, tmp_path):
        engine = AnomalyDetectionEngine()
        engine.fit(normal_data)
        engine.save(str(tmp_path))
        loaded = AnomalyDetectionEngine.load(str(tmp_path))
        orig   = engine.score(normal_data)
        loaded_scores = loaded.score(normal_data)
        np.testing.assert_allclose(orig, loaded_scores, rtol=1e-5)

    def test_unfitted_raises(self, normal_data):
        engine = AnomalyDetectionEngine()
        with pytest.raises(RuntimeError, match="fit"):
            engine.score(normal_data)
