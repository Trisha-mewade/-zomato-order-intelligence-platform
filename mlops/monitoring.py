from collections import deque
from threading import Lock

import numpy as np


class MonitoringMetrics:
    """Stores prediction counters, cancellation flags and latency values."""

    def __init__(self):
        self.lock = Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self.cancel_flags = deque(maxlen=100)
        self.latencies_ms = []

    def record_prediction(
        self,
        latency_ms,
        endpoint,
        flagged=None
    ):
        with self.lock:
            self.total_predictions += 1
            self.latencies_ms.append(float(latency_ms))

            if endpoint == "/predict/cancel-risk":
                self.cancel_flags.append(bool(flagged))

    def record_error(self, latency_ms):
        with self.lock:
            self.total_errors += 1
            self.latencies_ms.append(float(latency_ms))

    def reset(self):
        """Reset in-memory metrics before a fresh verification run."""
        with self.lock:
            self.total_predictions = 0
            self.total_errors = 0
            self.cancel_flags.clear()
            self.latencies_ms.clear()

    def snapshot(self):
        with self.lock:
            if self.cancel_flags:
                flagged_share = (
                    sum(self.cancel_flags) / len(self.cancel_flags)
                )
            else:
                flagged_share = None

            if self.latencies_ms:
                percentiles = np.percentile(
                    self.latencies_ms,
                    [50, 95, 99]
                )

                latency_distribution = {
                    "count": len(self.latencies_ms),
                    "p50_ms": float(percentiles[0]),
                    "p95_ms": float(percentiles[1]),
                    "p99_ms": float(percentiles[2])
                }
            else:
                latency_distribution = {
                    "count": 0,
                    "p50_ms": None,
                    "p95_ms": None,
                    "p99_ms": None
                }

            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_risk_observations": len(self.cancel_flags),
                "cancel_risk_flag_share": flagged_share,
                "latency_distribution": latency_distribution
            }


# Shared metrics instance used by the API.
metrics = MonitoringMetrics()