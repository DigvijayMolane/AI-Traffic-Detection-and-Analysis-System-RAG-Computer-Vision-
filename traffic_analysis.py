# traffic_analysis.py
# Maintain traffic stats and compute congestion level.

from collections import deque
import numpy as np
import time

class TrafficAnalyzer:
    def __init__(self, window_seconds=60, fps_assumed=10):
        """
        window_seconds: time window for rolling aggregation (seconds)
        fps_assumed: approximate frames per second to convert frames -> time
        """
        self.window_seconds = window_seconds
        self.fps_assumed = fps_assumed
        self.window_size = max(1, int(window_seconds * fps_assumed))
        # store vehicle counts per frame
        self.counts_window = deque(maxlen=self.window_size)
        self.frame_count = 0
        self.start_time = time.time()

    def update(self, detection_results):
        """
        detection_results: results_dict from VehicleDetector
        Returns stats dictionary:
         - total_vehicles_frame
         - avg_vehicles_per_frame (rolling)
         - vehicles_per_minute (approx)
         - congestion_level: "low"/"moderate"/"high"
         - uptime_seconds
         - frame_count
        """
        num_vehicles = len(detection_results.get("boxes", []))
        self.counts_window.append(num_vehicles)
        self.frame_count += 1
        uptime = int(time.time() - self.start_time)

        avg = float(np.mean(self.counts_window)) if len(self.counts_window) > 0 else 0.0
        # vehicles per minute estimate
        vpm = avg * self.fps_assumed * 60 / self.fps_assumed  # simplifies to avg * 60
        # congestion heuristic (tunable)
        if avg >= 8:
            congestion = "high"
        elif avg >= 3:
            congestion = "moderate"
        else:
            congestion = "low"

        stats = {
            "total_vehicles_frame": num_vehicles,
            "rolling_avg_vehicles": round(avg, 2),
            "vehicles_per_minute": int(avg * 60),
            "congestion_level": congestion,
            "uptime_seconds": uptime,
            "frame_count": self.frame_count
        }
        return stats
