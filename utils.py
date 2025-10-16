# utils.py
import csv
import os
from datetime import datetime

def log_stats_csv(path, stats):
    header = ["timestamp", "frame_count", "total_vehicles_frame", "rolling_avg_vehicles", "vehicles_per_minute", "congestion_level", "uptime_seconds"]
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(header)
        row = [datetime.now().isoformat(), stats.get("frame_count"), stats.get("total_vehicles_frame"),
               stats.get("rolling_avg_vehicles"), stats.get("vehicles_per_minute"),
               stats.get("congestion_level"), stats.get("uptime_seconds")]
        writer.writerow(row)
