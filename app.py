# app.py
import streamlit as st
import cv2
import tempfile
import time
import os
from vehicle_detector import VehicleDetector
from traffic_analysis import TrafficAnalyzer
from rag_analysis import RAGAnalyzer
from utils import log_stats_csv

st.set_page_config(page_title="AI Traffic Detection & Analysis", layout="wide")

st.title("🚦 AI-Powered Real-Time Traffic Detection & Analysis System (RAG + CV)")

# Sidebar options
st.sidebar.header("Select Input Source")
option = st.sidebar.radio("Choose input method:", ["📷 Live Webcam", "🎞️ Upload Video"])

# Initialize analyzers
analyzer = TrafficAnalyzer(window_seconds=60, fps_assumed=10)
rag = RAGAnalyzer(use_langchain=False)

# Ensure directories exist
os.makedirs("data", exist_ok=True)
os.makedirs("data/uploads", exist_ok=True)

def process_video(source):
    detector = VehicleDetector(source=source, show=False)
    frame_placeholder = st.empty()
    info_placeholder = st.empty()
    start_time = time.time()

    for frame, results in detector.run_detection():
        stats = analyzer.update(results)
        insight = None

        # Show every nth frame
        annotated = results["annotated"]
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(annotated, channels="RGB")

        info_placeholder.markdown(f"""
        **Frame:** {stats['frame_count']}  
        **Vehicles (Current Frame):** {stats['total_vehicles_frame']}  
        **Rolling Avg Vehicles:** {stats['rolling_avg_vehicles']}  
        **Congestion Level:** :{ 'red_circle:' if stats['congestion_level']=='high' else ('yellow_circle:' if stats['congestion_level']=='moderate' else 'green_circle:') } **{stats['congestion_level'].capitalize()}**  
        **Uptime:** {stats['uptime_seconds']} seconds
        """)

        log_stats_csv("data/traffic_log.csv", stats)

        # Generate RAG insight every 150 frames
        if stats['frame_count'] % 150 == 0:
            insight = rag.generate_insight(stats)
            with st.expander("🧠 AI Insight"):
                st.write(insight)

        if stats['frame_count'] > 1000:  # stop after ~1000 frames to prevent infinite loop
            break

# Webcam Option
if option == "📷 Live Webcam":
    st.info("Using Live Webcam. Click below to start.")
    if st.button("▶️ Start Detection"):
        process_video(0)

# Upload Video Option
elif option == "🎞️ Upload Video":
    uploaded_file = st.file_uploader("Upload a traffic video file", type=["mp4", "avi", "mov"])
    if uploaded_file is not None:
        temp_path = os.path.join("data/uploads", uploaded_file.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())
        st.success("Video uploaded successfully!")

        if st.button("▶️ Start Detection"):
            process_video(temp_path)

st.markdown("---")
st.caption("Built by Digvijay ⚡ using YOLOv8 + Streamlit + AI Insights (RAG)")
