"""
=============================================================================
Autonomous Multi-Sensor Drone for Human Detection in Disaster Response
Module: app.py
Description: Production Flask web server and multi-sensor real-time processing pipeline.
             Synchronizes optical YOLOv8 person detection, LWIR thermal heat signature
             tracking, MEMS microphone array TDOA beamforming, RF/BLE probe sniffer,
             MAVLink telemetry, and Bayesian multi-sensor fusion probability estimation.
=============================================================================
"""

import os
import sys
import time
import signal
import logging
import threading
import webbrowser
import io
import csv
from typing import Generator, List, Dict, Any
from flask import Flask, render_template, Response, jsonify, request, make_response
import cv2
import numpy as np

import config
from mavlink_bridge import MAVLinkReceiver
from detect_engine import HumanDetector
from sensor_bridge import ThermalSubsystem, AcousticSubsystem, RFSubsystem, SensorFusionEngine

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("DisasterDroneApp")

# Initialize Flask application
app = Flask(
    __name__,
    template_folder=str(config.TEMPLATES_DIR),
    static_folder=str(config.STATIC_DIR)
)

# Global Application State
class DroneSystemState:
    def __init__(self):
        self.mavlink = MAVLinkReceiver()
        self.detector = HumanDetector()
        self.thermal_subsystem = ThermalSubsystem()
        self.acoustic_subsystem = AcousticSubsystem()
        self.rf_subsystem = RFSubsystem()
        self.fusion_engine = SensorFusionEngine()
        
        self.lock = threading.Lock()
        self.latest_frame_jpeg: bytes = b""
        self.latest_thermal_jpeg: bytes = b""
        self.latest_thermal_data: Dict[str, Any] = {}
        self.latest_acoustic_data: Dict[str, Any] = {}
        self.latest_rf_data: Dict[str, Any] = {}
        self.latest_fusion_data: Dict[str, Any] = {}
        
        self.target_history: List[Dict[str, Any]] = []
        self.current_detections: List[Dict[str, Any]] = []
        self.pinned_waypoints: List[Dict[str, Any]] = []
        
        self.fps: float = 0.0
        self.frame_count: int = 0
        self.is_running: bool = False
        self.camera_active: bool = False
        self.start_time: float = time.time()

state = DroneSystemState()


def generate_fallback_frame(status_msg: str = "SEARCHING FOR OPTICAL SENSOR...") -> np.ndarray:
    """Generates an animated tactical standby pattern when no camera is detected."""
    img = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), dtype=np.uint8)
    h, w = img.shape[:2]

    # Grid background
    grid_size = 40
    for x in range(0, w, grid_size):
        cv2.line(img, (x, 0), (x, h), (20, 26, 32), 1)
    for y in range(0, h, grid_size):
        cv2.line(img, (0, y), (w, y), (20, 26, 32), 1)

    # Central Radar Reticle
    cx, cy = w // 2, h // 2
    cv2.circle(img, (cx, cy), 80, (0, 165, 255), 1)
    cv2.circle(img, (cx, cy), 140, (0, 100, 180), 1)
    cv2.line(img, (cx - 150, cy), (cx + 150, cy), (0, 100, 180), 1)
    cv2.line(img, (cx, cy - 150), (cx, cy + 150), (0, 100, 180), 1)

    # Pulsing scanner line
    t = time.time()
    angle = (t * 2.0) % (2 * np.pi)
    end_x = int(cx + 140 * np.cos(angle))
    end_y = int(cy + 140 * np.sin(angle))
    cv2.line(img, (cx, cy), (end_x, end_y), (0, 255, 255), 2)

    # Status text
    cv2.putText(img, "AERO-RESCUE TACTICAL VISION", (cx - 150, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 204), 2, cv2.LINE_AA)
    cv2.putText(img, status_msg, (cx - 150, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1, cv2.LINE_AA)
    cv2.putText(img, time.strftime("%Y-%m-%d %H:%M:%S"), (15, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1, cv2.LINE_AA)

    return img


def camera_capture_loop() -> None:
    """
    Dedicated background worker thread for camera acquisition, YOLOv8 inference,
    LWIR thermal rendering, MEMS acoustic simulation, RF beacon sniffing,
    multi-sensor fusion, and georeferenced coordinate estimation.
    """
    logger.info("Starting 4-modality multi-sensor threaded capture loop...")
    cap = None
    fps_timer = time.time()
    frames_in_interval = 0

    while state.is_running:
        # Camera Connection / Reconnection logic
        if cap is None or not cap.isOpened():
            state.camera_active = False
            logger.info("Opening VideoCapture on index %d...", config.CAMERA_INDEX)
            
            # On Windows, cv2.CAP_DSHOW or cv2.CAP_ANY; on Jetson Linux, CAP_V4L2 or GStreamer
            if sys.platform == "win32":
                cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(config.CAMERA_INDEX)

            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
                cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
                state.camera_active = True
                logger.info("Camera successfully connected at %dx%d @ %d FPS",
                            config.FRAME_WIDTH, config.FRAME_HEIGHT, config.TARGET_FPS)
            else:
                # Standby synthetic frames
                fallback_frame = generate_fallback_frame()
                telemetry = state.mavlink.get_telemetry()
                annotated_frame, new_dets = state.detector.detect(fallback_frame, telemetry)
                
                thermal_data = state.thermal_subsystem.get_telemetry(new_dets)
                acoustic_data = state.acoustic_subsystem.get_telemetry(new_dets, telemetry.get("heading_deg", 0.0))
                rf_data = state.rf_subsystem.get_telemetry(new_dets)
                fusion_data = state.fusion_engine.calculate_fusion(new_dets, thermal_data, acoustic_data, rf_data)
                thermal_frame = state.thermal_subsystem.render_thermal_frame(fallback_frame, thermal_data, new_dets)
                
                _, jpeg_bytes = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY])
                _, thermal_bytes = cv2.imencode('.jpg', thermal_frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY])
                
                with state.lock:
                    state.latest_frame_jpeg = jpeg_bytes.tobytes()
                    state.latest_thermal_jpeg = thermal_bytes.tobytes()
                    state.latest_thermal_data = thermal_data
                    state.latest_acoustic_data = acoustic_data
                    state.latest_rf_data = rf_data
                    state.latest_fusion_data = fusion_data
                time.sleep(0.5)
                continue

        ret, frame = cap.read()
        if not ret or frame is None:
            logger.warning("Camera read error or frame dropped. Attempting reconnect...")
            state.camera_active = False
            cap.release()
            cap = None
            time.sleep(0.5)
            continue

        # Resize if dimensions do not match target resolution
        if frame.shape[1] != config.FRAME_WIDTH or frame.shape[0] != config.FRAME_HEIGHT:
            frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))

        # Retrieve current UAV telemetry
        telemetry = state.mavlink.get_telemetry()

        # 1. Optical YOLOv8 Detection & Georeferencing
        annotated_frame, new_detections = state.detector.detect(frame, telemetry)

        # 2. LWIR Thermal Sensor Telemetry & Rendering
        thermal_data = state.thermal_subsystem.get_telemetry(new_detections)
        thermal_frame = state.thermal_subsystem.render_thermal_frame(frame, thermal_data, new_detections)

        # 3. MEMS Microphone Array Acoustic Telemetry
        uav_heading = telemetry.get("heading_deg", config.DEFAULT_TELEMETRY["heading_deg"])
        acoustic_data = state.acoustic_subsystem.get_telemetry(new_detections, uav_heading)

        # 4. RF / Wireless Signal Detector Telemetry
        rf_data = state.rf_subsystem.get_telemetry(new_detections)

        # 5. Multi-Sensor Fusion Calculation: P(H) = f(V, T, A, W)
        fusion_data = state.fusion_engine.calculate_fusion(new_detections, thermal_data, acoustic_data, rf_data)

        # 6. Enrich Detection Records with Cross-Modal Metrics
        for det in new_detections:
            det["rgb_conf"] = det.get("confidence", 0.0)
            det["thermal_conf"] = thermal_data["thermal_confidence"]
            det["thermal_temp_c"] = thermal_data["max_temp_c"]
            det["acoustic_conf"] = acoustic_data["acoustic_confidence"]
            det["acoustic_sound"] = acoustic_data["detected_sound_type"]
            det["rf_conf"] = rf_data["rf_confidence"]
            det["rf_rssi_dbm"] = rf_data["rssi_dbm"]
            det["fusion_prob"] = fusion_data["fusion_probability"]
            det["fusion_percentage"] = fusion_data["fusion_percentage"]
            det["threat_level"] = fusion_data["threat_level"]

        # 7. Encode Frames
        success_rgb, jpeg_rgb = cv2.imencode(
            '.jpg',
            annotated_frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY]
        )

        success_therm, jpeg_therm = cv2.imencode(
            '.jpg',
            thermal_frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY]
        )

        if success_rgb and success_therm:
            with state.lock:
                state.latest_frame_jpeg = jpeg_rgb.tobytes()
                state.latest_thermal_jpeg = jpeg_therm.tobytes()
                state.latest_thermal_data = thermal_data
                state.latest_acoustic_data = acoustic_data
                state.latest_rf_data = rf_data
                state.latest_fusion_data = fusion_data
                state.current_detections = new_detections
                
                # Append new detections to historical log
                for det in new_detections:
                    state.target_history.insert(0, det)
                if len(state.target_history) > config.MAX_TARGET_HISTORY:
                    state.target_history = state.target_history[:config.MAX_TARGET_HISTORY]

        # Calculate live FPS
        frames_in_interval += 1
        elapsed = time.time() - fps_timer
        if elapsed >= 1.0:
            with state.lock:
                state.fps = round(frames_in_interval / elapsed, 1)
            frames_in_interval = 0
            fps_timer = time.time()

        time.sleep(max(0.001, (1.0 / config.TARGET_FPS) - 0.01))

    if cap is not None and cap.isOpened():
        cap.release()
    logger.info("Multi-sensor capture thread terminated.")


# =============================================================================
# Flask Web Routes & API Endpoints
# =============================================================================

@app.route("/")
def index():
    """Renders the main tactical multi-sensor disaster monitoring dashboard."""
    return render_template("index.html")


def video_stream_generator() -> Generator[bytes, None, None]:
    """Yields MJPEG multipart frame buffers for primary RGB camera stream."""
    while state.is_running:
        with state.lock:
            frame_bytes = state.latest_frame_jpeg

        if frame_bytes:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(1.0 / config.TARGET_FPS)


def thermal_stream_generator() -> Generator[bytes, None, None]:
    """Yields MJPEG multipart frame buffers for secondary LWIR thermal stream."""
    while state.is_running:
        with state.lock:
            frame_bytes = state.latest_thermal_jpeg

        if frame_bytes:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(1.0 / config.TARGET_FPS)


@app.route("/video_feed")
def video_feed():
    """MJPEG streaming endpoint for live RGB optical camera feed."""
    return Response(
        video_stream_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/thermal_feed")
def thermal_feed():
    """MJPEG streaming endpoint for simulated LWIR thermal feed."""
    return Response(
        thermal_stream_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/data")
@app.route("/api/telemetry")
def api_telemetry():
    """
    Returns unified real-time multi-sensor telemetry payload:
    All 4 modalities (Optical, Thermal, Acoustic, RF), Bayesian Fusion P(H),
    Battery / Power status, Mission timer, and Survivor logs.
    """
    telemetry = state.mavlink.get_telemetry()
    uptime = int(time.time() - state.start_time)
    hours, rem = divmod(uptime, 3600)
    minutes, seconds = divmod(rem, 60)
    mission_time_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    # Battery simulation (slow, realistic discharge)
    batt_pct = max(15, round(config.BATTERY_INITIAL_PCT - (uptime * 0.01), 1))
    batt_volts = round(20.0 + 2.2 * (batt_pct / 100.0), 1)

    with state.lock:
        data = {
            "status": "success",
            "mission": {
                "armed": telemetry.get("armed", True),
                "flight_mode": telemetry.get("flight_mode", "SIMULATED"),
                "mission_time": mission_time_str,
                "uptime_sec": uptime,
                "battery_pct": batt_pct,
                "battery_volts": batt_volts,
                "current_draw_a": 13.8,
                "total_targets_detected": len(state.target_history),
                "pinned_waypoints_count": len(state.pinned_waypoints)
            },
            "system": {
                "fps": state.fps,
                "camera_connected": state.camera_active,
                "mavlink_connected": telemetry.get("connected", False),
            },
            "telemetry": telemetry,
            "thermal": state.latest_thermal_data or {
                "status": "NORMAL SCANNING",
                "ambient_temp_c": config.THERMAL_AMBIENT_BASE_C,
                "max_temp_c": config.THERMAL_AMBIENT_BASE_C + 2.0,
                "delta_temp_c": 2.0,
                "thermal_confidence": 0.05,
                "thermal_anomaly_flag": False,
                "spot_pixel": [320, 240]
            },
            "acoustic": state.latest_acoustic_data or {
                "status": "LISTENING",
                "decibel_level_db": config.ACOUSTIC_NOISE_FLOOR_DB,
                "detected_sound_type": "None (Ambient Noise)",
                "sound_direction_deg": 90.0,
                "acoustic_confidence": 0.05,
                "spectrum_bars": [12, 18, 15, 10, 8, 14, 11, 9]
            },
            "rf": state.latest_rf_data or {
                "status": "SCANNING BEACONS",
                "rssi_dbm": config.RF_NOISE_FLOOR_DBM,
                "devices_detected": 0,
                "frequency_band": config.RF_FREQUENCY_BANDS,
                "rf_confidence": 0.05,
                "beacon_tag": "No Probing Devices in Range"
            },
            "fusion": state.latest_fusion_data or {
                "fusion_probability": 0.05,
                "fusion_percentage": 5,
                "threat_level": "SEARCH SECTOR CLEAR",
                "threat_color": "green",
                "contributions": {"visual": 0.0, "thermal": 0.05, "acoustic": 0.05, "rf": 0.05}
            },
            "current_detections": state.current_detections,
            "target_history": state.target_history,
            "pinned_waypoints": state.pinned_waypoints
        }
    return jsonify(data)


@app.route("/api/mark_waypoint", methods=["POST"])
def api_mark_waypoint():
    """Marks a detected target coordinate as an active rescue waypoint."""
    payload = request.get_json() or {}
    target_id = payload.get("id")
    with state.lock:
        for det in state.target_history:
            if det.get("id") == target_id:
                if det not in state.pinned_waypoints:
                    state.pinned_waypoints.append(det)
                    return jsonify({"status": "success", "message": f"Waypoint for Target #{target_id} pinned to flight plan."})
    return jsonify({"status": "error", "message": "Target not found or already pinned."})


@app.route("/api/export_logs", methods=["GET"])
def api_export_logs():
    """Exports all logged survivor detection events into a downloadable CSV."""
    with state.lock:
        history = list(state.target_history)

    si = io.StringIO()
    cw = csv.writer(si)
    cw.writerow(["Target ID", "Timestamp", "Latitude", "Longitude", "Optical Conf", "Thermal Max (C)", "Acoustic Type", "RF RSSI (dBm)", "Fusion P(H)", "Offset Distance (m)"])
    
    for row in history:
        cw.writerow([
            row.get("id"),
            row.get("timestamp"),
            row.get("target_lat"),
            row.get("target_lon"),
            row.get("rgb_conf", row.get("confidence")),
            row.get("thermal_temp_c"),
            row.get("acoustic_sound"),
            row.get("rf_rssi_dbm"),
            row.get("fusion_prob"),
            row.get("distance_m")
        ])

    output = make_response(si.getvalue())
    output.headers["Content-Disposition"] = "attachment; filename=SAR_UAV_Survivor_Mission_Logs.csv"
    output.headers["Content-type"] = "text/csv"
    return output


@app.route("/api/clear_logs", methods=["POST", "GET"])
def api_clear_logs():
    """Clears the target detection history table."""
    with state.lock:
        state.target_history.clear()
        state.current_detections.clear()
        state.pinned_waypoints.clear()
    return jsonify({"status": "success", "message": "Target history and waypoints cleared."})


# =============================================================================
# Graceful Process Management & Startup
# =============================================================================

def handle_shutdown(signum, frame):
    """Graceful shutdown handler for SIGINT (Ctrl+C) and SIGTERM."""
    logger.info("Shutdown signal received (%d). Cleaning up resources...", signum)
    state.is_running = False
    state.mavlink.stop()
    sys.exit(0)


def open_browser():
    """Waits for Flask server to initialize and automatically opens default browser."""
    url = f"http://127.0.0.1:{config.SERVER_PORT}"
    logger.info("Opening tactical dashboard in default web browser: %s", url)
    webbrowser.open(url)


def start_system():
    """Initializes telemetry receiver, multi-sensor worker, and starts the Flask server."""
    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    state.is_running = True

    # 1. Start MAVLink Telemetry Bridge
    state.mavlink.start()

    # 2. Start Multi-Sensor Capture & Inference Worker Thread
    cam_thread = threading.Thread(target=camera_capture_loop, daemon=True, name="MultiSensorWorker")
    cam_thread.start()

    logger.info("==================================================================")
    logger.info(" AERO-RESCUE TACTICAL COMMAND | AUTONOMOUS MULTI-SENSOR SAR UAV  ")
    logger.info(" Dashboard: http://%s:%d", config.SERVER_HOST, config.SERVER_PORT)
    logger.info(" Subsystems: [1] RGB/YOLO [2] LWIR Thermal [3] Acoustic [4] RF   ")
    logger.info(" MAVLink listening on: %s", config.MAVLINK_CONNECTION_STRING)
    logger.info("==================================================================")

    # 3. Automatically open web dashboard in default browser after 1.5s
    threading.Timer(1.5, open_browser).start()

    # 4. Start Flask Web Server
    app.run(
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        debug=config.SERVER_DEBUG,
        threaded=True,
        use_reloader=False
    )


if __name__ == "__main__":
    start_system()
