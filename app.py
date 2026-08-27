"""
=============================================================================
Autonomous Multi-Sensor Drone for Human Detection in Disaster Response
Module: app.py
Description: Production Flask web server and real-time processing pipeline.
             Manages threaded camera acquisition, YOLOv8 detection inference,
             PyMAVLink telemetry synchronization, MJPEG video streaming,
             and JSON telemetry REST API endpoints.
=============================================================================
"""

import os
import sys
import time
import signal
import logging
import threading
from typing import Generator, List, Dict, Any
from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np

import config
from mavlink_bridge import MAVLinkReceiver
from detect_engine import HumanDetector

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
        
        self.lock = threading.Lock()
        self.latest_frame_jpeg: bytes = b""
        self.target_history: List[Dict[str, Any]] = []
        self.current_detections: List[Dict[str, Any]] = []
        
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
        cv2.line(img, (x, 0), (x, h), (25, 30, 35), 1)
    for y in range(0, h, grid_size):
        cv2.line(img, (0, y), (w, y), (25, 30, 35), 1)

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
    cv2.putText(img, "DISASTER DRONE TACTICAL VISION", (cx - 160, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, status_msg, (cx - 150, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1, cv2.LINE_AA)
    cv2.putText(img, time.strftime("%Y-%m-%d %H:%M:%S"), (15, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1, cv2.LINE_AA)

    return img


def camera_capture_loop() -> None:
    """
    Dedicated background worker thread for camera acquisition, YOLOv8 inference,
    georeferenced coordinate estimation, and JPEG frame encoding.
    """
    logger.info("Starting threaded camera capture & detection loop...")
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
                # Generate synthetic radar pattern while waiting for hardware camera
                fallback_frame = generate_fallback_frame()
                telemetry = state.mavlink.get_telemetry()
                annotated_frame, new_dets = state.detector.detect(fallback_frame, telemetry)
                
                _, jpeg_bytes = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY])
                with state.lock:
                    state.latest_frame_jpeg = jpeg_bytes.tobytes()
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

        # Run detection and calculate target coordinates
        annotated_frame, new_detections = state.detector.detect(frame, telemetry)

        # Encode frame to JPEG
        success, jpeg_buffer = cv2.imencode(
            '.jpg',
            annotated_frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY]
        )

        if success:
            with state.lock:
                state.latest_frame_jpeg = jpeg_buffer.tobytes()
                state.current_detections = new_detections
                
                # Append new detections to historical log (keeping latest MAX_TARGET_HISTORY)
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

        # Framerate throttle to match target FPS
        time.sleep(max(0.001, (1.0 / config.TARGET_FPS) - 0.01))

    if cap is not None and cap.isOpened():
        cap.release()
    logger.info("Camera capture thread terminated.")


# =============================================================================
# Flask Web Routes & API Endpoints
# =============================================================================

@app.route("/")
def index():
    """Renders the main tactical HUD disaster monitoring dashboard."""
    return render_template("index.html")


def video_stream_generator() -> Generator[bytes, None, None]:
    """Yields MJPEG multipart frame buffers to connected browser clients."""
    while state.is_running:
        with state.lock:
            frame_bytes = state.latest_frame_jpeg

        if frame_bytes:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        # Stream frame delay (~30 FPS output)
        time.sleep(1.0 / config.TARGET_FPS)


@app.route("/video_feed")
def video_feed():
    """MJPEG streaming endpoint for HTML <img> element."""
    return Response(
        video_stream_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/data")
@app.route("/api/telemetry")
def api_telemetry():
    """
    Returns real-time UAV telemetry, active targets, historical detection log,
    and system diagnostic metrics.
    """
    telemetry = state.mavlink.get_telemetry()
    with state.lock:
        data = {
            "status": "success",
            "system": {
                "fps": state.fps,
                "camera_connected": state.camera_active,
                "mavlink_connected": telemetry.get("connected", False),
                "uptime_sec": int(time.time() - state.start_time),
                "total_targets_detected": len(state.target_history)
            },
            "telemetry": telemetry,
            "current_detections": state.current_detections,
            "target_history": state.target_history
        }
    return jsonify(data)


@app.route("/api/clear_logs", methods=["POST", "GET"])
def api_clear_logs():
    """Clears the target detection history table."""
    with state.lock:
        state.target_history.clear()
        state.current_detections.clear()
    return jsonify({"status": "success", "message": "Target history cleared."})


# =============================================================================
# Graceful Process Management & Startup
# =============================================================================

def handle_shutdown(signum, frame):
    """Graceful shutdown handler for SIGINT (Ctrl+C) and SIGTERM."""
    logger.info("Shutdown signal received (%d). Cleaning up resources...", signum)
    state.is_running = False
    state.mavlink.stop()
    sys.exit(0)


def start_system():
    """Initializes telemetry receiver, camera worker, and starts the Flask server."""
    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    state.is_running = True

    # 1. Start MAVLink Telemetry Bridge
    state.mavlink.start()

    # 2. Start Camera Capture & Inference Worker Thread
    cam_thread = threading.Thread(target=camera_capture_loop, daemon=True, name="CameraWorker")
    cam_thread.start()

    logger.info("==================================================================")
    logger.info(" Autonomous Multi-Sensor Drone for Human Detection in Disaster   ")
    logger.info(" Flask Server running on: http://%s:%d", config.SERVER_HOST, config.SERVER_PORT)
    logger.info(" MAVLink listening on: %s", config.MAVLINK_CONNECTION_STRING)
    logger.info("==================================================================")

    # 3. Start Flask Web Server
    app.run(
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        debug=config.SERVER_DEBUG,
        threaded=True,
        use_reloader=False
    )


if __name__ == "__main__":
    start_system()
