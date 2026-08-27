# Autonomous Multi-Sensor Drone for Human Detection in Disaster Response

A production-ready, modular, and 100% offline computer vision and autonomy codebase for autonomous disaster response operations on NVIDIA Jetson Nano / Ground Control Station (GCS) laptops.

---

## System Architecture

```
disaster_drone_detection/
├── config.py              # Centralized configuration (MAVLink UDP, camera FOV, YOLO thresholds)
├── georeferencing.py      # Optical pinhole ray-casting & WGS-84 Earth coordinate estimation
├── mavlink_bridge.py      # Thread-safe PyMAVLink listener polling telemetry in background
├── detect_engine.py       # YOLOv8n inference pipeline targeting Class 0 (person) + HUD annotator
├── app.py                 # Multi-threaded Flask server with MJPEG streaming & Telemetry REST API
├── templates/
│   └── index.html         # 100% offline tactical HUD dashboard (no external CDNs)
├── static/
│   └── style.css          # High-contrast mission control dark theme styling
├── test_georeferencing.py # Unit test suite for georeferencing & ray-casting math
└── requirements.txt       # Dependencies
```

---

## Features

1. **PyMAVLink Autonomy Bridge**:
   - Background daemon thread listening over UDP (`udpin:127.0.0.1:14550`) or serial telemetry port.
   - Extracts real-time Latitude, Longitude, Altitude AGL, Heading/Yaw, Pitch, Roll, and Armed status.
   - Thread-safe state synchronization with automatic fallback values.

2. **Optical Ray-Casting Georeferencing Engine**:
   - Pinhole camera model with calibrated Horizontal ($62.2^\circ$) and Vertical ($48.8^\circ$) Field of View.
   - Projects 2D bounding box center pixels $(u, v)$ to 3D North-East-Down (NED) ground coordinates based on relative altitude ($h_{\text{AGL}}$) and camera gimbal depression angle ($90^\circ$ nadir).
   - Converts NED displacements $(\Delta N, \Delta E)$ to exact Earth WGS-84 geodetic coordinates (Target Latitude, Target Longitude).

3. **YOLOv8 Real-Time Person Detection**:
   - Fast inference using `yolov8n.pt` targeting Class 0 (`person`) at confidence threshold $\ge 0.50$.
   - Tactical HUD overlay with corner-bracket bounding boxes, center crosshair, target ID, confidence %, and estimated target GPS coordinates.

4. **100% Offline Flask Web Dashboard**:
   - Zero external CDNs or cloud dependencies (works on standalone ad-hoc Wi-Fi networks in disaster zones).
   - Threaded MJPEG video stream at `/video_feed`.
   - Real-time telemetry cards and scrollable target detection table auto-refreshing every 500 ms via `/api/telemetry`.
   - Integrated Web Audio API alert sound when new human targets are identified in the search sector.

---

## Installation & Setup

### 1. Install Dependencies
```bash
cd disaster_drone_detection
pip install -r requirements.txt
```

### 2. Configure Mission Planner MAVLink UDP Forwarding
1. Open **Mission Planner**.
2. Connect your Pixhawk / SITL drone.
3. Press **Ctrl + F** to open the *Temp / Diagnostic* menu.
4. Click **MAVLink** (Output).
5. Select **UDP Client** or **UDP Host** and enter port `14550` (or `127.0.0.1:14550`).
6. Click **Connect**.

### 3. Run the Application
```bash
python app.py
```

### 4. Access the Web Dashboard
Open your browser and navigate to:
```
http://127.0.0.1:5000
```
or from any laptop/tablet connected to the drone's local Wi-Fi:
```
http://<DRONE_LOCAL_IP>:5000
```

---

## Running Automated Math & Unit Tests
```bash
python test_georeferencing.py
```
