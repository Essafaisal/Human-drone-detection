"""
=============================================================================
Autonomous Multi-Sensor Drone for Human Detection in Disaster Response
Module: config.py
Description: Centralized configuration parameters for MAVLink telemetry,
             optical sensors, YOLOv8 inference, georeferencing, and Flask server.
=============================================================================
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

# =============================================================================
# MAVLink Telemetry Configuration
# =============================================================================
# UDP connection string forwarded from Mission Planner / QGroundControl / SITL
# Standard Mission Planner UDP output is 127.0.0.1:14550
MAVLINK_CONNECTION_STRING = os.getenv("MAVLINK_CONNECTION", "udpin:127.0.0.1:14550")
MAVLINK_BAUDRATE = int(os.getenv("MAVLINK_BAUD", 115200))
MAVLINK_TIMEOUT_SEC = 2.0  # Time before telemetry is considered stale

# Default Fallback Telemetry (Used when MAVLink connection is offline or in simulation mode)
DEFAULT_TELEMETRY = {
    "lat": 34.0150000,          # Base Latitude (WGS-84 in decimal degrees)
    "lon": 72.6460000,          # Base Longitude (WGS-84 in decimal degrees)
    "alt_rel_m": 15.0,          # Relative altitude above ground level (AGL in meters)
    "heading_deg": 45.0,        # UAV Yaw / Compass Heading (0-360 deg, 0 = North)
    "pitch_deg": 0.0,           # UAV Pitch angle in degrees
    "roll_deg": 0.0,            # UAV Roll angle in degrees
    "vx": 0.0,                  # Velocity North (m/s)
    "vy": 0.0,                  # Velocity East (m/s)
    "vz": 0.0,                  # Velocity Down (m/s)
    "armed": True,              # Motors armed status
    "flight_mode": "SIMULATED", # Flight mode (SIMULATED, AUTO, GUIDED, LOITER, etc.)
    "connected": False,         # MAVLink heartbeat active status
    "satellites_visible": 14,   # Number of GPS satellites tracked
}

# =============================================================================
# Camera & Optical Sensor Configuration
# =============================================================================
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", 0))
FRAME_WIDTH = 640               # Horizontal resolution in pixels
FRAME_HEIGHT = 480              # Vertical resolution in pixels
TARGET_FPS = 30                 # Target capture framerate
CAMERA_WARMUP_SEC = 2.0         # Sensor warmup delay

# Camera Field of View (Standard Raspberry Pi Camera Module v2 / Jetson IMX219)
HFOV_DEG = 62.2                 # Horizontal Field of View in degrees
VFOV_DEG = 48.8                 # Vertical Field of View in degrees

# Default Gimbal / Camera Mount Pitch Angle
# 90.0 deg = Nadir (pointing vertically downwards towards the ground)
# 0.0 deg  = Forward-facing horizon
DEFAULT_GIMBAL_PITCH_DEG = 90.0

# =============================================================================
# YOLOv8 Deep Learning Inference Configuration
# =============================================================================
MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt")
CONFIDENCE_THRESHOLD = 0.50     # Detection confidence threshold (0.0 to 1.0)
NMS_IOU_THRESHOLD = 0.45        # Non-Maximum Suppression IoU threshold
TARGET_CLASS_ID = 0             # COCO Class 0 = 'person'
TARGET_CLASS_NAME = "person"
DEVICE = os.getenv("YOLO_DEVICE", "")  # "" for auto (CUDA if available, else CPU)

# =============================================================================
# Georeferencing Constants
# =============================================================================
EARTH_RADIUS_M = 6378137.0      # WGS-84 equatorial radius in meters
MIN_VALID_ALTITUDE_M = 0.5      # Minimum relative altitude AGL to perform ray-casting

# =============================================================================
# LWIR Thermal Sensor Subsystem Configuration (Simulated / FLIR Lepton)
# =============================================================================
THERMAL_AMBIENT_BASE_C = 22.5      # Typical ambient terrain temperature in Celsius
THERMAL_HUMAN_BODY_TEMP_C = 36.8   # Peak surface skin/clothing temperature in Celsius
THERMAL_ANOMALY_THRESHOLD_C = 31.0 # Minimum temperature above ambient to trigger hotspot alarm
THERMAL_COLORMAP = "INFERNO"       # Colormap for thermal visualization (INFERNO, JET, HOT)

# =============================================================================
# MEMS Microphone Array Subsystem Configuration (TDOA Acoustic Beamforming)
# =============================================================================
ACOUSTIC_NOISE_FLOOR_DB = 42.0     # Baseline environmental sound intensity in dB
ACOUSTIC_PEAK_SURVIVOR_DB = 72.0   # Acoustic trigger threshold for survivor speech/shout
ACOUSTIC_SOUND_TYPES = [
    "Speech/Shouting",
    "Tapping/Knocking",
    "Whistle",
    "Ambient Wind/Debris"
]

# =============================================================================
# RF / Wireless Signal Detector Configuration (BLE / Wi-Fi Probe Sniffer)
# =============================================================================
RF_NOISE_FLOOR_DBM = -85.0         # Baseline ambient RF noise level in dBm
RF_PEAK_SURVIVOR_DBM = -58.0       # Elevated RSSI when survivor mobile device is proximate
RF_FREQUENCY_BANDS = "2.4 GHz / 5.8 GHz"

# =============================================================================
# UAV Power & Battery Telemetry Configuration
# =============================================================================
BATTERY_CELLS = 6                  # 6S LiPo Battery
BATTERY_VOLTAGE_NOMINAL = 22.2     # Nominal voltage (V)
BATTERY_INITIAL_PCT = 88.0         # Starting battery percentage

# =============================================================================
# Multi-Sensor Fusion Weighting Configuration: P(H) = f(V, T, A, W)
# =============================================================================
FUSION_WEIGHT_VISUAL = 0.35        # Optical YOLOv8 Person Detection (35%)
FUSION_WEIGHT_THERMAL = 0.35       # LWIR Thermal Hotspot Anomaly (35%)
FUSION_WEIGHT_ACOUSTIC = 0.20      # MEMS Acoustic Array Signature (20%)
FUSION_WEIGHT_RF = 0.10            # RF/Wireless Wi-Fi/BLE Beacon Signature (10%)

# =============================================================================
# Flask Web Server & Stream Configuration
# =============================================================================
SERVER_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("FLASK_PORT", 5000))
SERVER_DEBUG = False
JPEG_QUALITY = 80               # MJPEG compression quality (1-100)
MAX_TARGET_HISTORY = 50         # Maximum number of logged detection events in memory
