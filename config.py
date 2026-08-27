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
# Flask Web Server & Stream Configuration
# =============================================================================
SERVER_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("FLASK_PORT", 5000))
SERVER_DEBUG = False
JPEG_QUALITY = 80               # MJPEG compression quality (1-100)
MAX_TARGET_HISTORY = 50         # Maximum number of logged detection events in memory
