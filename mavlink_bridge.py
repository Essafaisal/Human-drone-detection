"""
=============================================================================
Autonomous Multi-Sensor Drone for Human Detection in Disaster Response
Module: mavlink_bridge.py
Description: Thread-safe PyMAVLink receiver and telemetry interface.
             Maintains a non-blocking background connection to Pixhawk /
             ArduPilot via UDP/Serial, extracting live global position,
             attitude, flight modes, and health metrics with automatic fallback.
=============================================================================
"""

import time
import math
import logging
import threading
from typing import Dict, Any, Optional

try:
    from pymavlink import mavutil
except ImportError:
    mavutil = None

import config

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("MAVLinkBridge")

# Common ArduPilot Flight Mode Mapping (Copter)
ARDUPILOT_MODES = {
    0: "STABILIZE",
    1: "ACRO",
    2: "ALT_HOLD",
    3: "AUTO",
    4: "GUIDED",
    5: "LOITER",
    6: "RTL",
    7: "CIRCLE",
    9: "LAND",
    11: "DRIFT",
    13: "SPORT",
    14: "FLIP",
    15: "AUTOTUNE",
    16: "POSHOLD",
    17: "BRAKE",
    18: "THROW",
    19: "AVOID_ADSB",
    20: "GUIDED_NOGPS",
    21: "SMART_RTL",
    22: "FLOWHOLD",
    23: "FOLLOW",
    24: "ZIGZAG",
    25: "SYSTEMID",
    26: "AUTOROTATE",
    27: "AUTO_RTL",
}


class MAVLinkReceiver:
    """
    Thread-safe MAVLink telemetry bridge.
    
    Spawns a background daemon thread that continuously listens for MAVLink
    packets from ArduPilot/PX4 over UDP (e.g., forwarded from Mission Planner)
    or direct serial connection.
    """

    def __init__(self, connection_string: str = config.MAVLINK_CONNECTION_STRING, baudrate: int = config.MAVLINK_BAUDRATE):
        self.connection_string = connection_string
        self.baudrate = baudrate
        
        self._master: Optional[Any] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Live telemetry state initialized with safe fallback values
        self._telemetry: Dict[str, Any] = config.DEFAULT_TELEMETRY.copy()
        self._last_heartbeat_time: float = 0.0
        self._last_msg_time: float = 0.0

    def start(self) -> None:
        """Starts the background MAVLink listener daemon thread."""
        if self._running:
            logger.warning("MAVLink listener thread is already running.")
            return

        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="MAVLinkWorker")
        self._thread.start()
        logger.info("MAVLink listener daemon thread started for connection: %s", self.connection_string)

    def stop(self) -> None:
        """Signals the background listener thread to stop and closes connection."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        if self._master:
            try:
                self._master.close()
            except Exception as e:
                logger.error("Error closing MAVLink connection: %s", e)
            self._master = None

        logger.info("MAVLink listener stopped.")

    def _connect(self) -> bool:
        """Establishes or re-establishes connection using pymavlink mavutil."""
        if mavutil is None:
            logger.error("pymavlink library is not installed. Telemetry will run in offline fallback mode.")
            return False

        try:
            logger.info("Attempting MAVLink connection to %s ...", self.connection_string)
            self._master = mavutil.mavlink_connection(
                self.connection_string,
                baud=self.baudrate,
                autoreconnect=True
            )
            return True
        except Exception as e:
            logger.warning("Failed to open MAVLink port (%s): %s", self.connection_string, e)
            self._master = None
            return False

    def _worker_loop(self) -> None:
        """Background daemon loop polling incoming MAVLink packets."""
        while self._running:
            if self._master is None:
                connected = self._connect()
                if not connected:
                    time.sleep(2.0)
                    continue

            try:
                # Non-blocking or short timeout message read
                msg = self._master.recv_match(blocking=True, timeout=0.5)

                current_time = time.time()

                if msg is None:
                    # Fallback / Simulation mode when no MAVLink heartbeat is detected
                    if (current_time - self._last_heartbeat_time) > config.MAVLINK_TIMEOUT_SEC:
                        with self._lock:
                            self._telemetry["connected"] = False
                            self._telemetry["flight_mode"] = "SIMULATED"
                            # Realistic micro-variations for testing UAV telemetry
                            sim_t = current_time
                            base_lat = config.DEFAULT_TELEMETRY["lat"]
                            base_lon = config.DEFAULT_TELEMETRY["lon"]
                            base_alt = config.DEFAULT_TELEMETRY["alt_rel_m"]
                            base_hdg = config.DEFAULT_TELEMETRY["heading_deg"]
                            
                            self._telemetry["lat"] = round(base_lat + 0.000004 * math.sin(sim_t * 0.4), 7)
                            self._telemetry["lon"] = round(base_lon + 0.000004 * math.cos(sim_t * 0.3), 7)
                            self._telemetry["alt_rel_m"] = round(base_alt + 0.15 * math.sin(sim_t * 0.8), 2)
                            self._telemetry["heading_deg"] = round((base_hdg + 0.8 * math.sin(sim_t * 0.2)) % 360.0, 1)
                            self._telemetry["pitch_deg"] = round(0.5 * math.sin(sim_t * 0.6), 2)
                            self._telemetry["roll_deg"] = round(0.5 * math.cos(sim_t * 0.7), 2)
                            self._telemetry["armed"] = True
                            self._telemetry["satellites_visible"] = 14
                    continue

                msg_type = msg.get_type()
                self._last_msg_time = current_time

                # 1. HEARTBEAT
                if msg_type == "HEARTBEAT":
                    self._last_heartbeat_time = current_time
                    mode_id = msg.custom_mode
                    flight_mode = ARDUPILOT_MODES.get(mode_id, f"MODE_{mode_id}")
                    armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)

                    with self._lock:
                        self._telemetry["connected"] = True
                        self._telemetry["flight_mode"] = flight_mode
                        self._telemetry["armed"] = armed

                # 2. GLOBAL_POSITION_INT (Latitude, Longitude, Altitude, Velocities)
                elif msg_type == "GLOBAL_POSITION_INT":
                    # lat/lon in 1e7 degrees, relative_alt in mm, heading in cdeg
                    lat_deg = msg.lat / 1e7
                    lon_deg = msg.lon / 1e7
                    alt_rel_m = msg.relative_alt / 1000.0
                    heading_deg = msg.hdg / 100.0 if msg.hdg != 65535 else self._telemetry.get("heading_deg", 0.0)
                    vx = msg.vx / 100.0
                    vy = msg.vy / 100.0
                    vz = msg.vz / 100.0

                    with self._lock:
                        # Only update lat/lon if non-zero (GPS lock acquired)
                        if abs(lat_deg) > 0.001 and abs(lon_deg) > 0.001:
                            self._telemetry["lat"] = round(lat_deg, 7)
                            self._telemetry["lon"] = round(lon_deg, 7)
                        self._telemetry["alt_rel_m"] = max(0.0, round(alt_rel_m, 2))
                        self._telemetry["heading_deg"] = round(heading_deg, 1)
                        self._telemetry["vx"] = round(vx, 2)
                        self._telemetry["vy"] = round(vy, 2)
                        self._telemetry["vz"] = round(vz, 2)

                # 3. ATTITUDE (Roll, Pitch, Yaw)
                elif msg_type == "ATTITUDE":
                    # Angles arrive in radians; convert to degrees
                    roll_deg = math.degrees(msg.roll)
                    pitch_deg = math.degrees(msg.pitch)
                    yaw_deg = math.degrees(msg.yaw)
                    if yaw_deg < 0:
                        yaw_deg += 360.0

                    with self._lock:
                        self._telemetry["roll_deg"] = round(roll_deg, 2)
                        self._telemetry["pitch_deg"] = round(pitch_deg, 2)
                        # If GLOBAL_POSITION_INT heading wasn't present, use attitude yaw
                        if self._telemetry.get("heading_deg", 0.0) == 0.0:
                            self._telemetry["heading_deg"] = round(yaw_deg, 1)

                # 4. GPS_RAW_INT (Satellite count, Fix type)
                elif msg_type == "GPS_RAW_INT":
                    with self._lock:
                        self._telemetry["satellites_visible"] = getattr(msg, "satellites_visible", 0)

            except Exception as e:
                logger.error("Error reading MAVLink packet: %s", e)
                with self._lock:
                    self._telemetry["connected"] = False
                time.sleep(1.0)

    def get_telemetry(self) -> Dict[str, Any]:
        """
        Thread-safe getter returning a snapshot of the latest UAV telemetry.
        If connection has been lost or no packets have arrived, returns safe fallback values.
        
        :return: Dictionary containing lat, lon, alt_rel_m, heading_deg, pitch_deg, roll_deg, etc.
        """
        with self._lock:
            data = self._telemetry.copy()
            # Double check freshness
            if (time.time() - self._last_heartbeat_time) > config.MAVLINK_TIMEOUT_SEC:
                data["connected"] = False
            return data


# Module self-test when run directly
if __name__ == "__main__":
    print("[*] Initializing standalone MAVLink receiver test...")
    receiver = MAVLinkReceiver()
    receiver.start()
    try:
        for _ in range(5):
            time.sleep(1.0)
            telemetry = receiver.get_telemetry()
            print(f"[Telemetry Snapshot] Connected: {telemetry['connected']} | Mode: {telemetry['flight_mode']} | Lat: {telemetry['lat']}, Lon: {telemetry['lon']}, Alt: {telemetry['alt_rel_m']}m, Hdg: {telemetry['heading_deg']} deg")
    finally:
        receiver.stop()
        print("[*] Receiver test finished.")
