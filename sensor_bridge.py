"""
=============================================================================
Autonomous Multi-Sensor Drone for Human Detection in Disaster Response
Module: sensor_bridge.py
Description: Long-Wave Infrared (LWIR) Thermal Sensor & MEMS Microphone Array
             telemetry generators, pseudo-thermal colormap rendering,
             acoustic TDOA beamforming simulations, and Multi-Sensor Fusion.
=============================================================================
"""

import time
import math
import random
from typing import Dict, Any, List, Tuple, Optional
import cv2
import numpy as np

import config


class ThermalSubsystem:
    """
    Simulated LWIR Thermal Sensor (FLIR Lepton / Seek Thermal equivalent).
    Provides radiometric spot temperatures, hotspot detection, and thermal colormaps.
    """

    def __init__(self):
        self.base_ambient = config.THERMAL_AMBIENT_BASE_C
        self.human_body_temp = config.THERMAL_HUMAN_BODY_TEMP_C
        self.anomaly_threshold = config.THERMAL_ANOMALY_THRESHOLD_C

    def get_telemetry(self, visual_detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Computes real-time thermal telemetry correlated with optical YOLO detections.
        """
        t = time.time()
        # Ambient noise fluctuation
        ambient_temp = round(self.base_ambient + 0.3 * math.sin(t * 0.5) + random.uniform(-0.1, 0.1), 1)

        if visual_detections and len(visual_detections) > 0:
            # Human present -> Hotspot detected
            max_temp = round(self.human_body_temp + random.uniform(-0.4, 0.4), 1)
            confidence = round(min(0.98, 0.85 + 0.1 * random.uniform(0, 1)), 2)
            anomaly_flag = True
            status = "HOTSPOT DETECTED (LWIR 8-14um)"
            primary_det = visual_detections[0]
            spot_loc = primary_det.get("center_pixel", [config.FRAME_WIDTH // 2, config.FRAME_HEIGHT // 2])
        else:
            # Ambient background only
            max_temp = round(ambient_temp + 2.0 + 0.5 * math.cos(t * 0.4) + random.uniform(-0.2, 0.2), 1)
            confidence = round(max(0.02, 0.05 + 0.03 * math.sin(t * 0.3)), 2)
            anomaly_flag = False
            status = "SCANNING (Standby/LWIR)"
            spot_loc = [int(config.FRAME_WIDTH // 2 + 50 * math.sin(t * 0.5)),
                        int(config.FRAME_HEIGHT // 2 + 50 * math.cos(t * 0.5))]

        return {
            "status": status,
            "ambient_temp_c": ambient_temp,
            "max_temp_c": max_temp,
            "thermal_confidence": confidence,
            "thermal_anomaly_flag": anomaly_flag,
            "spot_pixel": [int(spot_loc[0]), int(spot_loc[1])],
            "emissivity": 0.98,
            "spectral_band": "8 - 14 um (LWIR)"
        }

    def render_thermal_frame(
        self,
        rgb_frame: Optional[np.ndarray],
        thermal_data: Dict[str, Any],
        visual_detections: List[Dict[str, Any]]
    ) -> np.ndarray:
        """
        Renders an Ironbow / Inferno pseudocolor thermal frame with HUD crosshairs,
        hotspot trackers, and temperature scale annotations.
        """
        w, h = config.FRAME_WIDTH, config.FRAME_HEIGHT

        if rgb_frame is not None and rgb_frame.size > 0:
            # Convert RGB frame to realistic pseudo-thermal image
            gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY)
            # Enhance contrast for thermal heat signatures
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            equalized = cv2.equalizeHist(blurred)
            
            # Boost brightness in regions where human bounding boxes are detected
            if visual_detections:
                for det in visual_detections:
                    bbox = det.get("bbox", [])
                    if len(bbox) == 4:
                        x1, y1, x2, y2 = bbox
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        equalized[y1:y2, x1:x2] = cv2.add(equalized[y1:y2, x1:x2], 50)

            thermal_img = cv2.applyColorMap(equalized, cv2.COLORMAP_INFERNO)
        else:
            # Fallback synthetic thermal canvas
            thermal_img = np.zeros((h, w, 3), dtype=np.uint8)
            thermal_img[:] = (30, 10, 10)

        # Draw Tactical Thermal HUD Overlay
        # 1. Hotspot Crosshair
        spot_x, spot_y = thermal_data["spot_pixel"]
        spot_x = max(20, min(w - 20, spot_x))
        spot_y = max(20, min(h - 20, spot_y))

        crosshair_color = (0, 255, 255) if thermal_data["thermal_anomaly_flag"] else (180, 180, 180)
        ch_len = 12
        cv2.line(thermal_img, (spot_x - ch_len, spot_y), (spot_x + ch_len, spot_y), crosshair_color, 1)
        cv2.line(thermal_img, (spot_x, spot_y - ch_len), (spot_x, spot_y + ch_len), crosshair_color, 1)
        cv2.circle(thermal_img, (spot_x, spot_y), 4, crosshair_color, 1)

        # Spot Temperature Badge
        temp_badge = f"{thermal_data['max_temp_c']:.1f} C"
        cv2.putText(thermal_img, temp_badge, (spot_x + 8, spot_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, crosshair_color, 1, cv2.LINE_AA)

        # 2. Top Banner
        overlay = thermal_img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 24), (10, 10, 15), -1)
        cv2.addWeighted(overlay, 0.75, thermal_img, 0.25, 0, thermal_img)

        banner_text = f"LWIR THERMAL | AMB: {thermal_data['ambient_temp_c']:.1f}C | MAX: {thermal_data['max_temp_c']:.1f}C"
        if thermal_data["thermal_anomaly_flag"]:
            banner_text += " | [!] HEAT ANOMALY"
        cv2.putText(thermal_img, banner_text, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 240, 255), 1, cv2.LINE_AA)

        # 3. Vertical Thermal Color Palette Bar (Right side)
        bar_w = 10
        bar_h = h - 60
        bar_x = w - 20
        bar_y = 35
        gradient = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape((bar_h, 1))
        palette_col = cv2.applyColorMap(np.tile(gradient, (1, bar_w)), cv2.COLORMAP_INFERNO)
        thermal_img[bar_y:bar_y + bar_h, bar_x:bar_x + bar_w] = palette_col
        cv2.rectangle(thermal_img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)

        cv2.putText(thermal_img, f"{thermal_data['max_temp_c']:.0f}C", (bar_x - 30, bar_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(thermal_img, f"{thermal_data['ambient_temp_c']:.0f}C", (bar_x - 30, bar_y + bar_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)

        return thermal_img


class AcousticSubsystem:
    """
    Simulated MEMS Microphone Array Subsystem.
    Performs TDOA (Time Difference of Arrival) acoustic source bearing estimation
    and decibel intensity classification.
    """

    def __init__(self):
        self.noise_floor_db = config.ACOUSTIC_NOISE_FLOOR_DB
        self.peak_db = config.ACOUSTIC_PEAK_SURVIVOR_DB
        self._current_bearing = 90.0

    def get_telemetry(self, visual_detections: List[Dict[str, Any]], uav_heading: float) -> Dict[str, Any]:
        """
        Computes acoustic sound level, classification tag, and TDOA bearing.
        """
        t = time.time()

        if visual_detections and len(visual_detections) > 0:
            # Human in vicinity -> Survivor acoustic emissions
            decibel = round(self.peak_db - 5.0 + 4.0 * math.sin(t * 1.5) + random.uniform(-1.5, 1.5), 1)
            sound_type = random.choice(["Speech/Shouting", "Tapping/Knocking", "Whistle"])
            confidence = round(min(0.95, 0.75 + 0.15 * random.uniform(0, 1)), 2)
            status = "AUDIO EVENT DETECTED (MEMS 4-MIC)"
            # Bearing correlated to target pixel offset
            det = visual_detections[0]
            cx = det.get("center_pixel", [config.FRAME_WIDTH / 2, config.FRAME_HEIGHT / 2])[0]
            rel_offset = ((cx - (config.FRAME_WIDTH / 2)) / (config.FRAME_WIDTH / 2)) * 30.0
            self._current_bearing = round((uav_heading + rel_offset) % 360.0, 1)
        else:
            # Ambient background sound
            decibel = round(self.noise_floor_db + 2.5 * math.sin(t * 0.8) + random.uniform(-1.0, 1.0), 1)
            sound_type = "None (Ambient Noise)"
            confidence = round(max(0.02, 0.06 + 0.03 * math.cos(t * 0.5)), 2)
            status = "LISTENING (TDOA Array Standby)"
            self._current_bearing = round((self._current_bearing + 0.5 * math.sin(t * 0.3)) % 360.0, 1)

        return {
            "status": status,
            "decibel_level_db": decibel,
            "detected_sound_type": sound_type,
            "sound_direction_deg": self._current_bearing,
            "acoustic_confidence": confidence,
            "mic_count": 4,
            "array_topology": "Cross MEMS (TDOA)"
        }


class SensorFusionEngine:
    """
    Weighted Multi-Sensor Fusion Engine:
    P(H) = w_V * V + w_T * T + w_A * A + w_W * W
    """

    def __init__(
        self,
        w_visual: float = config.FUSION_WEIGHT_VISUAL,
        w_thermal: float = config.FUSION_WEIGHT_THERMAL,
        w_acoustic: float = config.FUSION_WEIGHT_ACOUSTIC,
        w_rf: float = config.FUSION_WEIGHT_RF
    ):
        self.w_visual = w_visual
        self.w_thermal = w_thermal
        self.w_acoustic = w_acoustic
        self.w_rf = w_rf

    def calculate_fusion(
        self,
        visual_detections: List[Dict[str, Any]],
        thermal_data: Dict[str, Any],
        acoustic_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Calculates overall probability of human presence P(H) from all subsystems.
        """
        # 1. Visual confidence (max confidence among detected people, else 0.0)
        if visual_detections and len(visual_detections) > 0:
            v_conf = max(d.get("confidence", 0.0) for d in visual_detections)
        else:
            v_conf = 0.0

        # 2. Thermal confidence
        t_conf = thermal_data.get("thermal_confidence", 0.0)

        # 3. Acoustic confidence
        a_conf = acoustic_data.get("acoustic_confidence", 0.0)

        # 4. RF / Wireless beacon placeholder (simulated Wi-Fi probe / BLE presence)
        if v_conf > 0.4:
            rf_conf = 0.70  # Nearby mobile beacon detected
            rf_status = "BLE / Wi-Fi Probe Detected"
        else:
            rf_conf = 0.05
            rf_status = "RF Scanning (No Beacon)"

        # Weighted multi-sensor fusion formula
        p_human = (self.w_visual * v_conf +
                   self.w_thermal * t_conf +
                   self.w_acoustic * a_conf +
                   self.w_rf * rf_conf)
        p_human = round(min(1.0, max(0.0, p_human)), 3)

        # Threat/Detection Status Classification
        if p_human >= 0.75:
            threat_level = "CONFIRMED SURVIVOR"
            threat_color = "red"
        elif p_human >= 0.45:
            threat_level = "PROBABLE TARGET"
            threat_color = "amber"
        else:
            threat_level = "SEARCH SECTOR CLEAR"
            threat_color = "green"

        return {
            "fusion_probability": p_human,
            "fusion_percentage": int(round(p_human * 100)),
            "threat_level": threat_level,
            "threat_color": threat_color,
            "contributions": {
                "visual": round(v_conf, 2),
                "thermal": round(t_conf, 2),
                "acoustic": round(a_conf, 2),
                "rf": round(rf_conf, 2)
            },
            "rf_beacon": {
                "status": rf_status,
                "confidence": rf_conf
            },
            "weights": {
                "visual": self.w_visual,
                "thermal": self.w_thermal,
                "acoustic": self.w_acoustic,
                "rf": self.w_rf
            }
        }
