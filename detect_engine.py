"""
=============================================================================
Autonomous Multi-Sensor Drone for Human Detection in Disaster Response
Module: detect_engine.py
Description: Real-time YOLOv8 person detection engine with tactical HUD overlays
             and integrated georeferenced GPS coordinate estimation.
=============================================================================
"""

import time
import logging
from typing import List, Dict, Tuple, Any, Optional
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

import config
from georeferencing import calculate_target_gps

logger = logging.getLogger("DetectEngine")


class HumanDetector:
    """
    YOLOv8 Nano inference engine configured for Class 0 ('person') detection.
    Combines computer vision with UAV telemetry to calculate real-world target GPS.
    """

    def __init__(
        self,
        model_path: str = config.MODEL_PATH,
        conf_threshold: float = config.CONFIDENCE_THRESHOLD,
        iou_threshold: float = config.NMS_IOU_THRESHOLD,
        device: str = config.DEVICE
    ):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.model = None
        self._target_counter = 0

        self._initialize_model()

    def _initialize_model(self) -> None:
        """Loads the YOLOv8 model onto CUDA / Jetson GPU if available, else CPU."""
        if YOLO is None:
            logger.warning("Ultralytics library is not installed. Detection engine running in fallback mode.")
            return

        try:
            logger.info("Loading YOLOv8 weights from: %s", self.model_path)
            self.model = YOLO(self.model_path)
            # Warm up model if device specified
            if self.device:
                self.model.to(self.device)
            logger.info("YOLOv8 model loaded successfully.")
        except Exception as e:
            logger.error("Failed to load YOLOv8 model: %s", e)
            self.model = None

    def detect(self, frame: np.ndarray, telemetry: Dict[str, Any]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Executes person detection on a single image frame, calculates GPS coordinates
        for every detected person using live telemetry, and renders tactical HUD overlays.

        :param frame: Input BGR image from camera (np.ndarray)
        :param telemetry: Live UAV telemetry dictionary (lat, lon, alt_rel_m, heading_deg, etc.)
        :return: (annotated_frame, list_of_detection_dictionaries)
        """
        if frame is None or frame.size == 0:
            return frame, []

        h, w = frame.shape[:2]
        annotated_frame = frame.copy()
        detections: List[Dict[str, Any]] = []

        # Extract UAV state for georeferencing
        uav_lat = telemetry.get("lat", config.DEFAULT_TELEMETRY["lat"])
        uav_lon = telemetry.get("lon", config.DEFAULT_TELEMETRY["lon"])
        uav_alt = telemetry.get("alt_rel_m", config.DEFAULT_TELEMETRY["alt_rel_m"])
        uav_heading = telemetry.get("heading_deg", config.DEFAULT_TELEMETRY["heading_deg"])
        uav_pitch = telemetry.get("pitch_deg", 0.0)
        uav_roll = telemetry.get("roll_deg", 0.0)

        # 1. Run YOLO inference if model is available
        if self.model is not None:
            try:
                results = self.model.predict(
                    source=frame,
                    classes=[config.TARGET_CLASS_ID],  # Class 0: person
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    verbose=False,
                    device=self.device if self.device else None
                )

                if results and len(results) > 0:
                    boxes = results[0].boxes
                    for box in boxes:
                        self._target_counter += 1
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        conf = float(box.conf[0].cpu().numpy())

                        # Compute center pixel of bounding box
                        cx = float((x1 + x2) / 2.0)
                        cy = float((y1 + y2) / 2.0)

                        # Calculate Target GPS Coordinates using optical ray-casting
                        target_lat, target_lon, dist_m = calculate_target_gps(
                            uav_lat=uav_lat,
                            uav_lon=uav_lon,
                            uav_alt_m=uav_alt,
                            heading_deg=uav_heading,
                            pixel_x=cx,
                            pixel_y=cy,
                            img_w=w,
                            img_h=h,
                            hfov_deg=config.HFOV_DEG,
                            vfov_deg=config.VFOV_DEG,
                            gimbal_pitch_deg=config.DEFAULT_GIMBAL_PITCH_DEG,
                            uav_pitch_deg=uav_pitch,
                            uav_roll_deg=uav_roll
                        )

                        detection_record = {
                            "id": self._target_counter,
                            "class": config.TARGET_CLASS_NAME,
                            "confidence": round(conf, 2),
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "center_pixel": [round(cx, 1), round(cy, 1)],
                            "target_lat": target_lat,
                            "target_lon": target_lon,
                            "distance_m": dist_m,
                            "timestamp": time.strftime("%H:%M:%S")
                        }
                        detections.append(detection_record)

                        # Draw Tactical Bounding Box & HUD Elements
                        self._draw_tactical_target(
                            annotated_frame,
                            x1=x1, y1=y1, x2=x2, y2=y2,
                            cx=int(cx), cy=int(cy),
                            target_id=self._target_counter,
                            confidence=conf,
                            target_lat=target_lat,
                            target_lon=target_lon,
                            dist_m=dist_m
                        )

            except Exception as e:
                logger.error("Inference execution error: %s", e)

        # 2. Draw Camera Optical Center Reticle
        self._draw_optical_center_reticle(annotated_frame, w, h)

        # 3. Draw Telemetry HUD Header on Frame
        self._draw_telemetry_bar(annotated_frame, telemetry, num_targets=len(detections))

        return annotated_frame, detections

    def _draw_tactical_target(
        self,
        img: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        cx: int, cy: int,
        target_id: int,
        confidence: float,
        target_lat: float,
        target_lon: float,
        dist_m: float
    ) -> None:
        """Renders high-visibility tactical HUD graphics around detected human."""
        # Neon Red/Orange Alert Color for Human in Disaster HUD (BGR: [30, 70, 255])
        color_primary = (0, 69, 255)      # Bright Red-Orange
        color_crosshair = (0, 255, 255)    # Yellow Center Reticle
        color_text = (255, 255, 255)       # White Text
        color_bg = (20, 20, 20)            # Dark Background badge

        # Corner bracket bounding box
        line_len = max(10, min(int((x2 - x1) * 0.25), int((y2 - y1) * 0.25)))
        thickness = 2

        # Bounding box rectangle outline
        cv2.rectangle(img, (x1, y1), (x2, y2), color_primary, 1)

        # Top-Left Corner
        cv2.line(img, (x1, y1), (x1 + line_len, y1), color_primary, thickness + 1)
        cv2.line(img, (x1, y1), (x1, y1 + line_len), color_primary, thickness + 1)
        # Top-Right Corner
        cv2.line(img, (x2, y1), (x2 - line_len, y1), color_primary, thickness + 1)
        cv2.line(img, (x2, y1), (x2, y1 + line_len), color_primary, thickness + 1)
        # Bottom-Left Corner
        cv2.line(img, (x1, y2), (x1 + line_len, y2), color_primary, thickness + 1)
        cv2.line(img, (x1, y2), (x1, y2 - line_len), color_primary, thickness + 1)
        # Bottom-Right Corner
        cv2.line(img, (x2, y2), (x2 - line_len, y2), color_primary, thickness + 1)
        cv2.line(img, (x2, y2), (x2, y2 - line_len), color_primary, thickness + 1)

        # Center Crosshair with Reticle Coordinates (u, v)
        ch_size = 8
        cv2.line(img, (cx - ch_size, cy), (cx + ch_size, cy), color_crosshair, 1)
        cv2.line(img, (cx, cy - ch_size), (cx, cy + ch_size), color_crosshair, 1)
        cv2.circle(img, (cx, cy), 2, color_crosshair, -1)
        cv2.putText(img, f"({cx},{cy})", (cx + 6, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color_crosshair, 1, cv2.LINE_AA)

        # Label Information Badge
        label_line1 = f"HUMAN #{target_id} [{int(confidence * 100)}%] (u,v):({cx},{cy})"
        label_line2 = f"LAT: {target_lat:.6f}"
        label_line3 = f"LON: {target_lon:.6f} ({dist_m:.1f}m)"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.36
        font_thickness = 1

        # Position badge above target if space permits, else inside
        badge_y = y1 - 44 if y1 > 48 else y2 + 12
        badge_x = max(2, min(x1, img.shape[1] - 195))

        # Background rectangle for text readability
        cv2.rectangle(img, (badge_x, badge_y - 12), (badge_x + 190, badge_y + 32), color_bg, -1)
        cv2.rectangle(img, (badge_x, badge_y - 12), (badge_x + 190, badge_y + 32), color_primary, 1)

        cv2.putText(img, label_line1, (badge_x + 4, badge_y), font, font_scale, (0, 255, 128), font_thickness, cv2.LINE_AA)
        cv2.putText(img, label_line2, (badge_x + 4, badge_y + 14), font, font_scale, color_text, font_thickness, cv2.LINE_AA)
        cv2.putText(img, label_line3, (badge_x + 4, badge_y + 27), font, font_scale, (200, 200, 255), font_thickness, cv2.LINE_AA)

    def _draw_optical_center_reticle(self, img: np.ndarray, w: int, h: int) -> None:
        """Draws subtle optical principal point crosshairs at center of sensor frame."""
        cx, cy = int(w / 2), int(h / 2)
        color = (100, 100, 100)  # Muted grey
        
        cv2.line(img, (cx - 15, cy), (cx - 5, cy), color, 1)
        cv2.line(img, (cx + 5, cy), (cx + 15, cy), color, 1)
        cv2.line(img, (cx, cy - 15), (cx, cy - 5), color, 1)
        cv2.line(img, (cx, cy + 5), (cx, cy + 15), color, 1)
        cv2.circle(img, (cx, cy), 1, color, -1)

    def _draw_telemetry_bar(self, img: np.ndarray, telemetry: Dict[str, Any], num_targets: int) -> None:
        """Draws a compact semi-transparent telemetry status bar at the top of the video feed."""
        h, w = img.shape[:2]
        
        # Semi-transparent top bar overlay
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 24), (15, 15, 20), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

        alt = telemetry.get("alt_rel_m", 0.0)
        hdg = telemetry.get("heading_deg", 0.0)
        mode = telemetry.get("flight_mode", "DISCONNECTED")
        connected = telemetry.get("connected", False)

        status_color = (0, 255, 0) if connected else (0, 0, 255)
        status_text = "MAV: OK" if connected else "MAV: OFFLINE"

        hud_text = f"{status_text} | ALT: {alt:.1f}m | HDG: {hdg:.0f}* | MODE: {mode} | TARGETS: {num_targets}"
        
        cv2.putText(img, hud_text, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.circle(img, (w - 12, 12), 4, status_color, -1)
