"""
=============================================================================
Autonomous Multi-Sensor Drone for Human Detection in Disaster Response
Module: test_system.py
Description: Automated unit and validation test suite for Georeferencing math,
             PyMAVLink telemetry structure, and module imports.
=============================================================================
"""

import math
import unittest
import config
from georeferencing import (
    pixel_to_ray_camera_frame,
    camera_to_body_frame,
    body_to_ned_frame,
    calculate_target_gps,
    haversine_distance
)
from mavlink_bridge import MAVLinkReceiver
from detect_engine import HumanDetector


class TestGeoreferencing(unittest.TestCase):
    def setUp(self):
        self.uav_lat = 34.0150000
        self.uav_lon = 72.6460000
        self.uav_alt = 15.0  # 15 meters AGL
        self.img_w = 640
        self.img_h = 480
        self.cx = self.img_w / 2.0
        self.cy = self.img_h / 2.0

    def test_nadir_optical_center_projection(self):
        """Optical center pixel at Nadir (90 deg pitch) must project directly beneath drone (0m offset)."""
        target_lat, target_lon, dist_m = calculate_target_gps(
            uav_lat=self.uav_lat,
            uav_lon=self.uav_lon,
            uav_alt_m=self.uav_alt,
            heading_deg=0.0,
            pixel_x=self.cx,
            pixel_y=self.cy,
            img_w=self.img_w,
            img_h=self.img_h,
            gimbal_pitch_deg=90.0
        )
        self.assertAlmostEqual(target_lat, self.uav_lat, places=6)
        self.assertAlmostEqual(target_lon, self.uav_lon, places=6)
        self.assertAlmostEqual(dist_m, 0.0, delta=0.05)

    def test_heading_north_top_pixel(self):
        """When drone faces North (heading=0), top pixel (cy < cy_mid) should be North of drone (lat increases)."""
        target_lat, target_lon, dist_m = calculate_target_gps(
            uav_lat=self.uav_lat,
            uav_lon=self.uav_lon,
            uav_alt_m=self.uav_alt,
            heading_deg=0.0,
            pixel_x=self.cx,
            pixel_y=120.0,  # Top half of image
            img_w=self.img_w,
            img_h=self.img_h,
            gimbal_pitch_deg=90.0
        )
        self.assertGreater(target_lat, self.uav_lat)
        self.assertAlmostEqual(target_lon, self.uav_lon, places=6)
        self.assertGreater(dist_m, 0.0)

    def test_heading_north_right_pixel(self):
        """When drone faces North (heading=0), right pixel (cx > cx_mid) should be East of drone (lon increases)."""
        target_lat, target_lon, dist_m = calculate_target_gps(
            uav_lat=self.uav_lat,
            uav_lon=self.uav_lon,
            uav_alt_m=self.uav_alt,
            heading_deg=0.0,
            pixel_x=480.0,  # Right half of image
            pixel_y=self.cy,
            img_w=self.img_w,
            img_h=self.img_h,
            gimbal_pitch_deg=90.0
        )
        self.assertAlmostEqual(target_lat, self.uav_lat, places=6)
        self.assertGreater(target_lon, self.uav_lon)
        self.assertGreater(dist_m, 0.0)

    def test_haversine_consistency(self):
        """Haversine distance between UAV and Target GPS must match calculated ground distance."""
        target_lat, target_lon, dist_m = calculate_target_gps(
            uav_lat=self.uav_lat,
            uav_lon=self.uav_lon,
            uav_alt_m=self.uav_alt,
            heading_deg=45.0,
            pixel_x=500.0,
            pixel_y=100.0,
            img_w=self.img_w,
            img_h=self.img_h,
            gimbal_pitch_deg=90.0
        )
        hav_dist = haversine_distance(self.uav_lat, self.uav_lon, target_lat, target_lon)
        self.assertAlmostEqual(dist_m, hav_dist, delta=0.2)


class TestMAVLinkBridge(unittest.TestCase):
    def test_fallback_telemetry(self):
        """MAVLink receiver must provide safe default values when offline."""
        receiver = MAVLinkReceiver()
        data = receiver.get_telemetry()
        self.assertIn("lat", data)
        self.assertIn("lon", data)
        self.assertIn("alt_rel_m", data)
        self.assertIn("heading_deg", data)
        self.assertFalse(data["connected"])


class TestSensorSubsystems(unittest.TestCase):
    def setUp(self):
        from sensor_bridge import ThermalSubsystem, AcousticSubsystem, RFSubsystem, SensorFusionEngine
        self.thermal = ThermalSubsystem()
        self.acoustic = AcousticSubsystem()
        self.rf = RFSubsystem()
        self.fusion = SensorFusionEngine()

    def test_thermal_subsystem_nominal_and_hotspot(self):
        """Thermal subsystem must trigger anomaly and elevate temperatures when targets are detected."""
        nominal_data = self.thermal.get_telemetry([])
        self.assertFalse(nominal_data["thermal_anomaly_flag"])
        self.assertLess(nominal_data["max_temp_c"], 30.0)
        self.assertLess(nominal_data["thermal_confidence"], 0.20)

        hotspot_data = self.thermal.get_telemetry([{"center_pixel": [320, 240], "confidence": 0.85}])
        self.assertTrue(hotspot_data["thermal_anomaly_flag"])
        self.assertGreaterEqual(hotspot_data["max_temp_c"], 36.0)
        self.assertGreater(hotspot_data["thermal_confidence"], 0.80)

    def test_acoustic_subsystem_tdoa(self):
        """Acoustic subsystem must calculate decibels, spectrum bins, and directional bearing."""
        amb_data = self.acoustic.get_telemetry([], uav_heading=90.0)
        self.assertIn("decibel_level_db", amb_data)
        self.assertIn("sound_direction_deg", amb_data)
        self.assertIn("spectrum_bars", amb_data)
        self.assertEqual(len(amb_data["spectrum_bars"]), 8)
        self.assertEqual(amb_data["detected_sound_type"], "None (Ambient Noise)")

        surv_data = self.acoustic.get_telemetry([{"center_pixel": [320, 240], "confidence": 0.90}], uav_heading=90.0)
        self.assertGreater(surv_data["decibel_level_db"], 50.0)
        self.assertGreater(surv_data["acoustic_confidence"], 0.60)

    def test_rf_subsystem_probe_sniffer(self):
        """RF subsystem must calculate RSSI and device counts."""
        amb_rf = self.rf.get_telemetry([])
        self.assertEqual(amb_rf["devices_detected"], 0)
        self.assertLess(amb_rf["rssi_dbm"], -70.0)

        det_rf = self.rf.get_telemetry([{"confidence": 0.85}])
        self.assertGreaterEqual(det_rf["devices_detected"], 1)
        self.assertGreater(det_rf["rssi_dbm"], -70.0)
        self.assertGreater(det_rf["rf_confidence"], 0.50)

    def test_sensor_fusion_weights(self):
        """Sensor fusion must correctly weight optical (35%), thermal (35%), acoustic (20%), and RF (10%)."""
        nominal_th = {"thermal_confidence": 0.05}
        nominal_ac = {"acoustic_confidence": 0.05}
        nominal_rf = {"rf_confidence": 0.05}
        fus_clear = self.fusion.calculate_fusion([], nominal_th, nominal_ac, nominal_rf)
        self.assertLess(fus_clear["fusion_probability"], 0.20)
        self.assertEqual(fus_clear["threat_level"], "SEARCH SECTOR CLEAR")

        high_det = [{"confidence": 0.90}]
        high_th = {"thermal_confidence": 0.90}
        high_ac = {"acoustic_confidence": 0.80}
        high_rf = {"rf_confidence": 0.70}
        fus_detected = self.fusion.calculate_fusion(high_det, high_th, high_ac, high_rf)
        self.assertGreaterEqual(fus_detected["fusion_probability"], 0.75)
        self.assertEqual(fus_detected["threat_level"], "CONFIRMED SURVIVOR")


if __name__ == "__main__":
    print("[*] Running Autonomous Disaster Drone Multi-Sensor Test Suite...")
    unittest.main()
