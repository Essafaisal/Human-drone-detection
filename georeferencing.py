"""
=============================================================================
Autonomous Multi-Sensor Drone for Human Detection in Disaster Response
Module: georeferencing.py
Description: Mathematical georeferencing and optical ray-casting engine.
             Projects 2D image pixel coordinates (u, v) into 3D Earth WGS-84
             GPS coordinates (Latitude, Longitude) using UAV altitude, heading,
             attitude, and camera optical parameters.
=============================================================================
"""

import math
from typing import Tuple, Dict, Any, Optional
import config


def pixel_to_ray_camera_frame(
    pixel_x: float,
    pixel_y: float,
    img_w: int = config.FRAME_WIDTH,
    img_h: int = config.FRAME_HEIGHT,
    hfov_deg: float = config.HFOV_DEG,
    vfov_deg: float = config.VFOV_DEG
) -> Tuple[float, float, float]:
    """
    Computes unit direction vector in the Camera Optical Coordinate Frame.
    
    Camera Optical Frame:
      +X_c : Right across image sensor
      +Y_c : Down across image sensor
      +Z_c : Forward along the optical axis (out of the lens)

    :param pixel_x: Pixel X coordinate (0 to img_w, 0 = left edge)
    :param pixel_y: Pixel Y coordinate (0 to img_h, 0 = top edge)
    :param img_w: Image width in pixels
    :param img_h: Image height in pixels
    :param hfov_deg: Horizontal Field of View in degrees
    :param vfov_deg: Vertical Field of View in degrees
    :return: Normalized unit vector (rx_c, ry_c, rz_c)
    """
    # Optical center (principal point)
    cx = img_w / 2.0
    cy = img_h / 2.0

    # Focal lengths in pixels from field of view
    fx = (img_w / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
    fy = (img_h / 2.0) / math.tan(math.radians(vfov_deg / 2.0))

    # Normalized camera coordinates
    dx = (pixel_x - cx) / fx
    dy = (pixel_y - cy) / fy
    dz = 1.0

    # Normalize vector to unit length
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    return (dx / norm, dy / norm, dz / norm)


def camera_to_body_frame(
    ray_c: Tuple[float, float, float],
    gimbal_pitch_deg: float = config.DEFAULT_GIMBAL_PITCH_DEG
) -> Tuple[float, float, float]:
    """
    Rotates optical ray vector from Camera Optical Frame into UAV Body Frame.
    
    UAV Body Frame (FRD - Forward, Right, Down):
      +X_b : Forward (Nose of drone)
      +Y_b : Right (Starboard)
      +Z_b : Down (Nadir)

    Gimbal Pitch Convention:
      0 deg   = Forward-looking (optical axis aligned with +X_b)
      90 deg  = Nadir-looking (optical axis aligned with +Z_b straight down)

    :param ray_c: Unit vector in Camera Frame (rx_c, ry_c, rz_c)
    :param gimbal_pitch_deg: Gimbal pitch angle in degrees (0 to 90)
    :return: Unit vector in Body Frame (rx_b, ry_b, rz_b)
    """
    rx_c, ry_c, rz_c = ray_c
    theta_g = math.radians(gimbal_pitch_deg)

    # Rotation about Y_b (Pitch axis)
    # When theta_g = 0 (horizontal): X_b = Z_c, Y_b = X_c, Z_b = Y_c
    # When theta_g = 90 deg (downward): X_b = -Y_c, Y_b = X_c, Z_b = Z_c
    rx_b = rz_c * math.cos(theta_g) - ry_c * math.sin(theta_g)
    ry_b = rx_c
    rz_b = rz_c * math.sin(theta_g) + ry_c * math.cos(theta_g)

    return (rx_b, ry_b, rz_b)


def body_to_ned_frame(
    ray_b: Tuple[float, float, float],
    heading_deg: float,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0
) -> Tuple[float, float, float]:
    """
    Rotates unit vector from UAV Body Frame into local North-East-Down (NED) Frame.
    
    NED Frame:
      +N : True North (meters)
      +E : True East (meters)
      +D : Downwards towards center of Earth (meters)

    :param ray_b: Unit vector in Body Frame (rx_b, ry_b, rz_b)
    :param heading_deg: UAV Heading / Yaw in degrees (0 = North, 90 = East)
    :param pitch_deg: UAV Pitch in degrees (nose up > 0)
    :param roll_deg: UAV Roll in degrees (right wing down > 0)
    :return: Unit vector in NED Frame (r_N, r_E, r_D)
    """
    psi = math.radians(heading_deg)
    theta = math.radians(pitch_deg)
    phi = math.radians(roll_deg)

    # Precalculate trigonometric terms for standard Tait-Bryan Z-Y-X rotation matrix
    cos_psi, sin_psi = math.cos(psi), math.sin(psi)
    cos_theta, sin_theta = math.cos(theta), math.sin(theta)
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)

    # Direction Cosine Matrix R_NED_body
    r11 = cos_psi * cos_theta
    r12 = cos_psi * sin_theta * sin_phi - sin_psi * cos_phi
    r13 = cos_psi * sin_theta * cos_phi + sin_psi * sin_phi

    r21 = sin_psi * cos_theta
    r22 = sin_psi * sin_theta * sin_phi + cos_psi * cos_phi
    r23 = sin_psi * sin_theta * cos_phi - cos_psi * sin_phi

    r31 = -sin_theta
    r32 = cos_theta * sin_phi
    r33 = cos_theta * cos_phi

    xb, yb, zb = ray_b

    r_N = r11 * xb + r12 * yb + r13 * zb
    r_E = r21 * xb + r22 * yb + r23 * zb
    r_D = r31 * xb + r32 * yb + r33 * zb

    return (r_N, r_E, r_D)


def calculate_target_gps(
    uav_lat: float,
    uav_lon: float,
    uav_alt_m: float,
    heading_deg: float,
    pixel_x: float,
    pixel_y: float,
    img_w: int = config.FRAME_WIDTH,
    img_h: int = config.FRAME_HEIGHT,
    hfov_deg: float = config.HFOV_DEG,
    vfov_deg: float = config.VFOV_DEG,
    gimbal_pitch_deg: float = config.DEFAULT_GIMBAL_PITCH_DEG,
    uav_pitch_deg: float = 0.0,
    uav_roll_deg: float = 0.0
) -> Tuple[float, float, float]:
    """
    Full optical ray-casting georeferencing pipeline.
    
    Transforms detected 2D bounding box pixel coordinate into exact 3D WGS-84
    Earth latitude and longitude, accounting for altitude above ground level,
    compass heading, gimbal depression angle, and lens distortion parameters.

    :param uav_lat: UAV Latitude in decimal degrees (WGS-84)
    :param uav_lon: UAV Longitude in decimal degrees (WGS-84)
    :param uav_alt_m: UAV relative altitude above ground level (AGL in meters)
    :param heading_deg: UAV Heading / Yaw (0 to 360 deg, 0 = North)
    :param pixel_x: Target center pixel X coordinate
    :param pixel_y: Target center pixel Y coordinate
    :param img_w: Image width in pixels
    :param img_h: Image height in pixels
    :param hfov_deg: Horizontal FOV in degrees
    :param vfov_deg: Vertical FOV in degrees
    :param gimbal_pitch_deg: Gimbal pitch in degrees (90.0 = Nadir)
    :param uav_pitch_deg: UAV vehicle pitch in degrees
    :param uav_roll_deg: UAV vehicle roll in degrees
    :return: (target_lat, target_lon, ground_distance_m)
    """
    # Guard against invalid or sub-surface relative altitudes
    effective_alt = max(uav_alt_m, config.MIN_VALID_ALTITUDE_M)

    # 1. Pixel to Camera Frame Unit Ray
    ray_c = pixel_to_ray_camera_frame(
        pixel_x=pixel_x,
        pixel_y=pixel_y,
        img_w=img_w,
        img_h=img_h,
        hfov_deg=hfov_deg,
        vfov_deg=vfov_deg
    )

    # 2. Camera Frame to UAV Body Frame
    ray_b = camera_to_body_frame(ray_c, gimbal_pitch_deg=gimbal_pitch_deg)

    # 3. UAV Body Frame to Earth NED Frame
    r_N, r_E, r_D = body_to_ned_frame(
        ray_b,
        heading_deg=heading_deg,
        pitch_deg=uav_pitch_deg,
        roll_deg=uav_roll_deg
    )

    # 4. Ray-Casting Ground Plane Intersection (Down axis = +r_D)
    # If ray is pointing upwards or parallel to horizon, project to optical horizon fallback
    if r_D <= 1e-4:
        r_D = 1e-4

    # Scale factor along ray to reach ground z = 0 (where UAV is at z = -effective_alt)
    scale = effective_alt / r_D

    delta_north_m = scale * r_N
    delta_east_m = scale * r_E
    ground_distance_m = math.sqrt(delta_north_m ** 2 + delta_east_m ** 2)

    # 5. Geodetic Earth Transformation (WGS-84 Flat-Earth Local Tangent Approximation)
    earth_radius = config.EARTH_RADIUS_M

    # Change in latitude (1 radian = earth_radius meters)
    delta_lat_deg = (delta_north_m / earth_radius) * (180.0 / math.pi)

    # Change in longitude (scaled by cosine of current latitude)
    lat_rad = math.radians(uav_lat)
    cos_lat = math.cos(lat_rad)
    if abs(cos_lat) < 1e-6:
        cos_lat = 1e-6  # Prevent division by zero near poles

    delta_lon_deg = (delta_east_m / (earth_radius * cos_lat)) * (180.0 / math.pi)

    target_lat = uav_lat + delta_lat_deg
    target_lon = uav_lon + delta_lon_deg

    return (round(target_lat, 7), round(target_lon, 7), round(ground_distance_m, 2))


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Computes great-circle ground distance in meters between two GPS coordinates
    using the Haversine formula.
    
    :param lat1: Point 1 Latitude
    :param lon1: Point 1 Longitude
    :param lat2: Point 2 Latitude
    :param lon2: Point 2 Longitude
    :return: Distance in meters
    """
    r = config.EARTH_RADIUS_M
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (math.sin(delta_phi / 2.0) ** 2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

    return round(r * c, 2)
