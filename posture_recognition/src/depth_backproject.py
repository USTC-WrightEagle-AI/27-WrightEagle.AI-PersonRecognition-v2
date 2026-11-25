#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Depth image back-projection module
Convert YOLOv8-pose 2D keypoints and a depth image into 3D coordinates

Back-projection equations:
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    Z = depth(u, v)

Target environment: Jetson AGX Orin + Intel RealSense D455
"""

import numpy as np


class DepthBackProjector:
    """Convert 2D keypoints and a depth image into 3D coordinates."""

    def __init__(self, fx, fy, cx, cy,
                 depth_unit="mm",
                 min_depth=0.3,
                 max_depth=10.0,
                 hole_radius=5):
        """
        Args:
            fx, fy, cx, cy: Camera intrinsics
            depth_unit: Depth image unit, "mm" or "m"
            min_depth: Minimum valid depth in meters
            max_depth: Maximum valid depth in meters
            hole_radius: Neighborhood search radius for depth holes in pixels
        """
        self.update_intrinsics(fx, fy, cx, cy)
        self.set_depth_unit(depth_unit)
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.hole_radius = hole_radius

    def update_intrinsics(self, fx, fy, cx, cy):
        """Update color camera intrinsics from ROS CameraInfo."""
        values = tuple(float(v) for v in (fx, fy, cx, cy))
        if values[0] <= 0 or values[1] <= 0:
            raise ValueError("fx and fy must be greater than 0")
        self.fx, self.fy, self.cx, self.cy = values

    def set_depth_unit(self, depth_unit):
        """Set the depth unit, supporting RealSense 16UC1 and 32FC1 output."""
        if depth_unit not in ("mm", "m"):
            raise ValueError(f"Unsupported depth unit: {depth_unit}")
        self.depth_unit = depth_unit
        self.depth_scale_m = 0.001 if depth_unit == "mm" else 1.0

    def set_depth_scale(self, depth_scale_m):
        """Set the raw-depth-to-meters scale queried from the device at runtime."""
        depth_scale_m = float(depth_scale_m)
        if depth_scale_m <= 0:
            raise ValueError("depth_scale_m must be greater than 0")
        self.depth_unit = "device"
        self.depth_scale_m = depth_scale_m

    def _get_depth(self, depth_image, u, v):
        """
        Get the depth at (u, v) in meters.
        If the center is invalid, search the neighborhood for the nearest valid value.
        """
        h, w = depth_image.shape

        # Check boundaries
        if u < 0 or u >= w or v < 0 or v >= h:
            return 0.0

        # When the center is valid, suppress outliers with a 3x3 median of similar depths,
        # avoiding background depths behind body edges in joint estimates.
        z_raw = float(depth_image[v, u])
        if z_raw > 0:
            z = z_raw * self.depth_scale_m
            if self.min_depth <= z <= self.max_depth:
                y0, y1 = max(0, v - 1), min(h, v + 2)
                x0, x1 = max(0, u - 1), min(w, u + 2)
                values = (depth_image[y0:y1, x0:x1].astype(float) *
                          self.depth_scale_m)
                valid = values[
                    (values >= self.min_depth) &
                    (values <= self.max_depth) &
                    (np.abs(values - z) <= max(0.08, 0.03 * z))]
                return float(np.median(valid)) if valid.size else z

        # When the center is empty, use the median of the nearest ring with valid values.
        # Avoid scan-order-dependent "first pixel" selection and random jumps between body and background depths.
        for r in range(1, self.hole_radius + 1):
            ring_values = []
            for dv in range(-r, r + 1):
                for du in range(-r, r + 1):
                    if abs(du) != r and abs(dv) != r:
                        continue  # Search only the outer ring
                    nu, nv = u + du, v + dv
                    if 0 <= nu < w and 0 <= nv < h:
                        z_raw = float(depth_image[nv, nu])
                        if z_raw > 0:
                            z = z_raw * self.depth_scale_m
                            if self.min_depth <= z <= self.max_depth:
                                ring_values.append(z)
            if ring_values:
                return float(np.median(ring_values))
        return 0.0

    def backproject(self, kpts_2d, depth_image):
        """
        Back-project one person's 2D keypoints into 3D space.

        Args:
            kpts_2d: np.ndarray (17, 3) [x, y, conf]
            depth_image: np.ndarray (H, W) depth image

        Returns:
            kpts_3d: np.ndarray (17, 4) [X, Y, Z, valid]
                     valid=1.0 indicates that the point has valid 3D coordinates
        """
        kpts_3d = np.zeros((17, 4), dtype=float)

        for i in range(17):
            x, y, conf = kpts_2d[i]

            if conf < 0.3:
                continue

            u, v = int(round(x)), int(round(y))

            z = self._get_depth(depth_image, u, v)
            if z <= 0:
                continue

            kpts_3d[i, 0] = (u - self.cx) * z / self.fx  # X
            kpts_3d[i, 1] = (v - self.cy) * z / self.fy  # Y
            kpts_3d[i, 2] = z                              # Z
            kpts_3d[i, 3] = 1.0                           # valid

        return kpts_3d

    def backproject_batch(self, kpts_list, depth_image):
        """
        Back-project keypoints for multiple people in a batch.

        Args:
            kpts_list: list of (17, 3) arrays
            depth_image: (H, W) depth image

        Returns:
            list of (17, 4) arrays
        """
        return [self.backproject(kpts, depth_image) for kpts in kpts_list]

def person_position_3d(kpts_3d):
    """Return a robust person center in the color optical frame."""
    points = np.asarray(kpts_3d, dtype=float)
    if points.ndim != 2 or points.shape[0] < 17 or points.shape[1] < 4:
        return None

    valid = ((points[:, 3] > 0) &
             np.all(np.isfinite(points[:, :3]), axis=1) &
             (points[:, 2] > 0))
    groups = (
        (5, 6, 11, 12),
        (11, 12, 13, 14),
        (13, 14, 15, 16),
        tuple(range(17)),
    )
    for indices in groups:
        selected = [points[index, :3] for index in indices if valid[index]]
        if len(selected) >= 2:
            center = np.median(np.asarray(selected), axis=0)
            if np.all(np.isfinite(center)) and center[2] > 0:
                return center.astype(float)
    return None


def person_distance_3d(kpts_3d):
    """
    Estimate the Euclidean distance from the body center to the camera optical center in meters.

    Prefer the median of shoulder and hip points to reduce the effect of individual
    keypoint depths jumping to the background; fall back to legs, then all valid points if the torso is unavailable.
    Return np.inf if no valid 3D points are available.
    """
    center = person_position_3d(kpts_3d)
    if center is None:
        return float("inf")
    distance = float(np.linalg.norm(center))
    return distance if np.isfinite(distance) and distance > 0 else float("inf")


def select_nearest_detection(detections):
    """Select the nearest 3D detection; fall back to the largest box if all depths are invalid."""
    if not detections:
        return None

    distances = [person_distance_3d(item.get("kpts_3d"))
                 for item in detections]
    valid_indices = [index for index, distance in enumerate(distances)
                     if np.isfinite(distance)]
    if valid_indices:
        selected_index = min(valid_indices, key=lambda index: distances[index])
    else:
        def bbox_area(item):
            bbox = item.get("bbox", [0, 0, 0, 0])
            if len(bbox) < 4:
                return 0.0
            return max(0.0, float(bbox[2]) - float(bbox[0])) * max(
                0.0, float(bbox[3]) - float(bbox[1]))

        selected_index = max(range(len(detections)),
                             key=lambda index: bbox_area(detections[index]))

    selected = detections[selected_index]
    selected["distance_m"] = distances[selected_index]
    return selected
