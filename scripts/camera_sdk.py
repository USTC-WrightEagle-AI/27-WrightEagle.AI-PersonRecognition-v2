#!/usr/bin/env python3
"""Resident SDK head-camera daemon for the head D455.

Publishes the same ROS topics as realsense2_camera
(/head/camera/color/image_raw, /head/camera/aligned_depth_to_color/image_raw,
/head/camera/color/camera_info) so the detector node needs no changes.

The daemon process stays resident; control messages on
/head/camera_sdk/control ("on" / "off") only start/stop the pyrealsense2
pipeline. Off stops the USB stream, releasing the stream bandwidth while
the device stays enumerated; re-opening costs about one second.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from rcl_interfaces.msg import ParameterValue
from rcl_interfaces.srv import GetParameters
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
CONTROL_TOPIC = '/head/camera_sdk/control'
FRAME_TIMEOUT_MS = 1000
START_ATTEMPTS = 10


def log(message):
    print('[CAMERA-SDK] ' + message, flush=True)


class HeadCameraSdk(Node):
    def __init__(self, config_path):
        super().__init__('head_camera_sdk')
        with open(config_path, 'r', encoding='utf-8') as stream:
            cfg = (yaml.safe_load(stream) or {}).get('camera', {})
        self.serial = str(cfg['serial_no'])
        self.width = int(cfg['width'])
        self.height = int(cfg['height'])
        self.fps = int(cfg['fps'])
        self.frame_id = str(cfg.get('frame_id', 'head_camera_color_optical_frame'))
        self.rgb_topic = str(cfg.get('rgb_topic', '/head/camera/color/image_raw'))
        self.depth_topic = str(cfg.get(
            'depth_topic', '/head/camera/aligned_depth_to_color/image_raw'))
        self.profile_text = f'{self.width},{self.height},{self.fps}'

        self.rgb_pub = self.create_publisher(Image, self.rgb_topic, qos_profile_sensor_data)
        self.depth_pub = self.create_publisher(Image, self.depth_topic, qos_profile_sensor_data)
        self.info_pub = self.create_publisher(
            CameraInfo, str(cfg.get('camera_info_topic', '/head/camera/color/camera_info')),
            qos_profile_sensor_data)
        # The detector validates serial and stream profile through this
        # service at startup (pose_classifier_3d_ros._validate_camera_node).
        self.create_service(GetParameters, str(cfg.get(
            'parameter_service', '/head/camera/get_parameters')), self.get_parameters)
        self.create_subscription(String, CONTROL_TOPIC, self.control, 10)

        self.pipeline = None
        self.align = None
        self.info_template = None
        self.desired = False  # start with the stream off; camera.sh sends "on"
        log(f'serial={self.serial} profile={self.profile_text}; stream off until control "on"')

    def control(self, msg):
        command = str(msg.data).strip().lower()
        if command in ('on', 'off'):
            self.desired = command == 'on'

    def get_parameters(self, request, response):
        for name in request.names:
            value = ParameterValue()
            if name == 'serial_no':
                value.type = 4  # PARAMETER_STRING
                value.string_value = '_' + self.serial
            elif name in ('rgb_camera.color_profile', 'depth_module.depth_profile'):
                value.type = 4
                value.string_value = self.profile_text
            response.values.append(value)
        return response

    def stream_on(self):
        if self.pipeline is not None:
            return
        import pyrealsense2 as rs
        config = rs.config()
        config.enable_device(self.serial)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        for attempt in range(1, START_ATTEMPTS + 1):
            try:
                pipeline = rs.pipeline()
                profile = pipeline.start(config)
                break
            except RuntimeError as error:
                pipeline = None
                log(f'pipeline start failed ({attempt}/{START_ATTEMPTS}): {error}; '
                    'is another program using the camera?')
                time.sleep(1)
        if pipeline is None:
            log('giving up for now; will retry on the next "on" command')
            return
        self.pipeline = pipeline
        self.align = rs.align(rs.stream.color)
        video = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intrinsics = video.get_intrinsics()
        self.info_template = self.build_camera_info(intrinsics)
        log(f'streaming on ({self.profile_text}, '
            f'fx={intrinsics.fx:.2f} fy={intrinsics.fy:.2f})')

    def stream_off(self):
        if self.pipeline is None:
            return
        try:
            self.pipeline.stop()
        except RuntimeError as error:
            log(f'pipeline stop error: {error}')
        self.pipeline = None
        self.align = None
        self.info_template = None
        # The USB stream is closed here: no color/depth data crosses the bus
        # until the next "on", while the device stays enumerated.
        log('streaming off')

    def build_camera_info(self, intrinsics):
        info = CameraInfo()
        info.width = self.width
        info.height = self.height
        info.distortion_model = 'plumb_bob'
        info.d = [float(value) for value in intrinsics.coeffs]  # [k1,k2,p1,p2,k3]
        fx, fy, cx, cy = (float(intrinsics.fx), float(intrinsics.fy),
                          float(intrinsics.ppx), float(intrinsics.ppy))
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def publish_frameset(self, frameset):
        aligned = self.align.process(frameset)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return
        stamp = self.get_clock().now().to_msg()
        color = np.asanyarray(color_frame.get_data())
        depth = np.asanyarray(depth_frame.get_data())
        rgb_msg = Image()
        rgb_msg.header.stamp = stamp
        rgb_msg.header.frame_id = self.frame_id
        rgb_msg.height, rgb_msg.width = color.shape[:2]
        rgb_msg.encoding = 'bgr8'
        rgb_msg.is_bigendian = False
        rgb_msg.step = int(color.strides[0])
        # Bulk-copy into ROS's uint8 array; assigning bytes to the property
        # performs Python validation for every pixel byte in debug builds.
        rgb_msg.data.frombytes(color.tobytes())
        depth_msg = Image()
        depth_msg.header.stamp = stamp
        depth_msg.header.frame_id = self.frame_id
        depth_msg.height, depth_msg.width = depth.shape[:2]
        depth_msg.encoding = '16UC1'
        depth_msg.is_bigendian = False
        depth_msg.step = int(depth.strides[0])
        depth_msg.data.frombytes(depth.tobytes())
        info_msg = deepcopy(self.info_template)
        info_msg.header.stamp = stamp
        info_msg.header.frame_id = self.frame_id
        self.rgb_pub.publish(rgb_msg)
        self.depth_pub.publish(depth_msg)
        self.info_pub.publish(info_msg)

    def run(self):
        while rclpy.ok():
            # wait_for_frames already paces streaming; do not add 50 ms per frame.
            rclpy.spin_once(self, timeout_sec=0.0 if self.pipeline is not None else 0.05)
            if self.desired and self.pipeline is None:
                self.stream_on()
            elif not self.desired and self.pipeline is not None:
                self.stream_off()
            if self.pipeline is not None:
                try:
                    self.publish_frameset(self.pipeline.wait_for_frames(FRAME_TIMEOUT_MS))
                except RuntimeError:
                    # Occasional frame timeouts happen during USB hiccups;
                    # keep going rather than tearing the stream down.
                    pass

    def shutdown(self):
        self.stream_off()
        self.destroy_node()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=ROOT / 'posture_recognition/config/pose_3d_config.yaml')
    args = parser.parse_args()
    rclpy.init()
    node = HeadCameraSdk(args.config)
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
