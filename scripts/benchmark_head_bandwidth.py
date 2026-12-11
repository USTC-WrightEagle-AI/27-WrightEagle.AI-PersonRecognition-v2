#!/usr/bin/env python3
"""Measure delivered RGB/depth payload, not physical USB wire bandwidth.

Run with system Python after sourcing ROS and the robot workspace. Uses an
isolated ROS domain; refuses to run if any RealSense driver is already active.
Images are counted in memory and never saved. Results and driver logs are saved.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import threading
import time

SERIAL = '260722304986'
CASES = {
    'max_resolution': {'color': (1280, 800, 30), 'depth': (1280, 720, 30)},
    'max_common_fps': {'color': (640, 360, 90), 'depth': (848, 480, 90)},
    'max_individual_fps': {'color': (640, 360, 90), 'depth': (848, 100, 100)},
}


class Counter:
    def __init__(self):
        self.lock = threading.Lock()
        self.start = float('inf')
        self.end = 0
        self.streams = {}

    def add(self, key, size, stamp, shape):
        now = time.monotonic()
        with self.lock:
            if not self.start <= now < self.end:
                return
            s = self.streams.setdefault(key, dict(frames=0, bytes=0,
                                                  first_stamp=stamp, last_stamp=stamp,
                                                  shape=shape))
            s['frames'] += 1
            s['bytes'] += size
            s['last_stamp'] = stamp

    def result(self, duration):
        for s in self.streams.values():
            s['received_fps'] = s['frames'] / duration
            s['payload_MB_s'] = s['bytes'] / duration / 1e6
            dt = s['last_stamp'] - s['first_stamp']
            s['timestamp_fps'] = (s['frames'] - 1) / dt if dt else None
        return self.streams


def video_formats():
    result = {}
    for name in Path('/sys/class/video4linux').glob('video*'):
        p = subprocess.run(['v4l2-ctl', '-d', '/dev/' + name.name, '--get-fmt-video'],
                           capture_output=True, text=True)
        if p.returncode == 0:
            result[name.name] = p.stdout.strip()
    return result


def measure(backend, profiles, duration, warmup, logpath):
    counter = Counter()
    cleanup = []
    driver = None
    try:
        if backend == 'sdk':
            import pyrealsense2 as rs
            ctx = rs.context()
            dev = next(d for d in ctx.query_devices()
                       if d.get_info(rs.camera_info.serial_number) == SERIAL)
            for key, stream, fmt in [('color', rs.stream.color, rs.format.bgr8),
                                     ('depth', rs.stream.depth, rs.format.z16)]:
                w, h, fps = profiles[key]
                for sensor in dev.query_sensors():
                    match = [p for p in sensor.get_stream_profiles()
                             if p.is_video_stream_profile() and p.stream_type() == stream
                             and p.format() == fmt and p.fps() == fps
                             and p.as_video_stream_profile().width() == w
                             and p.as_video_stream_profile().height() == h]
                    if match:
                        sensor.open(match[0])
                        cleanup.append(sensor)
                        def callback(frame, key=key):
                            f = frame.as_video_frame()
                            counter.add(key, f.get_stride_in_bytes() * f.get_height(),
                                        f.get_timestamp() / 1000,
                                        [f.get_width(), f.get_height(), str(f.get_profile().format())])
                        sensor.start(callback)
                        break
                else:
                    raise RuntimeError('Profile unavailable: ' + key)
            def spin():
                time.sleep(.01)
        else:
            import rclpy
            from rclpy.signals import SignalHandlerOptions
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Image
            from ament_index_python.packages import get_package_prefix
            rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
            node = rclpy.create_node('head_bandwidth_counter')
            subs = []
            for key, topic in [('color', 'color'), ('depth', 'depth')]:
                def callback(msg, key=key):
                    # Read CDR header/length fields only; avoid copying image pixels
                    # into Python arrays just to count them.
                    endian = '<' if msg[1] & 1 else '>'
                    sec, nano, name_length = struct.unpack_from(endian + 'iII', msg, 4)
                    offset = (16 + name_length + 3) & ~3
                    height, width, encoding_length = struct.unpack_from(endian + 'III', msg, offset)
                    offset += 12
                    encoding = msg[offset:offset + encoding_length - 1].decode()
                    offset = (offset + encoding_length + 1 + 3) & ~3
                    step, size = struct.unpack_from(endian + 'II', msg, offset)
                    if size != step * height or width != profiles[key][0] or height != profiles[key][1]:
                        raise RuntimeError('Unexpected serialized image dimensions')
                    counter.add(key, size, sec + nano / 1e9, [width, height, encoding])
                suffix = '/image_raw' if key == 'color' else '/image_rect_raw'
                subs.append(node.create_subscription(Image, '/bandwidth/camera/' + topic + suffix,
                                                     callback, qos_profile_sensor_data, raw=True))
            params = {'serial_no': '_' + SERIAL, 'camera_name': 'camera',
                      'enable_color': True, 'enable_depth': True,
                      'enable_infra1': False, 'enable_infra2': False,
                      'enable_accel': False, 'enable_gyro': False,
                      'enable_sync': False, 'publish_tf': False,
                      'align_depth.enable': False, 'pointcloud.enable': False,
                      'rgb_camera.color_format': 'BGR8', 'depth_module.depth_format': 'Z16',
                      'rgb_camera.color_profile': ','.join(map(str, profiles['color'])),
                      'depth_module.depth_profile': ','.join(map(str, profiles['depth']))}
            command = [str(Path(get_package_prefix('realsense2_camera')) /
                           'lib/realsense2_camera/realsense2_camera_node'),
                       '--ros-args', '-r', '__node:=camera', '-r', '__ns:=/bandwidth']
            for k, v in params.items():
                command += ['-p', k + ':=' + (str(v).lower() if isinstance(v, bool) else str(v))]
            with open(logpath, 'w') as log:
                driver = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True)
            def spin():
                if driver.poll() is not None:
                    raise RuntimeError('ROS driver exited; see ' + str(logpath))
                rclpy.spin_once(node, timeout_sec=.02)

        # Wait for both actual streams before beginning a fixed warmup.
        counter.start = time.monotonic()
        counter.end = counter.start + 30
        while len(counter.streams) < 2 and time.monotonic() < counter.end:
            spin()
        if len(counter.streams) != 2:
            raise RuntimeError('Both streams did not arrive within 30 seconds')
        counter.start = float('inf')
        until = time.monotonic() + warmup
        while time.monotonic() < until:
            spin()
        formats = video_formats()
        with counter.lock:
            counter.streams = {}
            counter.start = time.monotonic()
            counter.end = counter.start + duration
        while time.monotonic() < counter.end:
            spin()
        streams = counter.result(duration)
        return {'streams': streams, 'total_payload_MB_s': sum(s['payload_MB_s'] for s in streams.values()),
                'v4l2_formats': formats}
    finally:
        for sensor in reversed(cleanup):
            try:
                sensor.stop()
            finally:
                sensor.close()
        if driver is not None:
            if driver.poll() is None:
                os.killpg(driver.pid, signal.SIGINT)
                try:
                    driver.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(driver.pid, signal.SIGKILL)
                    driver.wait()
        if backend == 'ros' and 'node' in locals():
            node.destroy_node()
            rclpy.shutdown()


def main():
    def interrupted(_sig, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--duration', type=float, default=20)
    p.add_argument('--warmup', type=float, default=5)
    p.add_argument('--repeats', type=int, default=2)
    args = p.parse_args()
    processes = subprocess.check_output(['ps', '-eo', 'comm='], text=True)
    if any('realsense2_' in line for line in processes.splitlines()):
        raise RuntimeError('Existing RealSense driver detected; stop it before benchmarking')
    os.environ['ROS_DOMAIN_ID'] = '187'
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    args.output.mkdir(parents=True, exist_ok=True)
    result = {'serial': SERIAL, 'duration_s': args.duration, 'warmup_s': args.warmup,
              'scope': 'Received image payload only; decimal MB/s; no physical USB counter access',
              'results': []}
    for repeat in range(args.repeats):
        for case, profiles in CASES.items():
            for backend in ('sdk', 'ros') if repeat % 2 == 0 else ('ros', 'sdk'):
                item = dict(repeat=repeat + 1, case=case, backend=backend, profiles=profiles)
                print('START', item, flush=True)
                try:
                    item.update(measure(backend, profiles, args.duration, args.warmup,
                                        args.output / f'{case}-{backend}-{repeat + 1}.log'))
                except Exception as exc:
                    item['error'] = str(exc)
                result['results'].append(item)
                (args.output / 'results.json').write_text(json.dumps(result, indent=2))
                print('RESULT', {k: v for k, v in item.items() if k != 'v4l2_formats'}, flush=True)
                time.sleep(3)


if __name__ == '__main__':
    main()
