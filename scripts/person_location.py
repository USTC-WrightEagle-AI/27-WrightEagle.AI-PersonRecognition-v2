#!/usr/bin/env python3
"""Query a named person's current coordinates from the detector's ROS topic."""
import argparse
import json
import math
import sys
import time


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def xyz(value):
    return isinstance(value, list) and len(value) == 3 and all(finite_number(v) for v in value)


def find_location(payload, name, now, max_age):
    """Return one unambiguous, fresh observation, or None while waiting."""
    if not isinstance(payload, dict):
        return None
    header = payload.get('header')
    if not isinstance(header, dict):
        return None
    stamp = header.get('stamp')
    if not finite_number(stamp) or not 0 <= now - stamp <= max_age:
        return None
    people = payload.get('persons')
    if not isinstance(people, list):
        return None
    matches = [p for p in people if isinstance(p, dict)
               and p.get('name') == name and p.get('name_known') is True]
    if len(matches) > 1:
        raise ValueError(f'Multiple people are identified as "{name}"; cannot uniquely determine coordinates.')
    if not matches or not xyz(matches[0].get('camera_xyz_m')):
        return None
    person = matches[0]
    result = {
        'name': name,
        'person_id': person.get('person_id'),
        'stamp': stamp,
        'unit': 'm',
        'camera_coordinate_frame': payload.get('camera_coordinate_frame') or header.get('frame_id'),
        'camera_coordinate_convention': payload.get('camera_coordinate_convention', '+X right, +Y down, +Z forward'),
        'camera_xyz_m': person['camera_xyz_m'],
    }
    if xyz(person.get('left_base_xyz_m')):
        result['left_base_xyz_m'] = person['left_base_xyz_m']
        result['left_base_transform_validated'] = person.get(
            'left_base_transform_validated', payload.get('left_base_transform_validated', False)) is True
    return result


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('must be a positive number')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description='Query current 3D coordinates in meters by name. Start the camera and detector first.')
    parser.add_argument('name', nargs='?', help='enrolled name (exact match); prompt interactively if omitted')
    parser.add_argument('--timeout', type=positive, default=10.0, help='maximum wait in seconds (default: 10)')
    parser.add_argument('--max-age', type=positive, default=2.0, help='maximum observation age in seconds (default: 2)')
    args = parser.parse_args(argv)
    try:
        name = (args.name if args.name is not None else input('Enter the person name: ')).strip()
    except EOFError:
        parser.error('no person name entered')
    if not name:
        parser.error('person name must not be empty')
    try:
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from std_msgs.msg import String
    except ImportError as error:
        print(f'ROS environment unavailable: {error}. Run via scripts/person_location.sh.', file=sys.stderr)
        return 1

    rclpy.init(args=[])
    node = None
    try:
        node = rclpy.create_node('person_location_query')
        state = {'result': None, 'error': None, 'received': False}

        def receive(message):
            state['received'] = True
            try:
                payload = json.loads(message.data)
            except (ValueError, TypeError):
                return
            try:
                state['result'] = find_location(
                    payload, name, node.get_clock().now().nanoseconds / 1e9, args.max_age)
            except ValueError as error:
                state['error'] = str(error)

        subscription = node.create_subscription(
            String, '/person_identity_locations', receive, qos_profile_sensor_data)
        deadline = time.monotonic() + args.timeout
        while rclpy.ok() and state['result'] is None and state['error'] is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            rclpy.spin_once(node, timeout_sec=min(0.2, remaining))
        if state['error']:
            print(state['error'], file=sys.stderr)
            return 1
        if state['result'] is not None:
            print(json.dumps(state['result'], ensure_ascii=False, allow_nan=False))
            return 0
        detail = ('Detection messages received, but no valid fresh coordinates for this name.' if state['received'] else
                  'No detection messages received. Check the camera, detector and ROS environment.')
        print(f'Query timed out after {args.timeout:g} seconds for "{name}". {detail}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
