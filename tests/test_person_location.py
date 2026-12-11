"""Name query checks without loading models or opening the camera."""
import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'person_location', Path(__file__).resolve().parents[1] / 'scripts/person_location.py')
query = importlib.util.module_from_spec(spec)
spec.loader.exec_module(query)


class PersonLocationTests(unittest.TestCase):
    def setUp(self):
        self.payload = {
            'header': {'stamp': 100.0, 'frame_id': 'head_camera_color_optical_frame'},
            'persons': [
                {'name': 'Alice', 'name_known': True, 'person_id': 7,
                 'camera_xyz_m': [0.2, -0.1, 1.5]},
                {'name': 'Bob', 'name_known': True, 'person_id': 8,
                 'camera_xyz_m': [-0.5, 0.3, 2.0]},
            ],
        }

    def test_selects_requested_person_and_preserves_frame(self):
        result = query.find_location(self.payload, 'Bob', 100.5, 2)
        self.assertEqual(result['person_id'], 8)
        self.assertEqual(result['camera_xyz_m'], [-0.5, 0.3, 2.0])
        self.assertEqual(result['unit'], 'm')
        self.assertEqual(result['camera_coordinate_frame'], 'head_camera_color_optical_frame')

    def test_missing_unknown_stale_and_future_are_not_returned(self):
        self.assertIsNone(query.find_location(self.payload, 'Charlie', 100.5, 2))
        self.assertIsNone(query.find_location(self.payload, 'Alice', 103, 2))
        self.assertIsNone(query.find_location(self.payload, 'Alice', 99, 2))
        self.payload['persons'][0]['name_known'] = False
        self.assertIsNone(query.find_location(self.payload, 'Alice', 100.5, 2))

    def test_ambiguous_identity_is_rejected_even_if_one_has_no_depth(self):
        duplicate = copy.deepcopy(self.payload['persons'][0])
        duplicate.pop('camera_xyz_m')
        self.payload['persons'].append(duplicate)
        with self.assertRaisesRegex(ValueError, 'cannot uniquely determine'):
            query.find_location(self.payload, 'Alice', 100.5, 2)

    def test_invalid_depth_is_not_returned(self):
        for value in (None, [], [1, 2], [1, 2, float('nan')], [1, 2, float('inf')], [True, 2, 3]):
            self.payload['persons'][0]['camera_xyz_m'] = value
            self.assertIsNone(query.find_location(self.payload, 'Alice', 100.5, 2))

    def test_base_coordinates_keep_validation_status(self):
        person = self.payload['persons'][0]
        person['left_base_xyz_m'] = [1, 2, 3]
        result = query.find_location(self.payload, 'Alice', 100.5, 2)
        self.assertEqual(result['left_base_xyz_m'], [1, 2, 3])
        self.assertIs(result['left_base_transform_validated'], False)
        person['left_base_transform_validated'] = True
        self.assertIs(query.find_location(self.payload, 'Alice', 100.5, 2)['left_base_transform_validated'], True)

    def test_malformed_payload_is_ignored(self):
        for value in ([], None, {}, {'header': []}, {'header': {'stamp': '100'}},
                      {'header': {'stamp': 100}, 'persons': None}):
            self.assertIsNone(query.find_location(value, 'Alice', 100.5, 2))


if __name__ == '__main__':
    unittest.main()
