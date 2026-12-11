"""Enrollment keeps the same head profile for direct and launcher entry points."""
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from remember_person import build_parser, validate_args


class EnrollmentConfigTests(unittest.TestCase):
    def test_direct_enrollment_uses_low_resolution_calibration(self):
        args = build_parser().parse_args(['Guest'])
        validate_args(args)
        self.assertEqual((args.width, args.height, args.fps), (640, 480, 15))
        self.assertEqual(args.calibration_dir, ROOT / 'calibration/head_d455')

    def test_head_profile_override_is_rejected_before_opening_camera(self):
        for options in (['--width', '1280'], ['--height', '720'], ['--fps', '30']):
            with self.subTest(options=options):
                args = build_parser().parse_args(['Guest', *options])
                with self.assertRaisesRegex(ValueError, '640x480 at 15 FPS'):
                    validate_args(args)


if __name__ == '__main__':
    unittest.main()
