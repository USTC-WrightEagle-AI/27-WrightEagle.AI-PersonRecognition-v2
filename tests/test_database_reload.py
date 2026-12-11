import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from face_robot.database import FaceDatabase


class DatabaseLocationTests(unittest.TestCase):
    def test_all_entry_points_and_detector_use_date_directory(self):
        import manage_faces
        import recognize_person
        import remember_person
        import yaml
        root = Path(__file__).resolve().parents[1]
        expected = root / 'date/faces.npz'
        for module, arguments in ((manage_faces, ['list']),
                                  (recognize_person, []),
                                  (remember_person, ['Guest'])):
            with self.subTest(entry=module.__name__):
                self.assertEqual(module.build_parser().parse_args(arguments).database, expected)
        config = root / 'posture_recognition/config/pose_3d_config.yaml'
        settings = yaml.safe_load(config.read_text())
        self.assertEqual((config.parent / settings['face_recognition']['database']).resolve(), expected)


class DatabaseReloadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / 'faces.npz'
        self.a = np.array([1., 0., 0., 0.], dtype=np.float32)
        self.b = np.array([0., 1., 0., 0.], dtype=np.float32)

    def test_running_reader_sees_enrollment_and_deletion(self):
        reader = FaceDatabase(self.path)
        writer = FaceDatabase(self.path)
        writer.upsert('Alice', self.a)
        self.assertTrue(reader.reload_if_changed())
        self.assertEqual(reader.match(self.a, .45).name, 'Alice')
        writer.upsert('Bob', self.b)
        self.assertTrue(reader.reload_if_changed())
        self.assertEqual(reader.match(self.b, .45).name, 'Bob')
        writer.remove('Alice')
        self.assertTrue(reader.reload_if_changed())
        self.assertFalse(reader.match(self.a, .45).known)

    def test_atomic_replacement_is_detected_even_with_same_timestamp(self):
        writer = FaceDatabase(self.path)
        writer.upsert('Alice', self.a)
        reader = FaceDatabase(self.path)
        old = self.path.stat()
        writer.upsert('Alice', self.b, replace=True)
        os.utime(self.path, ns=(old.st_atime_ns, old.st_mtime_ns))
        self.assertTrue(reader.reload_if_changed())
        self.assertEqual(reader.match(self.b, .45).name, 'Alice')
        self.assertFalse(reader.match(self.a, .45).known)

    def test_unchanged_database_is_not_loaded_again(self):
        db = FaceDatabase(self.path)
        db.upsert('Alice', self.a)
        with mock.patch.object(db, 'load') as load:
            self.assertFalse(db.reload_if_changed())
            load.assert_not_called()

    def test_invalid_update_preserves_last_valid_data_and_can_recover(self):
        db = FaceDatabase(self.path)
        db.upsert('Alice', self.a)
        revision = db.revision
        self.path.write_bytes(b'invalid')
        with self.assertRaises(ValueError):
            db.reload_if_changed()
        self.assertEqual(db.revision, revision)
        self.assertEqual(db.match(self.a, .45).name, 'Alice')
        writer = FaceDatabase(None)
        writer.path = self.path
        writer.upsert('Bob', self.b)
        self.assertTrue(db.reload_if_changed())
        self.assertEqual(db.names, ['Bob'])

    def test_removed_file_clears_reader_and_memory_database_is_isolated(self):
        db = FaceDatabase(self.path)
        db.upsert('Alice', self.a)
        self.path.unlink()
        self.assertTrue(db.reload_if_changed())
        self.assertEqual(db.names, [])
        memory = FaceDatabase(None)
        memory.upsert('Guest', self.b)
        self.assertFalse(memory.reload_if_changed())
        self.assertEqual(memory.names, ['Guest'])


if __name__ == '__main__':
    unittest.main()
