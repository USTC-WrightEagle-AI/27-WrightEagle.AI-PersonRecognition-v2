"""A running worker must see enrollment performed after its first request."""
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'posture_recognition/src'))
sys.path.insert(0, str(ROOT))
import face_identity_worker as worker
from face_robot.database import FaceDatabase


class WorkerReloadTests(unittest.TestCase):
    def test_new_enrollment_is_used_without_restarting_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'faces.npz'
            writer = FaceDatabase(path)
            query = np.array([0., 1., 0., 0.], dtype=np.float32)
            writer.upsert('Existing', np.array([1., 0., 0., 0.], dtype=np.float32))
            requests = io.BytesIO()
            for sequence in (1, 2):
                packet = io.BytesIO()
                np.savez(packet, sequence=sequence, frame=np.zeros((2, 2, 3), dtype=np.uint8),
                         track_ids=[1], boxes=[[0, 0, 2, 2]], keypoints=np.zeros((1, 17, 3)),
                         identity_request=json.dumps(None))
                data = packet.getvalue()
                requests.write(struct.pack('!I', len(data)) + data)
            requests.seek(0)
            responses = []

            def recognize(engine, database, *args, **kwargs):
                match = database.match(query, .45)
                return [{'track_id': 1, 'name': match.name, 'known': match.known, 'score': match.score}]

            def emit(response):
                responses.append(response)
                if len(responses) == 1:
                    writer.upsert('NewGuest', query)

            with mock.patch.object(sys, 'argv', ['worker', '--database', str(path)]), \
                    mock.patch.object(sys, 'stdin', SimpleNamespace(buffer=requests)), \
                    mock.patch.object(sys, 'stderr', io.StringIO()), \
                    mock.patch.object(worker, 'FaceEngine', return_value=object()), \
                    mock.patch.object(worker, 'recognize_tracks', side_effect=recognize), \
                    mock.patch.object(worker, 'emit', side_effect=emit):
                worker.main()
            self.assertFalse(responses[0]['matches'][0]['known'])
            self.assertEqual(responses[1]['matches'][0]['name'], 'NewGuest')
            self.assertNotEqual(responses[0]['database_revision'], responses[1]['database_revision'])


if __name__ == '__main__':
    unittest.main()
