"""Exercise the original ROS pipeline with transport stubs, not live DDS."""

import importlib.util
import json
from pathlib import Path
import sys
import types
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.engine.results import Results

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from depth_backproject import DepthBackProjector
from person_identity import NameBinder
from rgb_classifier import ResNetPoseClassifier


def load_ros_node():
    names = ["cv_bridge", "rclpy", "rclpy.node", "rclpy.qos", "rcl_interfaces",
             "rcl_interfaces.srv", "sensor_msgs", "sensor_msgs.msg", "std_msgs",
             "std_msgs.msg", "message_filters"]
    stubs = {name: types.ModuleType(name) for name in names}
    stubs["cv_bridge"].CvBridge = object
    stubs["cv_bridge"].CvBridgeError = RuntimeError
    stubs["rclpy.node"].Node = object
    stubs["rclpy.qos"].qos_profile_sensor_data = object()
    stubs["rcl_interfaces.srv"].GetParameters = object
    stubs["sensor_msgs.msg"].CameraInfo = object
    stubs["sensor_msgs.msg"].Image = object
    stubs["std_msgs.msg"].String = lambda data: types.SimpleNamespace(data=data)
    spec = importlib.util.spec_from_file_location("rgb_ros_contract", ROOT / "src" / "pose_classifier_3d_ros.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module.PoseClassifier3DNode


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(json.loads(message.data))


class RGBDPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.NodeClass = load_ros_node()
        cls.classifier = ResNetPoseClassifier(ROOT / "models" / "resnet18_polar5.pth", device="cpu")

    def test_local_engine_selection_and_portable_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            config = str(Path(directory) / 'config.yaml')
            engine = Path(directory) / 'local.engine'
            settings = {'weights_path': 'portable.pt', 'engine_path': 'local.engine', 'device': 0}
            portable = str(Path(directory) / 'portable.pt')
            with patch('importlib.util.find_spec', return_value=object()):
                self.assertEqual(self.NodeClass._select_model_path(settings, config), portable)
                engine.touch()
                self.assertEqual(self.NodeClass._select_model_path(settings, config), str(engine))
                self.assertEqual(self.NodeClass._select_model_path(dict(settings, device='cpu'), config), portable)
            with patch('importlib.util.find_spec', return_value=None):
                self.assertEqual(self.NodeClass._select_model_path(settings, config), portable)

    def test_database_revision_resets_old_names_but_not_same_revision_history(self):
        self.node.name_binder = NameBinder(confirmations=2)
        response = {'session': None, 'database_revision': [1, 10, 20],
                    'matches': [{'track_id': 41, 'name': 'Alice', 'known': True, 'score': .9}]}
        self.node._update_identities(response, [41], 10.)
        self.assertFalse(self.node.name_binder.identity(41)['known'])
        self.node._update_identities(response, [41], 10.1)
        self.assertEqual(self.node.name_binder.identity(41)['name'], 'Alice')
        response = {'session': None, 'database_revision': [2, 11, 20], 'matches': []}
        self.node._update_identities(response, [41], 10.2)
        self.assertFalse(self.node.name_binder.identity(41)['known'])

    def test_crowded_labels_stay_inside_frame_without_overlapping(self):
        occupied = [(0,0,640,24), (0,456,640,480)]
        boxes = [(220,80,420,430), (250,85,450,435), (270,90,470,440)]
        occupied.extend((x1,y1,x2,y1+int((y2-y1)*.22)) for x1,y1,x2,y2 in boxes)
        for box in boxes:
            x,y = self.NodeClass._place_label(box, (200,52), (640,480), occupied)
            self.assertGreaterEqual(x,4)
            self.assertGreaterEqual(y,4)
            self.assertLessEqual(x+200,636)
            self.assertLessEqual(y+52,476)
            for left,top,right,bottom in occupied:
                self.assertFalse(x<right and x+200>left and y<bottom and y+52>top)
            occupied.append((x,y,x+200,y+52))

    def setUp(self):
        node = object.__new__(self.NodeClass)
        self.classifier.reset()
        node.classifier = self.classifier
        node.conf_threshold, node.input_size, node.device = .35, 640, "cpu"
        node.tracker_config = str(ROOT / "config" / "bytetrack.yaml")
        node.down_axis = np.array([0., 1., 0.])
        node.backprojector = DepthBackProjector(100, 100, 100, 50)
        node.nearest_only = False
        node.face_interval, node.frame_sequence = 1, 0
        node.name_binder = NameBinder(confirmations=1)
        self.face_requests = []
        node.face_client = types.SimpleNamespace(
            poll=lambda: {"matches": [{"track_id": 41, "name": "Alice", "known": True, "score": .9}]},
            submit=lambda *args: self.face_requests.append(args), pop_error=lambda: None)
        node.base_transform = np.eye(4)
        node.base_transform[:3, 3] = [1, 2, 3]
        node.base_transform_validated = False
        node._log_throttled = lambda *args: None
        self.tracker_calls = []
        self.empty = False
        points = np.zeros((2, 17, 2), dtype=np.float32)
        for i, x in enumerate([50, 150]):
            points[i, :] = [x, 45]
            points[i, 5], points[i, 6] = [x - 10, 30], [x + 10, 30]
            points[i, 11], points[i, 12] = [x - 10, 60], [x + 10, 60]
        self.points = points
        self.output = Results(
            orig_img=np.zeros((120, 200, 3), dtype=np.uint8), path="synthetic", names={0: "person"},
            boxes=torch.tensor([[20, 5, 80, 100, 41, .9, 0], [120, 5, 180, 100, 9, .9, 0]]),
            keypoints=torch.cat([torch.from_numpy(points), torch.ones((2, 17, 1))], dim=2))

        def track(frame, **kwargs):
            self.tracker_calls.append(kwargs)
            return [] if self.empty else [self.output]

        node.model = types.SimpleNamespace(track=track)
        node.publish_image, node.frame_skip, node.frame_count = False, 0, 0
        node.last_callback_time, node.realtime_fps, node.debug = None, 0.0, False
        node.image_width, node.image_height = 200, 120
        node.results_pub, node.identity_locations_pub = Publisher(), Publisher()
        node.bridge = types.SimpleNamespace(imgmsg_to_cv2=lambda msg, encoding: msg.frame)
        self.frame = np.full((120, 200, 3), (20, 50, 220), dtype=np.uint8)
        self.depth = np.full((120, 200), 2000, dtype=np.uint16)
        self.node = node

    def run_callback(self):
        header = types.SimpleNamespace(stamp=types.SimpleNamespace(sec=10, nanosec=123000000),
                                       frame_id="head_camera_color_optical_frame")
        rgb = types.SimpleNamespace(frame=self.frame, header=header)
        depth = types.SimpleNamespace(frame=self.depth, encoding="16UC1")
        with patch.object(self.classifier, "_predict", return_value=np.array(
                [[0, 1, 0, 0, 0], [0, 0, 0, 1, 0]], dtype=np.float32)):
            self.node.callback(rgb, depth)
        return self.node.results_pub.messages[-1]

    def test_rgb_labels_preserve_original_ids_face_inputs_xyz_and_json_schema(self):
        result = self.run_callback()
        self.assertEqual({"header", "fps", "realtime_fps", "tracking", "camera_coordinate_frame",
                          "camera_coordinate_convention", "left_base_transform_validated", "num_persons", "persons"},
                         set(result))
        self.assertEqual("ByteTrack", result["tracking"])
        self.assertEqual(10.123, result["header"]["stamp"])
        self.assertEqual([41, 9], [p["person_id"] for p in result["persons"]])
        first, second = result["persons"]
        self.assertEqual(("sitting", "sitting", 1.0, "Alice"),
                         (first["pose"], first["pose_cn"], first["conf"], first["name"]))
        self.assertEqual("lying", second["pose"])
        self.assertEqual({"bbox", "person_id", "name", "name_known", "face_score", "pose", "pose_cn", "conf",
                          "features", "distance_m", "camera_xyz_m", "left_base_xyz_m", "left_base_transform_validated"},
                         set(first))
        np.testing.assert_allclose(first["camera_xyz_m"], [-1., -.1, 2.])
        np.testing.assert_allclose(first["left_base_xyz_m"], [0., 1.9, 5.])
        self.assertFalse(first["left_base_transform_validated"])
        self.assertEqual({"track_id", "history_size", "warmup", "stale_feature", "stale_count"}, set(first["features"]))
        sequence, frame, detections = self.face_requests[0]
        self.assertEqual(1, sequence)
        self.assertIs(self.frame, frame)
        np.testing.assert_array_equal(detections[0]["kpts_2d"][:, :2], self.points[0])
        self.assertEqual((17, 4), detections[0]["kpts_3d"].shape)
        self.assertEqual([41, 9], [d["track_id"] for d in detections])
        self.assertTrue(self.tracker_calls[0]["persist"])
        self.assertEqual(self.node.tracker_config, self.tracker_calls[0]["tracker"])
        identity = self.node.identity_locations_pub.messages[0]
        self.assertEqual({"person_id", "name", "name_known", "face_score", "camera_xyz_m",
                          "left_base_xyz_m", "left_base_transform_validated"}, set(identity["persons"][0]))

    def test_enrollment_confirms_only_the_sampled_track_in_the_first_pose(self):
        node = self.node
        node.task_session = True
        node.identity_session = "task-test"
        node.enrollment = {"id": "request", "track_id": 41, "label": "guest_1", "deadline": float("inf")}
        node.enrollment_receipt = None
        node.enrollment_pub = Publisher()
        node.face_evidence = {}
        node.name_binder = NameBinder(confirmations=2)
        response = {
            "session": "task-test", "capture_stamp": 10.123,
            "matches": [{"track_id": 9, "name": "guest_1", "known": True, "score": .9}],
            "enrollment": {"id": "request", "ok": True, "samples": 10},
        }
        node.face_client.poll = lambda: response

        wrong_track, other = self.run_callback()["persons"]
        self.assertFalse(wrong_track["name_known"])
        self.assertNotIn("enrollment", other)
        self.assertEqual([], node.enrollment_pub.messages)

        response["matches"] = [{"track_id": 41, "name": "guest_1", "known": True, "score": .9}]
        enrolled, other = self.run_callback()["persons"]
        self.assertTrue(enrolled["name_known"])
        self.assertEqual("guest_1", enrolled["name"])
        self.assertEqual(10.123, enrolled["identity_observed_at"])
        self.assertEqual({"id": "request", "samples": 10}, enrolled["enrollment"])
        self.assertFalse(other["name_known"])
        self.assertNotIn("enrollment", other)
        self.assertTrue(node.enrollment_pub.messages[0]["ok"])

    def test_label_only_request_binds_the_current_track_from_vision(self):
        node = self.node
        node.task_session = True
        node.identity_session = "task-test"
        node.enrollment = None
        node.enrollment_receipt = None
        node.enrollment_pub = Publisher()
        node.face_evidence = {}
        node.active_tracks = set()
        node._enrollment_request(types.SimpleNamespace(data=json.dumps(
            {"op": "enroll", "id": "request", "session": "task-test", "label": "guest_1"})))
        self.assertIsNone(node.enrollment["track_id"])
        node.face_client.poll = lambda: {
            "session": "task-test", "capture_stamp": 10.123,
            "matches": [{"track_id": 9, "name": "guest_1", "known": True, "score": .9}],
            "enrollment": {"id": "request", "ok": True, "samples": 10},
        }
        guest = self.run_callback()["persons"][1]
        self.assertEqual((9, "guest_1"), (guest["person_id"], guest["name"]))
        self.assertEqual({"id": "request", "samples": 10}, guest["enrollment"])

    def test_shared_detector_keeps_regular_identity_outside_task_session(self):
        node = self.node
        node.task_session = True
        node.identity_session = None
        node.enrollment_receipt = None
        node.enrollment_pub = Publisher()
        node.active_tracks = set()
        node.face_evidence = {}

        self.assertEqual("Alice", self.run_callback()["persons"][0]["name"])
        self.assertEqual(3, len(self.face_requests[-1]))
        node._enrollment_request(types.SimpleNamespace(data=json.dumps(
            {"op": "start", "id": "begin", "session": "task"})))
        self.assertEqual("Unknown", self.run_callback()["persons"][0]["name"])
        self.assertEqual("task", self.face_requests[-1][3]["session"])
        node._enrollment_request(types.SimpleNamespace(data=json.dumps(
            {"op": "end", "id": "finish", "session": "task"})))
        self.assertEqual("Alice", self.run_callback()["persons"][0]["name"])
        self.assertEqual(3, len(self.face_requests[-1]))
        self.assertEqual({"id": "finish", "session": "task", "ok": True}, node.enrollment_pub.messages[-1])

    def test_missing_depth_does_not_block_rgb_posture_or_invent_xyz(self):
        self.depth[:] = 0
        result = self.run_callback()
        self.assertEqual(["sitting", "lying"], [p["pose"] for p in result["persons"]])
        for person in result["persons"]:
            self.assertNotIn("camera_xyz_m", person)
            self.assertNotIn("distance_m", person)

    def test_empty_detection_does_not_publish_old_people_or_call_face_worker(self):
        self.run_callback()
        self.empty = True
        result = self.node._detect_and_classify(self.frame, self.depth)
        self.assertEqual([], result)
        self.assertEqual(1, len(self.face_requests))


if __name__ == "__main__":
    unittest.main()
