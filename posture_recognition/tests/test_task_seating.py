import asyncio
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from task_seating import SeatObservations, SkillError, estimate_center, seating


class SeatingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = {'seats': [{'id': 'left', 'center': [1., 2.], 'radius_m': .4}]}
        self.journal = Mock()

    def test_no_face_is_not_a_free_seat(self):
            seats=self.config["seats"]
            self.assertEqual(seating([],seats,{s["id"]:True for s in seats},False)[seats[0]["id"]],"unknown")
            self.assertEqual(seating([],seats,{},True)[seats[0]["id"]],"unknown")
            self.assertEqual(seating([],seats,{s["id"]:True for s in seats},True)[seats[0]["id"]],"free")
            self.assertEqual(seating([{"map_xyz":None}],seats,{s["id"]:True for s in seats},True)[seats[0]["id"]],"unknown")

    async def test_seated_identity_requires_three_distinct_body_and_face_observations(self):
            seat = self.config["seats"][0]
            person = {"identity_id": "guest_1", "person_id": 7, "source_id": "pose", "pose": "sitting",
                      "conf": .9, "map_xyz": [*seat["center"], 1.]}

            async def reidentify(stamps):
                clock = 0.
                current = iter(stamps)

                def observe():
                    nonlocal clock
                    clock += .1
                    pair = next(current, None)
                    return [dict(person, observed_at=pair[0], identity_observed_at=pair[1])] if pair else []

                observations = SeatObservations([seat], None, observe, self.journal)
                with patch("task_seating.time", SimpleNamespace(monotonic=lambda: clock)), \
                        patch("task_seating.asyncio", SimpleNamespace(sleep=AsyncMock())):
                    return await observations.reidentify(["guest_1"], .5)

            for stamps in ([(10., 9.6), (10., 9.7), (10., 9.8)], [(10., 9.9), (10.1, 9.9), (10.2, 9.9)]):
                with self.subTest(stamps=stamps), self.assertRaisesRegex(TimeoutError, "SEATED_IDENTITY_NOT_VERIFIED"):
                    await reidentify(stamps)
            self.assertEqual(await reidentify([(10., 9.9), (10.1, 10.), (10.2, 10.1)]), {"guest_1": seat["id"]})

@unittest.skipUnless(importlib.util.find_spec("numpy"), "LiDAR observations require NumPy")
class SeatLidarTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.np = np
        self.random = np.random.default_rng(58)

    def cloud(self, *chairs):
        np = self.np
        points = []
        for x, y in chairs:
            width = self.random.uniform(-.21, .21, 250) + y
            points.append(np.column_stack((self.random.uniform(x - .21, x + .21, 250), width, np.full(250, .38))))
            points.append(np.column_stack((np.full(250, x + .21), width, self.random.uniform(.58, .95, 250))))
        wall = np.column_stack((np.full(350, 2.15), self.random.uniform(-.45, .45, 350),
                                self.random.uniform(.57, 1.04, 350)))
        points.append(wall)
        xyz = np.concatenate(points)
        return xyz + self.random.normal(0, .004, xyz.shape)

    def test_extracts_seat_in_front_of_distant_wall(self):
        center, agreement = estimate_center([self.cloud((1.25, -.07)) for _ in range(14)])
        self.assertAlmostEqual(center[0], 1.25, delta=.05)
        self.assertAlmostEqual(center[1], -.07, delta=.05)
        self.assertLess(agreement, .03)

    def test_rejects_wall_without_seat(self):
        with self.assertRaisesRegex(SkillError, "NO_UNIQUE_CHAIR"):
            estimate_center([self.cloud() for _ in range(14)])

    def test_rejects_two_plausible_chairs(self):
        with self.assertRaisesRegex(SkillError, "NO_UNIQUE_CHAIR"):
            estimate_center([self.cloud((.93, .0), (1.73, .0)) for _ in range(14)])

    def test_rejects_inconsistent_observations(self):
        with self.assertRaisesRegex(SkillError, "CENTER_UNSTABLE"):
            estimate_center([self.cloud((1.20, .0)) for _ in range(7)] +
                            [self.cloud((1.40, .0)) for _ in range(7)])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "ROS cloud/depth observations require NumPy")
class SeatingSensorPortTests(unittest.IsolatedAsyncioTestCase):
    def test_depth_clearance_rejects_obstruction_missing_data_and_stale_images(self):
        import numpy as np
        import task_seating
        depth = SimpleNamespace(encoding='16UC1', width=64, height=64, step=128,
                                is_bigendian=False, header=SimpleNamespace(frame_id='camera'))
        info = SimpleNamespace(d=[0.]*5, k=[100.,0.,32.,0.,100.,32.,0.,0.,1.])
        ros = SimpleNamespace(latest=lambda key, age: depth if key=='depth' else info,
                              stamp=lambda message: 100., xyz=lambda *args: (0.,0.,1.))
        seat = {'center':[1.,0.]}
        with patch.object(task_seating, 'time', SimpleNamespace(time=lambda:100.1)):
            for distance, expected in [(2000,True),(800,False),(0,False)]:
                depth.data = np.full((64,64),distance,dtype='<u2').tobytes()
                self.assertEqual(task_seating.seat_visible(ros,seat),expected)
            ros.stamp = lambda message:90.
            self.assertFalse(task_seating.seat_visible(ros,seat))
            ros.latest = lambda key, age:None
            self.assertFalse(task_seating.seat_visible(ros,seat))

    async def test_lidar_uses_timestamped_tf_and_releases_its_subscription(self):
        import numpy as np
        import threading
        import task_seating
        clock, callbacks = [0.], []
        pose = SimpleNamespace(x=0.,y=0.,yaw=0.,map_epoch='map')
        transform = SimpleNamespace(translation=SimpleNamespace(x=0.,y=0.,z=0.),
                                    rotation=SimpleNamespace(x=0.,y=0.,z=0.,w=1.))
        ros = SimpleNamespace(map_id='map',lock=threading.RLock(),
                              base_is_stopped=lambda:True,
                              tf=Mock(),node=Mock(),stamp=lambda message:message.stamp,
                              sample=lambda **kwargs:SimpleNamespace(localization_healthy=True,pose=pose))
        ros.tf.lookup_transform.return_value = SimpleNamespace(transform=transform)
        ros.node.create_subscription.side_effect = lambda cls,topic,callback,qos:callbacks.append(callback) or 'cloud-sub'
        async def receive(delay):
            clock[0] += .25
            callbacks[0](SimpleNamespace(stamp=1000.+clock[0],header=SimpleNamespace(
                stamp=1000.+clock[0],frame_id='lidar')))
        raw = np.array([(1.,0.,.4)],dtype=[('x','f4'),('y','f4'),('z','f4')])
        modules = {'rclpy.qos':SimpleNamespace(qos_profile_sensor_data=object()),
                   'rclpy.time':SimpleNamespace(Time=SimpleNamespace(from_msg=lambda stamp:stamp)),
                   'sensor_msgs.msg':SimpleNamespace(PointCloud2=object),
                   'sensor_msgs_py.point_cloud2':SimpleNamespace(read_points=lambda *args,**kwargs:raw),
                   'tf2_ros':SimpleNamespace(TransformException=RuntimeError)}
        with patch.dict(sys.modules,modules), \
             patch.object(task_seating,'time',SimpleNamespace(time=lambda:1000.+clock[0],monotonic=lambda:clock[0])), \
             patch.object(task_seating,'asyncio',SimpleNamespace(sleep=receive)), \
             patch.object(task_seating,'estimate_center',return_value=([1.2,.1],.01)) as estimate:
            self.assertEqual(await task_seating.lidar_seat_center(ros,pose,12),([1.2,.1],.01))
        self.assertEqual(len(estimate.call_args.args[0]),20)
        self.assertTrue(all(points.shape==(1,3) for points in estimate.call_args.args[0]))
        ros.node.destroy_subscription.assert_called_once_with('cloud-sub')
        self.assertEqual(ros.node.create_subscription.call_args.args[1],'/r1_arm_self_filter_3d/cloud')
