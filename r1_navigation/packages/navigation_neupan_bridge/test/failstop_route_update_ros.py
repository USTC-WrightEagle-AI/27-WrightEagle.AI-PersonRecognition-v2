"""Actual Navigator/Controller route revisions in isolated domain 192, no driver."""
import copy
import json
import os
from pathlib import Path as FilePath
import subprocess
import sys
import time
import unittest
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import Path
from rclpy.action import ActionServer
from r1_neupan_runtime.srv import UpdatePath
from std_msgs.msg import String
from failstop_navigator_owner_ros import NavigatorOwner
import failstop_chain_ros as chain
import failstop_navigator_ros as navigator


class RouteUpdateNavigator(NavigatorOwner):
    def start(self,exe,params,remaps):
        if exe == navigator.NAVIGATOR and self._testMethodName == "test_delayed_route_response_keeps_execution":
            report=self.report/"route-delay-peer"
            log=open(self.report/"route-delay-peer.log","w");self.logs.append(log)
            helper=FilePath(__file__).with_name("route_update_delay_peer.py")
            self.procs.append(subprocess.Popen([sys.executable,str(helper),str(report)],stdout=log,stderr=subprocess.STDOUT))
            self.until(lambda:(report/"ready.json").is_file(),5.)
            remaps=[*remaps,"/update_follow_path:="+chain.PREFIX+"delayed_route"]
        super().start(exe,params,remaps)

    def setUp(self):
        self.route_service_unavailable = self._testMethodName == "test_route_service_gap_keeps_current_execution"
        super().setUp()
        self.allow_bend = False
        self.planners[0].destroy()
        def compute(handle):
            self.planner_calls.append(time.monotonic())
            result = ComputePathToPose.Result()
            result.path.header.frame_id = 'map'
            result.path.header.stamp = self.node.get_clock().now().to_msg()
            target = handle.request.goal
            for x, y in [(0., 0.), (1., .25 if self.allow_bend else 0.),
                         (2., 0.), (target.pose.position.x, 0.)]:
                pose = PoseStamped(); pose.header = result.path.header
                pose.pose.position.x = x; pose.pose.position.y = y; pose.pose.orientation.w = 1.
                result.path.poses.append(pose)
            handle.succeed()
            return result
        self.planners[0] = ActionServer(self.node, ComputePathToPose, '/compute_path_to_pose', compute)

    def test_replanning_keeps_uuid_and_updates_material_route(self):
        client, handle, result = self.send_top()
        attempt = self.moving_attempt(result)
        initial_path = self.context['path_version']
        proofs = []
        self.node.create_subscription(String, '/neupan_route_preview',
            lambda msg: proofs.append(json.loads(msg.data)), 10)
        self.allow_bend = True
        marker = time.monotonic()
        for _ in range(16):
            self.position += .035
            next_step = time.monotonic() + .25
            self.until(lambda: time.monotonic() >= next_step or result.done(), 1.)
            self.assertFalse(result.done())
            self.assertEqual(self.context['path_version'], initial_path)
        self.assertFalse(proofs)
        steady = [(v, w) for t, v, w in self.outputs if marker+.2 < t < time.monotonic()-.1]
        self.assertGreater(len(steady), 20)
        self.assertLess(sum(abs(v) < .005 and abs(w) < .005 for v, w in steady)/len(steady), .05)
        self.until(lambda: self.context['path_version'] > initial_path or result.done(), 8.)
        self.assertFalse(result.done())
        self.until(lambda: bool(proofs))
        self.assertTrue(all(p['navigation_attempt_id'] == attempt and
                            p['path_version'] == initial_path for p in proofs))
        self.assertEqual(self.context['path_version'], initial_path + 1)
        attempts = {j['navigation_attempt_id'] for _, j in self.contexts if j['state'] == 'ACTIVE'}
        self.assertEqual(attempts, {attempt})
        self.assertFalse(any(j['state'] == 'END' for _, j in self.contexts))
        self.assertFalse(any(j.get('fault_latched') for _, j in self.runtime_statuses))
        (self.report/'route-update-result.json').write_text(json.dumps(dict(
            attempt=attempt, planner_calls=len(self.planner_calls),
            zero_fraction=sum(abs(v)<.005 and abs(w)<.005 for v,w in steady)/len(steady),
            initial_path_version=initial_path, final_path_version=self.context['path_version'],
            worker=self.worker_mode, physical_motion=False), indent=2))
        self.cancel_top(handle, result)
        client.destroy()

    def test_delayed_route_response_keeps_execution(self):
        client,handle,result=self.send_top()
        attempt=self.moving_attempt(result)
        initial=self.context["path_version"]
        self.allow_bend=True
        self.until(lambda:self.context["path_version"]>initial or result.done(),8.)
        self.assertFalse(result.done())
        peer=self.report/"route-delay-peer/events.json"
        self.until(lambda:peer.exists() and any("delayed_response" in e for e in json.loads(peer.read_text())),5.)
        events=json.loads(peer.read_text())
        confirmed=[e for e in events if e.get("accepted") and e.get("delayed_response",0)-e["actual_response"]>.8]
        self.assertTrue(confirmed)
        event=confirmed[0]
        rows=[(v,w) for t,v,w in self.outputs if event["received"]<t<event["delayed_response"]]
        self.assertGreater(len(rows),10)
        self.assertTrue(all(abs(v)>1e-8 or abs(w)>1e-8 for v,w in rows),rows)
        self.assertFalse(result.done())
        self.assertFalse(any(j.get("fault_latched") for _,j in self.runtime_statuses))
        self.assertEqual({j["navigation_attempt_id"] for _,j in self.contexts if j["state"]=="ACTIVE"},{attempt})
        self.cancel_top(handle,result)
        client.destroy()

    def test_route_service_gap_keeps_current_execution(self):
        client, handle, result = self.send_top()
        attempt = self.moving_attempt(result)
        self.allow_bend = True
        start = time.monotonic()
        self.until(lambda: time.monotonic() > start + 3.5 or result.done(), 5.)
        self.assertFalse(result.done())
        self.assertTrue(any(t > start + 1. and v > .04 for t,v,w in self.outputs))
        self.assertFalse(any(j.get('fault_latched') for _,j in self.runtime_statuses))
        self.assertEqual({j['navigation_attempt_id'] for _,j in self.contexts if j['state']=='ACTIVE'}, {attempt})
        self.cancel_top(handle, result)
        client.destroy()

    def test_update_rejects_wrong_execution_terminal_and_retired_goal(self):
        client, handle, result = self.send_top()
        attempt = self.moving_attempt(result)
        update = self.node.create_client(UpdatePath, '/update_follow_path')
        self.until(update.service_is_ready)
        path = Path(); path.header.frame_id = 'map'
        for x in (0., 2., 4.):
            pose = PoseStamped(); pose.header.frame_id = 'map'
            pose.pose.position.x = x; pose.pose.orientation.w = 1.; path.poses.append(pose)
        request = UpdatePath.Request(authority_boot_id=self.context['authority_boot_id'],
                                     navigation_attempt_id=attempt, revision_sequence=1000000, path=path)
        for field, value in [('authority_boot_id', 'old-boot'), ('navigation_attempt_id', 'old-attempt')]:
            wrong = copy.deepcopy(request); setattr(wrong, field, value)
            self.assertFalse(self.future(update.call_async(wrong)).accepted)
        wrong = copy.deepcopy(request); wrong.path.poses[-1].pose.position.x = 5.
        self.assertFalse(self.future(update.call_async(wrong)).accepted)
        wrong = copy.deepcopy(request); wrong.path.poses[1].pose.position.x = float('nan')
        self.assertFalse(self.future(update.call_async(wrong)).accepted)
        self.assertTrue(self.future(update.call_async(request)).accepted)
        self.assertFalse(self.future(update.call_async(request)).accepted)
        older = copy.deepcopy(request); older.revision_sequence -= 1
        self.assertFalse(self.future(update.call_async(older)).accepted)
        self.assertFalse(result.done())
        self.cancel_top(handle, result)
        self.assertFalse(self.future(update.call_async(request)).accepted)
        self.assertFalse(any(j.get('fault_latched') for _, j in self.runtime_statuses))
        client.destroy(); self.node.destroy_client(update)


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(RouteUpdateNavigator(name) for name in (
        'test_replanning_keeps_uuid_and_updates_material_route',
        'test_route_service_gap_keeps_current_execution',
        'test_delayed_route_response_keeps_execution',
        'test_update_rejects_wrong_execution_terminal_and_retired_goal',
        'test_preemption_rejects_old_owner_replay'))
