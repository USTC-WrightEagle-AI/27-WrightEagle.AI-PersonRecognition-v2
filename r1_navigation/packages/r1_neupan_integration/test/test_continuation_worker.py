"""Actual spawned NeuPAN revalidator; no ROS, driver or physical motion."""
import time
import unittest
from pathlib import Path
import numpy as np
from r1_neupan_integration.continuation_worker import ContinuationWorker, _result_is_relevant

ROOT=Path(__file__).resolve().parents[3]

class ContinuationWorkerTest(unittest.TestCase):
    def test_submit_wakes_idle_dispatch_and_preserves_evidence_order(self):
        import multiprocessing as mp
        import socket
        import threading
        from types import SimpleNamespace
        worker = ContinuationWorker.__new__(ContinuationWorker)
        worker._parent, child = mp.Pipe()
        sentinel, sentinel_peer = mp.Pipe()
        worker._process = SimpleNamespace(sentinel=sentinel, is_alive=lambda: True)
        worker._lock = threading.Lock()
        worker._epoch = worker._sequence = 0
        worker._plans = {}; worker._pending = {}; worker._events = {}; worker._completed = {}
        worker._closed = worker._ready = False; worker._failure = None
        worker._wake_read, worker._wake_write = socket.socketpair()
        worker._wake_read.setblocking(False); worker._wake_write.setblocking(False)
        entered = threading.Event(); release = threading.Event(); outcomes = []
        def callback(event):
            outcomes.append(event["outcome"])
            if len(outcomes) == 1:
                entered.set(); release.wait(2)
        worker._on_result = callback
        thread = threading.Thread(target=worker._io, daemon=True); thread.start()
        try:
            child.send({"type": "ready"})
            deadline = time.monotonic() + 2
            while not worker.snapshot()["ready"] and time.monotonic() < deadline: time.sleep(.001)
            self.assertTrue(worker.snapshot()["ready"])
            worker.install(context=("a",), request_id=1, scan_counter=1,
                           started_monotonic=time.monotonic(), controls=np.zeros((2, 2)))
            def submit(scan):
                return worker.submit(context=("a",), request_id=1, scan_counter=scan,
                    scan_received_monotonic=time.monotonic(), pose_received_monotonic=time.monotonic(),
                    input_timeout=.75, state=np.zeros((3, 1)), points=np.zeros((2, 1)))
            self.assertTrue(submit(2)); self.assertTrue(child.poll(1)); first = child.recv()
            child.send(dict(type="result", epoch=first["epoch"], sequence=first["sequence"],
                            request_id=1, result=None, outcome="obstacle_conflict"))
            self.assertTrue(entered.wait(1)); self.assertTrue(submit(3))
            self.assertFalse(child.poll(.03))  # callback completes before next dispatch
            release.set(); self.assertTrue(child.poll(1)); second = child.recv()
            child.send(dict(type="result", epoch=second["epoch"], sequence=second["sequence"],
                            request_id=1, result={}, outcome="validated"))
            deadline = time.monotonic() + 1
            while len(outcomes) < 2 and time.monotonic() < deadline: time.sleep(.001)
            self.assertEqual(outcomes, ["obstacle_conflict", "validated"])
        finally:
            release.set(); worker._closed = True; worker._wake(); thread.join(1)
            self.assertFalse(thread.is_alive())
            worker._parent.close(); child.close(); sentinel.close(); sentinel_peer.close()
            worker._wake_read.close(); worker._wake_write.close()

    def test_older_confirmed_obstacle_is_not_hidden_by_a_queued_scan(self):
        event={'type':'result','epoch':3,'sequence':8,'result':None,'outcome':'obstacle_conflict'}
        self.assertTrue(_result_is_relevant(event,3,9,7))
        self.assertTrue(_result_is_relevant(dict(event,outcome='unavailable'),3,9,7))
        self.assertTrue(_result_is_relevant(dict(event,result={'valid':True}),3,9,7))
        self.assertFalse(_result_is_relevant(event,4,9,7))
        self.assertFalse(_result_is_relevant(event,3,9,8))

    def test_fresh_arm_geometry_revalidates_old_trajectory(self):
        worker=ContinuationWorker(ROOT/'packages/navigation_neupan_bridge/config/planner_r1_hw1.yaml',
            ROOT/'packages/r1_neupan_integration/config/models/dune_model_5000.pth')
        self.addCleanup(worker.close)
        worker._trace_enabled = True
        deadline=time.monotonic()+25
        while time.monotonic()<deadline and not worker.snapshot()['ready'] and not worker.snapshot()['failure']:
            time.sleep(.02)
        self.assertTrue(worker.snapshot()['ready'],worker.snapshot())
        context=('authority','controller','attempt',1,0,'worker',1)
        worker.install(context=context,request_id=1,scan_counter=1,
            started_monotonic=time.monotonic()-.1,controls=np.vstack((np.full(20,.2),np.zeros(20))))
        now=time.monotonic()
        snapshot=dict(schema="r1_arm_geometry_v1",stamp_ns=1000000000,sequence=1,geometry_version=1,
            components=[dict(frame="left_link7",polygon_xy=[[.4,.4],[.8,.4],[.8,.6],[.4,.6]],
                             z_min=0.,z_max=1.)])
        self.assertTrue(worker.submit(context=context,scan_counter=2,
            scan_received_monotonic=now-.01,pose_received_monotonic=now-.01,input_timeout=.75,
            state=np.zeros((3,1)), points=np.array([[4., .9, .9], [3., .5, .5]]),
            point_heights=np.array([np.nan, 2.5, .5]), point_scope=np.array([0, 2, 2]),
            point_sources=(("fused_scan", 1000000001, 1),
                           ("front_cloud", 1000000002, 1),
                           ("rear_scan", 1000000003, 1)),
            geometry=dict(snapshot=snapshot,received_monotonic=now)))
        sequence=worker.snapshot()['sequence'];deadline=time.monotonic()+4
        while time.monotonic()<deadline:
            result=worker.snapshot()
            self.assertIsNone(result['failure'],result)
            if result['completed_sequence']==sequence: break
            time.sleep(.01)
        self.assertEqual(result['completed_sequence'],sequence,result)
        self.assertIsNone(result['result'])
        self.assertEqual(result['event']['outcome'],'obstacle_conflict')
        trace = result["event"]["latency_trace"]
        self.assertLessEqual(trace["scene_enqueued"], trace["parent_send_started"])
        self.assertLessEqual(trace["parent_send_started"], trace["worker_received"])
        self.assertLessEqual(trace["worker_received"], trace["validation_finished"])
        self.assertLessEqual(trace["validation_finished"], trace["parent_received"])
        self.assertEqual(result['event']['scan_counter'],2)
        witness = result['event']['conflict_witness']
        self.assertEqual(witness['point_index'], 2)
        self.assertEqual(witness['point_xy'], [.9, .5])
        self.assertEqual(witness['height'], .5)
        self.assertEqual(witness['observation_source'], 'rear_scan')
        self.assertEqual(witness['observation_stamp_ns'], 1000000003)
        self.assertEqual(witness['component_frame'], 'left_link7')
        self.assertEqual(witness['geometry_stamp_ns'], 1000000000)
        self.assertLess(witness['signed_clearance'], 0.)

    def test_new_wall_and_cancel_do_not_reuse_previous_result(self):
        worker=ContinuationWorker(ROOT/'packages/navigation_neupan_bridge/config/planner_r1_hw1.yaml',
            ROOT/'packages/r1_neupan_integration/config/models/dune_model_5000.pth')
        self.addCleanup(worker.close)
        deadline=time.monotonic()+25
        while time.monotonic()<deadline and not worker.snapshot()['ready'] and not worker.snapshot()['failure']:
            time.sleep(.02)
        self.assertTrue(worker.snapshot()['ready'],worker.snapshot())
        context=('authority','controller','attempt',1,0,'worker',1)
        controls=np.vstack((np.full(20,-.2),np.zeros(20)))
        worker.install(context=context,request_id=1,scan_counter=1,
                       started_monotonic=time.monotonic()-.1,controls=controls)
        def scene(scan,x):
            now=time.monotonic()
            points=np.vstack((np.full(11,x),np.linspace(-.4,.4,11)))
            self.assertTrue(worker.submit(context=context,scan_counter=scan,
                scan_received_monotonic=now-.01,pose_received_monotonic=now-.01,input_timeout=.75,
                state=np.zeros((3,1)),points=points))
            sequence=worker.snapshot()['sequence'];end=time.monotonic()+3
            while time.monotonic()<end:
                snapshot=worker.snapshot()
                self.assertIsNone(snapshot['failure'],snapshot)
                if snapshot['completed_sequence']==sequence:return snapshot['result']
                time.sleep(.01)
            self.fail('validator timed out')
        result=scene(2,-2.)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result['linear_x'],-.2)
        worker.install(context=context, request_id=2, scan_counter=2,
                       started_monotonic=time.monotonic()-.01, controls=-controls, retain=(1,))
        now = time.monotonic()
        points = np.vstack((np.full(11, -.43), np.linspace(-.4, .4, 11)))
        for parent in (1, 2):
            self.assertTrue(worker.submit(context=context, request_id=parent, scan_counter=3,
                scan_received_monotonic=now, pose_received_monotonic=now, input_timeout=.75,
                state=np.zeros((3, 1)), points=points, retain_pending=(1, 2)))
        deadline = time.monotonic()+3
        while time.monotonic() < deadline:
            snapshot = worker.snapshot()
            self.assertIsNone(snapshot["failure"], snapshot)
            if all(snapshot["events"].get(parent, {}).get("scan_counter") == 3 for parent in (1, 2)):
                break
            time.sleep(.01)
        else:
            self.fail("validator failed to complete both plans on the same scan")
        old = snapshot["events"][1]
        self.assertIsNone(old["result"])
        self.assertEqual(old["outcome"], "obstacle_conflict")
        self.assertLessEqual(old["validation_started_monotonic"], old["validated_monotonic"])
        self.assertEqual(snapshot["events"][2]["outcome"], "validated")
        worker.clear()
        self.assertIsNone(worker.snapshot()['result'])
        now=time.monotonic()
        self.assertFalse(worker.submit(context=context,scan_counter=4,scan_received_monotonic=now,
            pose_received_monotonic=now,input_timeout=.75,state=np.zeros((3,1)),points=np.empty((2,0))))

    def test_route_switch_seeds_velocity_from_measured_speed(self):
        import tempfile
        from r1_neupan_integration.n1_16_bridge import ProductionWholeCoreClient
        with tempfile.TemporaryDirectory() as temp:
            client = ProductionWholeCoreClient(
                temp,
                str(ROOT / 'packages/navigation_neupan_bridge/config/planner_r1_hw1.yaml'),
                str(ROOT / 'packages/r1_neupan_integration/config/models/dune_model_5000.pth'),
                {}, None, torch_intraop=1, torch_interop=1, warmup_count=0, timeout_sec=10.)
            self.addCleanup(client.close)
            x = np.linspace(0., 4., 41)
            path1 = np.vstack((x, np.zeros_like(x), np.zeros_like(x), np.ones_like(x)))
            state = np.zeros((3, 1))
            points = np.array([[10.0], [10.0]])
            client.startup(path1, state, points, 1)
            out1, rec1 = client.solve(
                state, points, path1, 1, 1, time.monotonic(),
                cycle_id=1, goal_version=0,
                measured_velocity=np.array([[0.0], [0.0]]))
            self.assertTrue(rec1["finite"])
            path2 = np.vstack((x, 0.25 * np.sin(x * 0.5), np.zeros_like(x), np.ones_like(x)))
            out2, rec2 = client.solve(
                np.array([[0.2], [0.0], [0.0]]), points, path2, 2, 2, time.monotonic(),
                cycle_id=2, goal_version=1,
                measured_velocity=np.array([[0.25], [0.0]]))
            self.assertTrue(rec2["finite"])
            v0 = float(np.asarray(out2["action"]).reshape(-1)[0])
            self.assertGreater(v0, 0.15)
            self.assertLessEqual(abs(v0 - 0.25), 0.16)

if __name__=='__main__':unittest.main()
