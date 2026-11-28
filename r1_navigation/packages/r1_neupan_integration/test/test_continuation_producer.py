"""N116 evidence scheduling without DDS or physical motion."""
from dataclasses import asdict
import json
import threading
import time
from types import SimpleNamespace
import unittest
import numpy as np
from unittest.mock import Mock, patch

from r1_neupan_integration.n1_15_node import ProcessedScanIdentity
from r1_neupan_integration.n1_16_node import ContinuationPlan, N116Node
from r1_neupan_integration.trajectory_continuation import Continuation


class Producer(unittest.TestCase):
    def setUp(self):
        self.node = node = N116Node.__new__(N116Node)
        node.state_lock = threading.Lock()
        node._shutdown_requested = False
        node._freeze_planner_result = False
        node._continuation_timeout = .75
        node._continuation_pub = Mock()
        node._trace_wait_state = Mock()
        node._continuation_worker = Mock()
        node._continuation_guard_status = None
        node.observed_odom_received_monotonic = -1.0
        node.auto_gear_odom_timeout_sec = .25
        node.scan_counter = 4
        node._processed_scan_identity = None
        self.now = now = time.monotonic()
        self.fields = dict(authority_boot_id="authority", controller_boot_id="controller",
                           navigation_attempt_id="attempt", path_version=1, goal_version=0)
        self.parent = dict(self.fields, schema="r1_neupan_planner_source_v2", worker_boot_id="worker",
                           worker_generation=7, request_id=1, cycle_id=1, scan_counter=1, finite=True,
                           scan_receive_monotonic=now-.5, request_dispatched_monotonic=now-.45,
                           worker_solve_end_monotonic=now-.4, planner_result_monotonic=now-.3,
                           trajectory=dict(step_sec=.2, controls=[[.1, .2]]*20),
                           command=dict(linear_x=.1, angular_z=.2))
        node._continuation_plans = {1: ContinuationPlan(self.parent, 1)}
        node._execution_store = SimpleNamespace(active=SimpleNamespace(fields=lambda: self.fields))

    def event(self, scan, sequence, *, outcome="validated", parent=None):
        parent = self.parent if parent is None else parent
        now = self.now
        value = Continuation(self.node._continuation_context(parent), parent["request_id"], scan,
                             parent["planner_result_monotonic"], now-.05, now-.05, now-.04,
                             now-.03, .15, -.1, .05)
        return dict(sequence=sequence, scan_counter=scan, outcome=outcome,
                    result=asdict(value) if outcome == "validated" else None,
                    scan_receive_monotonic=now-.05, pose_receive_monotonic=now-.05,
                    validation_started_monotonic=now-.04, validated_monotonic=now-.03)

    def published(self, events):
        self.node._continuation_worker.snapshot.return_value = dict(failure=None, events=events)
        self.node._continuation_tick()
        return [json.loads(call.args[0].data)
                for call in self.node._continuation_pub.publish.call_args_list]

    def test_latest_completed_frame_is_usable_while_a_new_scan_is_in_flight(self):
        node = self.node
        node.latest_scan_only = True
        node.last_processed_scan = 9
        node.scan_counter = 11
        ready = SimpleNamespace(counter=10, stamp_sec=42., received_monotonic=self.now)
        node._processed_scan_identity = ready
        self.assertIs(node._next_processed_scan(), ready)
        node.last_processed_scan = 10
        self.assertIsNone(node._next_processed_scan())
        newer = SimpleNamespace(counter=11, stamp_sec=42.1, received_monotonic=self.now + .1)
        node._processed_scan_identity = newer
        self.assertIs(node._next_processed_scan(), newer)

    def test_newest_fully_paired_frame_wins_without_mixing_scan_arrays(self):
        node = self.node
        header = 800_000_000_000
        node.get_clock = Mock()
        node.get_clock().now().nanoseconds = header + 100_000_000
        node._dynamic_neupan_geometry_enabled = True
        node._uses_fused_origins = True
        node._bound_fused_origins = (-1, None)
        node._arm_obstacle_scenes = Mock()
        node._arm_obstacle_scenes.snapshot.return_value = {
            "front": {"stamp_ns": header}, "rear": {"stamp_ns": header}}
        ranges = np.array([.7], dtype=np.float32)
        word = (int(ranges.view(np.uint32)[0]) << 32) | 3
        old = ProcessedScanIdentity(4, header, self.now - .1, ranges)
        newer = ProcessedScanIdentity(5, header + 50_000_000, self.now - .05, ranges)
        node._fused_origins = {header: [header, header, header, word]}
        node.latest_scan_beam_indices = np.array([0])
        node.latest_local_scan_points = node.obstacle_points = np.array([[.7], [.1]])
        node._processed_scene_history = [node._capture_processed_scene(old)]
        node.latest_local_scan_points = node.obstacle_points = np.array([[.5], [.2]])
        picked, sources = node._select_processed_scene(newer, 3, self.now)
        self.assertIs(picked.scan, old)
        np.testing.assert_array_equal(picked.world, [[.7], [.1]])
        self.assertEqual(sources[0][0], (header, header))
        self.assertEqual(node._scene_waiting_scan, newer.counter)
        picked, _ = node._select_processed_scene(newer, 4, self.now)
        self.assertIs(picked.scan, newer)
        np.testing.assert_array_equal(picked.world, [[.5], [.2]])

    def test_pairing_wait_does_not_replace_a_mature_latest_scan_with_history(self):
        node = self.node
        node._dynamic_neupan_geometry_enabled = True
        node._uses_fused_origins = True
        node._bound_fused_origins = (-1, None)
        node._arm_obstacle_scenes = Mock()
        stamp = 42_000_000_000
        node.get_clock = Mock()
        node.get_clock().now().nanoseconds = stamp + 260_000_000
        old = ProcessedScanIdentity(4, stamp, self.now - .25, np.ones(1, dtype=np.float32))
        latest = ProcessedScanIdentity(5, stamp + 140_000_000, self.now - .10, old.ranges)
        word = (int(old.ranges.view(np.uint32)[0]) << 32) | 3
        node._fused_origins = {stamp: [stamp, stamp, stamp, word]}
        node._arm_obstacle_scenes.snapshot.return_value = {
            "front": {"stamp_ns": stamp}, "rear": {"stamp_ns": stamp}}
        node.latest_scan_beam_indices = np.array([0])
        node.obstacle_points = node.latest_local_scan_points = np.array([[.4], [.1]])
        node._processed_scene_history = [node._capture_processed_scene(old)]
        node.obstacle_points = node.latest_local_scan_points = np.array([[.8], [.0]])
        with patch("r1_neupan_integration.n1_16_node.time.monotonic", return_value=self.now):
            frame, bound = node._select_processed_scene(latest, 3, self.now)
        self.assertIs(frame.scan, latest)
        self.assertIsNone(bound)
        np.testing.assert_array_equal(frame.world, [[.8], [.0]])

    def test_observation_age_preserves_the_fused_sources_original_stamp(self):
        node = self.node
        node.get_clock = Mock()
        node.get_clock().now().nanoseconds = 42_750_000_000
        scan = ProcessedScanIdentity(9, 42_700_000_000, self.now - .02, np.ones(2))
        frame = SimpleNamespace(scan=scan)
        bound = ((42_100_000_000, 42_690_000_000), np.array([2, 3], dtype=np.uint32)), {}
        self.assertAlmostEqual(node._processed_observation_start(frame, bound, self.now), self.now - .65)

    def test_terminal_beam_errors_keep_the_side_with_exact_height(self):
        node = self.node
        node._chassis_height = (-.08, .25)
        node._terminal_visibility_rays = Mock(return_value=None)
        identity = ProcessedScanIdentity(5, 100, self.now, np.ones(4), .02)
        frame = SimpleNamespace(scan=identity, beam_indices=np.arange(4), base_z=0., base_pose=None)
        points = np.array([[1., 1., -1., -1.], [0., .019, 0., .019]])
        bound = ((100, 101), np.array([2, 4, 3, 5], dtype=np.uint32)), {"front": {"stamp_ns": 100}}
        for known, heights, sources in (
            (slice(0, 2), [.20, .20, np.nan, np.nan], (("fused", 100, 4), ("front", 100, 2), ("rear", 99, 2))),
            (slice(2, 4), [np.nan, np.nan, .20, .20], (("fused", 100, 4), ("front", 99, 2), ("rear", 101, 2))),
        ):
            heights = np.array(heights)
            scope = np.zeros(4, dtype=np.uint8)
            origins, rays = node._terminal_beams(bound, heights, scope, sources)
            np.testing.assert_array_equal(rays, np.arange(4)[known])
            errors = node._terminal_obstacle_error(frame, bound, points, heights, scope, sources)
            assert np.all(errors[2, known] > .019)
            missing = origins == 0
            assert np.all(errors[0, missing] > .009)
            assert not np.any(errors[1:, missing])

    def test_visualization_is_scheduled_after_authorized_source(self):
        # Prevent a slow path serializer or DDS publisher from delaying the
        # command/source stream. Inspect nesting as well as execution order.
        import ast
        import inspect
        import textwrap
        tree = ast.parse(textwrap.dedent(inspect.getsource(N116Node.run)))
        run = tree.body[0]
        paths = [n for n in ast.walk(run) if isinstance(n, ast.FunctionDef) and n.name == "publish_paths"]
        self.assertEqual(len(paths), 1)
        path = paths[0]
        publishers = {n.value.attr for n in ast.walk(path) if isinstance(n, ast.Attribute)
                      and n.attr == "publish" and isinstance(n.value, ast.Attribute)}
        self.assertEqual(publishers, {"plan_pub", "ref_pub"})
        calls = [n for n in ast.walk(run) if isinstance(n, ast.Call)]
        source = [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == "publish"
                  and isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "planner_result_pub"]
        dispatch = [n for n in calls if isinstance(n.func, ast.Name) and n.func.id == "publish_diagnostics_safely"
                    and n.args and isinstance(n.args[0], ast.Name) and n.args[0].id == "publish_paths"]
        self.assertEqual(len(source), 1)
        self.assertEqual(len(dispatch), 1)
        self.assertLess(source[0].lineno, dispatch[0].lineno)

    def test_opt_in_latency_trace_is_not_part_of_proof(self):
        node = self.node
        node._continuation_latency_trace = True
        node._continuation_latency_last_log = -1e9
        node.get_logger = Mock()
        event = dict(self.event(2, 1), request_id=1,
                     latency_trace={"scene_enqueued": self.now - .02})
        node._continuation_result_ready(event)
        message = json.loads(node._continuation_pub.publish.call_args.args[0].data)
        self.assertNotIn("latency_trace", message)
        log = node.get_logger().info.call_args.args[0]
        self.assertIn("continuation_latency", log)
        self.assertIn("proof_publish_returned", log)

    def test_worker_completion_publishes_without_waiting_for_scene_timer(self):
        self.node._continuation_result_ready(dict(self.event(2, 1), request_id=1))
        self.node._continuation_result_ready(dict(self.event(2, 1), request_id=1))
        self.node._continuation_result_ready(dict(self.event(3, 2), request_id=999))
        message, = self.node._continuation_pub.publish.call_args_list
        self.assertEqual(json.loads(message.args[0].data)["scan_counter"], 2)

    def test_scan_completion_wakes_continuation_before_the_next_timer(self):
        node = self.node
        node._continuation_ready = Mock()
        node._planner_input_updated = Mock()
        node._scene_waiting_scan = None
        node._processed_scan_updated()
        node._continuation_ready.trigger.assert_called_once_with()
        node._planner_input_updated.assert_called_once_with()
        node._wake_for_fused_scene()
        self.assertEqual(node._continuation_ready.trigger.call_count, 2)

    def test_newer_scan_being_processed_does_not_hide_complete_evidence(self):
        node = self.node
        clock = 800.
        node.scan_counter = 4
        node._processed_scan_identity = ProcessedScanIdentity(
            3, int((clock - .05) * 1e9), self.now - .1, np.array([.7]))
        node.latest_scan_receive_monotonic = self.now - .01
        node.latest_local_scan_points = np.array([[.7], [0.]])
        node.obstacle_points = node.latest_local_scan_points.copy()
        node.get_clock = Mock()
        node.get_clock().now().nanoseconds = int(clock * 1e9)
        node.tf_buffer = Mock()
        node.map_frame, node.base_frame = "map", "base"
        node.tf_buffer.lookup_transform.return_value = SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=799, nanosec=999999999)),
            transform=SimpleNamespace(translation=SimpleNamespace(x=0., y=0.),
                                      rotation=SimpleNamespace(x=0., y=0., z=0., w=1.)))
        node._continuation_worker.snapshot.return_value = dict(failure=None, events={})
        node._continuation_tick()
        sent = node._continuation_worker.submit.call_args.kwargs
        self.assertEqual(sent["scan_counter"], 3)
        self.assertEqual(sent["scan_received_monotonic"], self.now - .1)
        np.testing.assert_array_equal(sent["points"], node.obstacle_points)
        node.tf_buffer.lookup_transform.assert_called_once()  # current TF only
        node._continuation_tick()
        node._continuation_worker.submit.assert_called_once()

    def test_late_exact_sources_upgrade_the_same_scan(self):
        node = self.node
        node._uses_fused_origins = True
        node._bound_fused_origins = (-1, None)
        node._last_accepted_scan_stamp_ns = 100
        node.latest_scan_receive_monotonic = self.now - .1
        node.latest_scan_ranges = np.array([.7], dtype=np.float32)
        node.latest_scan_beam_indices = np.array([0])
        word = (int(node.latest_scan_ranges.view(np.uint32)[0]) << 32) | 3
        node._fused_origins = {100: [100, 105, 100, word]}
        exact_front, exact_rear = {"stamp_ns": 105}, {"stamp_ns": 100}
        latest_rear = {"stamp_ns": 110}
        node._arm_obstacle_scenes = Mock()
        node._arm_obstacle_scenes.snapshot.side_effect = [
            {"front": exact_front},
            {"front": exact_front, "rear": latest_rear},
            {"front": exact_front, "rear": exact_rear},
        ]
        scan = ProcessedScanIdentity(5, 100, self.now - .1, node.latest_scan_ranges)
        first = node._origins_for_processed_scan(scan)
        self.assertIs(first[1]["rear"], latest_rear)
        second = node._origins_for_processed_scan(scan)
        self.assertIs(second[1]["rear"], exact_rear)
        self.assertIs(node._origins_for_processed_scan(scan), second)

    def test_completed_scene_survives_queue_but_expires(self):
        proofs = self.published({1: self.event(2, 1)})
        self.assertEqual([(item["scan_counter"], item["valid"]) for item in proofs], [(2, True)])
        expired = self.event(3, 2)
        expired["scan_receive_monotonic"] = self.now - 2
        self.assertEqual(self.published({1: expired}), proofs)
        self.assertEqual(self.published({1: self.event(4, 3, outcome="unavailable")}), proofs)

    def test_newer_wall_rejection_and_cancel(self):
        self.published({1: self.event(2, 1)})
        latest = self.event(3, 2, outcome="obstacle_conflict")
        proofs = self.published({1: latest})
        self.assertEqual([(item["sequence"], item["valid"]) for item in proofs], [(1, True), (2, False)])
        self.assertEqual(self.published({1: self.event(2, 1)}), proofs)
        self.node._execution_store.active = None
        self.assertEqual(self.published({1: self.event(4, 3)}), proofs)

    def test_preserved_old_parent_and_staged_candidate_both_get_evidence(self):
        node = self.node
        self.fields.update(path_version=2, goal_version=1)
        node._continuation_status_callback(SimpleNamespace(data=json.dumps(dict(
            self.fields, schema="r1_collision_guard_status_v1", monotonic=self.now,
            trajectory_active_request_id=1, trajectory_pending_request_id=2))))
        candidate = dict(self.parent, request_id=2, cycle_id=2, path_version=2, goal_version=1,
                         scan_counter=2, planner_result_monotonic=self.now-.2)
        node._remember_continuation(candidate, node._execution_store.active)
        self.assertEqual(node._continuation_worker.install.call_args.kwargs["retain"], [1])
        proofs = self.published({1: self.event(3, 1), 2: self.event(3, 2, parent=candidate)})
        self.assertEqual([(item["parent_request_id"], item["scan_counter"]) for item in proofs],
                         [(1, 3), (2, 3)])
        self.fields["navigation_attempt_id"] = "another-goal"
        self.assertEqual(self.published({1: self.event(4, 3), 2: self.event(4, 4, parent=candidate)}),
                         proofs)

    def test_finishing_old_trajectory_prioritizes_replacement_and_ignores_stale_pending(self):
        node = self.node
        stopped_parent = dict(
            self.parent, planner_result_monotonic=self.now - .6,
            trajectory=dict(step_sec=.2, controls=[[0., 0.]] * 5))
        node._continuation_plans = {1: ContinuationPlan(stopped_parent, 1)}
        self.fields.update(path_version=2, goal_version=1)
        candidate2 = dict(self.parent, request_id=2, cycle_id=2, path_version=2, goal_version=1,
                          scan_counter=2, planner_result_monotonic=self.now - .2)
        node._remember_continuation(candidate2, node._execution_store.active)
        # Even before Guard echoes continuation_parent_request_id or pending_id,
        # an expiring/stationary old trajectory prioritizes validating replacement 2.
        node._continuation_status_callback(SimpleNamespace(data=json.dumps(dict(
            self.fields, schema="r1_collision_guard_status_v1", monotonic=self.now,
            trajectory_active_request_id=1, trajectory_pending_request_id=0,
            continuation_parent_request_id=0, output_linear_x=0., output_angular_z=0.,
            actual_linear_x=0., actual_angular_z=0.))))
        self.assertEqual(node._replacement_to_validate_first(node._execution_store.active, self.now), 2)

        # Moving old trajectory still retains priority until its tail is stationary/finishing.
        moving_parent = dict(
            self.parent, planner_result_monotonic=self.now - .1,
            trajectory=dict(step_sec=.2, controls=[[.2, 0.]] * 5))
        node._continuation_plans[1] = ContinuationPlan(moving_parent, 1)
        node._continuation_status_callback(SimpleNamespace(data=json.dumps(dict(
            self.fields, schema="r1_collision_guard_status_v1", monotonic=self.now + .01,
            trajectory_active_request_id=1, trajectory_pending_request_id=2,
            continuation_parent_request_id=1, output_linear_x=.2, output_angular_z=0.,
            actual_linear_x=.18, actual_angular_z=0.))))
        self.assertEqual(node._replacement_to_validate_first(node._execution_store.active, self.now + .01), 0)

        # When route restores/updates to path_version=3 while Guard status still carries stale
        # trajectory_pending_request_id=2 (from path 2), latest request 3 must replace stale pending 2.
        node._continuation_plans[1] = ContinuationPlan(stopped_parent, 1)
        self.fields.update(path_version=3, goal_version=2)
        candidate3 = dict(self.parent, request_id=3, cycle_id=3, path_version=3, goal_version=2,
                          scan_counter=3, planner_result_monotonic=self.now - .1)
        node._remember_continuation(candidate3, node._execution_store.active)
        node._continuation_status_callback(SimpleNamespace(data=json.dumps(dict(
            self.fields, schema="r1_collision_guard_status_v1", monotonic=self.now + .02,
            path_version=2, goal_version=1,
            trajectory_active_request_id=1, trajectory_pending_request_id=2,
            continuation_parent_request_id=1, output_linear_x=0., output_angular_z=0.,
            actual_linear_x=0., actual_angular_z=0.))))
        scheduled = [p.source["request_id"] for p in node._continuation_sources(node._execution_store.active, self.now + .02)]
        self.assertEqual(scheduled, [1, 3])
        self.assertEqual(node._replacement_to_validate_first(node._execution_store.active, self.now + .02), 3)


    def test_queued_replacement_gets_priority_around_active_reversal(self):
        node = self.node
        parent = dict(
            self.parent, planner_result_monotonic=self.now - .05,
            trajectory=dict(step_sec=.2, controls=[[.2, 0.], [.1, 0.], [0., 0.], [-.1, 0.], [-.2, 0.]]))
        node._continuation_plans[1] = ContinuationPlan(parent, 1)
        replacement = dict(self.parent, request_id=2, cycle_id=2, scan_counter=2,
                           planner_result_monotonic=self.now + .3)
        node._remember_continuation(replacement, node._execution_store.active)
        for offset, deadline, expected in ((.3, None, 0), (.3, .4, 2), (.4, None, 2), (.57, None, 2)):
            node._continuation_plans[1].evidence_deadline = None if deadline is None else self.now + deadline
            now = self.now + offset
            node._continuation_status_callback(SimpleNamespace(data=json.dumps(dict(
                self.fields, schema="r1_collision_guard_status_v1", monotonic=now,
                trajectory_active_request_id=1, trajectory_pending_request_id=2,
                continuation_parent_request_id=1, output_linear_x=.10, output_angular_z=0.))))
            self.assertEqual(node._replacement_to_validate_first(node._execution_store.active, now), expected)


if __name__ == "__main__":
    unittest.main()
