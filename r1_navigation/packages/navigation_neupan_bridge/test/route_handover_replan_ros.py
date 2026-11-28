#!/usr/bin/env python3
"""Isolated ROS regression suite for continuation handover, timeout restore/abort, and replan stability."""
import json
import os
from pathlib import Path
import time
import unittest
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as NavPath
import failstop_chain_ros as chain

ROOT = Path(__file__).resolve().parents[3]
INSTALL = ROOT / "install_test"
chain.CONTROLLER = Path(os.environ.get(
    "NEUPAN_TEST_CONTROLLER", str(INSTALL / "nav2_controller/lib/nav2_controller/controller_server")))
chain.GUARD = Path(os.environ.get(
    "NEUPAN_TEST_GUARD", str(INSTALL / "r1_collision_guard/lib/r1_collision_guard/r1_collision_guard_node")))
chain.SMOOTHER = Path(os.environ.get(
    "NEUPAN_TEST_SMOOTHER", str(INSTALL / "nav2_velocity_smoother/lib/nav2_velocity_smoother/velocity_smoother")))


def make_nav_path(points):
    route = NavPath()
    route.header.frame_id = "map"
    for x, y in points:
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.orientation.w = 1.0
        route.poses.append(pose)
    return route


def longest_zero_segment_sec(rows):
    longest = 0.0
    zero_start = None
    for stamp, lin, ang in rows:
        stopped = abs(lin) <= 1e-6 and abs(ang) <= 1e-6
        if stopped and zero_start is None:
            zero_start = stamp
        elif not stopped and zero_start is not None:
            longest = max(longest, stamp - zero_start)
            zero_start = None
    if zero_start is not None and rows:
        longest = max(longest, rows[-1][0] - zero_start)
    return longest


class RouteHandoverReplanROS(chain.FailstopChainROS):
    controller_plugin = "navigation_neupan_bridge/SameUUIDRouteController"
    expected_plugin_root = os.environ.get(
        "NEUPAN_TEST_ROUTE_PLUGIN_ROOT", str(INSTALL / "navigation_neupan_bridge/lib"))
    worker_source_root = INSTALL / "r1_neupan_integration/lib/python3.10/site-packages/r1_neupan_integration"
    candidate_configdir = INSTALL / "navigation_neupan_bridge/share/navigation_neupan_bridge/config"
    candidate_checkpoint = INSTALL / "r1_neupan_integration/share/r1_neupan_integration/config/models/dune_model_5000.pth"
    worker_parameters_override = dict(auto_gear_transition_enabled=False, continuation_enabled=True)
    controller_parameters_override = dict(
        continuation_enabled=True, max_linear=.7, max_reverse=.7,
        envelope_timeout=.25, envelope_recovery_timeout=.8)
    guard_parameters_override = dict(
        continuation_enabled=True, max_linear_mps=.7, max_reverse_mps=.7,
        planner_source_timeout_sec=.25, planner_recovery_timeout_sec=.8)
    smoother_parameters_override = dict(max_velocity=[.7, 0., .4], min_velocity=[-.7, 0., -.4])

    def hold_source(self, hold):
        request = dict(hold_source=hold, nonce=time.time_ns())
        self.publish("inject", request)
        self.until(lambda: any(j == request for _, j in self.inject_acks), 4.)

    def diagnostic_reasons(self, after=0.0):
        return [
            j.get("reason", "")
            for t, j in self.runtime_statuses
            if t >= after and j.get("schema") == "r1_neupan_controller_status_v1"
        ]

    def execution_statuses(self, after=0.0):
        return [
            j for t, j in self.runtime_statuses
            if t >= after and j.get("schema") == "r1_neupan_execution_status_v1"
        ]

    def test_continuation_route_handover_survives_past_recovery_timeout(self):
        self.assertEqual(self.worker_mode, "actual-solver")
        handle = self.goal()
        result = handle.get_result_async()
        self.until(lambda: any(v > .04 for _, v, _ in self.outputs) or result.done(), 50.)
        self.assertFalse(result.done())
        self.until(lambda: any(s.get("continuation_parent_request_id", 0) > 0 for _, s in self.statuses), 10.)

        old_path = self.context["path_version"]
        pub = self.node.create_publisher(NavPath, chain.PREFIX + "route_update", 10)
        route = make_nav_path([(0., 0.), (1.5, .5), (3.0, .5), (4., 0.)])
        start = time.monotonic()
        while self.context["path_version"] == old_path and time.monotonic() - start < 5.5:
            pub.publish(route)
            self.tick()
        self.assertGreater(self.context["path_version"], old_path)
        new_path = self.context["path_version"]

        self.until(lambda: any(
            s.get("path_version") == new_path and s.get("authorization_state") == "ARMED"
            for _, s in self.statuses) or result.done(), 10.)
        self.assertFalse(result.done())

        # Wait for continuation proof on the new route and stay active well past recovery_timeout (0.5 s).
        self.until(lambda: any(
            s.get("path_version") == new_path and s.get("continuation_parent_request_id", 0) > 0
            for _, s in self.statuses) or result.done(), 5.)
        armed_at = time.monotonic()
        observe_until = armed_at + 1.35
        while time.monotonic() < observe_until and not result.done():
            self.tick()
        self.assertFalse(result.done())
        self.assertFalse(any("route_source_timeout" in r for r in self.diagnostic_reasons()))
        self.assertFalse(any(e.get("task_failure") == "route_source_timeout" for e in self.execution_statuses()))

        self.position = 4.0
        self.assertEqual(self.future(result, 8.).status, GoalStatus.STATUS_SUCCEEDED)

    def test_candidate_timeout_restores_verified_old_route_with_stage_vs_old_obstacle(self):
        self.assertEqual(self.worker_mode, "actual-solver")
        handle = self.goal()
        result = handle.get_result_async()
        self.until(lambda: any(v > .04 for _, v, _ in self.outputs) or result.done(), 50.)
        self.assertFalse(result.done())
        self.until(lambda: any(s.get("continuation_parent_request_id", 0) > 0 for _, s in self.statuses), 10.)

        old_path = self.context["path_version"]
        eligible = time.monotonic() + 3.2
        self.until(lambda: time.monotonic() >= eligible or result.done(), 4.)
        self.assertFalse(result.done())
        self.hold_source(True)
        pub = self.node.create_publisher(NavPath, chain.PREFIX + "route_update", 10)
        route = make_nav_path([(0., 0.), (1.5, .5), (3.0, .5), (4., 0.)])
        start = time.monotonic()
        while self.context["path_version"] == old_path and time.monotonic() - start < 5.5:
            pub.publish(route)
            self.tick()
        cand_path = self.context["path_version"]
        self.assertGreater(cand_path, old_path)

        # Wait past recovery_timeout (0.5 s): candidate was stuck in solving, old route stays verified.
        self.until(lambda: any(
            "route_candidate_expired_restoring_committed:stage=solving" in r
            for r in self.diagnostic_reasons(start)) and self.context["path_version"] > cand_path or result.done(), 5.)
        self.assertFalse(result.done(), "still-verified old trajectory must survive candidate timeout")
        self.assertGreater(self.context["path_version"], cand_path)
        self.assertTrue(any(v > .04 for t, v, _ in self.outputs if t > start + 0.85))

        self.hold_source(False)
        restored_path = self.context["path_version"]
        self.until(lambda: any(
            s.get("path_version") == restored_path and s.get("authorization_state") == "ARMED"
            for _, s in self.statuses) or result.done(), 8.)
        self.assertFalse(result.done())

        # Now inject BOTH held candidate source AND a close front obstacle so old route also fails revalidation.
        original_scan = self.pubs["worker_scan"]
        class BlockingWallScan:
            def publish(self, msg):
                ranges = list(msg.ranges)
                for idx in range(150, 166):
                    ranges[idx] = 0.35
                msg.ranges = ranges
                original_scan.publish(msg)

        eligible = time.monotonic() + 3.2
        self.until(lambda: time.monotonic() >= eligible or result.done(), 4.)
        self.assertFalse(result.done())
        fail_marker = time.monotonic()
        self.hold_source(True)
        self.pubs["worker_scan"] = BlockingWallScan()
        route2 = make_nav_path([(0., 0.), (1.5, -.5), (3.0, -.5), (4., 0.)])
        pub.publish(route2)
        self.assertEqual(self.future(result, 8.).status, GoalStatus.STATUS_ABORTED)
        self.assertFalse(any(t >= fail_marker and c["path_version"] > restored_path
                             for t, c in self.contexts))
        self.assertTrue(any(t >= fail_marker and s.get("reason") == "planner_result_recovery_timeout"
                            for t, s in self.statuses))

    def test_repeated_same_goal_replan_filters_equivalent_and_accepts_bypass(self):
        self.assertEqual(self.worker_mode, "actual-solver")
        handle = self.goal()
        result = handle.get_result_async()
        self.until(lambda: any(v > .04 for _, v, _ in self.outputs) or result.done(), 50.)
        self.assertFalse(result.done())
        self.until(lambda: any(s.get("continuation_parent_request_id", 0) > 0 for _, s in self.statuses), 10.)

        baseline_path = self.context["path_version"]
        log_path = self.report / "actual_worker_node.log"
        stale_before = log_path.read_text().count("stale_response") if log_path.is_file() else 0
        pub = self.node.create_publisher(NavPath, chain.PREFIX + "route_update", 10)

        window_start = time.monotonic()
        # Publish 8 same-goal updates with moved start, dense resampling, and short reconnection prefix.
        for idx in range(8):
            x0 = 0.02 * (idx % 3)
            y0 = 0.14 if idx % 2 == 0 else -0.14
            equivalent_route = make_nav_path([
                (x0, y0), (0.30, y0 * 0.5), (0.60, y0 * 0.1),
                (1.0, 0.0), (1.5, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)])
            pub.publish(equivalent_route)
            step_end = time.monotonic() + 0.25
            while time.monotonic() < step_end and not result.done():
                self.tick()
        window_end = time.monotonic()
        self.assertFalse(result.done())
        path_after_equivalent = self.context["path_version"]
        self.assertEqual(path_after_equivalent, baseline_path,
                         "equivalent/reconnecting replans must not trigger path_version switches")

        stale_after = log_path.read_text().count("stale_response") if log_path.is_file() else 0
        aborted_solves = stale_after - stale_before
        window_outputs = [(t, v, w) for t, v, w in self.outputs if window_start <= t <= window_end]
        max_zero_sec = longest_zero_segment_sec(window_outputs)
        self.assertLess(max_zero_sec, 0.15, window_outputs)

        # Now send a material opposite-side detour: must switch once cleanly.
        bypass_route = make_nav_path([(0., 0.), (1.2, -0.5), (2.5, -0.5), (4., 0.)])
        switch_start = time.monotonic()
        while self.context["path_version"] == baseline_path and time.monotonic() - switch_start < 5.5:
            pub.publish(bypass_route)
            self.tick()
        bypass_path = self.context["path_version"]
        self.assertGreater(bypass_path, baseline_path)
        self.until(lambda: any(
            s.get("path_version") == bypass_path and s.get("authorization_state") == "ARMED"
            for _, s in self.statuses) or result.done(), 8.)
        self.assertFalse(result.done())

        self.position = 4.0
        outcome = self.future(result, 8.).status
        self.assertEqual(outcome, GoalStatus.STATUS_SUCCEEDED)
        metrics = dict(
            baseline_path=baseline_path,
            path_after_equivalent_replans=path_after_equivalent,
            bypass_path=bypass_path,
            aborted_solves_during_equivalent_replans=aborted_solves,
            longest_zero_velocity_segment_sec=round(max_zero_sec, 4),
            task_outcome="SUCCEEDED")
        (self.report / "replan-metrics.json").write_text(json.dumps(metrics, indent=2))


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(RouteHandoverReplanROS(name) for name in [
        "test_continuation_route_handover_survives_past_recovery_timeout",
        "test_candidate_timeout_restores_verified_old_route_with_stage_vs_old_obstacle",
        "test_repeated_same_goal_replan_filters_equivalent_and_accepts_bypass",
    ])


if __name__ == "__main__":
    unittest.main()
