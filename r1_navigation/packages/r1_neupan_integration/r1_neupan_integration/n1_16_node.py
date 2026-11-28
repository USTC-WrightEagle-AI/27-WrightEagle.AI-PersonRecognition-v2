"""ROS I/O node for N1.16 production-grade isolated planner validation."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
import json
import math
import os
import signal
import threading
import time
from typing import Any

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Path
from sensor_msgs.msg import PointCloud2, LaserScan
from rclpy.qos import qos_profile_sensor_data
from neupan_ros2.utils import quat_to_yaw, yaw_to_quat
from r1_neupan_integration.execution_protocol import (
    ExecutionContextStore, ContextError, make_source,
)
from rcl_interfaces.msg import SetParametersResult
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String, UInt64MultiArray

from r1_neupan_integration.n1_15_node import N115Node
from r1_neupan_integration.n1_16_bridge import (
    BridgeProtocolError,
    N116_SCHEMA,
    ProductionWholeCoreClient,
)
from r1_neupan_integration.solver_status import RecoverableSolveError, SolveBudget
from r1_neupan_integration.command_stabilizer import (
    BidirectionalCommandStabilizer,
    CommandStabilizerConfig,
    GearTransitionConfig,
    GearTransitionGate,
)
from r1_neupan_integration.n2_3_contract import make_context, make_planner_envelope
from r1_neupan_integration.forward_only import ForwardOnlyConfig, ForwardOnlyController
from r1_neupan_integration.latest_input_scheduler import LatestInputScheduler
from r1_neupan_integration.latency_compensation import SolveLatency, predict_pose
from r1_neupan_integration.trajectory_continuation import motion_reversal_knots


_FUSED_SCENE_PENDING = object()
_FUSED_PAIRING_WAIT_SEC = .065

def encode_semantic(payload: dict[str, Any]) -> str:
    """Normalize NumPy values without changing finite-value validation."""
    def numeric_default(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Unsupported semantic value: {type(value).__name__}")
    return json.dumps(payload, default=numeric_default, allow_nan=False, sort_keys=True)


def publish_diagnostics_safely(publish, report_error) -> bool:
    """Only for the post-validation diagnostic block, never motion publication."""
    try:
        publish()
        return True
    except Exception as exc:
        try:
            report_error(exc)
        except Exception:
            pass  # logging/DDS failure cannot turn diagnostics into a fatal fault
        return False


def deviation_diagnostic(value: float) -> float | None:
    """An empty horizon has no measured deviation (the guard still sees inf)."""
    return float(value) if np.isfinite(value) else None
from r1_neupan_integration.path_validation import (
    max_path_deviation_m as calculate_max_path_deviation_m,
    near_term_path_deviation_m as calculate_near_term_path_deviation_m,
)


N116_TIMING_FIELDS = [
    "schema", "cycle_id", "scan_counter", "scan_stamp_sec",
    "scan_receive_monotonic", "path_version", "goal_version", "tf_stamp_sec",
    "cycle_start_monotonic", "worker_core_start_monotonic",
    "worker_core_end_monotonic", "output_publish_monotonic",
    "main_input_extraction_ms", "main_request_prep_ms",
    "main_request_serialization_ms", "main_request_send_ms", "main_wait_ms",
    "main_response_receive_ms", "main_reconstruction_ms", "main_ipc_roundtrip_ms",
    "main_publish_ms", "main_full_cycle_ms", "worker_decode_input_ms",
    "worker_dune_ms", "worker_nrmp_ms", "worker_cvxpy_ms", "worker_pan_ms",
    "worker_core_total_ms", "worker_core_cpu_ms", "worker_result_pack_ms",
    "worker_result_serialization_ms", "worker_response_send_ms",
    "obstacle_points_count", "worker_pan_iterations",
    "worker_pan_early_converged", "worker_dune_effective_points_count",
    "worker_nrmp_effective_points_count", "dropped_obsolete_scans",
    "duplicate_scan", "queue_depth", "request_id", "worker_sequence",
    "worker_pid", "worker_generation", "worker_failure", "finite", "nan_inf",
    "stale_response",
    "cloud_receive_monotonic", "scan_callback_receive_monotonic",
    "scan_update_monotonic", "request_created_monotonic",
    "request_dispatched_monotonic", "worker_request_received_monotonic",
    "worker_solve_start_monotonic", "worker_solve_end_monotonic",
    "worker_response_sent_monotonic", "main_response_received_monotonic",
    "main_validation_complete_monotonic", "planner_result_publish_monotonic",
    "relay_source_receive_monotonic", "relay_publish_monotonic",
    "gate_relay_receive_monotonic", "gate_output_publish_monotonic",
    "pose_prediction_sec", "solve_latency_estimate_sec", "tf_age_sec",
    "arm_geometry_stamp_sec", "arm_geometry_age_sec", "dynamic_scene_complete",
]


@dataclass(frozen=True)
class ProcessedScene:
    scan: Any
    local: np.ndarray | None
    world: np.ndarray | None
    beam_indices: np.ndarray | None
    base_pose: np.ndarray | None
    base_z: float
    updated: float
    metrics: dict
    filters: dict


@dataclass
class ContinuationPlan:
    source: dict
    last_scan: int
    handled: int = 0
    proof_sequence: int = 0
    evidence_deadline: float | None = None
    terminal_witness: bool = False

    @property
    def end_monotonic(self):
        trajectory = self.source["trajectory"]
        return (self.source["planner_result_monotonic"] +
                len(trajectory["controls"]) * trajectory["step_sec"])


class N116Node(N115Node):
    """N1.15 ROS I/O surface with a stricter production bridge contract."""

    NODE_NAME = "n1_16_production_bridge"
    CLIENT_CLASS = ProductionWholeCoreClient

    def declare_client_parameters(self) -> None:
        self.declare_parameter("n116_fault_mode", "")
        self.declare_parameter("n116_fault_request_id", -1)
        self.declare_parameter("n116_fault_sleep_sec", 1.0)
        self.declare_parameter("bridge_status_topic", "/neupan_bridge_status")
        self.declare_parameter("semantic_topic", "/neupan_semantics")
        self.declare_parameter("planner_result_topic", "/neupan_planner_result")
        self.declare_parameter("dynamic_neupan_geometry_enabled", False)
        self.declare_parameter("body_height_model_file", "")
        self.declare_parameter("dynamic_neupan_geometry_topic", "/r1_arm_geometry_snapshot")
        self.declare_parameter("dynamic_beam_origin_topic", "")
        self.declare_parameter("dynamic_front_cloud_topic", "/r1_arm_self_filter_3d/cloud")
        self.declare_parameter("dynamic_rear_scan_topic", "/r1_arm_self_filter_3d/rear_scan")
        self.declare_parameter("terminal_raw_front_topic", "")
        self.declare_parameter("terminal_raw_rear_topic", "")
        self.declare_parameter("dynamic_scene_max_skew_sec", 0.15)
        self.declare_parameter("continuation_enabled", False)
        self.declare_parameter("terminal_approach_enabled", False)
        self.declare_parameter("continuation_proof_topic", "/neupan_trajectory_proof")
        self.declare_parameter("continuation_input_timeout_sec", 0.75)
        self.declare_parameter("continuation_guard_status_topic", "/r1_collision_guard/status")
        self.declare_parameter("planner_context_topic", "/neupan_planner_context")
        self.declare_parameter("forward_only_status_topic", "/neupan_forward_only_status")
        self.declare_parameter("forward_only_enabled", True)
        self.declare_parameter("forward_only_lookahead_m", 0.6)
        self.declare_parameter("forward_only_max_forward_speed_mps", 0.15)
        self.declare_parameter("command_stabilizer_enabled", True)
        self.declare_parameter("command_stabilizer_angular_deadband_radps", 0.05)
        self.declare_parameter("command_stabilizer_linear_deadband_mps", 0.015)
        self.declare_parameter("command_stabilizer_angular_flip_threshold_radps", 0.12)
        self.declare_parameter("command_stabilizer_linear_flip_threshold_mps", 0.04)
        self.declare_parameter("command_stabilizer_flip_confirm_cycles", 2)
        self.declare_parameter("command_stabilizer_low_speed_linear_mps", 0.03)
        self.declare_parameter("command_stabilizer_decisive_turn_radps", 0.10)
        self.declare_parameter("auto_gear_transition_enabled", True)
        self.declare_parameter("auto_gear_mismatch_deadband_mps", 0.025)
        self.declare_parameter("auto_gear_confirm_cycles", 5)
        self.declare_parameter("auto_gear_opposite_direction_commit_cycles", 12)
        self.declare_parameter("auto_gear_stopped_speed_mps", 0.015)
        self.declare_parameter("auto_gear_stop_timeout_sec", 2.0)
        self.declare_parameter("auto_gear_odom_timeout_sec", 0.5)
        self.declare_parameter("path_deviation_near_term_states", 2)
        # Preserve legacy experiment parameters for audit, default disabled.
        # A+ fatal faults cannot be cleared by this path even if configured on;
        # automatic replacement needs the future explicit B authorization.
        self.declare_parameter("worker_recovery_enabled", False)
        self.declare_parameter("require_execution_context", True)
        self.declare_parameter("execution_context_topic", "/neupan_execution_context")
        self.declare_parameter("worker_health_topic", "/neupan_worker_health")
        self.declare_parameter("worker_health_period_sec", 0.10)
        self.declare_parameter("worker_recovery_budget", 2)
        self.declare_parameter("worker_recovery_wait_sec", 5.0)
        # These stay disabled outside the dedicated HW0 shadow launch. The
        # force flag is runtime-settable only when that launch explicitly
        # allows it, and a triggered fault requires a process restart.
        self.declare_parameter("shadow_tf_fault_injection_allowed", False)
        self.declare_parameter("shadow_force_robot_tf_failure", False)

    def make_client(self, output_dir: str, config_path: str, checkpoint_path: str,
                    pan: dict[str, Any], receding: int | None,
                    torch_intraop: int, torch_interop: int, warmup_count: int,
                    timeout_sec: float, exact_capture_dir: str = "",
                    exact_capture_max_records: int = 512,
                    capture_metadata: dict[str, Any] | None = None) -> ProductionWholeCoreClient:
        return ProductionWholeCoreClient(
            output_dir, config_path, checkpoint_path, pan, receding,
            torch_intraop, torch_interop, warmup_count, timeout_sec,
            exact_capture_dir=exact_capture_dir,
            exact_capture_max_records=exact_capture_max_records,
            capture_metadata=capture_metadata,
            fault_mode=str(self.get_parameter("n116_fault_mode").value),
            fault_request_id=int(self.get_parameter("n116_fault_request_id").value),
            fault_sleep_sec=float(self.get_parameter("n116_fault_sleep_sec").value),
        )

    def __init__(self) -> None:
        super().__init__()
        # N1.15 creates a timer during base initialisation. In production the
        # scan callback and that timer compete in the same Python executor;
        # cancel it before spinning and solve from fresh input notifications.
        self.timer.cancel()
        # Independent callback group: planner cleanup or input callbacks must not
        # serialize the health timer behind the planner scheduler/state lock.
        period = float(self.get_parameter("worker_health_period_sec").value)
        if not math.isfinite(period) or period <= 0:
            raise ValueError("worker_health_period_sec must be finite and positive")
        self._health_publish_lock = threading.Lock()
        self._health_callback_group = MutuallyExclusiveCallbackGroup()
        self.worker_health_pub = self.create_publisher(
            String, str(self.get_parameter("worker_health_topic").value), 10)
        self._health_timer = self.create_timer(
            period, self._publish_worker_health, callback_group=self._health_callback_group)
        self._publish_worker_health()
        self._shutdown_requested = False
        self._bridge_failed = False
        # Latest task inputs, cached so a failed worker can be rebuilt from the
        # current task instead of a replayed command. References only: each
        # cycle rebuilds these arrays, so nothing is mutated in place.
        self._last_inputs: dict[str, Any] | None = None
        self._scheduler_fault = ""
        self._worker_recovery_enabled = bool(
            self.get_parameter("worker_recovery_enabled").value
        )
        self._worker_recovery_budget = max(
            0, int(self.get_parameter("worker_recovery_budget").value)
        )
        self._worker_recovery_wait_sec = max(
            0.0, float(self.get_parameter("worker_recovery_wait_sec").value)
        )
        self._worker_recovery_used = 0
        self._worker_recovery_goal_version = None
        self._worker_recovery_last_code = ""
        # Optional context ledger: inert unless N116_CTX_LEDGER names a file.
        self._require_execution_context = bool(self.get_parameter("require_execution_context").value)
        self._execution_store = ExecutionContextStore()
        self._route_preview = None
        self._route_preview_worker = None
        self._route_preview_last = (None, 0.)
        self._route_preview_pub = self.create_publisher(String, "/neupan_route_preview", 10)
        self._execution_context_sub = self.create_subscription(
            String, str(self.get_parameter("execution_context_topic").value),
            self.execution_context_callback, 20)
        self._ctx_ledger_path = os.environ.get("N116_CTX_LEDGER", "").strip()
        if not self._require_execution_context:
            self._ctx_ledger_restore()
        self._shadow_tf_fault_injection_allowed = bool(
            self.get_parameter("shadow_tf_fault_injection_allowed").value
        )
        self._shadow_force_robot_tf_failure = bool(
            self.get_parameter("shadow_force_robot_tf_failure").value
        )
        if self._shadow_force_robot_tf_failure and not self._shadow_tf_fault_injection_allowed:
            raise ValueError(
                "shadow_force_robot_tf_failure requires "
                "shadow_tf_fault_injection_allowed=true"
            )
        self._solve_budget = SolveBudget()
        self._freeze_planner_result = False
        self._active_request = False
        self._active_lock = threading.Lock()
        self._last_wait_trace = ("", 0.0)
        self._scheduler_callback_started_monotonic = -1.0
        # Consecutive planner cycles whose predicted trajectory sits inside the
        # DUNE obstacle field. Downstream progress checking uses it to fail a
        # provably infeasible segment instead of dithering until the generic
        # movement timeout.
        self.infeasible_cycles = 0
        self.status_pub = self.create_publisher(
            String, str(self.get_parameter("bridge_status_topic").value), 50
        )
        self.semantic_pub = self.create_publisher(
            String, str(self.get_parameter("semantic_topic").value), 50
        )
        self.planner_result_pub = self.create_publisher(
            String, str(self.get_parameter("planner_result_topic").value), 50
        )
        self.planner_context_pub = self.create_publisher(
            String, str(self.get_parameter("planner_context_topic").value), 20
        )
        self.forward_only_enabled = bool(self.get_parameter("forward_only_enabled").value)
        self.forward_only = ForwardOnlyController(ForwardOnlyConfig(
            lookahead_m=float(self.get_parameter("forward_only_lookahead_m").value),
            max_forward_speed_mps=float(
                self.get_parameter("forward_only_max_forward_speed_mps").value),
        ))
        self.forward_only_status_pub = self.create_publisher(
            String, str(self.get_parameter("forward_only_status_topic").value), 50
        )
        self.command_stabilizer_enabled = bool(
            self.get_parameter("command_stabilizer_enabled").value
        )
        self.command_stabilizer = BidirectionalCommandStabilizer(CommandStabilizerConfig(
            angular_deadband_radps=float(
                self.get_parameter("command_stabilizer_angular_deadband_radps").value),
            linear_deadband_mps=float(
                self.get_parameter("command_stabilizer_linear_deadband_mps").value),
            angular_flip_threshold_radps=float(self.get_parameter(
                "command_stabilizer_angular_flip_threshold_radps").value),
            linear_flip_threshold_mps=float(self.get_parameter(
                "command_stabilizer_linear_flip_threshold_mps").value),
            flip_confirm_cycles=int(self.get_parameter(
                "command_stabilizer_flip_confirm_cycles").value),
            low_speed_linear_mps=float(self.get_parameter(
                "command_stabilizer_low_speed_linear_mps").value),
            decisive_turn_radps=float(self.get_parameter(
                "command_stabilizer_decisive_turn_radps").value),
        ))
        self.auto_gear_transition_enabled = (
            bool(self.get_parameter("auto_gear_transition_enabled").value) and
            self.allow_reverse
        )
        self.auto_gear_odom_timeout_sec = float(
            self.get_parameter("auto_gear_odom_timeout_sec").value
        )
        if self.auto_gear_odom_timeout_sec <= 0.0:
            raise ValueError("auto_gear_odom_timeout_sec must be positive")
        self.path_deviation_near_term_states = int(self.get_parameter(
            "path_deviation_near_term_states").value)
        self.gear_transition_gate = GearTransitionGate(GearTransitionConfig(
            mismatch_deadband_mps=float(self.get_parameter(
                "auto_gear_mismatch_deadband_mps").value),
            confirm_cycles=int(self.get_parameter("auto_gear_confirm_cycles").value),
            stopped_speed_mps=float(self.get_parameter(
                "auto_gear_stopped_speed_mps").value),
            stop_timeout_sec=float(self.get_parameter(
                "auto_gear_stop_timeout_sec").value),
            opposite_direction_commit_cycles=int(self.get_parameter(
                "auto_gear_opposite_direction_commit_cycles").value),
        ))
        self._forward_blocked_reported_context: tuple[int, int] | None = None
        self._dynamic_neupan_geometry_enabled = bool(
            self.get_parameter("dynamic_neupan_geometry_enabled").value)
        self._chassis_height = None
        height_file = self.get_parameter("body_height_model_file").value
        if height_file:
            with open(height_file, encoding="utf-8") as stream:
                height_model = json.load(stream)
            self._chassis_height = tuple(height_model["chassis_z_m"])
            if (height_model["schema"] != "r1_body_height_v1" or len(self._chassis_height) != 2
                    or not np.isfinite(self._chassis_height).all()
                    or self._chassis_height[0] >= self._chassis_height[1]):
                raise ValueError("invalid body height model")
        self._arm_geometry_snapshot = None
        self._arm_geometry_previous = None
        self._arm_obstacle_scenes = None
        self._terminal_ray_scenes = None
        self._fused_origins = {}
        self._bound_fused_origins = (None, None)
        self._scene_waiting_scan = None
        self._processed_scene_history = deque(maxlen=4)
        self._uses_fused_origins = False
        if getattr(self, "_dynamic_neupan_geometry_enabled", False):
            import yaml
            with open(self.client.config_path, encoding="utf-8") as config_file:
                config = yaml.safe_load(config_file)
            receding = int(self.get_parameter("planner_receding_override").value) or int(config["receding"])
            self._dynamic_horizon_sec = receding * float(config["step_time"])
            path_config = config.get("ipath", {})
            self._terminal_yaw_tolerance = float(path_config.get("yaw_arrive_threshold", .05))
            self._terminal_handover_distance = float(path_config.get("terminal_handover_distance", .50))
            if not math.isfinite(self._dynamic_horizon_sec) or self._dynamic_horizon_sec <= 0.:
                raise ValueError("invalid dynamic geometry horizon")
            from .arm_obstacle_scenes import LatestArmObstacleScenes
            from .obstacle_cloud import transform_matrix
            def lookup_sensor(frame, stamp_ns):
                tf = self.tf_buffer.lookup_transform(
                    self.map_frame, frame, rclpy.time.Time(nanoseconds=stamp_ns))
                return transform_matrix(tf.transform)
            self._arm_obstacle_scenes = LatestArmObstacleScenes(lookup_sensor, on_ready=self._wake_for_fused_scene)
            origin_topic = str(self.get_parameter("dynamic_beam_origin_topic").value)
            if origin_topic:
                self._uses_fused_origins = True
                self._arm_origins_sub = self.create_subscription(
                    UInt64MultiArray, origin_topic, self._fused_origin_callback,
                    qos_profile_sensor_data, callback_group=self.callback_group)
            self._arm_geometry_sub = self.create_subscription(
                String, str(self.get_parameter("dynamic_neupan_geometry_topic").value),
                self.arm_geometry_snapshot_callback, 1,
                callback_group=self.callback_group)
            self._arm_front_sub = self.create_subscription(
                PointCloud2, str(self.get_parameter("dynamic_front_cloud_topic").value),
                lambda m: self._arm_obstacle_scenes.submit("front",m),
                qos_profile_sensor_data, callback_group=self.callback_group)
            self._arm_rear_sub = self.create_subscription(
                LaserScan, str(self.get_parameter("dynamic_rear_scan_topic").value),
                lambda m: self._arm_obstacle_scenes.submit("rear",m),
                qos_profile_sensor_data, callback_group=self.callback_group)
            raw_topics = tuple(str(self.get_parameter(name).value) for name in
                               ("terminal_raw_front_topic", "terminal_raw_rear_topic"))
            if any(raw_topics):
                self._terminal_ray_scenes = LatestArmObstacleScenes(lookup_sensor, with_origins=True)
                self._terminal_raw_subscriptions = [
                    self.create_subscription(
                        msg_type, topic,
                        lambda msg, kind=kind: self._terminal_ray_scenes.submit(kind, msg),
                        qos_profile_sensor_data, callback_group=self.callback_group)
                    for kind, msg_type, topic in zip(("front", "rear"), (PointCloud2, LaserScan), raw_topics)
                    if topic
                ]
        self._continuation_worker = None
        self._continuation_latency_trace = os.environ.get("R1_CONTINUATION_LATENCY_TRACE") == "1"
        self._continuation_latency_last_log = -1e9
        self._scene_cache_lock = threading.Lock()
        self._scene_cache = None
        self._continuation_plans = {}
        self._continuation_guard_status = None
        self._continuation_timeout = float(self.get_parameter("continuation_input_timeout_sec").value)
        if not math.isfinite(self._continuation_timeout) or self._continuation_timeout <= 0.:
            raise ValueError("invalid_continuation_input_timeout")
        self._solve_latency = SolveLatency(self._continuation_timeout)
        if self._require_execution_context:
            from .route_preview_worker import RoutePreviewWorker
            self._route_preview_worker = RoutePreviewWorker(
                self.client.config_path, self.client.checkpoint_path, self.client.pan,
                self.client.receding, self._publish_route_preview,
                lambda error: self.get_logger().warn(f"NeuPAN route preview unavailable: {error}"))
        if bool(self.get_parameter("continuation_enabled").value):
            if not self._require_execution_context or self.auto_gear_transition_enabled or self.forward_only_enabled:
                raise ValueError("continuation requires task identity and direct NeuPAN commands")
            from .continuation_worker import ContinuationWorker
            self._continuation_worker = ContinuationWorker(
                self.client.config_path, self.client.checkpoint_path, self._continuation_result_ready)
            self._continuation_pub = self.create_publisher(
                String, str(self.get_parameter("continuation_proof_topic").value), 20)
            self._continuation_callback_group = MutuallyExclusiveCallbackGroup()
            self._continuation_ready = self.create_guard_condition(
                self._continuation_tick, callback_group=self._continuation_callback_group)
            self._continuation_status_sub = self.create_subscription(
                String, str(self.get_parameter("continuation_guard_status_topic").value),
                self._continuation_status_callback, 5)
            self._continuation_timer = self.create_timer(
                .05, self._continuation_tick, callback_group=self._continuation_callback_group)
        self.add_on_set_parameters_callback(self._shadow_fault_parameter_callback)
        self.get_logger().info(
            "N1.16 production bridge ready; forward-only=%s; active planner uses an isolated worker"
            % self.forward_only_enabled
        )
        signal.signal(signal.SIGUSR1, self._freeze_planner_result_signal)
        self._planner_scheduler = LatestInputScheduler(
            self._run_from_latest_input, self._planner_scheduler_error
        )
        self._planner_scheduler.start()
        if self._uses_fused_origins:
            self._scene_wake_timer = self.create_timer(.025, self._retry_waiting_fused_scene)
        self.get_logger().info(
            "N1.16 planner scheduling is scan-driven with a one-slot latest-input queue"
        )

    def arm_geometry_snapshot_callback(self, message):
        from .arm_geometry_snapshot import ArmGeometrySnapshot
        try:
            snapshot = ArmGeometrySnapshot.decode(message.data, time.monotonic())
        except (ValueError, TypeError, KeyError, OverflowError):
            return  # malformed update is never a new geometry
        with self.state_lock:
            previous = self._arm_geometry_snapshot
            if previous is not None and snapshot.stamp_ns <= previous.stamp_ns:
                return
            self._arm_geometry_previous = previous
            self._arm_geometry_snapshot = snapshot
        self._wake_continuation()
        self._planner_input_updated()

    def _fused_origin_callback(self, message):
        if len(message.data) <= 3:
            return
        stamp = int(message.data[0])
        with self.state_lock:
            self._fused_origins[stamp] = message.data
            while len(self._fused_origins) > 8:
                del self._fused_origins[next(iter(self._fused_origins))]
        scenes = getattr(self, "_arm_obstacle_scenes", None)
        if scenes is not None:
            scenes.prioritize(message.data[1:3])
        self._wake_for_fused_scene()

    def _wake_for_fused_scene(self):
        self._wake_continuation()
        self._retry_waiting_fused_scene()

    def _retry_waiting_fused_scene(self):
        if self._scene_waiting_scan is not None:
            self._planner_input_updated()

    def _origins_for_processed_scan(self, scan):
        # Both planning and continuation bind the same observation. A scan
        # can wait briefly for its own source transforms, before being used.
        if not self._uses_fused_origins:
            return None
        from .obstacle_scene import paired_beam_origins
        bound_counter, cached = self._bound_fused_origins
        same_scan = bound_counter == scan.counter
        if same_scan and cached is not None:
            stamps, _ = cached[0]
            if all(cached[1].get(kind, {}).get("stamp_ns") == stamp
                   for kind, stamp in zip(("front", "rear"), stamps)):
                return cached
        stamp = scan.stamp_ns
        data = self._fused_origins.get(stamp)
        if same_scan and cached is not None:
            origins = cached[0]
        else:
            origins = None if data is None else paired_beam_origins(
                data, stamp, scan.ranges, self.latest_scan_beam_indices)
        exact = ({} if origins is None else
                 self._arm_obstacle_scenes.snapshot(origins[0], exact=True, share_points=True))
        if (not same_scan and len(exact) != 2 and
                time.monotonic() - scan.received_monotonic < _FUSED_PAIRING_WAIT_SEC):
            self._scene_waiting_scan = scan.counter
            return _FUSED_SCENE_PENDING
        self._scene_waiting_scan = None
        if origins is None:
            bound_scene = None
        elif len(exact) == 2:
            bound_scene = (origins, exact)
        elif same_scan and cached is not None:
            # Upgrade a partial binding when its very own raw records arrive.
            # A nearby frame may supply obstacles, but cannot supply this beam's height.
            updated = dict(cached[1])
            updated.update(exact)
            if all(updated[key] is cached[1].get(key) or
                   updated[key]["stamp_ns"] == cached[1].get(key, {}).get("stamp_ns")
                   for key in updated):
                return cached
            bound_scene = (cached[0], updated)
        else:
            bound_scene = (origins, self._arm_obstacle_scenes.snapshot(origins[0], share_points=True))
        self._bound_fused_origins = (scan.counter, bound_scene)
        return bound_scene

    def _capture_processed_scene(self, scan):
        base_pose = getattr(self, "latest_scan_base_pose", None)
        if base_pose is None:
            base_pose = getattr(self, "base_pose_world", None)
        base_z = float(base_pose[2, 3]) if base_pose is not None else float(getattr(self, "base_height_map", 0.))
        return ProcessedScene(
            scan, getattr(self, "latest_local_scan_points", None), getattr(self, "obstacle_points", None),
            getattr(self, "latest_scan_beam_indices", None), base_pose, base_z,
            float(getattr(self, "latest_scan_update_monotonic", -1.)),
            dict(getattr(self, "latest_scan_metrics", {})), dict(getattr(self, "latest_scan_filter", {})))

    def _select_processed_scene(self, scan, last_used, now):
        """Select the newest usable scan and its immutable source records."""
        latest = self._capture_processed_scene(scan)
        if not getattr(self, "_dynamic_neupan_geometry_enabled", False):
            return latest, None
        if getattr(self, "_uses_fused_origins", False):
            from .obstacle_scene import paired_beam_origins
            ros_now = self.get_clock().now().nanoseconds
            history = getattr(self, "_processed_scene_history", ())
            waiting_for_latest = now - scan.received_monotonic < _FUSED_PAIRING_WAIT_SEC
            frames = [latest]
            if waiting_for_latest:
                frames.extend(old for old in reversed(history) if old.scan.counter < scan.counter)
            latency = getattr(self, "_solve_latency", None)
            solve_latency = latency.estimate() if latency is not None else 0.
            for frame in frames:
                stamp = frame.scan.stamp_ns
                data = self._fused_origins.get(stamp)
                if (frame.scan.counter <= last_used or data is None or frame.beam_indices is None
                        or frame.world is None or now - frame.scan.received_monotonic >= self._continuation_timeout):
                    continue
                origins = paired_beam_origins(data, stamp, frame.scan.ranges, frame.beam_indices)
                if origins is None:
                    continue
                stamps = (stamp, *origins[0])
                origin_age = (ros_now - min(stamps)) * 1.e-9
                if max(stamps) > ros_now or origin_age >= self._continuation_timeout:
                    continue
                if (frame is not latest and max(origin_age, now - frame.scan.received_monotonic)
                        + solve_latency + _FUSED_PAIRING_WAIT_SEC >= self._continuation_timeout):
                    continue
                records = self._arm_obstacle_scenes.snapshot(origins[0], exact=True, share_points=True)
                if not records:
                    continue
                if len(records) != 2:
                    # Nearby unpaired records still contribute obstacles.
                    # Only exact records may annotate the fused beams.
                    records = {**self._arm_obstacle_scenes.snapshot(origins[0], share_points=True), **records}
                bound_counter, cached = self._bound_fused_origins
                if (bound_counter == frame.scan.counter and cached is not None and len(cached[1]) == len(records) and
                        all(cached[1].get(kind) is record for kind, record in records.items())):
                    bound = cached
                else:
                    bound = origins, records
                    self._bound_fused_origins = frame.scan.counter, bound
                self._scene_waiting_scan = scan.counter if frame.scan.counter < scan.counter else None
                return frame, bound
        return latest, self._origins_for_processed_scan(scan)

    def _processed_observation_start(self, frame, bound_scene, now):
        """Keep the original capture time of every source represented in the scan."""
        stamps = [frame.scan.stamp_ns]
        if bound_scene is not None:
            sources, encoded = bound_scene[0]
            stamps.extend(stamp for index, stamp in enumerate(sources)
                          if np.any((encoded >= 2) & ((encoded & 1) == index)))
        ros_now = self.get_clock().now().nanoseconds
        oldest = min(stamps)
        if 0 < oldest <= ros_now:
            return min(frame.scan.received_monotonic, now - (ros_now - oldest) * 1.e-9)
        return frame.scan.received_monotonic

    def _make_arm_obstacle_scene(self, points, scan_stamp, snapshot, base_z, base_pose=None,
                                 bound_scene=None):
        from .obstacle_scene import assemble_scene, fused_beam_heights, select_sensor_scenes
        from neupan.dynamic_geometry import DynamicGeometry
        # This component order matches the worker's obstacle witness indices.
        ext=self.planner_base_extents
        base = [[-ext["base_rear_m"],-ext["base_right_m"]],
                [ext["base_front_m"],-ext["base_right_m"]],
                [ext["base_front_m"],ext["base_left_m"]],
                [-ext["base_rear_m"],ext["base_left_m"]]]
        chassis_height = getattr(self, "_chassis_height", None)
        if chassis_height is not None:
            base = dict(polygon_xy=base, z_min=chassis_height[0],
                        z_max=chassis_height[1], uncertainty_rate_mps=0.)
        ros_now=self.get_clock().now().nanoseconds
        with self.state_lock:
            previous = self._arm_geometry_previous if self._arm_geometry_snapshot is snapshot else None
        age = snapshot.age(ros_now)
        geometry=DynamicGeometry([base,*snapshot.planner_components(previous)],
                                 source_age_sec=0. if age is None else age)
        mono_now=time.monotonic()
        origins, sensors = ((None, self._arm_obstacle_scenes.snapshot(share_points=True))
                            if bound_scene is None else bound_scene)
        front,rear=select_sensor_scenes(
            sensors, min(origins[0]) if origins is not None else int(round(scan_stamp*1e9)),
            ros_now,float(self.get_parameter("dynamic_scene_max_skew_sec").value),
            self._continuation_timeout,return_records=True)
        source_counts = []
        rear_winner = (None if origins is None else
                       (origins[1] >= 2) & ((origins[1] & 1) == 1))
        result=assemble_scene(points,None if front is None else front["points"],
                              None if rear is None else rear["points"],
                              base_z_world=base_z,arm_geometry=geometry,base_pose_world=base_pose,
                              fused_heights=fused_beam_heights(origins, front, rear, base_z, base_pose),
                              horizon_sec=getattr(self,"_dynamic_horizon_sec",None),
                              source_counts=source_counts, rear_winner=rear_winner)
        oldest = min((mono_now-(ros_now-r["stamp_ns"])*1e-9 for r in (front,rear) if r is not None),
                     default=mono_now)
        stamps = (int(round(scan_stamp * 1e9)),
                  None if front is None else front["stamp_ns"],
                  None if rear is None else rear["stamp_ns"])
        sources = tuple(zip(("fused_scan", "front_cloud", "rear_scan"), stamps, source_counts))
        return (*result, oldest, sources)

    def _terminal_visibility_rays(self, stamps, base_z, base_pose):
        scenes = self._terminal_ray_scenes
        if scenes is None:
            return None
        from .obstacle_scene import _base_heights
        scenes.prioritize(stamps)
        max_age_ns = int(1.e9 * min(float(self.get_parameter("dynamic_scene_max_skew_sec").value),
                                    self._continuation_timeout))
        records = scenes.visibility_window(stamps, max_age_ns)
        scan_stamp = max(stamps)
        segments = []
        for sensor_index, kind in enumerate(("front", "rear")):
            for record in records.get(kind, ()):
                origins, hits = record["ray_origins"], record["points"]
                if origins is None or not hits.size:
                    continue
                start = np.vstack((origins[:2], _base_heights(origins, base_z, base_pose)))
                end = np.vstack((hits[:2], _base_heights(hits, base_z, base_pose)))
                sampled = np.full(hits.shape[1], (record["stamp_ns"] - scan_stamp) * 1.e-9)
                sensor = np.full(hits.shape[1], sensor_index)
                segments.append(np.vstack((start, end, sampled, sensor)).astype(np.float32))
        return np.hstack(segments) if segments else None

    def _terminal_beams(self, bound_scene, heights, scope, sources):
        """Keep exact source evidence independently for each fused return."""
        count = sources[0][2]
        stamps, origins = (None, np.zeros(count, dtype=np.uint32)) if bound_scene is None else bound_scene[0]
        if stamps is not None:
            origins = origins.copy()
            for source, stamp in enumerate(stamps):
                if source + 1 >= len(sources) or sources[source + 1][1] != stamp:
                    origins[(origins & 1) == source] = 0
        top = self._chassis_height[1] if self._chassis_height else np.inf
        low = (np.isfinite(heights[:count]) & (heights[:count] <= top)) | (
            (origins >= 2) & ((origins & 1) == 1) & (scope[:count] == 1))
        return origins, np.flatnonzero(low)

    def _terminal_obstacle_error(self, frame, bound_scene, points, heights, scope, sources):
        if frame.beam_indices is None:
            return None
        from .obstacle_scene import beam_edge_uncertainty, extend_beam_edges
        count = sources[0][2]
        if frame.beam_indices.size != count:
            return None
        origins, low_rays = self._terminal_beams(bound_scene, heights, scope, sources)
        ranges = frame.scan.ranges[frame.beam_indices]
        spacing = frame.scan.angle_increment
        beam_error = beam_edge_uncertainty(points[:, :count], heights[:count], frame.beam_indices, origins,
                                          ranges, spacing)
        recent = (None if bound_scene is None or not np.any(origins >= 2) else
                  self._terminal_visibility_rays(bound_scene[0][0], frame.base_z, frame.base_pose))
        if recent is not None:
            max_age = min(float(self.get_parameter("dynamic_scene_max_skew_sec").value), self._continuation_timeout)
            beam_error = extend_beam_edges(points[:, :count], heights[:count], origins, beam_error, recent, max_age)
        error = np.zeros((3, points.shape[1]))
        error[:, low_rays] = beam_error[:, low_rays]
        # A raw unpaired return still has angular resolution, but supplies
        # neither a surface tangent nor a known height.
        unpaired = np.flatnonzero(origins < 2)
        if np.isfinite(spacing) and spacing > 0.:
            error[0, unpaired] = ranges[unpaired] * np.sin(spacing / 2.)
        return error

    def _shared_arm_obstacle_scene(self, points, scan_stamp, snapshot, base_z, base_pose, bound_scene):
        # All of these objects are immutable snapshots. Never reuse a scene
        # when a later sensor pairing or arm geometry supersedes the input.
        with self._scene_cache_lock:
            cached = self._scene_cache
            if (cached is not None and cached[0] is points and cached[1] is snapshot and
                    cached[2] is base_pose and cached[3] is bound_scene):
                return cached[4]
            result = self._make_arm_obstacle_scene(
                points, scan_stamp, snapshot, base_z, base_pose, bound_scene)
            self._scene_cache = (points, snapshot, base_pose, bound_scene, result)
            return result

    @staticmethod
    def _continuation_context(source):
        return tuple(source[key] for key in ("authority_boot_id", "controller_boot_id",
            "navigation_attempt_id", "worker_boot_id", "worker_generation", "path_version", "goal_version"))

    @staticmethod
    def _continuation_context_is_live(parent, active):
        """A previous route can be rechecked only within its live attempt."""
        if active is None:
            return False
        fields = active.fields()
        try:
            return (all(parent[k] == v for k, v in fields.items()
                        if k not in ("path_version", "goal_version")) and
                    parent["path_version"] <= fields["path_version"] and
                    parent["goal_version"] <= fields["goal_version"])
        except (KeyError, TypeError):
            return False

    def _continuation_status_callback(self, message) -> None:
        try:
            payload = json.loads(message.data)
            if payload.get("schema") != "r1_collision_guard_status_v1":
                return
            active = payload["trajectory_active_request_id"]
            pending = payload["trajectory_pending_request_id"]
            stamp = payload["monotonic"]
            if (type(active) is not int or type(pending) is not int or
                    not isinstance(stamp, (int, float)) or not math.isfinite(stamp)):
                return
            with self.state_lock:
                previous = self._continuation_guard_status
                if previous is not None and stamp <= previous["monotonic"]:
                    return
                self._continuation_guard_status = payload
                changed = previous is None or (active, pending) != (
                    previous["trajectory_active_request_id"], previous["trajectory_pending_request_id"])
            if changed:
                self._wake_continuation()
        except (ValueError, KeyError, AttributeError, TypeError):
            return  # Proof scheduling can fall back to the latest published source.

    def _continuation_guard_ids(self, active, now):
        status = self._continuation_guard_status
        if status is None or not 0 <= now - status["monotonic"] <= self._continuation_timeout:
            return ()
        if not self._continuation_context_is_live(status, active):
            return ()
        return (status["trajectory_active_request_id"], status["trajectory_pending_request_id"])

    def _continuation_candidate_ids(self, active, now):
        plans = self._continuation_plans
        latest = next(reversed(plans), 0)
        guard_ids = self._continuation_guard_ids(active, now)
        if not guard_ids:
            return [latest] if latest in plans else []
        current, pending = guard_ids
        ordered = [current]
        # Only retain Guard's staged pending candidate when it belongs to the
        # active route context; a restored or superseded route moves latest first.
        fields = active.fields() if active is not None else {}
        pending_plan = plans.get(pending)
        if (pending_plan is not None and active is not None and
                pending_plan.source.get("path_version") == fields.get("path_version") and
                pending_plan.source.get("goal_version") == fields.get("goal_version")):
            ordered.append(pending)
            ordered.append(latest)
        else:
            ordered.append(latest)
            ordered.append(pending)
        return list(dict.fromkeys(ordered))

    def _continuation_sources(self, active, now):
        # Schedule the acknowledged parent and a single replacement. Status
        # guides work only; each proof is still checked by the controller and guard.
        plans = self._continuation_plans
        ids = self._continuation_candidate_ids(active, now)
        return [plans[key] for key in ids if key in plans and
                now < plans[key].end_monotonic and
                self._continuation_context_is_live(plans[key].source, active)][:2]

    def _replacement_to_validate_first(self, active, now):
        ids = self._continuation_guard_ids(active, now)
        if not ids:
            return 0
        current, pending = ids
        plans = self._continuation_plans
        latest = next(reversed(plans), 0)
        candidate_order = []
        fields = active.fields() if active is not None else {}
        pending_plan = plans.get(pending)
        if (pending_plan is not None and active is not None and
                pending_plan.source.get("path_version") == fields.get("path_version") and
                pending_plan.source.get("goal_version") == fields.get("goal_version")):
            candidate_order = [pending, latest]
        else:
            candidate_order = [latest, pending]
        target = next((key for key in candidate_order if key and key != current and
                       key in plans and now < plans[key].end_monotonic and
                       self._continuation_context_is_live(plans[key].source, active)), 0)
        if not target:
            return 0
        lane = plans.get(current)
        if lane is None:
            return target
        trajectory = lane.source["trajectory"]
        step_sec = trajectory["step_sec"]
        controls = trajectory["controls"]
        proof_end = lane.evidence_deadline
        if (now >= lane.end_monotonic - step_sec or
                (proof_end is not None and 0. <= proof_end - now <= step_sec)):
            return target
        # Prioritize the replacement around an active gear change, including
        # a scan that arrives just after the old phase proof expires.
        elapsed = now - lane.source["planner_result_monotonic"]
        switches = motion_reversal_knots([linear for linear, _ in controls]) * step_sec
        if np.any(np.abs(switches - elapsed) <= step_sec):
            return target
        status = self._continuation_guard_status
        parent_id = status.get("continuation_parent_request_id")
        if (parent_id not in (0, None, current) or
                abs(status.get("output_linear_x", 1.)) > .005 or
                abs(status.get("output_angular_z", 1.)) > .005):
            return 0
        knot = max(0, int(elapsed / step_sec))
        stationary_tail = all(abs(v) <= .005 and abs(w) <= .005
                              for v, w in controls[knot:])
        horizon_finishing = (now >= lane.end_monotonic - step_sec or
                             knot + 1 >= len(controls))
        stationary_actual = (abs(status.get("actual_linear_x", 1.)) <= .02 and
                             abs(status.get("actual_angular_z", 1.)) <= .04)
        return target if stationary_tail and (stationary_actual or horizon_finishing) else 0

    def _remember_continuation(self, planner_result, active, *, reference_states=None, terminal_witness=False):
        worker = self._continuation_worker
        request_id = planner_result["request_id"]
        trajectory = planner_result["trajectory"]
        now = time.monotonic()
        plans = self._continuation_plans
        # Allow for a status message crossing a planner publication. Keep
        # recent source identities, plus the parents the guard still knows.
        recent = (*self._continuation_guard_ids(active, now), *list(plans)[-4:])
        retain = [key for key in dict.fromkeys(recent) if key in plans and
                  now < plans[key].end_monotonic and
                  self._continuation_context_is_live(plans[key].source, active)]
        self._continuation_plans = {key: plans[key] for key in sorted(retain)}
        worker.install(context=self._continuation_context(planner_result), request_id=request_id,
                       scan_counter=planner_result["scan_counter"],
                       started_monotonic=planner_result["planner_result_monotonic"],
                       controls=np.asarray(trajectory["controls"], dtype=np.float64).T, retain=retain,
                       reference_states=reference_states)
        self._continuation_plans[request_id] = ContinuationPlan(
            planner_result, planner_result["scan_counter"], terminal_witness=terminal_witness)
        self._wake_continuation()

    def _publish_continuation_event(self, lane, event, now):
        from .trajectory_continuation import Continuation, make_trajectory_proof, make_trajectory_rejection
        if event is None or event["sequence"] <= lane.handled:
            return
        lane.handled = event["sequence"]
        parent = lane.source
        outcome = event["outcome"]
        if outcome not in ("validated", "obstacle_conflict"):
            self._trace_wait_state("continuation_validation", outcome=outcome, request_id=parent["request_id"])
            if outcome == "motion_phase_unverified":
                self._planner_input_updated()
            return
        if (now - min(event["scan_receive_monotonic"], event["pose_receive_monotonic"]) >
                self._continuation_timeout or now >= lane.end_monotonic):
            self._trace_wait_state("continuation_validation", outcome="evidence_expired",
                                   request_id=parent["request_id"], scan_counter=event["scan_counter"])
            return
        sequence = lane.proof_sequence + 1
        proof = (make_trajectory_rejection(parent, event, sequence, now) if outcome == "obstacle_conflict" else
                 make_trajectory_proof(parent, Continuation(**event["result"]), sequence, now))
        message = String()
        message.data = json.dumps(proof, allow_nan=False, sort_keys=True)
        self._continuation_pub.publish(message)
        lane.proof_sequence = sequence
        if outcome == "obstacle_conflict" or proof.get("phase_valid_until") is not None:
            self._planner_input_updated()
        lane.evidence_deadline = (min(lane.end_monotonic,
            min(event["scan_receive_monotonic"], event["pose_receive_monotonic"]) + self._continuation_timeout,
            proof.get("phase_valid_until", math.inf)) if outcome == "validated" else None)
        # Opt-in, sampled diagnostic; never alters proof timestamps or schema.
        trace = event.get("latency_trace")
        if getattr(self, "_continuation_latency_trace", False) and trace:
            published = time.monotonic()
            if published - self._continuation_latency_last_log >= 2.0:
                self._continuation_latency_last_log = published
                try:
                    details = dict(trace, proof_publish_returned=published,
                                   request_id=parent["request_id"], scan_counter=event["scan_counter"],
                                   scan_received=event["scan_receive_monotonic"],
                                   pose_received=event["pose_receive_monotonic"],
                                   validation_started=event["validation_started_monotonic"],
                                   outcome=outcome)
                    self.get_logger().info("continuation_latency " + json.dumps(details, allow_nan=False))
                except Exception:
                    pass  # diagnostics cannot invalidate an already published proof
        witness = event.get("conflict_witness")
        if witness:
            self.get_logger().info(
                f'NeuPAN continuation conflict request_id={parent["request_id"]} '
                f'scan_counter={event["scan_counter"]} {json.dumps(witness, allow_nan=False)}',
                throttle_duration_sec=2.0)

    def _continuation_result_ready(self, event):
        try:
            with self.state_lock:
                if self._shutdown_requested or self._freeze_planner_result:
                    return
                now = time.monotonic()
                active = self._execution_store.active
                lane = next((item for item in self._continuation_sources(active, now)
                             if item.source["request_id"] == event["request_id"]), None)
                if lane is not None:
                    self._publish_continuation_event(lane, event, now)
        except (ValueError, KeyError, TypeError, OverflowError, RuntimeError) as exc:
            self._trace_wait_state("continuation_proof", error=str(exc))

    def _continuation_tick(self) -> None:
        """Prepare evidence only; authority and motion remain downstream."""
        worker = self._continuation_worker
        if worker is None or self._shutdown_requested or self._freeze_planner_result:
            return
        from .trajectory_scene import make_time_aligned_scene
        snapshot = worker.snapshot()
        if snapshot["failure"]:
            self._trace_wait_state("continuation_worker", error=snapshot["failure"])
            return
        with self.state_lock:
            active = self._execution_store.active
            now = time.monotonic()
            lanes = self._continuation_sources(active, now)
            if not lanes:
                return
            # Publish by observation order, including a newer conflict even
            # if another validation has already been queued in the meantime.
            events = snapshot["events"]
            completed = [(lane, events[lane.source["request_id"]]) for lane in lanes
                         if lane.source["request_id"] in events]
            for lane, event in sorted(completed, key=lambda item: item[1]["scan_counter"]):
                try:
                    self._publish_continuation_event(lane, event, now)
                except (ValueError, KeyError, TypeError, OverflowError) as exc:
                    self._trace_wait_state("continuation_proof", error=str(exc))
            identity = self._processed_scan_identity
            if identity is None or self.latest_local_scan_points is None:
                return
            lanes = [lane for lane in lanes if identity.counter > lane.last_scan]
            if not lanes:
                return
            frame, bound_scene = self._select_processed_scene(identity, min(lane.last_scan for lane in lanes), now)
            if bound_scene is _FUSED_SCENE_PENDING:
                return
            scan = frame.scan.counter
            geometry = None
            if getattr(self, "_dynamic_neupan_geometry_enabled", False):
                snapshot = self._arm_geometry_snapshot
                geometry_age = None if snapshot is None else snapshot.age(self.get_clock().now().nanoseconds)
                if geometry_age is None or geometry_age > self.dynamic_mesh_components_timeout_sec:
                    return
                geometry = {"snapshot": snapshot.to_dict(),
                            "previous_snapshot": None if self._arm_geometry_previous is None else self._arm_geometry_previous.to_dict(),
                            "source_age_sec": snapshot.age(self.get_clock().now().nanoseconds),
                            "chassis_height": self._chassis_height,
                            "created_monotonic": time.monotonic(),
                            "received_monotonic": snapshot.received_monotonic}
            local, world = frame.local, frame.world
            measured = ((self.observed_linear_x, self.observed_angular_z)
                        if 0.0 <= now - self.observed_odom_received_monotonic <= self.auto_gear_odom_timeout_sec else None)
            stamp = frame.scan.stamp_sec
            received = frame.scan.received_monotonic
            base_pose, base_z = frame.base_pose, frame.base_z
        def lookup_pose(stamp_sec):
            when = (rclpy.time.Time() if stamp_sec is None else
                    rclpy.time.Time(nanoseconds=int(round(stamp_sec * 1e9))))
            transform = self.tf_buffer.lookup_transform(self.map_frame,self.base_frame,when)
            t = transform.transform.translation
            stamp = transform.header.stamp
            return (t.x,t.y,quat_to_yaw(transform.transform.rotation),
                    float(stamp.sec) + float(stamp.nanosec)*1e-9)
        scene = make_time_aligned_scene(local,stamp,received,
            self.get_clock().now().nanoseconds * 1e-9,time.monotonic(),self._continuation_timeout,lookup_pose,
            world_points=world)
        if scene is None:
            self._trace_wait_state("continuation_scene_tf")
            return
        scene_extras = {}
        terminal_error = None
        if geometry is not None:
            combined, heights, scope, _, oldest, sources = self._shared_arm_obstacle_scene(
                scene["points"], stamp, snapshot, base_z, base_pose, bound_scene)
            scene["points"] = combined
            scene["scan_received_monotonic"] = min(
                scene["scan_received_monotonic"], oldest,
                self._processed_observation_start(frame, bound_scene, time.monotonic()))
            scene_extras = {"geometry": geometry, "point_heights": heights, "point_scope": scope,
                            "point_sources": sources}
            if any(lane.terminal_witness for lane in lanes):
                terminal_error = self._terminal_obstacle_error(frame, bound_scene, combined, heights, scope, sources)
        with self.state_lock:
            current = self._execution_store.active
            now = time.monotonic()
            scheduled = self._continuation_sources(current, now)
            scheduled_ids = [lane.source["request_id"] for lane in scheduled]
            priority = self._replacement_to_validate_first(current, now)
            for lane in sorted(lanes, key=lambda lane: lane.source["request_id"] != priority):
                parent = lane.source
                if parent["request_id"] not in scheduled_ids or scan <= lane.last_scan:
                    continue
                if scene["scan_received_monotonic"] <= parent["planner_result_monotonic"]:
                    lane.last_scan = scan
                    continue
                if worker.submit(context=self._continuation_context(parent), request_id=parent["request_id"],
                        scan_counter=scan, scan_received_monotonic=scene["scan_received_monotonic"],
                        pose_received_monotonic=scene["pose_received_monotonic"],
                        input_timeout=self._continuation_timeout, state=scene["state"], points=scene["points"],
                        retain_pending=scheduled_ids, priority=parent["request_id"] == priority,
                        measured_velocity=measured, terminal=lane.terminal_witness, **scene_extras,
                        **({"point_error": terminal_error} if lane.terminal_witness and terminal_error is not None else {})):
                    lane.last_scan = scan

    def _wake_continuation(self) -> None:
        ready = getattr(self, "_continuation_ready", None)
        if ready is not None and not self._shutdown_requested:
            ready.trigger()

    def _processed_scan_updated(self) -> None:
        history = getattr(self, "_processed_scene_history", None)
        if history is not None and self._uses_fused_origins:
            with self.state_lock:
                scan = self._processed_scan_identity
                if scan is not None and (not history or scan.counter > history[-1].scan.counter):
                    history.append(self._capture_processed_scene(scan))
        self._wake_continuation()
        self._planner_input_updated()

    def _planner_input_updated(self) -> None:
        """Wake one planner cycle; concurrent updates are deliberately coalesced."""
        scheduler = getattr(self, "_planner_scheduler", None)
        if scheduler is not None and not self._shutdown_requested:
            scheduler.notify()

    def _run_from_latest_input(self, started_monotonic: float) -> None:
        self._scheduler_callback_started_monotonic = float(started_monotonic)
        self.run()

    def _publish_worker_health(self) -> None:
        # Fault state is set inside the client before logging/quarantine. This
        # publisher never takes state_lock or waits for the scheduler thread.
        # Timer and immediate fault/shutdown sends can race. Serialize snapshot
        # allocation with publish so later sequences never overtake earlier ones.
        with self._health_publish_lock:
            message = String()
            message.data = json.dumps(self.client.health.snapshot(), sort_keys=True, allow_nan=False)
            try:
                self.worker_health_pub.publish(message)
            except Exception:
                # Guard heartbeat/source watchdogs cover DDS failure independently.
                pass

    def _handle_fatal_error(self, code: str, message: str) -> None:
        self.client.health.latch(code, self.client.worker_generation)
        self._bridge_failed = True
        self._publish_worker_health()
        try:
            self._publish_failsafe_stop()
        except Exception:
            pass
        try:
            self._status(code, message)
        except Exception:
            pass

    def _planner_scheduler_error(self, exc: BaseException) -> None:
        self._scheduler_fault = "%s: %s" % (type(exc).__name__, exc)
        self._handle_fatal_error("scheduler_exception", self._scheduler_fault)

    def _recover_worker_from_cached_inputs(self, code: str) -> bool:
        """Rebuild the spawn worker from the latest valid task. Bounded.

        Returns True when a fresh worker handshake succeeded, so the caller must
        *not* latch ``_bridge_failed``. Returns False when recovery is disabled,
        unavailable, or the per-task budget is exhausted — the caller then
        latches as before. No command is reused: the caller has already
        published a zero Twist and no envelope is emitted for this cycle.
        """
        if self.client.health.fault is not None:
            self._worker_recovery_last_code = code + ":fatal_latched"
            return False
        if not self._worker_recovery_enabled:
            self._worker_recovery_last_code = code + ":disabled"
            return False
        inputs = self._last_inputs
        if inputs is None:
            self._worker_recovery_last_code = code + ":no_latest_task"
            return False
        goal_version = inputs.get("goal_version")
        if goal_version != self._worker_recovery_goal_version:
            # A new task starts a new recovery budget.
            self._worker_recovery_goal_version = goal_version
            self._worker_recovery_used = 0
        if self._worker_recovery_used >= self._worker_recovery_budget:
            self._worker_recovery_last_code = code + ":budget_exhausted"
            return False
        self._worker_recovery_used += 1
        self._worker_recovery_last_code = code
        started = time.monotonic()
        try:
            self.client.recover_worker(
                inputs["path"],
                inputs["state"],
                inputs["points"],
                inputs["path_version"],
                navigation_loop_mode=inputs["navigation_loop_mode"],
                active_gear=inputs["active_gear"],
                wait_sec=self._worker_recovery_wait_sec,
            )
        except Exception as exc:
            self._worker_recovery_last_code = (
                code + ":recovery_failed:" + type(exc).__name__ + ":" + str(exc)
            )
            try:
                self.get_logger().error(
                    "N1.16 worker recovery failed: %s" % (self._worker_recovery_last_code,)
                )
            except Exception:
                pass
            try:
                self._publish_failsafe_stop()
            except Exception:
                pass
            return False
        elapsed = time.monotonic() - started
        try:
            self.get_logger().warn(
                "N1.16 worker recovered from %s in %.3fs (attempt %d/%d)"
                % (code, elapsed, self._worker_recovery_used, self._worker_recovery_budget)
            )
        except Exception:
            pass
        try:
            self._publish_failsafe_stop()
        except Exception:
            pass
        # Schedule a fresh solve from the latest scan; never replay a command.
        self._planner_input_updated()
        return True

    def _trace_wait_state(self, stage: str, **fields: Any) -> None:
        """Expose the first unsatisfied live input without flooding the log."""
        now = time.monotonic()
        previous_stage, previous_time = self._last_wait_trace
        if stage == previous_stage and now - previous_time < 2.0:
            return
        details = ", ".join(f"{key}={value}" for key, value in fields.items())
        self.get_logger().info(f"N1.16 waiting for {stage}: {details}")
        self._last_wait_trace = (stage, now)

    def _shadow_fault_parameter_callback(self, parameters) -> SetParametersResult:
        """Permit the one-shot TF fault only in the explicit shadow launch."""
        # These values construct publishers/subscriptions, watchdog timers or
        # cached protocol/recovery state at startup. Accepting parameter-service
        # writes would advertise a configuration the running objects do not use.
        # Validate the entire batch before the shadow fault hook has side effects.
        immutable = {
            "worker_recovery_enabled", "worker_recovery_budget", "worker_recovery_wait_sec",
            "continuation_enabled", "continuation_input_timeout_sec",
            "terminal_raw_front_topic", "terminal_raw_rear_topic",
            "require_execution_context", "worker_health_period_sec", "n115_timeout_sec",
            "use_sim_time", "control_frequency", "map_frame", "base_frame", "lidar_frame",
            "shadow_tf_fault_injection_allowed",
        }
        if any(parameter.name in immutable or parameter.name.endswith("_topic")
               for parameter in parameters):
            return SetParametersResult(
                successful=False,
                reason="Worker protocol, transport and timing configuration requires controlled restart",
            )
        force_tf_fault = self._shadow_force_robot_tf_failure
        for parameter in parameters:
            if parameter.name == "shadow_tf_fault_injection_allowed":
                return SetParametersResult(
                    successful=False,
                    reason="shadow_tf_fault_injection_allowed is launch-time immutable",
                )
            if parameter.name != "shadow_force_robot_tf_failure":
                continue
            if not self._shadow_tf_fault_injection_allowed:
                return SetParametersResult(
                    successful=False,
                    reason="TF fault injection is disabled outside neupan_shadow",
                )
            if not isinstance(parameter.value, bool):
                return SetParametersResult(
                    successful=False,
                    reason="shadow_force_robot_tf_failure must be boolean",
                )
            if force_tf_fault and not parameter.value:
                return SetParametersResult(
                    successful=False,
                    reason="TF fault is latched; restart the shadow launch to reset",
                )
            force_tf_fault = bool(parameter.value)
        self._shadow_force_robot_tf_failure = force_tf_fault
        return SetParametersResult(successful=True)

    def _freeze_planner_result_signal(self, _signum, _frame) -> None:
        """N2.3R1 LF1 hook: stop only source-envelope publication."""
        self._freeze_planner_result = True

    def _publish_context(self) -> None:
        with self.state_lock:
            context = make_context(self.nav2_path_version, self.goal_version)
        message = String()
        message.data = json.dumps(context, sort_keys=True, allow_nan=False)
        self.planner_context_pub.publish(message)

    # ------------------------------------------------------------------
    # Optional context ledger (additive; inert unless N116_CTX_LEDGER is set).
    #
    # nav2_path_version/goal_version are local counters that must match the
    # controller's path_version_/goal_version_ exactly. They start at (0, -1)
    # in N1.15, so every restart of this process silently moves the origin and
    # the controller then discards every envelope as
    # "discarded_envelope_context_mismatch" while this side never learns why.
    #
    # Legacy diagnostic compatibility only. This is not a lossless motion
    # restart protocol: production execution-context mode never restores it.
    # Only a new authority context can establish production versions/identity.
    #
    # Both helpers swallow every error: a broken ledger must never affect
    # planning or navigation, only emit a warning.
    # ------------------------------------------------------------------
    def _ctx_ledger_restore(self) -> None:
        path = self._ctx_ledger_path
        if not path:
            return
        current = (self.nav2_path_version, self.goal_version)
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            path_version = int(payload["path_version"])
            goal_version = int(payload["goal_version"])
        except FileNotFoundError:
            self.get_logger().warn(
                f"N1.16 context ledger absent at {path}; "
                f"counters stay at {current}"
            )
            return
        except Exception as exc:
            self.get_logger().warn(
                f"N1.16 context ledger unreadable at {path} ({exc}); "
                f"counters stay at {current}"
            )
            return
        self.nav2_path_version = path_version
        self.goal_version = goal_version
        self.get_logger().warn(
            f"N1.16 context ledger restored {current} -> "
            f"({path_version}, {goal_version}) from {path}"
        )

    def _ctx_ledger_persist(self) -> None:
        path = self._ctx_ledger_path
        if not path:
            return
        try:
            payload = {
                "path_version": int(self.nav2_path_version),
                "goal_version": int(self.goal_version),
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "pid": os.getpid(),
            }
            tmp = f"{path}.tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True)
            os.replace(tmp, path)
        except Exception as exc:
            self.get_logger().warn(f"N1.16 context ledger persist failed: {exc}")

    def execution_context_callback(self, message) -> None:
        if not self._require_execution_context or self.client.health.fault is not None:
            return
        try:
            payload = json.loads(message.data)
            with self.state_lock:
                previous_store = self._execution_store
                # Context tuples are immutable; copying only the retirement
                # set avoids deep-copying a complete route on each heartbeat.
                candidate = copy.copy(previous_store)
                candidate.retired = previous_store.retired.copy()
                changed = candidate.accept(payload, time.monotonic())
                if not changed:
                    self._execution_store = candidate
                    if (candidate.sequence > previous_store.sequence and candidate.active is not None
                            and payload.get("state") == "ACTIVE"):
                        self._route_preview = self._read_route_preview(payload)
                    return
                context = candidate.active
            matrix = None
            if context is not None:
                if context.frame != self.map_frame:
                    raise ContextError("unexpected_execution_frame")
                path = Path()
                path.header.frame_id = context.frame
                for x, y, yaw in context.coordinates:
                    pose = PoseStamped()
                    pose.pose.position.x = x
                    pose.pose.position.y = y
                    pose.pose.orientation = yaw_to_quat(yaw)
                    path.poses.append(pose)
                matrix = self._prepare_path(path)
            with self.state_lock:
                if self._execution_store is not previous_store:
                    return  # a concurrently delivered newer context wins
                if self.client.health.fault is not None:
                    return
                self._execution_store = candidate
                self._route_preview = self._read_route_preview(payload) if context is not None else None
                if (getattr(self, "_continuation_worker", None) is not None and
                        (context is None or previous_store.active is None or
                         context.attempt != previous_store.active.attempt)):
                    self._continuation_plans.clear()
                    self._continuation_guard_status = None
                    self._continuation_worker.clear()
                self._solve_budget.bind(context.identity if context is not None else None)
                self.path_version += 1  # internal geometry epoch, not authority version
                if context is None:
                    self.path_matrix = None
                    self.goal = None
                    self.client.health.bind_execution(None, self.client.worker_generation,
                                                      self.nav2_path_version, self.goal_version)
                else:
                    if not self.independent_reference_direction:
                        matrix[3, :] = self.active_gear
                    self._raw_path_matrix = matrix[:3, :].copy()
                    self.path_matrix = matrix
                    self.nav2_path_version = context.path
                    self.goal_version = context.goal
                    self.goal = (matrix[:3, -1:].copy() if context.requested_goal is None else
                                 np.asarray(context.requested_goal, dtype=float).reshape(3, 1))
                    self.client.health.bind_execution(context.attempt, self.client.worker_generation,
                                                      context.path, context.goal)
            self._publish_worker_health()
            self._publish_context()
            if context is not None:
                self._planner_input_updated()
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            if getattr(exc, "fatal", False) or self._execution_store.active is not None:
                self._handle_fatal_error("execution_protocol_fault", str(exc))
            else:
                self._status("invalid_execution_context", str(exc))

    def _read_route_preview(self, payload):
        preview = payload.get("route_preview")
        if not isinstance(preview, dict) or type(preview.get("id")) is not int:
            return None
        if self._route_preview is not None and self._route_preview[0] == preview["id"]:
            return self._route_preview
        try:
            matrix = np.asarray(preview["path"], dtype=np.float64).T
        except (KeyError, ValueError, TypeError):
            return None
        if matrix.ndim != 2 or matrix.shape[0] != 3 or matrix.shape[1] < 2:
            return None
        if not np.isfinite(matrix).all() or tuple(matrix[:, -1]) != tuple(payload["goal"]):
            return None
        return preview["id"], matrix

    def _publish_route_preview(self, context, preview_id, received, validated):
        with self.state_lock:
            active = self._execution_store.active
            if (self._shutdown_requested or self._freeze_planner_result or
                    self.client.health.fault is not None or active != context or
                    self._route_preview is None or self._route_preview[0] != preview_id or
                    time.monotonic() - received >= self._continuation_timeout):
                return
            proof = dict(active.fields(), preview_id=preview_id,
                         scan_received_monotonic=received, validated_monotonic=validated)
            self._route_preview_pub.publish(String(data=json.dumps(proof, allow_nan=False)))

    def path_callback(self, message) -> None:
        if getattr(self, "_require_execution_context", True):
            return
        super().path_callback(message)
        self._publish_context()
        self._ctx_ledger_persist()

    def goal_callback(self, message) -> None:
        if getattr(self, "_require_execution_context", True):
            return
        super().goal_callback(message)
        self._publish_context()
        self._ctx_ledger_persist()

    def _status(self, code: str, message: str, **fields: Any) -> None:
        payload = {"schema": N116_SCHEMA, "status": "fail-safe", "code": code,
                   "message": str(message), "monotonic": time.monotonic(), **fields}
        msg = String()
        msg.data = json.dumps(payload, sort_keys=True)
        self.status_pub.publish(msg)
        self.get_logger().error(f"N1.16 bridge {code}: {message}")

    def _report_diagnostic_failure(self, exc: Exception, cycle_id: int, record: dict) -> None:
        # Preserve failure evidence even if the normal semantic publication died.
        import traceback
        self._diagnostic_failure_count = getattr(self, "_diagnostic_failure_count", 0) + 1
        payload = dict(schema=N116_SCHEMA, status="diagnostics_degraded",
                       code="diagnostic_publication_failed", cycle_id=int(cycle_id),
                       failure_count=self._diagnostic_failure_count,
                       message=f"{type(exc).__name__}: {exc}", monotonic=time.monotonic())
        record["diagnostic_error"] = dict(payload)
        # A malformed semantic payload must not poison later durable export.
        record.pop("cycle_evidence", None)
        now = time.monotonic()
        if now - getattr(self, "_last_diagnostic_error_report", -1e9) < 5.0:
            return
        self._last_diagnostic_error_report = now
        text = json.dumps(payload, sort_keys=True, allow_nan=False)
        try:
            with (self.client.output_dir / "diagnostic_events.jsonl").open("a") as stream:
                stream.write(text + "\n")
        except OSError:
            pass
        self.get_logger().warning(text + "\n" + traceback.format_exc())
        message = String(); message.data = text
        self.status_pub.publish(message)

    def _publish_failsafe_stop(self) -> None:
        # A zero command is the only command emitted after a bridge failure;
        # no planner output or stale plan is published.
        self.cmd_pub.publish(Twist())

    def _publish_forward_only_status(self, decision, path_version: int,
                                     goal_version: int, cycle_id: int) -> None:
        message = String()
        message.data = json.dumps({
            "schema": "r1_neupan_forward_only_status_v1",
            "state": decision.state,
            "reason": decision.reason,
            "blocked": bool(decision.blocked),
            "path_version": int(path_version),
            "goal_version": int(goal_version),
            "cycle_id": int(cycle_id),
            "raw_command": {
                "linear_x": float(decision.raw_linear_x),
                "angular_z": float(decision.raw_angular_z),
            },
            "actuator_command": {
                "linear_x": float(decision.linear_x),
                "angular_z": float(decision.angular_z),
            },
            "path_yaw_error_rad": float(decision.yaw_error_rad),
            "observed_front_clearance_m": decision.observed_front_clearance_m,
            "required_front_clearance_m": float(decision.required_front_clearance_m),
            "monotonic": time.monotonic(),
        }, allow_nan=False, sort_keys=True)
        self.forward_only_status_pub.publish(message)

    def _next_processed_scan(self):
        """Return the newest coherent scan even while a later receive is in flight."""
        scan = self._processed_scan_identity
        if scan is None or (self.latest_scan_only and scan.counter <= self.last_processed_scan):
            return None
        return scan

    def _fresh_for_publish(self, record: dict[str, Any], expected_scan: int,
                           expected_path: int, expected_goal: int,
                           expected_execution=None) -> tuple[bool, str]:
        with self.state_lock:
            current_path = int(self.path_version)
            current_goal = int(self.goal_version)
            if expected_execution is not None and self._execution_store.active != expected_execution:
                return False, "execution_context_changed"
        checks = (
            (int(record.get("scan_counter", -1)) >= int(expected_scan), "scan_counter_lt_expected"),
            (current_path == int(expected_path), "path_version_changed"),
            (current_goal == int(expected_goal), "goal_version_changed"),
        )
        for passed, reason in checks:
            if not passed:
                return False, reason
        return True, "fresh"

    def run(self) -> None:
        if self._shutdown_requested or self._bridge_failed or self.client.health.fault is not None:
            return
        transition = self._consume_gear_transition()
        if transition is not None:
            self.cmd_pub.publish(Twist())
            message = String()
            message.data = json.dumps({
                "schema": "r1_n2_pre_semantics_v1",
                "semantic_event": "gear_transition",
                "navigation_mode": self.navigation_mode,
                "loop": self.navigation_loop,
                "active_gear": int(self.active_gear),
                "requested_gear": int(self.requested_gear),
                "gear_transition": transition,
                "action": [[0.0], [0.0]],
                "info": {"arrive": False, "stop": False},
            }, allow_nan=False, sort_keys=True)
            self.semantic_pub.publish(message)
            # The active gear changed after this enforced zero. Schedule a
            # fresh solve from the same latest scan, not a replayed command.
            self._planner_input_updated()
            return
        with self._active_lock:
            if self._active_request:
                return
            self._active_request = True
        try:
            cycle_start = time.monotonic()
            if self._shadow_force_robot_tf_failure:
                self._handle_fatal_error(
                    "shadow_tf_fault_injected",
                    "shadow-only robot TF lookup failure injected; restart required",
                )
                return
            if not self._robot_transform():
                self._trace_wait_state("map_to_base_tf")
                return
            with self.state_lock:
                execution_context = self._execution_store.active if self._require_execution_context else None
                if self._require_execution_context and execution_context is None:
                    return
                if self._solve_budget.expired():
                    self.client.health.planning_failure(self.client.request_id, True)
                    self._publish_worker_health()
                    self._publish_failsafe_stop()
                    return
                if self.path_matrix is None:
                    self._trace_wait_state("global_path", path_version=self.path_version)
                    return
                geometry_snapshot = self._arm_geometry_snapshot
                geometry_previous = self._arm_geometry_previous
                if getattr(self, "_dynamic_neupan_geometry_enabled", False):
                    geometry_age = (None if geometry_snapshot is None else
                        geometry_snapshot.age(self.get_clock().now().nanoseconds))
                    if (geometry_age is None or
                            geometry_age > self.dynamic_mesh_components_timeout_sec):
                        self._trace_wait_state("timestamped_arm_geometry")
                        return
                if self.robot_state is None:
                    self._trace_wait_state("robot_state")
                    return
                if self.dynamic_footprint_enabled and not self.dynamic_footprint_ready:
                    self._trace_wait_state("dynamic_footprint")
                    self._publish_failsafe_stop()
                    return
                scan_identity = self._next_processed_scan()
                if scan_identity is None:
                    processed = self._processed_scan_identity
                    stage = "processed_scan" if processed is None or self.scan_counter > processed.counter else "new_scan"
                    self._trace_wait_state(stage, scan_counter=self.scan_counter,
                                           last_processed_scan=self.last_processed_scan)
                    return
                frame, bound_scene = self._select_processed_scene(
                    scan_identity, self.last_processed_scan if self.latest_scan_only else -1, time.monotonic())
                scan_identity = frame.scan
                # World points, beam indices and diagnostics share this identity.
                scan_counter = scan_identity.counter
                if frame.world is None:
                    self._trace_wait_state("scan_transform", scan_counter=scan_counter)
                    self._publish_failsafe_stop()
                    return
                state = self.robot_state.copy()
                points = frame.world
                path = self.path_matrix.copy()
                route_preview = self._route_preview if execution_context is not None else None
                path_version = int(self.path_version)
                nav2_path_version = int(self.nav2_path_version)
                goal = None if self.goal is None else self.goal.copy()
                goal_version = int(self.goal_version)
                scan_stamp = scan_identity.stamp_sec
                scan_callback_receive = scan_identity.received_monotonic
                scan_receive = scan_callback_receive
                scan_update = frame.updated
                scan_metrics = dict(frame.metrics)
                scan_filter = dict(frame.filters)
                odom_received = self.observed_odom_received_monotonic
                measured_velocity = (
                    np.asarray([[self.observed_linear_x], [self.observed_angular_z]], dtype=np.float64)
                    if 0.0 <= time.monotonic() - odom_received <= self.auto_gear_odom_timeout_sec else None
                )
                tf_stamp = float(getattr(self, "tf_stamp_sec", -1.0))
                guard_status = self._continuation_guard_status
                base_pose, base_z = frame.base_pose, frame.base_z
                active_gear = int(self.active_gear)
                requested_gear = int(self.requested_gear)
                gear_transition_pending = self.pending_gear is not None
                if bound_scene is _FUSED_SCENE_PENDING:
                    self._trace_wait_state("fused_scan_sources", scan_counter=scan_counter)
                    return
                previous_scan = int(self.last_processed_scan)
                self.last_processed_scan = scan_counter
                scan_metrics["newer_received_scans"] = float(self.scan_counter - scan_counter)
            scene_started = time.perf_counter()
            point_heights = point_scope = None
            point_sources = (("fused_scan", int(round(scan_stamp * 1e9)), points.shape[1]),)
            dynamic_scene_complete = False
            if getattr(self, "_dynamic_neupan_geometry_enabled", False):
                (points, point_heights, point_scope, dynamic_scene_complete,
                 oldest_sensor, point_sources) = self._shared_arm_obstacle_scene(
                    points, scan_stamp, geometry_snapshot, base_z, base_pose, bound_scene)
                scan_receive = min(scan_receive, oldest_sensor,
                                   self._processed_observation_start(frame, bound_scene, time.monotonic()))
                fused_count = point_sources[0][2]
                scan_filter["fused_height_points"] = int(np.isfinite(point_heights[:fused_count]).sum())
                scan_filter["fused_height_total"] = int(fused_count)
                scan_filter["fused_unknown_height_unrestricted"] = int(np.count_nonzero(
                    ~np.isfinite(point_heights[:fused_count]) & (point_scope[:fused_count] == 0)))
            if self._continuation_worker is not None and time.monotonic() - scan_receive >= self._continuation_timeout:
                self._trace_wait_state("planner_observation_expired", scan_counter=scan_counter)
                self._wake_continuation()
                return
            # Predict the pose at command availability from stamped TF and
            # measured twist; the world obstacle observation is unchanged.
            ros_now = self.get_clock().now().nanoseconds * 1e-9
            tf_age = ros_now - tf_stamp
            estimated_solve = self._solve_latency.estimate()
            measured_state = state
            state, prediction_sec = predict_pose(
                state, measured_velocity, tf_age, estimated_solve,
                self._continuation_timeout)
            terminal_handoff = None
            if (prediction_sec > 0. and estimated_solve > 0. and execution_context is not None
                    and guard_status is not None and guard_status.get("authorization_state") == "ARMED"
                    and guard_status.get("physical_safety_state") == "PASS"
                    and guard_status.get("worker_boot_id") == self.client.health.boot_id
                    and guard_status.get("worker_generation") == self.client.worker_generation
                    and all(guard_status.get(key) == value for key, value in execution_context.fields().items())):
                status_age = time.monotonic() - guard_status["monotonic"]
                command_age = guard_status.get("command_age_sec")
                applied = (guard_status.get("output_linear_x"), guard_status.get("output_angular_z"))
                if (isinstance(command_age, (int, float)) and 0. <= command_age
                        and 0. <= status_age <= self.auto_gear_odom_timeout_sec
                        and status_age + command_age + estimated_solve <= self._continuation_timeout
                        and all(isinstance(value, (int, float)) and math.isfinite(value) for value in applied)):
                    hold = max(0., prediction_sec - tf_age)
                    terminal_handoff = (*map(float, applied), tf_age, hold)
            # Cache the exact task a rebuilt worker must resume. These arrays
            # are rebuilt every cycle and never mutated in place, so keeping
            # references is safe and costs nothing per cycle.
            self._last_inputs = {
                "path": path,
                "state": state,
                "points": points,
                "path_version": path_version,
                "goal_version": goal_version,
                "navigation_loop_mode": self.navigation_mode,
                "active_gear": active_gear,
                "at_monotonic": time.monotonic(),
            }
            obsolete = 0 if previous_scan == 0 else max(0, scan_counter - previous_scan - 1)
            self.obsolete_dropped += obsolete
            self.unique_processed += 1
            self.cycle_id += 1
            cycle_id = int(self.cycle_id)
            self._trace_wait_state(
                "worker_result",
                cycle_id=cycle_id,
                scan_counter=scan_counter,
                path_version=path_version,
                goal_version=goal_version,
            )
            if not self._require_execution_context:
                self.client.health.update_context(self.client.worker_generation, nav2_path_version, goal_version)
            terminal_observed = None
            terminal_rays = None
            terminal_extents = None
            terminal_point_error = None
            component_rays = None
            terminal_fused_count = 0
            if self.get_parameter("terminal_approach_enabled").value and goal is not None:
                terminal_observed = False
                if self._dynamic_neupan_geometry_enabled and measured_velocity is not None:
                    _, terminal_rays = self._terminal_beams(bound_scene, point_heights, point_scope, point_sources)
                    terminal_extents = (
                        max(self.planner_base_extents["base_left_m"], self.planner_base_extents["base_right_m"]),
                        max(self.planner_base_extents["base_front_m"], self.planner_base_extents["base_rear_m"]),
                    )
                    terminal_observed = bool(terminal_rays.size)
                    if np.linalg.norm(goal[:2] - measured_state[:2]) <= self._terminal_handover_distance:
                        terminal_point_error = self._terminal_obstacle_error(
                            frame, bound_scene, points, point_heights, point_scope, point_sources)
                    # The geometric observation predicates still check the
                    # actual corridor and pivot. A source may arrive alone
                    # without providing visibility on the opposite side.
                    if bound_scene is not None and (not terminal_observed or tuple(
                            source[1] for source in point_sources[1:]) != bound_scene[0][0]):
                        component_rays = self._terminal_visibility_rays(bound_scene[0][0], base_z, base_pose)
                        # Both source-stamped sets of planar returns are still
                        # in this fused scan even though some 3-D tags are missing.
                        encoded = bound_scene[0][1]
                        if all(np.any((encoded >= 2) & ((encoded & 1) == source)) for source in (0, 1)):
                            terminal_fused_count = point_sources[0][2]
            scene_finished = time.perf_counter()
            try:
                self.client.startup(
                    path, state, points, path_version,
                    navigation_loop_mode=self.navigation_mode,
                    active_gear=active_gear,
                )
                input_finished = time.monotonic()
                geometry_args = ({"dynamic_geometry": {
                    "snapshot": geometry_snapshot.to_dict(),
                    "previous_snapshot": None if geometry_previous is None else geometry_previous.to_dict(),
                    "source_age_sec": geometry_snapshot.age(self.get_clock().now().nanoseconds),
                    "chassis_height": self._chassis_height,
                    "created_monotonic": time.monotonic(),
                    "received_monotonic": geometry_snapshot.received_monotonic},
                    "point_heights": point_heights, "point_scope": point_scope}
                    if self._dynamic_neupan_geometry_enabled else {})
                if (route_preview is not None and measured_velocity is not None and
                        self._route_preview_worker is not None and not self._freeze_planner_result):
                    now = time.monotonic()
                    previous_id, submitted = self._route_preview_last
                    preview_id, candidate_path = route_preview
                    # At most two trials per second for a given proposal. A
                    # new proposal can use the next available fresh scan.
                    if preview_id != previous_id or now - submitted >= .5:
                        self._route_preview_last = (preview_id, now)
                        self._route_preview_worker.submit(
                            execution_context, preview_id, scan_receive, self._continuation_timeout,
                            (candidate_path, measured_state, points, measured_velocity,
                             point_heights, point_scope, geometry_args.get("dynamic_geometry")))
                outputs, record = self.client.solve(
                    state, points, path, path_version, scan_counter, scan_stamp,
                    goal=goal, goal_version=goal_version, cycle_id=cycle_id,
                    navigation_loop_mode=self.navigation_mode,
                    active_gear=active_gear,
                    scan_callback_receive_monotonic=scan_callback_receive,
                    scan_update_monotonic=scan_update,
                    measured_velocity=measured_velocity,
                    execution_key=execution_context.identity if execution_context is not None else None,
                    point_sources=point_sources,
                    terminal_observed=terminal_observed,
                    terminal_state=measured_state,
                    terminal_rays=terminal_rays, terminal_extents=terminal_extents,
                    completion_tolerances=(None if execution_context is None else
                                           execution_context.completion_tolerances),
                    component_rays=component_rays, terminal_point_error=terminal_point_error,
                    terminal_fused_count=terminal_fused_count,
                    terminal_stop_latency=estimated_solve,
                    terminal_handoff=terminal_handoff,
                    terminal_observed_at=odom_received if measured_velocity is not None else None,
                    search_deadline=(scan_receive + self._continuation_timeout - .05
                                     if self._continuation_worker is not None else None),
                    **geometry_args,
                )
            except RecoverableSolveError as exc:
                with self.state_lock:
                    # An old solve cannot put a replacement execution into retry.
                    if self._require_execution_context and (self._execution_store.active is None or
                            self._execution_store.active.identity != execution_context.identity):
                        # A result from an obsolete attempt has no authority to
                        # inject a command into its replacement. Grant/revoke
                        # remains responsible for cancellation and freshness.
                        return
                    exhausted = self._solve_budget.failure()
                    self.client.health.planning_failure(exc.request_id, exhausted)
                # A retry is not a new zero-velocity plan. The authorization
                # layer retains a previously committed, still-fresh source and
                # stops it when that source expires; never refresh its stamps.
                if exhausted:
                    self._publish_failsafe_stop()
                self._publish_worker_health()
                self._status("solver_recovery_exhausted" if exhausted else "solver_retry",
                             str(exc), request_id=exc.request_id,
                             failures_used=self._solve_budget.used,
                             retry_limit=self._solve_budget.limit,
                             recovery_seconds_limit=self._solve_budget.seconds)
                return
            except BridgeProtocolError as exc:
                self._handle_fatal_error(exc.code, str(exc))
                return
            except Exception as exc:
                self._handle_fatal_error("bridge_exception", str(exc))
                return

            self._solve_latency.observe(time.monotonic() - input_finished)
            record.setdefault("timings", {})["pose_prediction_sec"] = float(prediction_sec)
            record["timings"]["solve_latency_estimate_sec"] = float(estimated_solve)
            record["timings"]["tf_age_sec"] = float(tf_age)
            record["timings"]["main_prepare_scene_ms"] = 1000. * (scene_finished - scene_started)
            record["timings"]["dynamic_scene_complete"] = float(dynamic_scene_complete)
            if getattr(self,"_dynamic_neupan_geometry_enabled",False):
                record["timings"]["arm_geometry_stamp_sec"] = geometry_snapshot.stamp_ns * 1e-9
                record["timings"]["arm_geometry_age_sec"] = max(
                    0.0,(self.get_clock().now().nanoseconds - geometry_snapshot.stamp_ns) * 1e-9)
            fresh, reason = self._fresh_for_publish(record, scan_counter, path_version, goal_version, execution_context)
            main_validation_complete_monotonic = time.monotonic()
            if (fresh and self._continuation_worker is not None and
                    main_validation_complete_monotonic - scan_receive >= self._continuation_timeout):
                fresh, reason = False, "planner_observation_expired_at_publish"
                self._wake_continuation()
            if not fresh:
                self.client.mark_stale_response(reason, record)
                self._status("stale_response", reason, request_id=record["request_id"],
                             cycle_id=cycle_id, scan_counter=scan_counter)
                # Do not publish either the old result or a zero from an old
                # context. The active grant owns command handover and revoke.
                return

            self._solve_budget.success()
            if record.get("info", {}).get("stop_reason") == "terminal_goal_blocked":
                self._status("terminal_goal_blocked", "NeuPAN found no verified terminal trajectory",
                             cycle_id=cycle_id, goal_version=goal_version)
            if record.get("info", {}).get("candidate_search_deferred") and self._continuation_worker is not None:
                self._trace_wait_state("candidate_search_budget", scan_counter=scan_counter)
                self._wake_continuation()
                return  # A bounded search is inconclusive. Only a fresh proof can continue the old horizon.
            if record.get("info", {}).get("terminal_preview_deferred"):
                self._trace_wait_state("terminal_preview", scan_counter=scan_counter,
                                       reason=record["info"].get("stop_reason"),
                                       arm_observation=record["info"].get("arm_observation"))
                self._wake_continuation()
                return
            # Classify the trajectory before any geometry runs. On a normal
            # arrive the core packs an empty opt_state; the >=3-state collision
            # helpers raise on that, and the exception used to escape run() and
            # kill the node through the scheduler error path.
            opt_state = outputs["opt_state"]
            plan_usable = bool(
                isinstance(opt_state, np.ndarray)
                and opt_state.ndim == 2
                and opt_state.shape[0] >= 3
                and opt_state.shape[1] >= 1
                and bool(np.isfinite(opt_state).all())
            )
            info = record.get("info", {})
            arrived = bool(info.get("arrive"))
            recovery_reason = info.get("stop_reason") if info.get("stop") else None
            if recovery_reason not in ("goal_region_blocked", "passed_turn_rejoin_unverified",
                                       "route_blocked_no_progress"):
                recovery_reason = None
            if not plan_usable and not arrived and recovery_reason is None:
                # Empty/invalid plan without an arrival is a solve-side fault,
                # not a stop: hold the fail-safe output and stay alive so the
                # next valid scan can produce a plan.
                self._status(
                    "invalid_trajectory",
                    "core returned an unusable opt_state: ndim=%s shape=%s"
                    % (getattr(opt_state, "ndim", None),
                       getattr(opt_state, "shape", None)),
                    request_id=record["request_id"],
                    cycle_id=cycle_id,
                    scan_counter=scan_counter,
                )
                self._publish_failsafe_stop()
                return

            timing = dict(record["timings"])
            timing["main_input_extraction_ms"] = (input_finished - cycle_start) * 1000.0
            timing["scheduler_wakeup_to_cycle_start_ms"] = max(
                0.0,
                (cycle_start - self._scheduler_callback_started_monotonic) * 1000.0,
            )
            # The worker PID is carried by the response envelope. Copy it
            # into the published timing record for resource attribution.
            timing["worker_pid"] = float(record.get("worker_pid", -1))
            timing["dropped_obsolete_scans"] = float(obsolete)
            timing["duplicate_scan"] = 0.0
            timing["queue_depth"] = 1.0
            timing["worker_generation"] = float(record["worker_generation"])
            timing["worker_failure"] = 0.0
            timing["finite"] = 1.0
            timing["nan_inf"] = 0.0
            timing["stale_response"] = 0.0
            timing["obstacle_points_count"] = float(points.shape[1])
            timing.update(scan_metrics)
            publish_started = time.perf_counter()
            stamp = self.get_clock().now().to_msg()
            action = outputs["action"]
            command = Twist()
            max_path_deviation_m = calculate_max_path_deviation_m(outputs["opt_state"], path)
            near_term_deviation_m = calculate_near_term_path_deviation_m(
                outputs["opt_state"], path, self.path_deviation_near_term_states)
            raw_linear_x = 0.0
            raw_angular_z = 0.0
            decision = None
            stabilization = None
            gear_gate_decision = None
            stop_requested = bool(record.get("info", {}).get("stop"))
            arrived = bool(record.get("info", {}).get("arrive"))
            if not arrived and not stop_requested:
                candidate = action
                if candidate.size >= 2:
                    raw_linear_x = float(candidate.reshape(-1)[0])
                    raw_angular_z = float(candidate.reshape(-1)[1])
                    if self.forward_only_enabled:
                        decision = self.forward_only.decide(
                            raw_linear_x=raw_linear_x,
                            raw_angular_z=raw_angular_z,
                            stop_requested=stop_requested,
                            arrived=arrived,
                            state=state,
                            path=path,
                            path_version=path_version,
                            goal_version=goal_version,
                        )
                        self._publish_forward_only_status(
                            decision, path_version, goal_version, cycle_id
                        )
                        command.linear.x = decision.linear_x
                        command.angular.z = decision.angular_z
                    else:
                        # Reverse is allowed only in the explicit HW1 profile.
                        if self.auto_gear_transition_enabled:
                            with self.state_lock:
                                observed_linear_x = float(self.observed_linear_x)
                                observed_odom_receive = float(
                                    self.observed_odom_received_monotonic)
                            now = time.monotonic()
                            odom_fresh = (
                                observed_odom_receive >= 0.0 and
                                now - observed_odom_receive <=
                                self.auto_gear_odom_timeout_sec
                            )
                            gear_gate_decision = self.gear_transition_gate.decide(
                                linear_x=raw_linear_x,
                                angular_z=raw_angular_z,
                                active_gear=active_gear,
                                observed_linear_x=observed_linear_x,
                                odom_fresh=odom_fresh,
                                now=now,
                            )
                            if gear_gate_decision.request_gear is not None:
                                with self.state_lock:
                                    if (self.active_gear == active_gear and
                                            self.pending_gear is None):
                                        self.pending_gear = (
                                            gear_gate_decision.request_gear)
                                        self.requested_gear = (
                                            gear_gate_decision.request_gear)
                                    else:
                                        self.gear_transition_gate.reset()
                            if gear_gate_decision.state != "DRIVE":
                                # Never feed an opposite-direction action to
                                # the closed-loop velocity smoother.
                                self.command_stabilizer.reset()
                            elif self.command_stabilizer_enabled:
                                stabilization = self.command_stabilizer.stabilize(
                                    gear_gate_decision.linear_x,
                                    gear_gate_decision.angular_z
                                )
                                command.linear.x = stabilization.linear_x
                                command.angular.z = stabilization.angular_z
                            else:
                                command.linear.x = gear_gate_decision.linear_x
                                command.angular.z = gear_gate_decision.angular_z
                        elif self.command_stabilizer_enabled:
                            stabilization = self.command_stabilizer.stabilize(
                                raw_linear_x, raw_angular_z
                            )
                            command.linear.x = stabilization.linear_x
                            command.angular.z = stabilization.angular_z
                        else:
                            command.linear.x = raw_linear_x
                            command.angular.z = raw_angular_z
            if arrived or stop_requested:
                self.command_stabilizer.reset()
                self.gear_transition_gate.reset()
            if self.client.health.fault is not None or self._shutdown_requested:
                self._publish_failsafe_stop()
                return
            planner_result_monotonic = time.monotonic()
            planner_result = make_planner_envelope(
                linear_x=command.linear.x,
                angular_z=command.angular.z,
                worker_generation=int(record["worker_generation"]),
                request_id=int(record["request_id"]),
                cycle_id=cycle_id,
                scan_counter=scan_counter,
                planner_result_monotonic=planner_result_monotonic,
                path_version=nav2_path_version,
                goal_version=goal_version,
            )
            if execution_context is not None:
                planner_result = make_source(
                    execution_context, worker_boot=self.client.health.boot_id,
                    generation=record["worker_generation"], request=record["request_id"],
                    cycle=cycle_id, scan=scan_counter, scan_received=scan_receive,
                    dispatched=timing["request_dispatched_monotonic"],
                    solved=timing["worker_solve_end_monotonic"],
                    published=planner_result_monotonic, linear=command.linear.x,
                    angular=command.angular.z)
                if record.get("info", {}).get("terminal_approach"):
                    planner_result["terminal_approach"] = True
                if recovery_reason is not None:
                    planner_result["local_recovery_reason"] = recovery_reason
                    if info.get("goal_region_witness") is not None:
                        planner_result["goal_region_witness"] = info["goal_region_witness"]
            # Preserve the actual optimized horizon with its original source
            # identity. A downstream revalidator can prove a later control
            # belongs to this immutable plan without forging a new solve time.
            horizon = outputs.get("optimized_velocity")
            step = record.get("semantic", {}).get("planner_step_time_sec", 0.0)
            if (execution_context is not None and not arrived and not stop_requested and
                    isinstance(horizon, np.ndarray) and horizon.ndim == 2 and
                    horizon.shape[0] == 2 and 0 < horizon.shape[1] <= 1000 and
                    np.isfinite(horizon).all() and isinstance(step, (float, int)) and
                    np.isfinite(step) and step > 0.0 and
                    np.allclose(horizon[:, 0], [command.linear.x, command.angular.z], rtol=0.0, atol=1e-7)):
                planner_result["trajectory"] = {"step_sec": float(step),
                    "controls": horizon.T.tolist()}
            planner_result_message = String()
            planner_result_message.data = json.dumps(
                planner_result, sort_keys=True, allow_nan=False
            )
            # N2.3R1 LF1 test hook: freeze only the planner-result source
            # stream.  The bridge, timing heartbeat, and relay input remain
            # alive so the safety gate must distinguish source staleness from
            # relay loss.  The default path is unchanged.
            with self.state_lock:
                if (self.client.health.fault is not None or self._shutdown_requested or
                        self.path_version != path_version or self.goal_version != goal_version or
                        (execution_context is not None and self._execution_store.active != execution_context)):
                    return  # old computation cannot publish after a context/terminal update
                cmd_publish_monotonic = time.monotonic()
                self.cmd_pub.publish(command)
                output_publish = time.monotonic()
                if not self._freeze_planner_result:
                    self.planner_result_pub.publish(planner_result_message)
                    planner_result_publish_monotonic = time.monotonic()
                    if self._continuation_worker is not None:
                        if "trajectory" in planner_result:
                            reference = (opt_state[:3] if plan_usable and opt_state.shape[1] == horizon.shape[1] + 1
                                         else None)
                            tracking = info.get("route_tracking") or {}
                            terminal_witness = tracking.get("decision") in ("goal_recovery", "goal_recovery_prefix")
                            self._remember_continuation(planner_result, execution_context, reference_states=reference,
                                                        terminal_witness=terminal_witness)
                        elif arrived or (stop_requested and record.get("info", {}).get("stop_reason")
                                         == "route_blocked_no_progress"):
                            # A completed stop decision supersedes earlier
                            # motion. Deferred searches return before here.
                            self._continuation_plans.clear()
                            self._continuation_worker.clear()
                else:
                    planner_result_publish_monotonic = -1.0
            record["planner_result"] = planner_result
            def publish_cycle_diagnostics():
                timing["main_validation_complete_monotonic"] = main_validation_complete_monotonic
                timing["planner_result_publish_monotonic"] = planner_result_publish_monotonic
                timing["main_publish_ms"] = (time.perf_counter() - publish_started) * 1000.0
                timing["main_full_cycle_ms"] = (output_publish - cycle_start) * 1000.0
                timing_record = {
                    "schema": N116_SCHEMA, "cycle_id": float(cycle_id),
                    "scan_counter": float(scan_counter), "scan_stamp_sec": scan_stamp,
                    "scan_receive_monotonic": scan_receive,
                    "path_version": float(nav2_path_version),
                    "goal_version": float(goal_version), "tf_stamp_sec": tf_stamp,
                    "cycle_start_monotonic": float(cycle_start),
                    "worker_core_start_monotonic": float(timing.get("worker_core_start_monotonic", cycle_start)),
                    "worker_core_end_monotonic": float(timing.get("worker_core_end_monotonic", output_publish)),
                    "output_publish_monotonic": float(output_publish),
                    "planner_result_monotonic": float(planner_result_monotonic),
                    "main_validation_complete_monotonic": float(main_validation_complete_monotonic),
                    "planner_result_publish_monotonic": float(planner_result_publish_monotonic),
                }
                for field in N116_TIMING_FIELDS:
                    if field not in timing_record:
                        timing_record[field] = float(
                            timing.get(field, -1.0 if field.endswith("_monotonic") else 0.0)
                        )
                timing_message = Float64MultiArray()
                timing_message.data = [float(timing_record[field]) for field in N116_TIMING_FIELDS]
                self.timing_pub.publish(timing_message)
                record["timing_record"] = timing_record
                semantic = dict(record.get("semantic", {}))
                dune_min_value = semantic.get("dune_min_distance_m")
                if stop_requested and isinstance(dune_min_value, (int, float)) and dune_min_value < 0.0:
                    self.infeasible_cycles += 1
                else:
                    self.infeasible_cycles = 0
                if isinstance(semantic.get("initial_path"), np.ndarray):
                    semantic["initial_path"] = semantic["initial_path"].tolist()
                semantic.update({
                    "schema": "r1_n2_pre_semantics_v1",
                    "cycle_id": int(cycle_id),
                    "scan_counter": int(scan_counter),
                    "path_version": int(nav2_path_version),
                    "planner_path_version": int(path_version),
                    "goal_version": int(goal_version),
                    "state": state.tolist(),
                    "input_path": path.tolist(),
                    "goal": None if goal is None else goal.tolist(),
                    "action": action.tolist(),
                    "ref_state": outputs["ref_state"].tolist(),
                    "ref_speed": outputs.get("ref_speed", np.empty((0,))).tolist(),
                    "opt_state": outputs.get("opt_state", np.empty((0,))).tolist(),
                    "optimized_velocity": outputs.get("optimized_velocity", np.empty((0,))).tolist(),
                    "distance": outputs.get("distance", np.empty((0,))).tolist(),
                    "min_planner_distance": (
                        float(np.min(outputs["distance"]))
                        if outputs.get("distance") is not None and outputs["distance"].size else None
                    ),
                    "scan_filter": scan_filter,
                    "infeasible_cycles": int(self.infeasible_cycles),
                    "scan_timing_ms": {
                        key: float(value) for key, value in scan_metrics.items()
                    },
                    "dune": {
                        "min_distance_m": semantic.get("dune_min_distance_m"),
                        "obstacle_points_count": semantic.get("dune_obstacle_points_count"),
                    },
                    "forward_only": {
                        "enabled": self.forward_only_enabled,
                        "state": decision.state if decision is not None else "IDLE",
                        "reason": (
                            decision.reason if decision is not None else
                            ("legacy_clamp" if not self.forward_only_enabled else "no_action")
                        ),
                        "raw_linear_x": float(raw_linear_x),
                        "raw_angular_z": float(raw_angular_z),
                        "actuator_linear_x": float(command.linear.x),
                        "actuator_angular_z": float(command.angular.z),
                        "path_yaw_error_rad": (
                            float(decision.yaw_error_rad) if decision is not None else None
                        ),
                        "observed_front_clearance_m": (
                            decision.observed_front_clearance_m if decision is not None else None
                        ),
                        "required_front_clearance_m": (
                            float(decision.required_front_clearance_m)
                            if decision is not None else None
                        ),
                    },
                    "command_stabilizer": {
                        "enabled": self.command_stabilizer_enabled,
                        "state": stabilization.state if stabilization is not None else "BYPASSED",
                        "reason": stabilization.reason if stabilization is not None else (
                            "forward_only" if decision is not None else "no_action"
                        ),
                        "raw_linear_x": float(raw_linear_x),
                        "raw_angular_z": float(raw_angular_z),
                        "linear_x": float(command.linear.x),
                        "angular_z": float(command.angular.z),
                    },
                    "path_deviation": {
                        "max_horizon_deviation_m": deviation_diagnostic(max_path_deviation_m),
                        "near_term_deviation_m": deviation_diagnostic(near_term_deviation_m),
                        "near_term_states": int(self.path_deviation_near_term_states),
                    },
                    "gear_transition_gate": {
                        "enabled": self.auto_gear_transition_enabled,
                        "state": (
                            gear_gate_decision.state if gear_gate_decision is not None
                            else "BYPASSED"
                        ),
                        "reason": (
                            gear_gate_decision.reason if gear_gate_decision is not None
                            else "forward_only" if decision is not None else "no_action"
                        ),
                        "request_gear": (
                            gear_gate_decision.request_gear
                            if gear_gate_decision is not None else None
                        ),
                        "observed_linear_x": float(self.observed_linear_x),
                        "odom_fresh": bool(
                            self.observed_odom_received_monotonic >= 0.0 and
                            time.monotonic() - self.observed_odom_received_monotonic <=
                            self.auto_gear_odom_timeout_sec
                        ),
                        "raw_linear_x": float(raw_linear_x),
                        "raw_angular_z": float(raw_angular_z),
                        "linear_x": float(command.linear.x),
                        "angular_z": float(command.angular.z),
                    },
                    "obstacle_points_count": int(points.shape[1]),
                    "pan": {
                        "iterations": int(timing.get("worker_pan_iterations", 0.0)),
                        "early_converged": bool(timing.get("worker_pan_early_converged", 0.0)),
                        "dune_effective_points_count": int(timing.get("worker_dune_effective_points_count", 0.0)),
                        "nrmp_effective_points_count": int(timing.get("worker_nrmp_effective_points_count", 0.0)),
                    },
                    "goal_distance": float(np.linalg.norm(
                        state[:2, 0] - (goal[:2, 0] if goal is not None else path[:2, -1])
                    )),
                    "output_publish_monotonic": float(output_publish),
                    "transport_trace": {
                        key: float(timing[key]) for key in (
                            "cycle_start_monotonic",
                            "worker_core_start_monotonic",
                            "worker_core_end_monotonic",
                            "transport_request_send_started_monotonic",
                            "transport_request_send_finished_monotonic",
                            "transport_wait_started_monotonic",
                            "transport_response_available_monotonic",
                            "transport_response_received_monotonic",
                            "transport_response_decoded_monotonic",
                        ) if key in timing
                    } | {
                        "cmd_publish_monotonic": float(cmd_publish_monotonic),
                        "output_publish_monotonic": float(output_publish),
                        "main_full_cycle_ms": float(timing.get("main_full_cycle_ms", 0.0)),
                        "worker_core_total_ms": float(timing.get("worker_core_total_ms", 0.0)),
                        "scheduler_wakeup_to_cycle_start_ms": float(
                            timing.get("scheduler_wakeup_to_cycle_start_ms", 0.0)),
                    },
                    "scheduler": self._planner_scheduler.snapshot(),
                    "info": dict(record.get("info", {})),
                    "navigation_mode": self.navigation_mode,
                    "loop": self.navigation_loop,
                    "active_gear": active_gear,
                    "requested_gear": requested_gear,
                    "gear_transition_pending": gear_transition_pending,
                    "gear_values": record.get("semantic", {}).get("gear_values", []),
                })
                # Keep the same complete numeric evidence in the durable bridge
                # record and on the semantic topic consumed by the N2 audit.
                record["cycle_evidence"] = dict(semantic)
                semantic_message = String()
                semantic_message.data = encode_semantic(semantic)
                self.semantic_pub.publish(semantic_message)
            publish_diagnostics_safely(
                publish_cycle_diagnostics,
                lambda exc: self._report_diagnostic_failure(exc, cycle_id, record))
            # Path serialization and DDS are diagnostic, so they must not
            # delay the authority-checked command or planner source publication.
            def publish_paths():
                self.plan_pub.publish(self._path_message(outputs["opt_state"], self.map_frame, stamp))
                self.ref_pub.publish(self._path_message(outputs["ref_state"], self.map_frame, stamp))
            publish_diagnostics_safely(
                publish_paths,
                lambda exc: self._report_diagnostic_failure(exc, cycle_id, record))
        finally:
            with self._active_lock:
                self._active_request = False

    def finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        self._shutdown_requested = True
        preview = getattr(self, "_route_preview_worker", None)
        if preview is not None:
            preview.close()
        rays = getattr(self, "_terminal_ray_scenes", None)
        if rays is not None:
            rays.close()
        scenes = getattr(self, "_arm_obstacle_scenes", None)
        if scenes is not None:
            scenes.close()
        continuation = getattr(self, "_continuation_worker", None)
        if continuation is not None:
            self._continuation_timer.cancel()
            continuation.close()
        self.client.health.shutting_down()
        self._publish_worker_health()
        scheduler = getattr(self, "_planner_scheduler", None)
        if scheduler is not None:
            stopped = scheduler.stop(float(self.get_parameter("n115_timeout_sec").value) + 1.0)
            if not stopped:
                self.get_logger().error("N1.16 planner scheduler did not stop before finalization")
        try:
            self.timer.cancel()
        except Exception:
            pass
        self.client.shutdown["active_request_observed"] = bool(self._active_request)
        deadline = time.monotonic() + max(2.5, float(self.get_parameter("n115_timeout_sec").value) + 1.0)
        while self._active_request and time.monotonic() < deadline:
            time.sleep(0.01)
        self.client.set_scan_accounting(
            scans_received=self.scans_received,
            unique_processed=self.unique_processed,
            obsolete_dropped=self.obsolete_dropped,
            duplicate=self.duplicate_scans,
        )
        self.client.finalize()


def main(args=None) -> None:
    rclpy.init(args=args)
    # N2.4C6 Gate A: optional benchmark-only executor probe.  Disabled unless
    # R1_N116_EXEC_PROBE=1; observational only, no planner behaviour change.
    probe = None
    if os.environ.get("R1_N116_EXEC_PROBE"):
        from r1_neupan_integration.n1_16_exec_probe import install

        probe = install(N116Node)
    node = N116Node()
    if probe is not None:
        probe.install_node_hooks(node)
    # Scan, live-arm geometry, and path/status callbacks must remain
    # independently serviceable while the isolated planner is solving.
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.finalize()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
