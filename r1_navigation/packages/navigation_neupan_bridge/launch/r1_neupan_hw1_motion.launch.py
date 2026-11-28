"""NeuPAN HW1 motion chain for Humble.

The chassis driver remains externally owned. NeuPAN publishes through the
Nav2 controller, velocity smoother, and final command gate.
"""

import json
import math
import os
import shlex

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _load_extra_meshes(path):
    """Read one shared attachment list for perception and robot footprint."""
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as source:
            data = yaml.safe_load(source)
        if not isinstance(data, dict) or data.get("schema") != "r1_arm_extra_meshes_v1":
            raise ValueError("invalid schema")
        meshes=data.get("meshes")
        if not isinstance(meshes,list):
            raise ValueError("meshes must be a list")
        frames=[];uris=[];scales=[]
        for item in meshes:
            if not isinstance(item,dict):
                raise ValueError("mesh entry must be a mapping")
            frame,uri,scale=item.get("frame"),item.get("uri"),item.get("scale")
            if not isinstance(frame,str) or not frame or not isinstance(uri,str) or not uri:
                raise ValueError("mesh requires frame and URI")
            if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not math.isfinite(scale) or scale<=0:
                raise ValueError("mesh scale must be finite and positive")
            frames.append(frame);uris.append(uri);scales.append(float(scale))
        if not meshes:
            return {}
        return dict(additional_mesh_frames=frames,additional_mesh_uris=uris,additional_mesh_scales=scales)
    except (OSError,ValueError,TypeError,yaml.YAMLError) as error:
        raise RuntimeError("invalid arm extra mesh configuration: "+str(error)) from error


def _validate_lidar_calibration(calibration):
    """Reject an HW1 record that disagrees with the robot TF calibration."""
    calibration_path = os.path.join(
        get_package_share_directory("r1_description"),
        "config", "r1_lidar_extrinsics.yaml")
    try:
        with open(calibration_path, encoding="utf-8") as calibration_file:
            canonical = yaml.safe_load(calibration_file)["base_link_to_lidar_link"]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise RuntimeError("canonical R1 lidar calibration is unreadable: " + str(error)) from error

    record = calibration["lidar_to_base"]
    fields = ("x_m", "y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad")
    mismatches = [
        field for field in fields
        if field not in record or abs(float(record[field]) - float(canonical[field])) > 1e-4
    ]
    if mismatches:
        raise RuntimeError(
            "HW1 lidar calibration differs from r1_description for: " + ", ".join(mismatches))


def _validate_speed_profile(bridge_share, guard_share, command_profile):
    """Refuse contradictory planner and command-chain velocity profiles."""
    try:
        def load(share, name):
            with open(os.path.join(share, "config", name), encoding="utf-8") as source:
                return yaml.safe_load(source)
        planner = load(bridge_share, "planner_r1_hw1.yaml")
        nav = load(bridge_share, "nav2_params_r1_neupan_hw1.yaml")
        guard = load(guard_share, "r1_collision_guard_hw1.yaml")["r1_collision_guard"]["ros__parameters"]
        controller = nav["controller_server"]["ros__parameters"]["FollowPath"]
        smoother = nav["neupan_velocity_smoother"]["ros__parameters"]
        linear, angular = map(float, planner["robot"]["max_speed"][:2])
        reverse = float(planner["robot"].get("max_reverse_speed", linear))
        reference = float(planner["ref_speed"])
        limits = {"planner_linear": linear, "planner_reverse": reverse, "planner_angular": angular,
                  "reference": reference, "controller_forward": float(controller["max_linear"]),
                  "controller_reverse": float(controller["max_reverse"]),
                  "controller_angular": float(controller["max_angular"]),
                  "guard_forward": float(guard["max_linear_mps"]),
                  "guard_reverse": float(guard["max_reverse_mps"]),
                  "guard_angular": float(guard["max_angular_radps"])}
        if command_profile == "smoothed":
            limits.update(smoother_forward=float(smoother["max_velocity"][0]),
                          smoother_reverse=-float(smoother["min_velocity"][0]),
                          smoother_angular_forward=float(smoother["max_velocity"][2]),
                          smoother_angular_reverse=-float(smoother["min_velocity"][2]))
        if any(not math.isfinite(v) or v <= 0 for v in limits.values()):
            raise ValueError("speed values must be finite and positive")
        if reverse > linear + 1e-9:
            raise ValueError("reverse exceeds planner linear speed")
        if reference > linear + 1e-9:
            raise ValueError("reference exceeds planner linear speed")
        for name, value in limits.items():
            required = angular if "angular" in name else reverse if "reverse" in name else linear
            if name not in {"planner_linear", "planner_reverse", "planner_angular", "reference"} and value + 1e-9 < required:
                raise ValueError(f"{name}={value} is below planner limit {required}")
    except (OSError, KeyError, TypeError, ValueError, IndexError, yaml.YAMLError) as error:
        raise RuntimeError("inconsistent HW1 speed profile: " + str(error)) from error


def _build(context):
    bridge_share = get_package_share_directory("navigation_neupan_bridge")
    integration_share = get_package_share_directory("r1_neupan_integration")
    guard_share = get_package_share_directory("r1_collision_guard")
    python_executable = LaunchConfiguration("python_executable").perform(context)
    input_cloud = LaunchConfiguration("input_cloud").perform(context)
    scan_source = LaunchConfiguration("scan_source").perform(context)
    use_mesh_self_filter = LaunchConfiguration("use_mesh_self_filter").perform(context)
    mesh_filter_mode = LaunchConfiguration("mesh_filter_mode").perform(context)
    extra_mesh_path = LaunchConfiguration("arm_extra_mesh_config").perform(context)
    extra_meshes = _load_extra_meshes(extra_mesh_path)
    mesh_projection_margin_m = float(
        LaunchConfiguration("mesh_projection_margin_m").perform(context))
    mesh_3d_projection_margin_m = float(
        LaunchConfiguration("mesh_3d_projection_margin_m").perform(context))
    planner_footprint_margin_m = float(
        LaunchConfiguration("planner_footprint_margin_m").perform(context))
    command_profile = LaunchConfiguration("command_profile").perform(context)
    cmd_vel_out_topic = LaunchConfiguration("cmd_vel_out_topic").perform(context)
    calibration_record = LaunchConfiguration("calibration_record").perform(context)
    if not os.path.isfile(python_executable):
        raise RuntimeError(
            "NeuPAN Humble venv is unavailable: " + python_executable +
            ". Create it and install the vendored NeuPAN core before HW1."
        )
    if not calibration_record or not os.path.isfile(calibration_record):
        raise RuntimeError(
            "HW1 calibration record is required. Supply calibration_record:=/path/to/r1_hw1_calibration.json"
        )
    try:
        with open(calibration_record, encoding="utf-8") as record_file:
            calibration = json.load(record_file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("HW1 calibration record is unreadable: " + str(error)) from error
    if calibration.get("schema") != "r1_hw1_calibration_record_v1" or not calibration.get("approved_for_hw1"):
        raise RuntimeError("HW1 calibration record is not approved for HW1")
    if scan_source not in {"livox_only", "dual"}:
        raise RuntimeError("scan_source must be livox_only or dual")
    if use_mesh_self_filter not in {"false", "true"}:
        raise RuntimeError("use_mesh_self_filter must be true or false")
    if mesh_filter_mode not in {"2d", "3d"}:
        raise RuntimeError("mesh_filter_mode must be 2d or 3d")
    if not 0.0 <= mesh_projection_margin_m <= 0.10:
        raise RuntimeError("mesh_projection_margin_m must be within [0.0, 0.10]")
    if not 0.0 <= mesh_3d_projection_margin_m <= 0.10:
        raise RuntimeError("mesh_3d_projection_margin_m must be within [0.0, 0.10]")
    if not 0.0 <= planner_footprint_margin_m <= 0.30:
        raise RuntimeError("planner_footprint_margin_m must be within [0.0, 0.30]")
    if command_profile not in {"direct", "smoothed"}:
        raise RuntimeError("command_profile must be direct or smoothed")
    _validate_speed_profile(bridge_share, guard_share, command_profile)
    if not cmd_vel_out_topic.startswith("/"):
        raise RuntimeError("cmd_vel_out_topic must be an absolute ROS topic")
    required_sections = {
        "footprint", "drive", "lidar_to_base", "scan", "approval",
    }
    missing_sections = sorted(required_sections.difference(calibration))
    if missing_sections:
        raise RuntimeError(
            "HW1 calibration record is incomplete: " + ", ".join(missing_sections)
        )
    _validate_lidar_calibration(calibration)

    config_dir = os.path.join(bridge_share, "config")
    footprint = calibration["footprint"]
    polygon_xy = footprint.get("polygon_xy")
    if polygon_xy:
        footprint_points = [coordinate for point in polygon_xy for coordinate in point]
    else:
        # The approved HW1 record contains measured length and width. This
        # conservative rectangle is replaced automatically once polygon_xy is
        # surveyed and added to the calibration record.
        half_length = float(footprint["length_m"]) / 2.0
        half_width = float(footprint["width_m"]) / 2.0
        footprint_points = [
            half_length, half_width, half_length, -half_width,
            -half_length, -half_width, -half_length, half_width,
        ]
    # With no arm state stream, keep a measured-reach envelope rather than
    # dropping the arms from collision geometry. This keeps navigation alive
    # while conservatively rejecting spaces the unknown arm pose could occupy.
    arm_data_fallback_points = [
        1.05, 1.30, 1.05, -1.30,
        -1.05, -1.30, -1.05, 1.30,
    ]
    runtime_prefix = shlex.join([
        python_executable,
        "-m",
        "r1_neupan_integration.torch_runtime_bootstrap",
        # The planner itself is sub-30 ms.  Leaving BLAS/OpenMP at their host
        # defaults creates 28-thread pools in both bridge and worker, starving
        # the 10 Hz command publisher behind localization and mesh projection.
        "--torch-num-threads", "4",
        "--torch-num-interop-threads", "2",
        "--thread-env-policy", "match_intra",
        "--runtime-report-file",
        LaunchConfiguration("runtime_report_file").perform(context),
    ])

    use_3d = use_mesh_self_filter == "true" and mesh_filter_mode == "3d"
    body_height_model = os.path.join(config_dir, "r1_body_height.json") if use_3d else ""
    livox_scan_topic = "/scan_livox" if scan_source == "dual" else (
        "/scan_neupan_mesh_shadow" if use_3d else "/scan_neupan")
    navigation_scan_topic = (
        "/scan_neupan_mesh_shadow" if use_mesh_self_filter == "true" else "/scan_neupan")
    # The localization node withholds /deskew_cloud until its initial pose is
    # valid.  A dual-scan collision guard must still receive the front scan
    # during that bootstrap period, so use Livox's live source directly.
    # The default deskew cloud is PointXYZINormal and has no per-point
    # absolute timestamp. 3D filtering requires the raw Livox format.
    # Preserve an explicitly supplied alternate timestamped cloud.
    preprocess_input_cloud = "/lidar/pointcloud" if (
        scan_source == "dual" or (use_3d and input_cloud == "/deskew_cloud")) else input_cloud
    filter_3d = Node(
        package="navigation_neupan_bridge",
        executable="r1_arm_self_filter_3d_shadow",
        name="r1_arm_self_filter_3d",
        output="screen",
        parameters=[{
            "use_sim_time": False,
            "input_cloud_topic": preprocess_input_cloud,
            "input_scan_topic": "/scan",
            "output_cloud_topic": "/r1_arm_self_filter_3d/cloud",
            "output_scan_topic": "/r1_arm_self_filter_3d/rear_scan",
            "status_topic": "/r1_arm_self_filter_3d/status",
            "rear_scan_enabled": scan_source == "dual",
            "filter_body_meshes": use_3d,
            "base_volume_model_file": body_height_model,
            "base_volume_padding_m": 0.02,
            # Calibrated return samples follow their own link TF, never base_link.
            # Only the front Livox cloud uses these samples; the rear scan uses geometry.
            "confirmed_livox_echo_file": os.path.join(config_dir, "confirmed_livox_link_echo.json"),
            "joint_echo_padding_m": 0.10,
            **extra_meshes,
        }],
    ) if use_3d else None
    preprocess = Node(
        package="pointcloud_to_laserscan",
        executable="pointcloud_to_laserscan_node",
        name="neupan_pointcloud_to_scan",
        output="screen",
        remappings=[("cloud_in", "/r1_arm_self_filter_3d/cloud" if use_3d else preprocess_input_cloud),
                    ("scan", livox_scan_topic)],
        parameters=[os.path.join(config_dir, "lidar_r1_hw1.yaml"), {"use_sim_time": False}],
    )
    arm_footprint = Node(
        package="navigation_neupan_bridge",
        executable="r1_arm_footprint",
        name="r1_arm_footprint",
        output="screen",
        # In 3D mode the fused output owns the navigation scan topic.
        remappings=[("/scan_neupan_mesh_shadow", "/r1_arm_legacy_2d_scan")] if use_3d else [],
        parameters=[{
            "use_sim_time": False,
            "base_frame": "base_link",
            **extra_meshes,
            "body_height_model_file": body_height_model,
            "base_footprint_points": footprint_points,
            "fallback_footprint_points": arm_data_fallback_points,
            "joint_state_timeout_sec": 0.50,
            "update_frequency": 10.0,
            # Exact mesh projection is recomputed only after a material joint
            # change, then republished at 4 Hz for downstream freshness.
            "mesh_projection_frequency": 4.0,
            "mesh_filter_frequency": 15.0,
            "mesh_reprojection_joint_delta_rad": 0.01,
            "link_radius_m": 0.12,
            "tool_radius_m": 0.16,
            "projection_margin_m": 0.03,
            # In 3D mode the sensor filter already handles surface tolerance.
            # Publish physical mesh projections for planning: the worker adds
            # its own clearance once. The legacy 2D scan filter retains its
            # independent projection tolerance.
            "mesh_projection_margin_m": (
                mesh_3d_projection_margin_m if use_3d else mesh_projection_margin_m),
            # The planner uses the live arm hull for hard collision checks.
            # Clearance beyond that hull is a traversal cost in SMAC, so a
            # narrow but physically passable corridor remains searchable.
            "planner_footprint_margin_m": planner_footprint_margin_m,
        }],
    )
    footprint_sync = Node(
        package="navigation_neupan_bridge",
        executable="r1_dynamic_footprint_sync",
        name="r1_dynamic_footprint_sync",
        output="screen",
        parameters=[{
            "use_sim_time": False,
            # Feed the costmap footprint parameter from the planner-padded
            # hull so the SMAC lattice's per-plan footprint check and the
            # footprint topics always agree with the published envelope.
            "input_topic": "/r1_arm_footprint_planner",
            "base_frame": "base_link",
            "global_costmap_node": "/global_costmap/global_costmap",
            "local_costmap_node": "/local_costmap/local_costmap",
            "update_threshold_m": 0.02,
        }],
    )
    passage_clearance = Node(
        package="navigation_neupan_bridge",
        executable="r1_passage_clearance_diagnostics",
        name="r1_passage_clearance_diagnostics",
        output="screen",
        parameters=[{
            "use_sim_time": False,
            "base_frame": "base_link",
            "scan_topic": navigation_scan_topic,
            "path_topic": "/neupan_path",
            "footprint_topic": "/r1_arm_footprint",
            "planning_clearance_m": 0.10,
            "probe_distance_m": 0.45,
            "probe_half_width_m": 0.35,
        }],
    )
    scan_fusion = None
    fused_3d = use_3d and scan_source == "dual"
    front_projection = {}
    if fused_3d:
        with open(os.path.join(config_dir, "lidar_r1_hw1.yaml"), encoding="utf-8") as source:
            front_projection = yaml.safe_load(source)["/**"]["ros__parameters"]
    use_indexed_projection = fused_3d and not front_projection["target_frame"]
    beam_origin_topic = "/scan_neupan_mesh_shadow/beam_origins" if use_indexed_projection else ""
    if scan_source == "dual":
        scan_fusion = Node(
            package="r1_lidar_preprocess",
            executable="scan_fusion_node",
            name="r1_scan_fusion",
            output="screen",
            parameters=[
                os.path.join(
                    get_package_share_directory("r1_lidar_preprocess"),
                    "config", "scan_fusion_hw1.yaml"),
                {"use_sim_time": False},
                ({"rear_scan_topic": "/r1_arm_self_filter_3d/rear_scan",
                  "output_scan_topic": "/scan_neupan_mesh_shadow"} if fused_3d else {}),
                ({"front_cloud_topic": "/r1_arm_self_filter_3d/cloud",
                  "beam_origin_topic": beam_origin_topic,
                  **{f"front_{name}": float(front_projection[name]) for name in (
                      "min_height", "max_height", "angle_min", "angle_max", "angle_increment",
                      "range_min", "range_max", "scan_time")}} if use_indexed_projection else {}),
            ],
        )
    worker = Node(
        package="r1_neupan_integration",
        executable="n1_16_node",
        name="n1_16_production_bridge",
        output="screen",
        emulate_tty=True,
        prefix=runtime_prefix,
        parameters=[
            os.path.join(config_dir, "robot_r1_hw1.yaml"),
            {
                "use_sim_time": False,
                "robot_config_dir": config_dir,
                "planner_config_file": "planner_r1_hw1.yaml",
                "dune_checkpoint_file": os.path.join(
                    integration_share, "config", "models", "dune_model_5000.pth"),
                "scan_topic": navigation_scan_topic,
                "dynamic_beam_origin_topic": beam_origin_topic,
                "terminal_raw_front_topic": preprocess_input_cloud if use_indexed_projection else "",
                "terminal_raw_rear_topic": "/scan" if use_indexed_projection else "",
                "plan_input_topic": "/neupan_path",
                "goal_topic": "/neupan_goal",
                "map_frame": "map",
                "base_frame": "base_link",
                "lidar_frame": "base_link",
                "self_filter_enabled": True,
                "dynamic_footprint_enabled": True,
                "dynamic_footprint_topic": "/r1_arm_footprint",
                "dynamic_footprint_timeout_sec": 0.50,
                # The convex live footprint arrives at 10 Hz for Nav2; the
                # exact mesh arrives near 4 Hz for NeuPAN obstacle shaping.
                "dynamic_mesh_components_timeout_sec": 1.50,
                # Mesh geometry already includes 0.06 m projection tolerance.
                # This adds 0.04 m of planner clearance. The final command
                # gate can run collision checks when configured to do so.
                "dynamic_footprint_clearance_m": 0.04,
                "dynamic_mesh_components_enabled": True,
                "dynamic_mesh_components_topic": "/r1_arm_mesh_components",
                # Feed independently transformed links and real 3-D returns
                # directly into NeuPAN when the mesh filter is in use.
                "dynamic_neupan_geometry_enabled": use_3d,
                "body_height_model_file": body_height_model,
                "terminal_approach_enabled": fused_3d,
                "planner_base_front_m": 0.341,
                "planner_base_rear_m": 0.341,
                "planner_base_left_m": 0.266,
                "planner_base_right_m": 0.266,
                "allow_reverse": True,
                "control_frequency": 10.0,
                "latest_scan_only": True,
                "navigation_mode": "terminal",
                "planner_result_topic": "/neupan_planner_result",
                "planner_context_topic": "/neupan_planner_context",
                "bridge_status_topic": "/neupan_bridge_status",
                "worker_recovery_enabled": False,
                "require_execution_context": True,
                "execution_context_topic": "/neupan_execution_context",
                "worker_health_topic": "/neupan_worker_health",
                "worker_health_period_sec": 0.10,
                "torch_num_threads": 4,
                "torch_num_interop_threads": 2,
                "shadow_tf_fault_injection_allowed": False,
                "shadow_force_robot_tf_failure": False,
            },
        ],
    )
    collision_guard = Node(
        package="r1_collision_guard",
        executable="r1_collision_guard_node",
        name="r1_collision_guard",
        output="screen",
        parameters=[
            os.path.join(guard_share, "config", "r1_collision_guard_hw1.yaml"),
            {
                "use_sim_time": False,
                "odom_topic": "/odom",
                "cmd_vel_in_topic": (
                    "/neupan_nav2_smoothed_cmd_vel"
                    if command_profile == "smoothed" else "/neupan_nav2_cmd_vel"),
                "source_cmd_vel_topic": (
                    "/neupan_nav2_raw_cmd_vel"
                    if command_profile == "smoothed" else "/neupan_nav2_cmd_vel"),
                "cmd_vel_out_topic": cmd_vel_out_topic,
            },
        ],
    )
    localization_monitor = Node(
        package="navigation_neupan_bridge",
        executable="r1_localization_monitor",
        name="r1_localization_monitor",
        output="screen",
        parameters=[{
            "use_sim_time": False,
            "map_frame": "map",
            "base_frame": "base_link",
            "odom_topic": "/odom",
            "localization_status_topic": "/indoor_location/status",
            "costmap_service": "/global_costmap/get_costmap",
            "status_topic": "/r1_localization_health",
            "tf_timeout_sec": 1.5,
            "odom_timeout_sec": 1.5,
            "localization_timeout_sec": 1.5,
            "localization_fault_timeout_sec": 3.0,
            "footprint_points": footprint_points,
            "footprint_padding_m": 0.01,
            # A single occupied cell at the chassis edge is map uncertainty,
            # not evidence that localization placed the chassis inside a wall.
            "static_map_fault_inset_m": 0.05,
            # The live global costmap clears the current chassis from the
            # static layer, while preserving map cells outside it. A stale
            # occupied cell under an otherwise stably localized robot is an
            # inconsistency to report, not a permanent veto on every goal.
            "static_map_overlap_hard_fault": False,
            "require_dynamic_footprint": True,
            # Compare the planner-padded envelope against the costmap's
            # published footprint. Both carry planner_footprint_margin_m, so
            # the sync handshake validates like against like; the raw heartbeat
            # on /r1_arm_footprint stays reserved for the collision guard.
            "dynamic_footprint_topic": "/r1_arm_footprint_planner",
            # This monitor only gates localization readiness. Keep enough
            # margin for the 10 Hz mesh projection during scheduler pauses;
            # the final collision guard retains its independent 0.50 s limit.
            "dynamic_footprint_timeout_sec": 1.50,
        }],
    )
    nodes = [
        arm_footprint, footprint_sync, passage_clearance, localization_monitor, collision_guard, worker,
    ]
    if not use_indexed_projection:
        nodes.insert(0, preprocess)
    if scan_fusion is not None:
        nodes.insert(1, scan_fusion)
    if filter_3d is not None:
        nodes.insert(0, filter_3d)
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "input_cloud", default_value="/deskew_cloud",
            description="High-sampling localization's deskewed PointCloud2 in base_link."),
        DeclareLaunchArgument(
            "scan_source", default_value="livox_only",
            description="NeuPAN obstacle scan source: livox_only or dual (Livox plus rear BlueSea)."),
        DeclareLaunchArgument(
            "use_mesh_self_filter", default_value="false", choices=["false", "true"],
            description="Use the validated dual-arm mesh self-return filter; disabled by default."),
        DeclareLaunchArgument(
            "mesh_filter_mode", default_value="2d", choices=["2d", "3d"],
            description="Select the existing 2D filter or time-aligned 3D sensor filter."),
        DeclareLaunchArgument(
            "arm_extra_mesh_config", default_value="",
            description="Optional YAML file listing attached mesh frames, URIs and scales."),
        DeclareLaunchArgument(
            "mesh_projection_margin_m", default_value="0.06",
            description="Local mesh-only LiDAR self-return edge tolerance in metres."),
        DeclareLaunchArgument(
            "mesh_3d_projection_margin_m", default_value="0.0",
            description="Extra projected-mesh margin in 3D mode, before planner clearance."),
        DeclareLaunchArgument(
            "planner_footprint_margin_m", default_value="0.0",
            description=(
                "Extra hard margin around the arm footprint handed to costmaps "
                "and SMAC; zero keeps physically passable gaps searchable.")),
        DeclareLaunchArgument(
            "python_executable",
            default_value=os.path.expanduser("~/venvs/neupan_ros_humble/bin/python"),
            description="Dedicated Humble NeuPAN Python environment."),
        DeclareLaunchArgument(
            "calibration_record", default_value="",
            description="Approved JSON record for R1 HW1 footprint, drive, LiDAR, and scan calibration."),
        DeclareLaunchArgument(
            "command_profile", default_value="smoothed", choices=["direct", "smoothed"],
            description="Must match navigation_neupan.launch.py for the entire run."),
        DeclareLaunchArgument(
            "cmd_vel_out_topic", default_value="/cmd_vel",
            description="Collision-guard output; use an isolated topic for no-motion integration tests."),
        DeclareLaunchArgument("runtime_report_file", default_value="neupan_hw1_torch_runtime.json"),
        OpaqueFunction(function=_build),
    ])
