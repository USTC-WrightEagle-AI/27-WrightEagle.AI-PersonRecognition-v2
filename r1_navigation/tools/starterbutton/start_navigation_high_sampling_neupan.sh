#!/bin/bash
# Python imports must leave the release inventory intact.
export PYTHONDONTWRITEBYTECODE=1

script_file="$(readlink -f "${BASH_SOURCE[0]}")"
script_dir="$(dirname "${script_file}")"
source "${script_dir}/run_once.sh"
single_instance_or_exit "starterbutton-navigation-high-sampling-neupan"

source "${script_dir}/navigation_environment.bash" || exit 1
navigation_repo="$(cd "${script_dir}/../.." && pwd)"
if [[ ! -f "${navigation_repo}/install/local_setup.bash" ]]; then
  echo "R1 navigation install is missing: ${navigation_repo}/install" >&2
  exit 1
fi
source "${navigation_repo}/install/local_setup.bash"
# NeuPAN is a Python library, not a ROS package. Pin it to the same source tree.
export PYTHONPATH="${navigation_repo}/third_party/NeuPAN:${PYTHONPATH:-}"
# Record raw ECOS statuses and failure inputs in all spawned workers.
source "${navigation_repo}/tools/ecos_diagnostics/enable.bash" || exit 1

for navigation_package in nav2_controller nav2_velocity_smoother nav2_smac_planner r1_neupan_runtime navigation_2d navigation_neupan_bridge \
  r1_neupan_integration r1_lidar_preprocess r1_collision_guard; do
  navigation_prefix="$(ros2 pkg prefix "${navigation_package}" 2>/dev/null || true)"
  case "${navigation_prefix}" in
    "${navigation_repo}"/install/*) ;;
    *) echo "${navigation_package} does not resolve to ${navigation_repo}/install" >&2; exit 1 ;;
  esac
done

# Humble's Python extensions are built for system Python 3.10.  The button
# must not inherit an interactive Conda Python when starting ROS executables.
export PATH=/usr/bin:/bin:$PATH

# Refuse a conflicting discovered runtime before starting a second navigation
# stack. This is a read-only discovery snapshot, not a cross-machine lock.
if ! /usr/bin/python3 "${script_dir}/navigation_graph_preflight.py"; then
  echo "Navigation graph conflicts detected; stop the conflicting runtime before starting UI7." >&2
  exit 1
fi

# UI7 startup is operator controlled; release acceptance is tracked separately.
# Runtime authorization and fault/timeout stopping remain in the ROS nodes.

# Starterbutton runs outside the interactive GNOME session, so it does not
# inherit the Xwayland connection variables required by the RViz node in the
# launch file. Recover them from the active local Xwayland process.
if [[ -z "${DISPLAY:-}" ]]; then
  xwayland_args="$(pgrep -a -u "$(id -u)" Xwayland 2>/dev/null | head -n 1 || true)"
  xwayland_display="$(sed -nE 's#.*Xwayland ([^ ]+).*#\1#p' <<<"${xwayland_args}")"
  xwayland_auth="$(sed -nE 's#.* -auth ([^ ]+).*#\1#p' <<<"${xwayland_args}")"
  if [[ -n "${xwayland_display}" && -r "${xwayland_auth}" ]]; then
    export DISPLAY="${xwayland_display}"
    export XAUTHORITY="${xwayland_auth}"
  fi
fi

left_arm_ip="${RPP_LEFT_ARM_IP:-192.168.11.60}"
right_arm_ip="${RPP_RIGHT_ARM_IP:-192.168.11.61}"
arm_local_ip="${RPP_ARM_LOCAL_IP:-192.168.11.11}"
# UI 7 uses dual LiDAR and the live arm mesh for NeuPAN input filtering.
# The separate final obstacle checker is removed from this HW1 profile.
scan_source="${RPP_NEUPAN_SCAN_SOURCE:-dual}"
mesh_self_filter="${RPP_NEUPAN_USE_MESH_SELF_FILTER:-true}"
mesh_filter_mode="${RPP_NEUPAN_MESH_FILTER_MODE:-3d}"
mesh_3d_projection_margin_m="${RPP_NEUPAN_MESH_3D_PROJECTION_MARGIN_M:-0.0}"
arm_extra_mesh_config="${RPP_ARM_EXTRA_MESH_CONFIG:-}"

if [[ "${scan_source}" != "livox_only" && "${scan_source}" != "dual" ]]; then
  echo "RPP_NEUPAN_SCAN_SOURCE must be livox_only or dual" >&2
  exit 1
fi

if [[ "${mesh_self_filter}" != "false" && "${mesh_self_filter}" != "true" ]]; then
  echo "RPP_NEUPAN_USE_MESH_SELF_FILTER must be true or false" >&2
  exit 1
fi

if [[ "${mesh_filter_mode}" != "2d" && "${mesh_filter_mode}" != "3d" ]]; then
  echo "RPP_NEUPAN_MESH_FILTER_MODE must be 2d or 3d" >&2
  exit 1
fi
if [[ -n "${arm_extra_mesh_config}" && ( "${arm_extra_mesh_config}" != /* || ! -f "${arm_extra_mesh_config}" ) ]]; then
  echo "RPP_ARM_EXTRA_MESH_CONFIG must be an existing absolute path" >&2
  exit 1
fi

pointcloud_prefix="$(ros2 pkg prefix pointcloud_to_laserscan 2>/dev/null || true)"
if [[ ! -x "$pointcloud_prefix/lib/pointcloud_to_laserscan/pointcloud_to_laserscan_node" ]]; then
  echo "Missing pointcloud_to_laserscan in the workspace install prefix" >&2
  exit 1
fi

# Keep ROS launch in its own session while binding that session to this script.
# The helper closes inherited descriptors and receives SIGTERM if this script's
# terminal is closed, so neither a stale lock nor a partial navigation graph
# can survive the starterbutton process.
launch_pid=""
launch_finished=false

terminate_launch_group() {
  local pgid=""
  local target=""
  local signal=""
  local attempts=""

  [[ -z "${launch_pid}" || "${launch_finished}" == true ]] && return
  pgid="$(ps -o pgid= -p "${launch_pid}" 2>/dev/null | tr -d ' ')"
  if [[ "${pgid}" == "${launch_pid}" ]]; then
    target="-${pgid}"
  else
    # Do not risk signalling this script's own process group if setsid failed.
    target="${launch_pid}"
  fi

  for signal in INT TERM KILL; do
    kill -"${signal}" -- "${target}" 2>/dev/null || break
    for attempts in {1..20}; do
      if [[ "${target}" == -* ]]; then
        kill -0 -- "${target}" 2>/dev/null || break 2
      elif ! kill -0 "${launch_pid}" 2>/dev/null; then
        break 2
      fi
      sleep 0.25
    done
  done
}

on_exit_signal() {
  terminate_launch_group
  exit 130
}

trap on_exit_signal HUP INT TERM

# ROS 2 launch rejects `name:=` with an empty value. Omit the optional
# argument entirely when no attachment model is configured.
extra_mesh_launch_args=()
if [[ -n "${arm_extra_mesh_config}" ]]; then
  extra_mesh_launch_args+=("arm_extra_mesh_config:=${arm_extra_mesh_config}")
fi

/usr/bin/python3 "${script_dir}/launch_with_parent_death.py" \
  ros2 launch navigation_2d local_and_nav_high_sampling_controller.launch.py \
  local_controller_mode:=neupan \
  scan_source:="${scan_source}" \
  use_mesh_self_filter:="${mesh_self_filter}" \
  mesh_filter_mode:="${mesh_filter_mode}" \
  mesh_3d_projection_margin_m:="${mesh_3d_projection_margin_m}" \
  "${extra_mesh_launch_args[@]}" \
  calibration_record:=/home/rpp/rpp_ws/config/r1_hw1_calibration.json \
  start_arm_drivers:=false \
  left_robot_ip:="${left_arm_ip}" \
  right_robot_ip:="${right_arm_ip}" \
  local_ip:="${arm_local_ip}" 9>&- &
launch_pid=$!

wait "${launch_pid}"
launch_status=$?
launch_finished=true
exit "${launch_status}"
