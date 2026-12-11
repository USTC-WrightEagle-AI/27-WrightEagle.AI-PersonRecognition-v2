#!/usr/bin/env bash
# Match the detector's ROS environment and use the ROS system Python.
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_SETUP="${POSE_ROS_SETUP:-/opt/ros/humble/setup.bash}"
source "${SCRIPT_DIR}/ros_environment.sh"
exec /usr/bin/python3 "${SCRIPT_DIR}/person_location.py" "$@"
