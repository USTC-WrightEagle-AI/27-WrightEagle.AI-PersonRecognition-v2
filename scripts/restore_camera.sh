#!/usr/bin/env bash
# After unexpected power loss or kill -9, restore parameters saved before the last automatic switch.
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_SETUP="${FACE_ROS_SETUP:-${POSE_ROS_SETUP:-/opt/ros/humble/setup.bash}}"
source "${SCRIPT_DIR}/ros_environment.sh"
exec /usr/bin/python3 "${SCRIPT_DIR}/camera_session.py" --restore
