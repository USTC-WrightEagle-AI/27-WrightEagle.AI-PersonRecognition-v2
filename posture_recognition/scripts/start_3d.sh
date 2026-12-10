#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="${POSE_3D_CONFIG:-${ROOT_DIR}/config/pose_3d_config.yaml}"
ROS_SETUP="${POSE_ROS_SETUP:-/opt/ros/humble/setup.bash}"
PYTHON="${POSE_PYTHON:-/home/rpp/miniconda3/envs/foundationpose/bin/python}"

if [[ ! -f "${ROS_SETUP}" ]]; then
    echo "[ERROR] ROS 2 environment not found: ${ROS_SETUP}" >&2
    exit 1
fi
if [[ ! -x "${PYTHON}" ]]; then
    echo "[ERROR] Posture recognition Python not found: ${PYTHON}" >&2
    exit 1
fi
if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "[ERROR] Configuration file not found: ${CONFIG_PATH}" >&2
    exit 1
fi
CONFIG_PATH="$(realpath "${CONFIG_PATH}")"

# ROS 2 packages come from Humble; CUDA packages come from foundationpose.
# shellcheck disable=SC1090
source "${ROS_SETUP}"
set -u
export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

if ! "${PYTHON}" -c 'import rclpy, cv_bridge, torch, torchvision, ultralytics, yaml' >/dev/null; then
    echo "[ERROR] Python environment is missing ROS 2, compatible PyTorch/TorchVision, or Ultralytics dependencies" >&2
    exit 1
fi

for topic in \
    /head/camera/color/image_raw \
    /head/camera/aligned_depth_to_color/image_raw \
    /head/camera/color/camera_info; do
    # After the camera restarts, the CLI daemon can still report the old
    # publisher graph. Discover this node directly instead of using its cache.
    if ! /usr/bin/python3 /opt/ros/humble/bin/ros2 topic info \
            --no-daemon --spin-time 5 "${topic}" 2>/dev/null | \
            grep 'Publisher count: [1-9]' >/dev/null; then
        echo "[ERROR] No publisher for head camera topic: ${topic}" >&2
        echo "        Start the robot camera bringup first." >&2
        exit 1
    fi
done

cd "${ROOT_DIR}"
exec "${PYTHON}" "${ROOT_DIR}/src/pose_classifier_3d_ros.py" \
    --config "${CONFIG_PATH}" "$@"
