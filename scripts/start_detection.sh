#!/usr/bin/env bash
# One-command combined detection: switch camera, open the live viewer, then close it and restore camera on exit.
# Usage: ./scripts/start_detection.sh [additional start_3d.sh arguments...]
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROS_SETUP="${POSE_ROS_SETUP:-/opt/ros/humble/setup.bash}"
PYTHON="${POSE_PYTHON:-/home/rpp/miniconda3/envs/foundationpose/bin/python}"
for ARG in "$@"; do
    if [[ "${ARG}" == "--help" || "${ARG}" == "-h" ]]; then
        source "${SCRIPT_DIR}/ros_environment.sh"
        export PYTHONPATH="${ROOT_DIR}/posture_recognition/src${PYTHONPATH:+:${PYTHONPATH}}"
        exec "${PYTHON}" "${ROOT_DIR}/posture_recognition/src/pose_classifier_3d_ros.py" --help
    fi
done
if [[ ! -f "${ROS_SETUP}" || ! -x "${PYTHON}" ]]; then
    echo "[ERROR] ROS environment or posture recognition Python not found: ${ROS_SETUP}, ${PYTHON}" >&2
    exit 1
fi
if [[ ! -f "${ROOT_DIR}/data/faces.npz" ]]; then
    echo "[WARN] Default face database not found; names will be Unknown with the default configuration." >&2
fi
source "${SCRIPT_DIR}/ros_environment.sh"
echo "[INFO] Result topics: /pose_classifier_3d/results and /person_identity_locations"
exec /usr/bin/python3 "${SCRIPT_DIR}/camera_session.py" --mode detection -- \
    bash "${ROOT_DIR}/posture_recognition/scripts/start_3d.sh" "$@"
