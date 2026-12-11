#!/usr/bin/env bash
# One-command enrollment: temporarily switch the head camera configuration and restore it afterward.
# Usage: ./scripts/enroll_face.sh [additional remember_person.py arguments...]
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROS_SETUP="${FACE_ROS_SETUP:-/opt/ros/humble/setup.bash}"
PYTHON="${FACE_PYTHON:-/home/rpp/miniconda3/envs/robot-face/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
    echo "[ERROR] Face recognition Python not found: ${PYTHON}" >&2
    exit 1
fi
for ARG in "$@"; do
    if [[ "${ARG}" == "--help" || "${ARG}" == "-h" ]]; then
        exec "${PYTHON}" "${ROOT_DIR}/remember_person.py" --help
    fi
done
if [[ ! -f "${ROS_SETUP}" ]]; then
    echo "[ERROR] ROS 2 environment not found: ${ROS_SETUP}" >&2
    exit 1
fi
trim() {
    local value="$1"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    printf '%s' "${value}"
}
NAME=""
while [[ -z "${NAME}" ]]; do
    if ! read -r -p "Enter the name to enroll: " INPUT; then
        echo "[ERROR] No name entered; enrollment canceled." >&2
        exit 1
    fi
    NAME="$(trim "${INPUT}")"
    if [[ -z "${NAME}" ]]; then
        echo "[WARN] Name cannot be empty; please try again." >&2
    fi
done
echo "[INFO] About to enroll '${NAME}' (existing data with this name will be overwritten); press q to cancel."
# shellcheck disable=SC1090
source "${SCRIPT_DIR}/ros_environment.sh"
set -u
cd "${ROOT_DIR}"
exec /usr/bin/python3 "${SCRIPT_DIR}/camera_session.py" --mode enroll -- \
    "${PYTHON}" "${ROOT_DIR}/remember_person.py" --replace "$@" \
    --calibration-dir "${ROOT_DIR}/calibration/head_d455" \
    --width 640 --height 480 --fps 15 -- "${NAME}"
