#!/usr/bin/env bash
# Head camera control with two driver backends.
#
#   sdk (default)  Resident Python daemon (scripts/camera_sdk.py, pyrealsense2).
#                  `start` opens the USB stream (~1s); `stop` closes it (~0.5s),
#                  releasing the stream bandwidth while the daemon stays
#                  resident, so re-opening is fast. The daemon publishes the
#                  same topics as realsense2_camera.
#   ros            Legacy realsense2_camera path via camera_session.py:
#                  restarts the driver process to switch profiles and restores
#                  the previous configuration on stop. Select with
#                  CAMERA_DRIVER=ros. Restore after a kill -9 with
#                  scripts/restore_camera.sh (ros backend only).
#
# Both backends may be toggled while the detector is running: the loaded
# models stay in memory, the node idles without frames, and detection
# resumes automatically when the stream returns.
# Usage: ./scripts/camera.sh start|stop|status
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROS_SETUP="${POSE_ROS_SETUP:-/opt/ros/humble/setup.bash}"
SDK_PYTHON="${CAMERA_SDK_PYTHON:-/usr/bin/python3}"

RUN_DIR="${TMPDIR:-/tmp}/person-recognition-ctl-$(id -u)"
PID_FILE="${RUN_DIR}/camera.pid"
LOG_FILE="${RUN_DIR}/camera.log"
MODEL_PID_FILE="${RUN_DIR}/model.pid"
SDK_ON_MARKER="streaming on"
SDK_OFF_MARKER="streaming off"
ROS_READY_MARKER="Fresh images at the required resolution received"
ROS_ERROR_MARKER="[CAMERA] ERROR:"
SDK_TIMEOUT=30
ROS_TIMEOUT=90
DRIVER="${CAMERA_DRIVER:-sdk}"

alive() {
    [[ -f "$1" ]] && kill -0 "$(cat "$1")" 2>/dev/null
}

cmdline() {
    tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null || true
}

log_tail() {
    echo "-------- ${LOG_FILE} (last 20 lines) --------" >&2
    tail -n 20 "${LOG_FILE}" >&2 || true
}

fail_with_log() {
    echo "[ERROR] $1" >&2
    log_tail
    exit 1
}

source_ros() {
    if [[ ! -f "${ROS_SETUP}" ]]; then
        echo "[ERROR] ROS 2 environment not found: ${ROS_SETUP}" >&2
        exit 1
    fi
    # ros_environment.sh matches the robot's ROS_LOCALHOST_ONLY discovery.
    # shellcheck disable=SC1090,SC1091
    source "${SCRIPT_DIR}/ros_environment.sh"
}

detector_note() {
    if alive "${MODEL_PID_FILE}" && [[ "$(cmdline "$(cat "${MODEL_PID_FILE}")")" == *pose_classifier_3d_ros.py* ]]; then
        echo " (the detector keeps running and will resume when the camera returns)"
    else
        echo ""
    fi
}

sdk_running() {
    alive "${PID_FILE}" && [[ "$(cmdline "$(cat "${PID_FILE}")")" == *camera_sdk.py* ]]
}

sdk_stream_on() {  # check the most recent streaming marker in the log
    tail -n 50 "${LOG_FILE}" 2>/dev/null | grep -E 'streaming (on|off)' | tail -n 1 | grep -qF "${SDK_ON_MARKER}"
}

sdk_send() {  # sdk_send on|off
    source_ros
    if ! timeout 5 /opt/ros/humble/bin/ros2 topic pub --once -w 1 \
            /head/camera_sdk/control std_msgs/String "{data: '$1'}" >/dev/null 2>&1; then
        return 1
    fi
}

sdk_wait_state() {  # sdk_wait_state on|off timeout
    local marker="streaming $1" deadline=$(( $(date +%s) + $2 ))
    while (( $(date +%s) < deadline )); do
        if ! alive "${PID_FILE}"; then
            fail_with_log "Camera daemon exited early."
        fi
        if tail -n 3 "${LOG_FILE}" 2>/dev/null | grep -qF "${marker}"; then
            return 0
        fi
        sleep 0.2
    done
    fail_with_log "Timed out waiting for the camera to turn $1."
}

sdk_start() {
    if sdk_running; then
        if sdk_stream_on; then
            echo "[INFO] Camera stream is already on (daemon pid $(cat "${PID_FILE}"))."
            return 0
        fi
        echo "[INFO] Asking the resident daemon to open the stream."
        sdk_send on || fail_with_log "Could not reach the camera daemon control topic."
        sdk_wait_state on 15
    else
        rm -f "${PID_FILE}"
        mkdir -p "${RUN_DIR}" && chmod 700 "${RUN_DIR}"
        : > "${LOG_FILE}"
        source_ros
        echo "[INFO] Starting camera daemon (opens the USB stream once control 'on' arrives); log: ${LOG_FILE}"
        nohup setsid "${SDK_PYTHON}" "${SCRIPT_DIR}/camera_sdk.py" >> "${LOG_FILE}" 2>&1 &
        echo $! > "${PID_FILE}"
        # The daemon boots with the stream off and waits for the control
        # topic; -w 1 makes ros2 wait for the daemon's subscription.
        local tries=0
        until sdk_send on; do
            tries=$((tries + 1))
            if (( tries >= 5 )); then
                fail_with_log "Could not reach the camera daemon control topic."
            fi
            sleep 1
        done
        sdk_wait_state on "${SDK_TIMEOUT}"
    fi
    echo "[INFO] Head camera is on (pid $(cat "${PID_FILE}")).$(detector_note)"
}

sdk_stop() {
    if ! sdk_running; then
        rm -f "${PID_FILE}"
        echo "[INFO] No camera daemon is running."
        return 0
    fi
    if tail -n 50 "${LOG_FILE}" 2>/dev/null | grep -E 'streaming (on|off)' | tail -n 1 | grep -qF "${SDK_OFF_MARKER}"; then
        echo "[INFO] Camera stream is already off (daemon pid $(cat "${PID_FILE}") stays resident)."
        return 0
    fi
    echo "[INFO] Closing the USB stream; the daemon stays resident for a fast reopen.$(detector_note)"
    sdk_send off || fail_with_log "Could not reach the camera daemon control topic."
    sdk_wait_state off 15
    echo "[INFO] USB stream bandwidth released; reopen any time with: $0 start"
}

sdk_status() {
    if ! sdk_running; then
        echo "[INFO] Camera daemon is not running."
        return 0
    fi
    if sdk_stream_on; then
        echo "[INFO] Camera daemon is running (pid $(cat "${PID_FILE}")), stream on."
    else
        echo "[INFO] Camera daemon is running (pid $(cat "${PID_FILE}")), stream off (USB bandwidth released)."
    fi
}

ros_start() {
    if [[ ! -f "${ROOT_DIR}/posture_recognition/config/pose_3d_config.yaml" ]]; then
        echo "[ERROR] Detection config not found; the camera profile comes from it." >&2
        exit 1
    fi
    if alive "${PID_FILE}" && [[ "$(cmdline "$(cat "${PID_FILE}")")" == *camera_session.py* ]]; then
        echo "[INFO] Camera session already running (pid $(cat "${PID_FILE}")); nothing to do."
        return 0
    fi
    rm -f "${PID_FILE}"
    mkdir -p "${RUN_DIR}" && chmod 700 "${RUN_DIR}"
    : > "${LOG_FILE}"
    source_ros
    echo "[INFO] Starting head camera via realsense2_camera (profile switch may restart the driver); log: ${LOG_FILE}"
    nohup /usr/bin/python3 "${SCRIPT_DIR}/camera_session.py" --mode detection -- \
        sleep infinity >> "${LOG_FILE}" 2>&1 &
    echo $! > "${PID_FILE}"
    local deadline=$(( $(date +%s) + ROS_TIMEOUT ))
    while (( $(date +%s) < deadline )); do
        if ! alive "${PID_FILE}"; then
            fail_with_log "Camera preparation exited early."
        fi
        if tail -n 3 "${LOG_FILE}" 2>/dev/null | grep -qF "${ROS_READY_MARKER}"; then
            echo "[INFO] Head camera is ready (pid $(cat "${PID_FILE}")).$(detector_note)"
            return 0
        fi
        if tail -n 3 "${LOG_FILE}" 2>/dev/null | grep -qF "${ROS_ERROR_MARKER}"; then
            kill -INT "$(cat "${PID_FILE}")" 2>/dev/null || true
            fail_with_log "Camera preparation failed."
        fi
        sleep 1
    done
    kill -INT "$(cat "${PID_FILE}")" 2>/dev/null || true
    fail_with_log "Timed out after ${ROS_TIMEOUT}s waiting for the camera."
}

ros_stop() {
    if ! alive "${PID_FILE}"; then
        rm -f "${PID_FILE}"
        echo "[INFO] No camera session is running."
        return 0
    fi
    local pid
    pid=$(cat "${PID_FILE}")
    if [[ "$(cmdline "${pid}")" != *camera_session.py* ]]; then
        echo "[ERROR] Stale pid file ${PID_FILE} (pid ${pid} is not camera_session.py); removing it." >&2
        rm -f "${PID_FILE}"
        exit 1
    fi
    echo "[INFO] Stopping camera session (pid ${pid}); the previous configuration will be restored.$(detector_note)"
    kill -INT "${pid}"
    local waited=0
    while kill -0 "${pid}" 2>/dev/null && (( waited < 60 )); do
        sleep 0.5
        waited=$((waited + 1))
    done
    if kill -0 "${pid}" 2>/dev/null; then
        fail_with_log "Camera session did not exit after 30s; if it was force killed, run scripts/restore_camera.sh."
    fi
    rm -f "${PID_FILE}"
    echo "[INFO] Camera stopped; the previous configuration was restored."
}

ros_status() {
    if alive "${PID_FILE}" && [[ "$(cmdline "$(cat "${PID_FILE}")")" == *camera_session.py* ]]; then
        echo "[INFO] Camera session is running (pid $(cat "${PID_FILE}"))."
    else
        echo "[INFO] Camera session is not running."
    fi
}

case "${1:-}" in
    start)
        if [[ "${DRIVER}" == sdk ]]; then sdk_start; else ros_start; fi ;;
    stop)
        if [[ "${DRIVER}" == sdk ]]; then sdk_stop; else ros_stop; fi ;;
    status)
        if [[ "${DRIVER}" == sdk ]]; then sdk_status; else ros_status; fi ;;
    *)
        echo "Usage: $0 start|stop|status   (CAMERA_DRIVER=sdk|ros, default sdk)" >&2
        exit 2 ;;
esac
