#!/usr/bin/env bash
# Detector model load/unload, separated from camera control.
#   start   Load the YOLO/POLAR models and run the 3D posture node in the
#           background until `stop`.
#   stop    Unload the models by stopping the node. The camera is left
#           running; stop it separately with scripts/camera.sh.
#   status  Report whether the node is running.
# The head camera must already be up before `start`: run
# ./scripts/camera.sh start first.
# Usage: ./scripts/model.sh start|stop|status [start_3d.sh arguments...]
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROS_SETUP="${POSE_ROS_SETUP:-/opt/ros/humble/setup.bash}"

RUN_DIR="${TMPDIR:-/tmp}/person-recognition-ctl-$(id -u)"
PID_FILE="${RUN_DIR}/model.pid"
LOG_FILE="${RUN_DIR}/model.log"
READY_MARKER="Node startup complete"
ERROR_MARKER="[ERROR]"
TIMEOUT=120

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

cmd_start() {
    if alive "${PID_FILE}" && [[ "$(cmdline "$(cat "${PID_FILE}")")" == *pose_classifier_3d_ros.py* ]]; then
        echo "[INFO] Detector already running (pid $(cat "${PID_FILE}")); nothing to do."
        return 0
    fi
    rm -f "${PID_FILE}"
    if [[ ! -f "${ROS_SETUP}" ]]; then
        echo "[ERROR] ROS 2 environment not found: ${ROS_SETUP}" >&2
        exit 1
    fi
    mkdir -p "${RUN_DIR}" && chmod 700 "${RUN_DIR}"
    : > "${LOG_FILE}"
    echo "[INFO] Loading models and starting the detector; log: ${LOG_FILE}"
    # start_3d.sh sources ROS, checks the head camera topics, then `exec`s the
    # python node, so the recorded pid stays valid for the whole lifetime.
    # setsid makes the node a process-group leader so `stop` can also reap
    # the face recognition worker if graceful shutdown fails.
    nohup setsid bash "${ROOT_DIR}/posture_recognition/scripts/start_3d.sh" "$@" \
        >> "${LOG_FILE}" 2>&1 &
    echo $! > "${PID_FILE}"
    local deadline=$(( $(date +%s) + TIMEOUT ))
    while (( $(date +%s) < deadline )); do
        if ! alive "${PID_FILE}"; then
            fail_with_log "Detector exited early (is the head camera running? Try ./scripts/camera.sh start)."
        fi
        if tail -n 3 "${LOG_FILE}" 2>/dev/null | grep -qF "${READY_MARKER}"; then
            echo "[INFO] Detector is ready (pid $(cat "${PID_FILE}"))."
            echo "[INFO] Results: /pose_classifier_3d/results and /person_identity_locations"
            echo "[INFO] Unload the models later with: ./scripts/model.sh stop"
            return 0
        fi
        if tail -n 3 "${LOG_FILE}" 2>/dev/null | grep -qF "${ERROR_MARKER}"; then
            kill -INT "$(cat "${PID_FILE}")" 2>/dev/null || true
            fail_with_log "Detector startup failed."
        fi
        sleep 1
    done
    kill -INT "$(cat "${PID_FILE}")" 2>/dev/null || true
    fail_with_log "Timed out after ${TIMEOUT}s waiting for model loading."
}

cmd_stop() {
    if ! alive "${PID_FILE}"; then
        rm -f "${PID_FILE}"
        echo "[INFO] No detector is running."
        return 0
    fi
    local pid
    pid=$(cat "${PID_FILE}")
    if [[ "$(cmdline "${pid}")" != *pose_classifier_3d_ros.py* ]]; then
        echo "[ERROR] Stale pid file ${PID_FILE} (pid ${pid} is not pose_classifier_3d_ros.py); removing it." >&2
        rm -f "${PID_FILE}"
        exit 1
    fi
    echo "[INFO] Stopping detector (pid ${pid}); models will be unloaded."
    kill -INT "${pid}"
    local waited=0
    while kill -0 "${pid}" 2>/dev/null && (( waited < 60 )); do
        sleep 0.5
        waited=$((waited + 1))
    done
    if kill -0 "${pid}" 2>/dev/null; then
        echo "[WARN] Graceful shutdown timed out; sending SIGTERM to the process group." >&2
        kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
        waited=0
        while kill -0 "${pid}" 2>/dev/null && (( waited < 20 )); do
            sleep 0.5
            waited=$((waited + 1))
        done
    fi
    if kill -0 "${pid}" 2>/dev/null; then
        echo "[WARN] Still alive; sending SIGKILL to the process group." >&2
        kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
    fi
    rm -f "${PID_FILE}"
    echo "[INFO] Detector stopped and models unloaded. The camera is still running; stop it with: ./scripts/camera.sh stop"
}

cmd_status() {
    if alive "${PID_FILE}" && [[ "$(cmdline "$(cat "${PID_FILE}")")" == *pose_classifier_3d_ros.py* ]]; then
        echo "[INFO] Detector is running (pid $(cat "${PID_FILE}"))."
    else
        echo "[INFO] Detector is not running."
    fi
}

CMD="${1:-}"
shift || true
case "${CMD}" in
    start) cmd_start "$@" ;;
    stop) cmd_stop ;;
    status) cmd_status ;;
    *) echo "Usage: $0 start|stop|status [start_3d.sh arguments...]" >&2; exit 2 ;;
esac
