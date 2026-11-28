"""Latest-only route trial in a low-priority process. It cannot issue commands."""
from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
import math
import numpy as np


def _route_progress(path, poses, proximity):
    """Require sustained progress along a continuous part of the candidate."""
    xy = np.asarray(path[:2], dtype=float).T
    spans = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cumulative = np.r_[0., np.cumsum(spans)]
    epsilon = 1.e-4

    def project(pose):
        best = (float("inf"), 0., 0)
        for i, span in enumerate(spans):
            if span <= 1.e-9:
                continue
            delta = xy[i + 1] - xy[i]
            t = float(np.clip(np.dot(pose[:2, 0] - xy[i], delta) / (span * span), 0., 1.))
            distance = float(np.linalg.norm(pose[:2, 0] - (xy[i] + t * delta)))
            if distance < best[0]:
                best = (distance, cumulative[i] + t * span, i)
        return best

    projections = [project(pose) for pose in poses]
    first = projections[0]
    advances = 0
    progressed = False
    for previous, current, before, after in zip(projections, projections[1:], poses, poses[1:]):
        change = current[1] - previous[1]
        travel = float(np.linalg.norm(after[:2] - before[:2]))
        # An offset trajectory can cross a corner's nearest-segment boundary:
        # the projected arc then jumps despite continuous physical movement.
        # Never skip segments, and bound that jump by the two lateral offsets
        # as well as the robot's displacement.
        if (abs(current[2] - previous[2]) > 1 or
                abs(change) > travel + previous[0] + current[0] + epsilon):
            return False
        if change > epsilon:
            advances += 1
            progressed = True
        elif progressed and change < -epsilon:
            return False
    if (advances >= 2 and projections[-1][1] > first[1] + epsilon and
            projections[-1][0] <= first[0] + proximity):
        return True

    # Only a repeated-position segment is an explicit rotation. It must be
    # reached locally, and its error must decrease over multiple samples.
    for i, span in enumerate(spans):
        if (span > 1.e-9 or np.linalg.norm(poses[0][:2, 0] - xy[i]) > proximity or
                (np.isfinite(first[0]) and abs(first[1] - cumulative[i]) > proximity)):
            continue
        target = float(path[2, i + 1])
        errors = [abs(math.atan2(math.sin(target - p[2, 0]), math.cos(target - p[2, 0])))
                  for p in poses]
        changes = [a - b for a, b in zip(errors, errors[1:])]
        if (sum(change > epsilon for change in changes) >= 2 and
                all(change >= -epsilon for change in changes) and
                errors[-1] < errors[0] - epsilon):
            return True
    return False


def _trajectory_progress(planner, path, state, info):
    controls = info["vel_tensor"].detach().cpu().numpy()
    poses = [state.copy()]
    for velocity in controls.T:
        poses.append(planner.ipath.motion_predict_model(
            poses[-1], velocity[:, None], planner.robot.L, planner.dt))
    return _route_progress(path, poses, planner.ipath.close_threshold)


def _probe_progress(planner, path, state, points, measured, heights, scope):
    from .n1_15_whole_core import _probe_route
    return _probe_route(planner, path, state, points, measured, heights, scope,
                        progress=_trajectory_progress)


def _run(conn, config_path, checkpoint_path, pan, receding):
    try:
        os.nice(8)
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from .arm_geometry_snapshot import ArmGeometrySnapshot
        from .n1_15_whole_core import _build_planner

        planner = _build_planner(config_path, checkpoint_path, pan, receding)
        planner.ipath.loop = False
        conn.send(True)
        while True:
            job = conn.recv()
            if job is None:
                return
            context, preview_id, received, timeout, inputs = job
            valid = False
            if time.monotonic() - received < timeout:
                path, state, points, measured, heights, scope, geometry = inputs
                try:
                    if geometry is None:
                        planner.clear_dynamic_geometry()
                    else:
                        now = time.monotonic()
                        snapshot = ArmGeometrySnapshot.decode(
                            geometry["snapshot"], geometry["received_monotonic"])
                        previous = geometry.get("previous_snapshot")
                        previous = None if previous is None else ArmGeometrySnapshot.decode(
                            previous, geometry["received_monotonic"])
                        age = geometry["source_age_sec"] + max(0., now - geometry["created_monotonic"])
                        planner.set_dynamic_geometry(snapshot.planner_components(previous),
                            source_age_sec=age, chassis_height=geometry["chassis_height"])
                    valid = _probe_progress(planner, path, state, points, measured, heights, scope)
                except (ValueError, RuntimeError, KeyError):
                    pass
            finished = time.monotonic()
            conn.send((context, preview_id, received, finished) if valid and finished - received < timeout else None)
    except (EOFError, OSError):
        pass
    finally:
        conn.close()


class RoutePreviewWorker:
    """Isolate planner state and coalesce requests without delaying active results."""

    def __init__(self, config_path, checkpoint_path, pan, receding, on_ready, on_error):
        ctx = mp.get_context("spawn")
        self._pipe, child = ctx.Pipe()
        self._process = ctx.Process(target=_run, name="r1-neupan-route-preview",
            args=(child, config_path, checkpoint_path, pan, receding), daemon=True)
        self._process.start()
        child.close()
        self._on_ready = on_ready
        self._on_error = on_error
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._closed = threading.Event()
        self._pending = None
        self._thread = threading.Thread(target=self._io, name="r1-neupan-route-preview-io", daemon=True)
        self._thread.start()

    def submit(self, context, preview_id, received, timeout, inputs):
        with self._lock:
            if self._closed.is_set():
                return
            self._pending = (context, preview_id, received, timeout, inputs)
        self._wake.set()

    def _receive(self):
        while not self._closed.is_set():
            if self._pipe.poll(.05):
                return self._pipe.recv()
            if not self._process.is_alive():
                raise RuntimeError("route_preview_worker_exited")
        return None

    def _io(self):
        try:
            if self._receive() is not True:
                return
            while not self._closed.is_set():
                self._wake.wait()
                self._wake.clear()
                with self._lock:
                    job, self._pending = self._pending, None
                if self._closed.is_set():
                    return
                if job is None or time.monotonic() - job[2] >= job[3]:
                    continue
                self._pipe.send(job)
                result = self._receive()
                if result is not None and not self._closed.is_set():
                    self._on_ready(*result)
        except (OSError, EOFError, RuntimeError) as exc:
            if not self._closed.is_set():
                self._on_error(exc)

    def close(self):
        self._closed.set()
        self._wake.set()
        self._thread.join(timeout=.3)
        if self._thread.is_alive():
            self._process.terminate()
            self._thread.join(timeout=1.)
        elif self._process.is_alive():
            try:
                self._pipe.send(None)
            except (EOFError, OSError):
                pass
        self._process.join(timeout=.5)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=1.)
        self._pipe.close()
