"""Isolated latest-scene NeuPAN trajectory revalidator. It never publishes ROS.

The caller must separately check execution authority at publication time.
"""
from dataclasses import asdict
import copy
import multiprocessing as mp
import os
from multiprocessing.connection import wait
import socket
import threading
import time
import numpy as np

from .obstacle_scene import describe_obstacle_witness


def _result_is_relevant(message, epoch, latest_sequence, completed_sequence):
    """Accept completed evidence for the installed plan, even with pending work."""
    sequence=message.get("sequence",0)
    if message.get("epoch")!=epoch or sequence<=completed_sequence:
        return False
    return sequence <= latest_sequence


def _run(conn, config_path, checkpoint_path):
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from .n1_15_whole_core import _build_planner
        from .trajectory_continuation import TrajectoryContinuation
        planner = _build_planner(config_path, checkpoint_path, {}, None)
        engine = TrajectoryContinuation(planner)
        installed = None
        conn.send({"type": "ready"})
        while True:
            job = conn.recv()
            worker_received = time.monotonic()
            if job is None:
                return
            try:
                plan = job["plan"]
                key = (job["epoch"], plan["request_id"])
                if key != installed:
                    engine.install(**plan)
                    installed = key
                scene = dict(job["scene"])
                geometry = scene.pop("geometry", None)
                sources = scene.pop("point_sources", ())
                if geometry is not None:
                    from .arm_geometry_snapshot import ArmGeometrySnapshot
                    snapshot = ArmGeometrySnapshot.decode(
                        geometry["snapshot"], geometry["received_monotonic"])
                    previous_data = geometry.get("previous_snapshot")
                    previous_snapshot = (None if previous_data is None else ArmGeometrySnapshot.decode(previous_data, geometry["received_monotonic"]))
                    source_age = geometry.get("source_age_sec", 0.) + max(
                        0., time.monotonic() - geometry.get("created_monotonic", time.monotonic()))
                    planner.set_dynamic_geometry(
                        snapshot.planner_components(previous_snapshot), source_age_sec=source_age,
                        chassis_height=geometry.get("chassis_height"))
                scene["now"] = time.monotonic()
                witness = {}
                result, outcome = engine.validate_detailed(**scene, witness_out=witness)
                finished = time.monotonic()
                if witness:
                    describe_obstacle_witness(witness, sources, geometry)
                conn.send({"type": "result", "epoch": job["epoch"], "sequence": job["sequence"],
                           "request_id": plan["request_id"],
                           "result": None if result is None else asdict(result), "outcome": outcome,
                           "conflict_witness": witness or None,
                           "scan_counter": scene["scan_counter"],
                           "scan_receive_monotonic": scene["scan_received_monotonic"],
                           "pose_receive_monotonic": scene["pose_received_monotonic"],
                           "validation_started_monotonic": scene["now"],
                           "validated_monotonic": finished,
                           "latency_trace": (dict(job["latency_trace"], worker_received=worker_received,
                                                  validation_finished=finished)
                                             if "latency_trace" in job else None)})
            except Exception as exc:
                conn.send({"type": "error", "epoch": job["epoch"], "sequence": job["sequence"],
                           "request_id": job["plan"]["request_id"],
                           "error": type(exc).__name__ + ": " + str(exc)})
    except BaseException as exc:
        try: conn.send({"type": "fatal", "error": type(exc).__name__ + ": " + str(exc)})
        except Exception: pass
    finally:
        conn.close()


class ContinuationWorker:
    """One validator process, with at most one pending scene per scheduled plan."""

    def __init__(self, config_path, checkpoint_path, on_result=None):
        ctx = mp.get_context("spawn")
        self._parent, child = ctx.Pipe()
        self._process = ctx.Process(
            target=_run, args=(child, str(config_path), str(checkpoint_path)), daemon=True)
        self._process.start()
        child.close()
        self._lock = threading.Lock()
        self._epoch = 0
        self._sequence = 0
        self._plans = {}
        self._pending = {}
        self._events = {}
        self._completed = {}
        self._closed = False
        self._ready = False
        self._failure = None
        self._on_result = on_result
        self._trace_enabled = os.environ.get("R1_CONTINUATION_LATENCY_TRACE") == "1"
        self._wake_read, self._wake_write = socket.socketpair()
        self._wake_read.setblocking(False)
        self._wake_write.setblocking(False)
        self._thread = threading.Thread(target=self._io, daemon=True)
        self._thread.start()

    def install(self, *, context, request_id, scan_counter, started_monotonic, controls, retain=(), reference_states=None):
        plan = dict(context=tuple(context), request_id=request_id, scan_counter=scan_counter,
                    started_monotonic=started_monotonic, controls=np.asarray(controls, dtype=float).copy(),
                    reference_states=None if reference_states is None else np.asarray(reference_states, dtype=float).copy())
        with self._lock:
            if self._closed:
                raise RuntimeError("continuation_worker_closed")
            previous = set(retain)
            for key in set(self._plans) - previous:
                self._plans.pop(key, None)
                self._pending.pop(key, None)
                self._events.pop(key, None)
                self._completed.pop(key, None)
            self._epoch += 1
            self._plans[request_id] = (self._epoch, plan)
            return self._epoch

    def clear(self):
        with self._lock:
            self._plans.clear()
            self._pending.clear()
            self._events.clear()
            self._completed.clear()

    def submit(self, *, context, scan_counter, scan_received_monotonic, pose_received_monotonic,
               input_timeout, state, points, geometry=None, point_heights=None, point_scope=None,
               request_id=None, retain_pending=None, point_sources=(), priority=False, measured_velocity=None,
               point_error=None, terminal=False):
        with self._lock:
            if self._closed or self._failure or not self._plans:
                return False
            if request_id is None:
                request_id = next(reversed(self._plans))
            item = self._plans.get(request_id)
            if item is None or tuple(context) != item[1]["context"]:
                return False
            if retain_pending is not None:
                for key in set(self._pending) - set(retain_pending):
                    self._pending.pop(key, None)
            epoch, plan = item
            self._sequence += 1
            scene = dict(context=tuple(context), scan_counter=scan_counter,
                scan_received_monotonic=scan_received_monotonic, pose_received_monotonic=pose_received_monotonic,
                input_timeout=input_timeout, state=np.asarray(state, dtype=float).copy(),
                measured_velocity=None if measured_velocity is None else np.asarray(measured_velocity, dtype=float).copy(),
                points=None if points is None else np.asarray(points, dtype=float).copy(),
                geometry=copy.deepcopy(geometry), point_sources=tuple(point_sources),
                point_heights=None if point_heights is None else np.asarray(point_heights, dtype=float).copy(),
                point_scope=None if point_scope is None else np.asarray(point_scope, dtype=np.uint8).copy())
            if terminal:
                scene["terminal"] = True
            if point_error is not None:
                scene["point_error"] = np.asarray(point_error, dtype=float).copy()
            self._pending[request_id] = dict(epoch=epoch, sequence=self._sequence,
                                             plan=plan, scene=scene, priority=priority)
            if getattr(self, "_trace_enabled", False):
                self._pending[request_id]["latency_trace"] = {"scene_enqueued": time.monotonic()}
            self._wake()
            return True

    def _wake(self):
        try:
            self._wake_write.send(b"x")
        except BlockingIOError:
            pass  # Already readable; one wake covers all pending jobs.

    def snapshot(self):
        with self._lock:
            events = copy.deepcopy(self._events)
            event = max(events.values(), key=lambda value: value["sequence"], default=None)
            return dict(ready=self._ready, failure=self._failure, epoch=self._epoch,
                        sequence=self._sequence, completed_sequence=max(self._completed.values(), default=0),
                        result=None if event is None else event["result"], event=event, events=events)

    def _io(self):
        busy = False
        previous_request = None
        try:
            while not self._closed:
                ready = wait([self._parent, self._wake_read, self._process.sentinel])
                if self._wake_read in ready:
                    try:
                        while self._wake_read.recv(4096):
                            pass
                    except BlockingIOError:
                        pass
                if self._parent in ready:
                    message = self._parent.recv()
                    if message.get("latency_trace") is not None:
                        message["latency_trace"]["parent_received"] = time.monotonic()
                    notify = False
                    with self._lock:
                        kind = message.get("type")
                        if kind == "ready":
                            self._ready = True
                        elif kind == "fatal":
                            self._failure = message.get("error", "worker_failed")
                        else:
                            busy = False
                            request_id = message["request_id"]
                            item = self._plans.get(request_id)
                            if item and _result_is_relevant(
                                message, item[0], self._sequence, self._completed.get(request_id, 0)
                            ):
                                if kind == "error":
                                    self._failure = message.get("error", "validation_failed")
                                else:
                                    self._completed[request_id] = message["sequence"]
                                    # An expired or missing scene cannot erase a completed
                                    # conflict before the ROS publisher consumes it.
                                    if (message.get("outcome") in ("obstacle_conflict", "validated", "motion_phase_unverified") or
                                            request_id not in self._events):
                                        self._events[request_id] = message
                                        notify = True
                    if notify and self._on_result is not None:
                        self._on_result(message)
                if not self._process.is_alive():
                    with self._lock:
                        self._failure = self._failure or "continuation_worker_exited"
                    return
                with self._lock:
                    job = None
                    if self._ready and not busy and self._pending:
                        # Retain at most the latest job for each parent without
                        # starving the other parent during a continuous scan stream.
                        key = min(self._pending, key=lambda key: (
                            not self._pending[key]["priority"], key == previous_request,
                            self._pending[key]["sequence"]))
                        job = self._pending.pop(key)
                        previous_request = key
                        busy = True
                if job is not None:
                    if "latency_trace" in job:
                        job["latency_trace"]["parent_send_started"] = time.monotonic()
                    self._parent.send(job)
        except (EOFError, OSError, BrokenPipeError) as exc:
            with self._lock:
                self._failure = self._failure or type(exc).__name__

    def close(self):
        with self._lock:
            self._closed = True
            self._wake()
        self.clear()
        self._thread.join(timeout=.5)
        if self._thread.is_alive():
            self._process.terminate();self._thread.join(timeout=1.)
        elif self._process.is_alive():
            try:self._parent.send(None)
            except (OSError,BrokenPipeError):pass
        self._process.join(timeout=1.)
        if self._process.is_alive():self._process.terminate();self._process.join(timeout=1.)
        self._parent.close()
        self._wake_read.close()
        self._wake_write.close()
