"""Background projection of timestamp-aligned arm obstacle observations."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import threading
import time
import numpy as np
from .obstacle_cloud import decode_xyz_timestamps, project_cloud_to_world, project_scan_to_world


@dataclass(frozen=True)
class _Frame:
    sequence: int
    message: object
    stamp_ns: int
    received: float
    queued: float
    ready_at: float


class LatestArmObstacleScenes:
    """Read-only sensor processing. Never publishes or commands motion."""
    def __init__(self, lookup, bin_ns=5_000_000, max_span_ns=200_000_000, on_ready=None, *,
                 with_origins=False):
        self.lookup=lookup
        self.with_origins = with_origins
        self.bin_ns=int(bin_ns)
        self.max_span_ns=int(max_span_ns)
        self._lock=threading.Lock()
        self._work = threading.Condition(self._lock)
        self._stopped=False
        self._pending = {kind: deque(maxlen=3) for kind in ("front", "rear")}
        self._on_ready = on_ready
        self._preferred_stamps = None
        self._results={}
        self._history = {kind: deque(maxlen=8) for kind in ("front", "rear")}
        self._errors={}
        self._sequence=0
        # Transform lookup and projection for front clouds must not hold up
        # the matching rear scan. Only publish completed immutable snapshots.
        self._threads = [threading.Thread(target=self._run, args=(kind,),
                                          name=f"arm-obstacle-{kind}", daemon=True)
                         for kind in self._pending]
        for thread in self._threads:
            thread.start()

    def submit(self, kind, message, received_monotonic=None):
        if kind not in ("front","rear"):
            raise ValueError("unknown obstacle sensor")
        now = time.monotonic()
        received = now if received_monotonic is None else float(received_monotonic)
        try:
            stamp = message.header.stamp
            stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return False
        with self._work:
            if self._stopped:
                return False
            self._sequence += 1
            self._pending[kind].append(_Frame(self._sequence, message, stamp_ns, received, now, now))
            self._work.notify_all()
        return True

    def prioritize(self, source_stamps):
        stamps = tuple(int(stamp) for stamp in source_stamps)
        if len(stamps) != len(self._pending):
            return
        with self._work:
            if self._stopped or (self._preferred_stamps is not None and
                    min(stamps) < min(self._preferred_stamps)):
                return
            if stamps == self._preferred_stamps:
                return
            self._preferred_stamps = stamps
            self._work.notify_all()

    def snapshot(self, source_stamps=None, *, exact=False, share_points=False):
        with self._lock:
            selected = {} if exact else dict(self._results)
            if source_stamps is not None:
                for kind, stamp in zip(("front", "rear"), source_stamps):
                    for item in reversed(self._history[kind]):
                        if item["stamp_ns"] == stamp:
                            selected[kind] = item
                            break
            return {kind: {**item, "points": item["points"] if share_points else item["points"].copy()}
                    for kind, item in selected.items()}

    def visibility_window(self, source_stamps, max_age_ns):
        """Use immutable samples anchored to an exact fused acquisition."""
        with self._lock:
            matches = {
                kind: [item for item in self._history[kind]
                       if 0 <= stamp - item["stamp_ns"] <= max_age_ns]
                for kind, stamp in zip(("front", "rear"), source_stamps)
            }
            if not any(any(item["stamp_ns"] == stamp for item in matches[kind])
                       for kind, stamp in zip(("front", "rear"), source_stamps)):
                return {}
            # Projection can complete out of order. Only use samples at or
            # before the scan that was actually accepted by fusion.
            return {kind: tuple(sorted(items, key=lambda item: item["stamp_ns"]))
                    for kind, items in matches.items() if items}

    def close(self):
        with self._work:
            self._stopped = True
            self._work.notify_all()
        deadline = time.monotonic() + 1.
        for thread in self._threads:
            thread.join(timeout=max(0., deadline - time.monotonic()))
        return not any(thread.is_alive() for thread in self._threads)

    def _project(self, kind, sequence, message, received):
        frame = str(message.header.frame_id)
        if not frame:
            raise ValueError("missing sensor frame")
        lookup = lambda stamp: self.lookup(frame, stamp)
        header = int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)
        if kind == "front":
            xyz, stamps, _, source_indices = decode_xyz_timestamps(message, with_source_indices=True)
            projected = project_cloud_to_world(
                xyz, stamps, header, self.bin_ns, self.max_span_ns, lookup,
                with_origins=self.with_origins)
        else:
            *projected, source_indices = project_scan_to_world(
                message, self.bin_ns, self.max_span_ns, lookup,
                with_source_indices=True, with_origins=self.with_origins)
            if not self.with_origins:
                projected = projected[0]
        world, origins = projected if self.with_origins else (projected, None)
        world.setflags(write=False)
        source_indices.setflags(write=False)
        if origins is not None:
            origins.setflags(write=False)
        return dict(sequence=sequence, stamp_ns=header, received_monotonic=received,
                    processed_monotonic=time.monotonic(), points=world, source_indices=source_indices,
                    ray_origins=origins)

    def _run(self, kind):
        queue = self._pending[kind]
        sensor_index = ("front", "rear").index(kind)
        while True:
            with self._work:
                while not self._stopped:
                    now = time.monotonic()
                    ready = [sample for sample in queue if sample.ready_at <= now]
                    if ready:
                        preferred = (None if self._preferred_stamps is None
                                     else self._preferred_stamps[sensor_index])
                        sample = max(ready, key=lambda item: (item.stamp_ns == preferred, item.sequence))
                        queue.remove(sample)
                        break
                    next_retry = min((sample.ready_at for sample in queue), default=None)
                    self._work.wait(None if next_retry is None else next_retry - now)
                else:
                    return
                if any(item["stamp_ns"] == sample.stamp_ns for item in self._history[kind]):
                    continue
            try:
                item = self._project(kind, sample.sequence, sample.message, sample.received)
            except Exception as exc:
                with self._work:
                    self._errors[kind] = type(exc).__name__ + ":" + str(exc)
                    # Retry a TF miss without changing the observation time.
                    now = time.monotonic()
                    if (not isinstance(exc, (ValueError, TypeError, OverflowError)) and
                            now - sample.queued < .10):
                        pending = sorted((*queue, replace(sample, ready_at=now + .015)),
                                         key=lambda frame: frame.sequence)
                        queue.clear()
                        queue.extend(pending[-queue.maxlen:])
                continue
            with self._work:
                if self._stopped:
                    return
                old = self._results.get(kind)
                self._history[kind].append(item)
                if old is None or item["stamp_ns"] > old["stamp_ns"]:
                    self._results[kind] = item
            if self._on_ready is not None:
                self._on_ready()
