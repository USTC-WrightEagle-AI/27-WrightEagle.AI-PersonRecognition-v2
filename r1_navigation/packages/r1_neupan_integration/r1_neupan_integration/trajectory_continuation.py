"""State and provenance for revalidating an existing NeuPAN control horizon.

No ROS and no publication: the caller owns worker isolation, fresh scan/pose
validation, command authority, cancellation and the final actuator boundary.
"""
from dataclasses import dataclass
import math
import time
import threading
import numpy as np

def motion_reversal_knots(linear_controls):
    """Control knots marking a change between meaningful travel directions."""
    linear = np.asarray(linear_controls)
    moving = np.flatnonzero(np.abs(linear) > .02)
    return moving[1:][linear[moving[1:]] * linear[moving[:-1]] < 0.]


@dataclass(frozen=True)
class Continuation:
    context: tuple
    plan_request_id: int
    validation_scan_counter: int
    plan_started_monotonic: float
    scan_received_monotonic: float
    pose_received_monotonic: float
    validation_started_monotonic: float
    validated_monotonic: float
    linear_x: float
    angular_z: float
    minimum_distance_m: float | None
    phase_valid_until: float | None = None

class TrajectoryContinuation:
    """Keep original plan time fixed and demand a strictly newer scan."""
    def __init__(self, planner, clock=time.monotonic):
        self.planner = planner
        self.clock = clock
        self._lock = threading.Lock()
        self.clear()

    def clear(self):
        with self._lock:
            self._plan = None
            self._last_scan = -1

    def install(self, *, context, request_id, scan_counter, started_monotonic, controls, reference_states=None):
        a = np.asarray(controls, dtype=np.float64)
        if (not isinstance(context, tuple) or not context or
                type(request_id) is not int or request_id < 1 or
                type(scan_counter) is not int or scan_counter < 1 or
                not math.isfinite(started_monotonic) or started_monotonic <= 0 or
                a.ndim != 2 or a.shape[0] != 2 or a.shape[1] < 1 or
                not np.isfinite(a).all()):
            raise ValueError("invalid_continuation_plan")
        ref = None if reference_states is None else np.asarray(reference_states, dtype=np.float64)
        if ref is not None and (ref.shape != (3, a.shape[1] + 1) or not np.isfinite(ref).all()):
            raise ValueError("invalid_continuation_reference_states")
        switches = motion_reversal_knots(a[0])
        with self._lock:
            self._plan = (context, request_id, float(started_monotonic), a.copy(),
                          None if ref is None else ref.copy(), switches)
            self._last_scan = scan_counter

    def validate(self, **kwargs):
        return self.validate_detailed(**kwargs)[0]

    def validate_detailed(self, *, context, scan_counter, scan_received_monotonic,
                          pose_received_monotonic, now, input_timeout, state, points,
                          point_heights=None, point_scope=None, witness_out=None, measured_velocity=None, point_error=None,
                          terminal=False):
        with self._lock:
            plan = self._plan
            if plan is None or context != plan[0]:
                return None, "unavailable"
            if (type(scan_counter) is not int or scan_counter <= self._last_scan or
                    not all(math.isfinite(x) for x in (scan_received_monotonic,
                        pose_received_monotonic, now, input_timeout)) or input_timeout <= 0 or
                    scan_received_monotonic <= plan[2] or pose_received_monotonic <= 0 or
                    scan_received_monotonic > now or pose_received_monotonic > now or
                    now - scan_received_monotonic > input_timeout or
                    now - pose_received_monotonic > input_timeout or now < plan[2]):
                return None, "unavailable"
            # Failed revalidation cannot be replayed under the same scan identity.
            self._last_scan = scan_counter
        started = self.clock()
        # A certificate cannot outlive its oldest observation. Checking past
        # that instant rejects future motion which the certificate can never
        # authorize and causes unnecessary stops while the solver replans.
        duration = min(scan_received_monotonic, pose_received_monotonic) + input_timeout - now
        if duration <= 0.:
            return None, "unavailable"
        elapsed = now - plan[2]
        step = self.planner.dt
        knot = int(elapsed / step)
        switches = plan[5]
        phase_valid_until = None
        if switches.size and knot < plan[3].shape[1]:
            upcoming = switches[switches > knot]
            if upcoming.size:
                phase_valid_until = plan[2] + float(upcoming[0]) * step
                duration = min(duration, phase_valid_until - now)
        after_reversal = bool(np.any(switches <= knot))
        if knot < plan[3].shape[1] and (terminal or after_reversal):
            reference = plan[4]
            if reference is None or measured_velocity is None:
                return None, "motion_phase_unverified"
            pose = np.asarray(state, dtype=float).reshape(3)
            velocity = np.asarray(measured_velocity, dtype=float).reshape(2)
            fraction = elapsed / step - knot
            heading_step = reference[2, knot + 1] - reference[2, knot]
            expected = reference[:, knot] + fraction * (reference[:, knot + 1] - reference[:, knot])
            expected[2] = reference[2, knot] + fraction * math.atan2(math.sin(heading_step), math.cos(heading_step))
            heading_error = float(pose[2] - expected[2])
            axes = slice(None) if terminal else slice(0, 1)
            if (not np.isfinite(velocity).all()
                    or np.linalg.norm(pose[:2] - expected[:2]) > self.planner.ipath.close_threshold
                    or abs(math.atan2(math.sin(heading_error), math.cos(heading_error))) >
                    self.planner.ipath.terminal_bearing_tolerance
                    or np.any(np.abs(velocity[axes] - plan[3][axes, knot]) >
                              self.planner.robot.acce_bound.ravel()[axes] + 1.e-6)):
                return None, "motion_phase_unverified"
        if duration <= 0.:
            return None, "motion_phase_unverified"
        witness = {} if witness_out is not None else None
        certified = {}
        result, reason = self.planner.validate_remaining_trajectory(
            state, plan[3], elapsed, points, with_reason=True, duration_sec=duration,
            **({"point_heights": point_heights} if point_heights is not None else {}),
            **({"point_scope": point_scope} if point_scope is not None else {}),
            **({"point_error": point_error} if point_error is not None else {}),
            **({"terminal": True, "certified_duration": certified} if terminal else {}),
            **({"witness_out": witness} if witness is not None else {}))
        if "seconds" in certified:
            cutoff = now + certified["seconds"]
            phase_valid_until = cutoff if phase_valid_until is None else min(phase_valid_until, cutoff)
        finished = now + max(0.0, self.clock() - started)
        with self._lock:
            # Cancellation, replacement or a newer scan invalidates in-flight
            # results. The publisher must recheck authority at its own boundary.
            if self._plan is not plan or self._last_scan != scan_counter:
                return None, "unavailable"
        # Validation time cannot refresh input timestamps or extend the
        # original trajectory horizon; proofs cover their entire freshness period.
        if result is None:
            if witness and reason == "obstacle_conflict":
                witness_out.update(witness)
            return None, reason
        if (finished - scan_received_monotonic > input_timeout or
                finished - pose_received_monotonic > input_timeout or
                (phase_valid_until is None and finished - plan[2] >= plan[3].shape[1] * step)):
            return None, "unavailable"
        action, minimum = result
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.size != 2 or not np.isfinite(action).all():
            raise ValueError("invalid_validated_continuation")
        if minimum is not None and not math.isfinite(minimum):
            raise ValueError("invalid_continuation_distance")
        return (Continuation(context, plan[1], scan_counter, plan[2],
                            float(scan_received_monotonic), float(pose_received_monotonic),
                            float(now), float(finished), float(action[0]), float(action[1]), minimum,
                            phase_valid_until), "validated")


def make_trajectory_proof(parent_source, continuation, sequence, published_monotonic):
    """Describe a real, newly validated trajectory knot without changing plan time."""
    from .execution_protocol import validate_source
    if type(sequence) is not int or sequence < 1:
        raise ValueError("invalid_trajectory_proof_sequence")
    source = validate_source(parent_source, published_monotonic)
    fields = ("authority_boot_id", "controller_boot_id", "navigation_attempt_id",
              "worker_boot_id", "worker_generation", "path_version", "goal_version")
    context = tuple(source[k] for k in fields)
    if continuation.context != context or continuation.plan_request_id != source["request_id"]:
        raise ValueError("trajectory_proof_parent_mismatch")
    if (continuation.plan_started_monotonic != source["planner_result_monotonic"] or
            continuation.validation_scan_counter <= source["scan_counter"] or
            continuation.scan_received_monotonic <= continuation.plan_started_monotonic or
            not (continuation.scan_received_monotonic <= continuation.validation_started_monotonic <=
                 continuation.validated_monotonic <= published_monotonic) or
            continuation.pose_received_monotonic > continuation.validation_started_monotonic):
        raise ValueError("invalid_trajectory_proof_times")
    proof = {key:source[key] for key in fields}
    proof.update(schema="r1_neupan_trajectory_proof_v1", sequence=sequence,
        parent_request_id=source["request_id"], parent_cycle_id=source["cycle_id"],
        parent_scan_counter=source["scan_counter"], scan_counter=continuation.validation_scan_counter,
        plan_started_monotonic=continuation.plan_started_monotonic,
        scan_receive_monotonic=continuation.scan_received_monotonic,
        pose_receive_monotonic=continuation.pose_received_monotonic,
        validation_started_monotonic=continuation.validation_started_monotonic,
        validated_monotonic=continuation.validated_monotonic,
        published_monotonic=float(published_monotonic), valid=True,
        command=dict(linear_x=continuation.linear_x, angular_z=continuation.angular_z))
    if continuation.phase_valid_until is not None:
        # A delayed cutoff still revokes any older, longer proof. The receiver
        # may record the newer scan but can only execute before this cutoff.
        if (not math.isfinite(continuation.phase_valid_until) or
                continuation.phase_valid_until <= continuation.validation_started_monotonic):
            raise ValueError("invalid_continuation_phase")
        proof["phase_valid_until"] = continuation.phase_valid_until
    return proof


def make_trajectory_rejection(parent_source, event, sequence, published_monotonic):
    """Revoke a previously validated continuation after a newer failed scan."""
    from .execution_protocol import validate_source
    source = validate_source(parent_source, published_monotonic)
    if (type(sequence) is not int or sequence < 1 or event.get("result") is not None or
            type(event.get("scan_counter")) is not int or event["scan_counter"] <= source["scan_counter"]):
        raise ValueError("invalid_trajectory_rejection")
    keys = ("scan_receive_monotonic", "pose_receive_monotonic",
            "validation_started_monotonic", "validated_monotonic")
    if any(type(event.get(k)) not in (int, float) or not math.isfinite(event[k]) for k in keys):
        raise ValueError("invalid_trajectory_rejection_times")
    scan, pose, started, done = (float(event[k]) for k in keys)
    if not (source["planner_result_monotonic"] < scan <= started <= done <= published_monotonic and
            0 < pose <= started):
        raise ValueError("invalid_trajectory_rejection_times")
    fields = ("authority_boot_id", "controller_boot_id", "navigation_attempt_id",
              "worker_boot_id", "worker_generation", "path_version", "goal_version")
    proof = {key:source[key] for key in fields}
    proof.update(schema="r1_neupan_trajectory_proof_v1", sequence=sequence,
        parent_request_id=source["request_id"], parent_cycle_id=source["cycle_id"],
        parent_scan_counter=source["scan_counter"], scan_counter=event["scan_counter"],
        plan_started_monotonic=source["planner_result_monotonic"],
        scan_receive_monotonic=scan, pose_receive_monotonic=pose,
        validation_started_monotonic=started, validated_monotonic=done,
        published_monotonic=float(published_monotonic), valid=False)
    return proof
