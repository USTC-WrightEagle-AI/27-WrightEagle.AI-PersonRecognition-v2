"""Build a short NeuPAN reference from the live pose and the original goal."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from neupan.blocks.initial_path import stopping_speed
from neupan.util import WrapToPi


def goal_only(path):
    return path.shape[1] == 2 and np.array_equal(path[:3, 0], path[:3, 1])


def admissible_pose(ipath, state, goal):
    start, target = np.asarray(state[:3, 0]), np.asarray(goal[:3, 0])
    delta = target[:2] - start[:2]
    distance = float(np.linalg.norm(delta))
    if distance <= ipath.goal_xy_tolerance:
        return True
    yaw_error = abs(WrapToPi(target[2] - start[2]))
    bearing_error = abs(WrapToPi(math.atan2(delta[1], delta[0]) - start[2]))
    return (distance <= ipath.terminal_handover_distance
            and yaw_error <= ipath.terminal_heading_tolerance
            and bearing_error <= ipath.terminal_bearing_tolerance)


class TerminalProgress:
    """Track the best measured progress of this short approach."""
    def __init__(self, ipath, state, goal, now):
        self.distance, self.angle = self.errors(state, goal)
        self.last_progress = now
        self.outside = 0
        self.position_tolerance = ipath.goal_xy_tolerance
        self.distance_step = ipath.close_threshold * .5
        self.angle_step = ipath.yaw_arrive_threshold * .5
        self.range = ipath.terminal_handover_distance
        self.timeout = ipath.terminal_progress_timeout
        self.phase = "approach"
        self.speed = float("inf")
        self.exit_reason = "none"

    @staticmethod
    def errors(state, goal):
        distance = float(np.linalg.norm(state[:2] - goal[:2]))
        angle = abs(WrapToPi(float(goal[2, 0] - state[2, 0])))
        return distance, angle

    def exhausted(self, state, goal, now, *, turn=None, measured=None):
        distance, angle = self.errors(state, goal)
        speed = abs(float(measured[0, 0])) if measured is not None else None
        phase = ("turn" if turn is not None and (speed is None or speed <= self.distance_step)
                 else "braking" if turn is not None else "approach")
        if phase != self.phase:
            self.phase = phase
            self.last_progress = now
            self.angle = abs(turn.remaining) if turn is not None else angle
            self.speed = speed if speed is not None else float("inf")
        if phase == "braking" and speed is not None and speed < self.speed - 1.e-4:
            self.speed = speed
            self.last_progress = now
        if phase == "turn" and turn is not None:
            angle = abs(turn.remaining)
        self.outside = self.outside + 1 if distance > self.range else 0
        if (distance < self.distance - self.distance_step or
                distance <= self.position_tolerance < self.distance):
            self.distance = distance
            self.last_progress = now
        if (self.phase == "turn" or (turn is None and distance <= self.position_tolerance)) and angle < self.angle - self.angle_step:
            self.angle = angle
            self.last_progress = now
        self.exit_reason = ("outside_handover" if self.outside >= 2 else
                            "progress_timeout_" + self.phase if now - self.last_progress >= self.timeout
                            else "none")
        return self.exit_reason != "none"


def terminal_reference(planner, state, goal, measured, *, measured_state=None):
    if not admissible_pose(planner.ipath, state if measured_state is None else measured_state, goal):
        return None
    start, goal = np.asarray(state[:3, 0]), np.asarray(goal[:3, 0])
    delta = goal[:2] - start[:2]
    distance = float(np.linalg.norm(delta))
    measured_position = state if measured_state is None else measured_state
    if np.linalg.norm(measured_position[:2] - goal[:2, None]) <= planner.ipath.goal_xy_tolerance:
        return np.array([[start[0], start[0]], [start[1], start[1]],
                         [start[2], goal[2]], [1., 1.]])
    step = float(planner.robot.acce_bound[0, 0])
    speed = float(planner.robot.max_speed[0, 0])
    if step <= 0. or speed <= 0.:
        return None
    # A short translation must fit while accelerating and being able to stop.
    times = np.arange(1, planner.T + 1)
    v = float(measured[0, 0])
    reachable = np.minimum.reduce((np.full(planner.T, speed), abs(v) + times * step,
                                   (planner.T - times + 1) * step)).sum() * planner.dt
    braking = np.maximum(abs(v) - times * step, 0.).sum() * planner.dt
    if distance > reachable or (distance < braking and distance > planner.ipath.arrive_threshold):
        return None
    yaw = math.atan2(delta[1], delta[0])
    gear = 1.
    # A compatible reverse already under way should not be reversed solely
    # to enter the final approach. From rest choose a forward-facing route.
    if v < -step and abs(WrapToPi(yaw + math.pi - start[2])) < abs(WrapToPi(yaw - start[2])):
        gear = -1.
        yaw = WrapToPi(yaw + math.pi)
    count = max(1, math.ceil(distance / planner.ipath.close_threshold))
    xy = np.linspace(start[:2], goal[:2], count + 1).T
    path = np.vstack((xy, np.full(count + 1, yaw), np.full(count + 1, gear)))
    if abs(WrapToPi(goal[2] - yaw)) > planner.ipath.yaw_arrive_threshold:
        path = np.column_stack((path, np.r_[goal, gear]))
    else:
        path[2, -1] = goal[2]
    return path


def terminal_references(planner, state, goal, measured, measured_state):
    """A small ordered set of feasible-to-connect references inside goal tolerance."""
    ipath = planner.ipath
    measured_xy = measured_state[:2, 0]
    target = goal[:2, 0]
    delta = target - measured_xy
    distance = np.linalg.norm(delta)
    if not admissible_pose(ipath, measured_state, goal):
        return
    # Keep this slot stable while the admissibility angles change.
    yield terminal_reference(planner, state, goal, measured, measured_state=measured_state)

    if distance > 1.e-6:
        approach = delta / distance
    else:
        approach = np.array([math.cos(goal[2, 0]), math.sin(goal[2, 0])])
    side = np.array([-approach[1], approach[0]])
    inset = .9 * ipath.goal_xy_tolerance
    # The earlier point is tried first. Side offsets are inside the same disk.
    for offset in (-approach, -.6 * approach + .8 * side, -.6 * approach - .8 * side,
                   -.5 * approach, np.zeros(2)):
        stop_xy = target + inset * offset
        if np.linalg.norm(stop_xy - measured_xy) <= ipath.close_threshold * .25:
            yield None
            continue
        # Keep a usable first motion while rolling. At rest, allow a turn
        # before translation and defer the goal yaw to the end of the path.
        displacement = stop_xy - state[:2, 0]
        length = np.linalg.norm(displacement)
        if length <= 1.e-6:
            yield None
            continue
        bearing = math.atan2(displacement[1], displacement[0])
        v = float(measured[0, 0])
        acceleration_step = planner.robot.acce_bound[0, 0]
        gear = -1. if v < -acceleration_step else 1.
        travel_yaw = WrapToPi(bearing + (math.pi if gear < 0. else 0.))
        turn = abs(WrapToPi(travel_yaw - state[2, 0]))
        steps = np.arange(1, planner.T + 1)
        decel = float(planner.robot.max_decel[0, 0] * planner.dt)
        braking = np.maximum(abs(v) - steps * decel, 0.).sum() * planner.dt
        if length < braking or (turn > ipath.terminal_bearing_tolerance and abs(v) > decel):
            yield None
            continue
        if (distance > ipath.goal_xy_tolerance and
                np.dot(stop_xy - measured_xy, approach) <= 0.):
            yield None
            continue
        count = max(1, math.ceil(length / ipath.close_threshold))
        xy = np.linspace(state[:2, 0], stop_xy, count + 1).T
        travel = np.vstack((xy, np.full(count + 1, travel_yaw), np.full(count + 1, gear)))
        if turn > ipath.yaw_arrive_threshold:
            travel = np.column_stack((np.r_[state[:3, 0], gear], travel))
        yield np.column_stack((travel, np.r_[stop_xy, goal[2, 0], gear]))


@dataclass(frozen=True)
class TerminalTurn:
    yaw: float
    remaining: float

    @classmethod
    def start(cls, yaw, target, angular_speed, tolerance):
        remaining = WrapToPi(target - yaw)
        if abs(remaining) > math.pi - tolerance and remaining * angular_speed < 0.:
            remaining += math.copysign(2. * math.pi, angular_speed)
        return cls(yaw, remaining)

    def at(self, yaw):
        return TerminalTurn(yaw, self.remaining - WrapToPi(yaw - self.yaw))


def terminal_controls(planner, state, reference, measured, original_goal, turn,
                      *, anticipated_state=None):
    """Retain the chosen approach line and final turn across successive solves."""
    target = reference[:3, -1]
    gear = reference[3, -1]
    step = planner.robot.acce_bound.reshape(2)
    limits = planner.robot.max_speed.reshape(2).copy()
    if gear < 0.:
        limits[0] = -planner.robot.speed_lower_bound[0, 0]
    dt = planner.dt
    ipath = planner.ipath
    yaw_tolerance = ipath.yaw_arrive_threshold
    travel = target[:2] - reference[:2, 0]
    length = np.linalg.norm(travel)
    pivot_only = length <= 1.e-6
    course = np.zeros(2) if pivot_only else travel / length
    normal = np.array([-course[1], course[0]])
    course_yaw = math.atan2(course[1], course[0]) + (math.pi if gear < 0. else 0.)
    bearing_tolerance = ipath.terminal_bearing_tolerance

    def ready_to_turn(pose):
        inside = np.linalg.norm(pose[:2] - original_goal[:2]) <= ipath.goal_xy_tolerance
        return inside and (target[:2] - pose[:2, 0]) @ course <= ipath.close_threshold

    pose = state.copy()
    speed = measured.reshape(2).copy()
    if turn is not None:
        turn = turn.at(float(pose[2, 0]))
    elif ready_to_turn(pose):
        turn = TerminalTurn.start(float(pose[2, 0]), target[2], speed[1], yaw_tolerance)
    predicted_turn = turn
    # The application pose can already be farther along the approach. Keep
    # that travel and the velocity smoother's first ramp out of the stop budget.
    latency_travel = (0. if anticipated_state is None else
                      max(0., (anticipated_state[:2, 0] - state[:2, 0]) @ course))
    delay = latency_travel / abs(speed[0]) if abs(speed[0]) > 1.e-4 else 0.
    # With delayed feedback it takes longer to observe each deceleration
    # step and request another. Use that effective rate for the stop profile.
    braking_step = step[0] * dt / (dt + delay)
    controls = np.zeros((2, planner.T))
    for index in range(planner.T):
        yaw = float(pose[2, 0])
        if predicted_turn is not None:
            predicted_turn = predicted_turn.at(yaw)
        elif ready_to_turn(pose):
            predicted_turn = TerminalTurn.start(yaw, target[2], speed[1], yaw_tolerance)
        remaining = float((target[:2] - pose[:2, 0]) @ course)
        linear = 0.
        if predicted_turn is not None or pivot_only:
            error = (predicted_turn.remaining if predicted_turn is not None else
                     WrapToPi(target[2] - yaw))
            # Complete linear braking before committing angular motion.
            if abs(speed[0]) > step[0] or abs(error) <= yaw_tolerance * .5:
                error = 0.
        else:
            lateral = (target[:2] - pose[:2, 0]) @ normal
            lead = max(ipath.close_threshold, remaining)
            correction = float(np.clip(math.atan2(lateral, lead), -bearing_tolerance, bearing_tolerance))
            error = WrapToPi(course_yaw + correction - yaw)
            if abs(error) <= bearing_tolerance:
                ramp_travel = max(0., gear * speed[0]) * dt / 2.
                distance = max(0., remaining - latency_travel - ramp_travel)
                linear = gear * min(limits[0], stopping_speed(distance, braking_step, dt))
        angular_ramp = max(0., math.copysign(1., error) * speed[1]) * dt / 2.
        angular_budget = max(0., abs(error) - angular_ramp)
        angular = math.copysign(min(limits[1], stopping_speed(angular_budget, step[1], dt)), error)
        speed = np.clip([linear, angular], speed - step, speed + step)
        controls[:, index] = speed
        pose = ipath.motion_predict_model(pose, speed[:, None], planner.robot.L, dt)
    return controls, turn


def selected_turn_is_clear(planner, state, turn, points, heights, scopes):
    """Sweep the committed turn direction, including the part beyond the horizon."""
    angular = float(planner.robot.max_speed[1, 0])
    count = max(1, math.ceil(abs(turn.remaining) / (angular * planner.dt)))
    controls = np.zeros((2, count))
    controls[1, :] = turn.remaining / (count * planner.dt)
    return planner.validate_remaining_trajectory(
        state, controls, 0., points, point_heights=heights, point_scope=scopes) is not None


def reference_is_clear(planner, state, reference, points, heights, scopes):
    """Sweep the complete nominal reference, including turns beyond one solve horizon."""
    if reference is None:
        return False
    knot = state[:3, 0].copy()
    controls = []
    linear, angular = np.asarray(planner.robot.max_speed).reshape(2)
    for column in reference.T:
        span = np.linalg.norm(column[:2] - knot[:2])
        angle = WrapToPi(column[2] - knot[2])
        if span > 1.e-8:
            bearing = math.atan2(column[1] - knot[1], column[0] - knot[0])
            heading = WrapToPi(bearing + (math.pi if column[3] < 0. else 0.))
            lead = WrapToPi(heading - knot[2])
            if abs(lead) > 1.e-8:
                count = math.ceil(abs(lead) / (angular * planner.dt))
                controls.extend([(0., lead / (count * planner.dt))] * count)
            count = math.ceil(span / (linear * planner.dt))
            controls.extend([(column[3] * span / (count * planner.dt), 0.)] * count)
            angle = WrapToPi(column[2] - heading)
        if abs(angle) > 1.e-8:
            count = math.ceil(abs(angle) / (angular * planner.dt))
            controls.extend([(0., angle / (count * planner.dt))] * count)
        knot = column[:3]
    if not controls:
        controls.append((0., 0.))
    return planner.validate_remaining_trajectory(
        state, np.asarray(controls).T, 0., points, point_heights=heights,
        point_scope=scopes) is not None


def follows_current_route(planner, state, reference):
    """Admit a translation handover only if it represents the live route."""
    path = planner.ipath
    if np.max(np.linalg.norm(reference[:2] - reference[:2, :1], axis=0)) <= 1.e-6:
        return True
    if path.curve_index + 1 != path.curve_number:
        return False
    knots = np.hstack(path.cur_curve[path.point_index:])[:3]
    lengths = np.linalg.norm(np.diff(knots[:2], axis=1), axis=0)
    moving = np.flatnonzero(lengths > 1.e-6)
    if not moving.size or any(path._is_rotation(path.point_index + index) for index in range(moving[-1])):
        return False
    _, entry = planner._route_projection(state[:2], knots)
    if entry[0] > path.route_tracking_tolerance:
        return False
    sampled = [reference[:3, :1]]
    for start, end in zip(reference[:3].T, reference[:3, 1:].T):
        count = max(1, math.ceil(np.linalg.norm(end[:2] - start[:2]) / (path.close_threshold * .25)))
        sampled.append(np.linspace(start, end, count + 1)[1:].T)
    return planner._goal_tracks_route(
        state, np.hstack(sampled), knots, tolerance=path.close_threshold * .25)


def observed_approach(state, goal, scan, measured_rays, lateral_extent, yaw_tolerance,
                      *, longitudinal_extent=0., translation_only=False):
    """Require measured low-plane rays spanning the approach, not mere sensor presence."""
    if not measured_rays.any():
        return False
    relative = scan[:, measured_rays] - state[:2]
    radii = np.linalg.norm(relative, axis=0)
    angles = np.arctan2(relative[1], relative[0])
    displacement = goal[:2, 0] - state[:2, 0]
    distance = float(np.linalg.norm(displacement))
    pivot_radius = math.hypot(lateral_extent, longitudinal_extent)
    surrounding = all(np.any((angles >= angle) & (angles < angle + math.pi / 2.)
                             & (radii >= pivot_radius))
                      for angle in (-math.pi, -math.pi/2., 0., math.pi/2.))
    if distance <= lateral_extent and not translation_only:
        return surrounding
    yaw = math.atan2(displacement[1], displacement[0])
    span = math.atan2(lateral_extent, distance)
    theta = np.arctan2(np.sin(angles - yaw), np.cos(angles - yaw))
    # Three contiguous sectors of the chassis-width corridor. The exact
    # trajectory, including any turns, still undergoes the collision sweep.
    cuts = np.linspace(-span, span, 4)
    observed = all(np.any((theta >= a) & (theta <= b)
                          & (radii >= distance + longitudinal_extent))
                   for a, b in zip(cuts, cuts[1:]))
    if translation_only:
        return observed
    turns = (abs(WrapToPi(float(state[2, 0]) - yaw)) > yaw_tolerance or
             abs(WrapToPi(float(goal[2, 0]) - yaw)) > yaw_tolerance)
    return observed and (not turns or surrounding)


def observed_translation(planner, state, points, rays, extents, controls, *, component_rays=None,
                         diagnostic=None):
    """Check the observation of an already swept, feasible translation."""
    if diagnostic is None:
        diagnostic = {}
    diagnostic.clear()
    if points is None or not rays.size:
        diagnostic["reason"] = "missing_chassis_returns"
        return False
    dense = planner._rollout_controls(state, controls, subdivisions=3)
    yaw_change = np.arctan2(np.sin(dense[2] - dense[2, 0]), np.cos(dense[2] - dense[2, 0]))
    if np.max(np.abs(yaw_change)) > planner.ipath.terminal_heading_tolerance:
        diagnostic["reason"] = "requires_rotation_observation"
        return False
    endpoint = dense[:, -1:]
    displacement = endpoint[:2, 0] - state[:2, 0]
    length = np.linalg.norm(displacement)
    if length <= 1.e-6:
        return False
    progress = displacement @ (dense[:2] - state[:2]) / length
    if np.min(progress) < -1.e-6:
        return False
    if not observed_approach(
            state, endpoint, points[:, rays], np.ones(rays.size, dtype=bool), extents[0],
            planner.ipath.yaw_arrive_threshold, longitudinal_extent=extents[1], translation_only=True):
        diagnostic["reason"] = "chassis_corridor_unobserved"
        return False
    return observed_component_sweeps(
        planner.pan.dynamic_geometry, dense, component_rays, planner.ipath.close_threshold,
        diagnostic=diagnostic)


def _component_cells(polygon, heights, poses, resolution):
    footprint = set()
    yaw = poses[2]
    cos, sin = np.cos(yaw), np.sin(yaw)
    for x, y, c, s in zip(poses[0], poses[1], cos, sin):
        outline = polygon @ np.array([[c, s], [-s, c]]) + [x, y]
        lower = np.floor(outline.min(axis=0) / resolution).astype(int)
        upper = np.floor(outline.max(axis=0) / resolution).astype(int)
        xx, yy = np.meshgrid(*(np.arange(a, b + 1) for a, b in zip(lower, upper)))
        indices = np.column_stack((xx.ravel(), yy.ravel()))
        centers = (indices + .5) * resolution
        edge = np.roll(outline, -1, axis=0) - outline
        offsets = centers[:, None] - outline
        cross = edge[None, :, 0] * offsets[:, :, 1] - edge[None, :, 1] * offsets[:, :, 0]
        margin = np.linalg.norm(edge, axis=1) * resolution * .5
        inside = np.all(cross >= -margin, axis=1) | np.all(cross <= margin, axis=1)
        footprint.update(map(tuple, indices[inside]))
    bottom = math.floor(heights[0] / resolution)
    top = max(bottom, math.ceil(heights[1] / resolution) - 1)
    return {(x, y, z) for x, y in footprint for z in range(bottom, top + 1)}


def observed_terminal_prefix(geometry, state, dense, fused_points, component_rays, resolution):
    """Check coverage of the newly swept chassis and projecting components.

    The fresh planar scan provides chassis coverage only. The full-height
    obstacle sweep still includes unpaired returns with unknown height.
    """
    if geometry is None or fused_points.shape[1] < 3:
        return False
    poses = np.column_stack((state, dense))
    base = geometry.components[0]
    occupied = _component_cells(base, (0., 0.), state, resolution)
    entering = _component_cells(base, (0., 0.), poses, resolution) - occupied
    if entering:
        centers = (np.asarray(sorted(entering), dtype=float)[:, :2] + .5) * resolution - state[:2, 0]
        ranges = np.linalg.norm(centers, axis=1)
        # Use the two rays bracketing each cell. A large angular gap or a
        # closer return on either side cannot establish chassis coverage.
        angles = np.arctan2(centers[:, 1], centers[:, 0])
        scan = fused_points - state[:2]
        scan_angles = np.arctan2(scan[1], scan[0])
        order = np.argsort(scan_angles)
        bearings, starts = np.unique(scan_angles[order], return_index=True)
        depth = np.minimum.reduceat(np.linalg.norm(scan[:, order], axis=0), starts)
        bearings = np.r_[bearings[-1] - 2. * np.pi, bearings, bearings[0] + 2. * np.pi]
        depth = np.r_[depth[-1], depth, depth[0]]
        upper = np.searchsorted(bearings, angles, side="right")
        lower = upper - 1
        padding = resolution * .5
        if np.any(np.minimum(depth[lower], depth[upper]) < ranges - padding):
            return False
        if np.any((bearings[upper] - bearings[lower]) * ranges > resolution):
            return False
    return observed_component_sweeps(geometry, poses, component_rays, resolution)


def observed_component_sweeps(geometry, dense, rays, resolution, *, diagnostic=None):
    """Require measured visibility where the current motion enters new space."""
    if diagnostic is None:
        diagnostic = {}
    diagnostic.clear()
    if geometry is None or not np.isfinite(resolution) or resolution <= 0.:
        diagnostic["reason"] = "missing_geometry"
        return False
    base = geometry.components[0]
    lower, upper = base.min(axis=0), base.max(axis=0)
    components = [(index, polygon, heights) for index, (polygon, heights) in
                  enumerate(zip(geometry.components, geometry.height_ranges))
                  if index and np.any((polygon < lower - 1.e-6) | (polygon > upper + 1.e-6))]
    if not components:
        return True
    if rays is None or rays.ndim != 2 or rays.shape[0] not in (6, 8) or not np.isfinite(rays).all():
        diagnostic["reason"] = "missing_paired_rays"
        return False
    if not all(np.isfinite(heights).all() for _, _, heights in components):
        diagnostic["reason"] = "unknown_component_height"
        return False
    occupied_now = set()
    for polygon, heights in zip(geometry.components, geometry.height_ranges):
        if np.isfinite(heights).all():
            occupied_now.update(_component_cells(polygon, heights, dense[:, :1], resolution))
    poses = np.unique(dense, axis=1)
    origins, hits = rays[:3].T, rays[3:6].T
    stamps = rays[6] if rays.shape[0] == 8 else np.zeros(rays.shape[1])
    sensors = rays[7] if rays.shape[0] == 8 else np.zeros(rays.shape[1])
    direction = hits - origins
    length = np.linalg.norm(direction, axis=1)
    valid = length > 1.e-6
    origins, hits, direction, length = origins[valid], hits[valid], direction[valid], length[valid]
    stamps, sensors = stamps[valid], sensors[valid]
    direction /= length[:, None]
    # Resolve multiple returns per acquisition before clipping to the sweep.
    keys = np.column_stack((origins, direction, stamps, sensors))
    order = np.argsort(length, kind="stable")
    _, nearest = np.unique(np.round(keys[order], 5), axis=0, return_index=True)
    keep = order[nearest]
    origins, hits, direction, length = origins[keep], hits[keep], direction[keep], length[keep]
    stamps, sensors = stamps[keep], sensors[keep]
    sensor_ranges = {sensor: float(np.max(length[sensors == sensor])) for sensor in np.unique(sensors)}
    reach = np.array([sensor_ranges[sensor] for sensor in sensors])
    far_end = origins + direction * reach[:, None]
    lower = np.minimum(origins, far_end)
    upper = np.maximum(origins, far_end)
    radius = resolution * .5
    checked_cells = set()
    for component, polygon, heights in components:
        required = _component_cells(polygon, heights, poses, resolution) - occupied_now - checked_cells
        if not required:
            continue
        centers = (np.array(sorted(required), dtype=float) + .5) * resolution
        viable = ((upper >= centers.min(axis=0) - radius) &
                  (lower <= centers.max(axis=0) + radius)).all(axis=1)
        starts, endpoints = origins[viable], hits[viable]
        vectors, ranges = direction[viable], length[viable]
        times = stamps[viable]
        for offset in range(0, centers.shape[0], 32):
            cells = centers[offset:offset + 32]
            delta = cells[:, None] - starts
            along = np.einsum("cni,ni->cn", delta, vectors)
            distance2 = np.einsum("cni,cni->cn", delta, delta) - along ** 2
            aimed = (distance2 <= radius ** 2) & (along >= 0.) & (along <= reach[viable])
            through = aimed & (along + radius < ranges)
            hit = np.all(np.abs(endpoints[None] - cells[:, None]) <= radius, axis=2)
            occluded = aimed & (along - radius >= ranges)
            newest_free = np.max(np.where(through, times, -np.inf), axis=1, initial=-np.inf)
            newest_hit = np.max(np.where(hit, times, -np.inf), axis=1, initial=-np.inf)
            newest_occluded = np.max(np.where(occluded, times, -np.inf), axis=1, initial=-np.inf)
            blocked = np.isfinite(newest_hit) & (newest_hit >= newest_free)
            unobserved = ~np.isfinite(newest_free) | (newest_occluded > newest_free)
            failures = np.flatnonzero(blocked | unobserved)
            if failures.size:
                index = int(failures[0])
                reason = ("occupied" if blocked[index] else "first_return_occlusion" if
                          np.isfinite(newest_occluded[index]) else "no_sampled_ray")
                diagnostic.update(reason=reason, component_index=component,
                                  cell_map_xy_base_height_m=cells[index].tolist(),
                                  component_cells=len(required), covering_rays=int(through[index].sum()))
                return False
        checked_cells.update(required)
    return True


def admissible_result(planner, state, points, heights, scopes, measured, action, info):
    if info.get("stop"):
        return False
    if info.get("arrive"):
        return True
    controls = info["vel_tensor"].detach().cpu().numpy()
    limits = np.asarray(planner.robot.acce_bound).reshape(2, 1)
    if (np.any(np.abs(measured) > 1.e-4) and not np.any(np.abs(action) > 1.e-4)):
        return False  # no zero first command while an active route can continue
    if (not np.isfinite(controls).all() or
            np.any(np.abs(action - measured) > limits + 2e-5) or
            not np.any(np.abs(controls) > 1e-4)):
        return False
    # Every original point participates in the handover sweep. A planner
    # optimization subset is not sufficient to authorize this route change.
    return planner.validate_remaining_trajectory(
        state, controls, 0., points, point_heights=heights, point_scope=scopes) is not None
