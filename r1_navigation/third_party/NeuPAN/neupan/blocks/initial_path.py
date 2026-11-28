
"""
InitialPath is the class for generating the naive initial path for NeuPAN from the given waypoints.

Developed by Ruihua Han
Copyright (c) 2025 Ruihua Han

NeuPAN planner is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

NeuPAN planner is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with NeuPAN planner. If not, see <https://www.gnu.org/licenses/>.
"""

import numpy as np
from math import tan, inf, cos, sin, sqrt
from gctl import curve_generator
from neupan.util import WrapToPi, distance
import math

def infer_route_gears(path):
    """Infer segment gears using displacement and both neighboring chassis yaws.

    Ambiguous or stationary segments inherit the nearest reliable direction.
    A 0.25 cosine deadband avoids flips for nearly perpendicular samples.
    """
    delta = np.diff(path[:2], axis=1)
    length = np.linalg.norm(delta, axis=0)
    directions = np.zeros(delta.shape[1], dtype=np.float64)
    for i, distance_m in enumerate(length):
        if distance_m <= 1.0e-3:
            continue
        unit = delta[:, i] / distance_m
        yaw = path[2, i:i + 2]
        alignment = float(np.mean(unit[0] * np.cos(yaw) + unit[1] * np.sin(yaw)))
        if abs(alignment) > 0.25:
            directions[i] = 1.0 if alignment > 0 else -1.0
    reliable = np.flatnonzero(directions)
    if reliable.size:
        directions[:reliable[0]] = directions[reliable[0]]
        for i in range(reliable[0] + 1, len(directions)):
            if directions[i] == 0:
                directions[i] = directions[i - 1]
    else:
        directions[:] = 1.0
    return np.r_[directions, directions[-1]]


def stopping_speed(distance, velocity_step, dt):
    """Largest first knot whose discrete braking rollout fits in distance."""
    speed_sum = max(0., distance) / dt
    n = math.floor((math.sqrt(1. + 8. * speed_sum / velocity_step) - 1.) / 2.)
    return (speed_sum + velocity_step * n * (n + 1) / 2.) / (n + 1)


class InitialPath:
    """
    generate initial path from the given waypoints
        waypoints: list of waypoints, waypoint: [x, y, yaw] or numpy array of shape (n, 3)
        loop: if True, the path and curve index will be reset to the beginning when reaching the end
    """

    def __init__(
        self,
        receding,
        step_time,
        ref_speed,
        robot,
        waypoints=None,
        loop=False,
        curve_style="line",
        **kwargs,
    ) -> None:

        self.T = receding
        self.dt = step_time
        self.ref_speed = ref_speed
        self.robot = robot
        self.waypoints = self.trans_to_np_list(waypoints)
        self.loop = loop
        self.curve_style = curve_style
        self.min_radius = kwargs.get("min_radius", self.default_turn_radius())
        self.interval = kwargs.get("interval", self.dt * self.ref_speed)
        self.arrive_threshold = kwargs.get("arrive_threshold", 0.1)
        self.close_threshold = kwargs.get("close_threshold", 0.1)
        self.route_tracking_tolerance = float(kwargs.get("route_tracking_tolerance", self.close_threshold))
        self.ind_range = kwargs.get("ind_range", 10)
        self.arrive_index_threshold = kwargs.get("arrive_index_threshold", 1)
        self.arrive_flag = False
        self.yaw_arrive_threshold = float(kwargs.get("yaw_arrive_threshold", 0.05))
        self.goal_xy_tolerance = float(kwargs.get("goal_xy_tolerance", .10))
        self.terminal_handover_distance = float(kwargs.get("terminal_handover_distance", .50))
        self.terminal_heading_tolerance = float(kwargs.get("terminal_heading_tolerance", math.radians(10)))
        self.terminal_bearing_tolerance = float(kwargs.get("terminal_bearing_tolerance", math.radians(15)))
        self.terminal_progress_timeout = float(kwargs.get("terminal_progress_timeout", 3.0))

        self.cg = curve_generator()
        # initial path and gear
        self.initial_path = None

        

    def generate_nom_ref_state(self, state: np.ndarray, cur_vel_array: np.ndarray,
                               ref_speed: float, measured_velocity=None):
        """
        state: current state of the robot, shape (3, 1)
        cur_vel_array: current velocity array of the robot, shape (2, T)
        """
        state = state[:3]

        speed_profile = np.full(self.T, ref_speed, dtype=np.float64)
        ref_state = self.cur_point[0:3].copy()
        ref_index = self.point_index
        pre_state = state.copy()

        state_pre_list = [pre_state]
        state_ref_list = [ref_state]

        assert self.cur_point.shape[0] >= 4
        gear_list = [self.cur_point[-1, 0]] * self.T
        started_rotation = self._is_rotation(ref_index)
        if started_rotation:
            # Follow the heading at the measured pivot, even if a refreshed
            # path moved its co-located waypoints to a nearby map cell.
            ref_state = state.copy()
            state_ref_list[0] = ref_state
        angular_speed = float(cur_vel_array[1, 0] if measured_velocity is None
                              else np.asarray(measured_velocity).reshape(-1)[1])

        path_cost = getattr(self.robot, "path_relative_cost", False)
        speeds = self._curvature_speed_limits(ref_speed) if path_cost else None
        stop_distances = None
        if path_cost and not self.loop and self.robot.kinematics == "diff":
            stop_distances = self._distances_to_stop()
            if not started_rotation:
                # Use the progress of the pose at command application, including
                # fractional progress, without crossing an observed turn knot.
                ref_index, ref_state = self._project_reference(state, ref_index)
                state_ref_list[0] = ref_state
        for t in range(self.T):
            pre_state = self.motion_predict_model(
                pre_state, cur_vel_array[:, t : t + 1], self.robot.L, self.dt
            )
            state_pre_list.append(pre_state)

            if speeds is not None:
                speed_profile[t] = speeds[min(ref_index, len(speeds) - 1)]
            if stop_distances is not None and not self._is_rotation(ref_index):
                remaining = stop_distances[ref_index] - self._edge_progress(ref_index, ref_state)
                step = float(self.robot.acce_bound[0, 0])
                if step > 0.:
                    speed_profile[t] = min(speed_profile[t], stopping_speed(remaining, step, self.dt))
            ref_speed_forward = speed_profile[t] * self.dt
            if self._is_rotation(ref_index):
                angular_limit = float(np.asarray(self.robot.max_speed).reshape(-1)[1])
                angular_step = float(np.asarray(self.robot.acce_bound).reshape(-1)[1])
                target = float(self.cur_curve[ref_index + 1][2, 0])
                delta = self._angle_delta(float(self.cur_curve[ref_index][2, 0]), target)
                remaining = delta - self._angle_delta(float(self.cur_curve[ref_index][2, 0]), float(ref_state[2, 0]))
                direction = np.sign(delta)
                # acce_bound is the per-step velocity change used by NRMP.
                braking_distance = max(0.0, direction * remaining)
                lookahead = ref_index + 1
                while self._is_rotation(lookahead):
                    next_delta = self._angle_delta(float(self.cur_curve[lookahead][2, 0]),
                                                   float(self.cur_curve[lookahead + 1][2, 0]))
                    if np.sign(next_delta) != direction:
                        break
                    braking_distance += abs(next_delta)
                    lookahead += 1
                braking_speed = math.sqrt(max(0.0, 2 * angular_step / self.dt * braking_distance))
                desired = direction * min(angular_limit, braking_speed)
                angular_speed = float(np.clip(desired, angular_speed - angular_step, angular_speed + angular_step))
                advance = angular_speed * self.dt
                if direction * remaining <= 0.0 or direction * advance >= direction * remaining:
                    ref_state = self.cur_curve[ref_index + 1][0:3].copy()
                    if started_rotation:
                        ref_state[:2] = state[:2]
                    ref_index += 1
                    if not self._is_rotation(ref_index):
                        angular_speed = 0.0
                else:
                    ref_state = ref_state.copy()
                    ref_state[2, 0] += advance
                gear_list[t] = 0
            elif started_rotation:
                # Hold the end of the turn until measured progress reaches it.
                # Translation is introduced on the next tracking cycle.
                gear_list[t] = 0
            elif ref_speed_forward > 0.0:
                # Preserve fractional waypoint progress. Integer truncation
                # quantized 1.0 m/s down to 0.8 m/s with 0.1 m waypoints.
                ref_state, ref_index = self.find_interaction_point(
                    ref_state, ref_index, ref_speed_forward
                )
                if ref_index >= len(self.cur_curve) - 1 or self._is_rotation(ref_index):
                    gear_list[t] = 0

            diff = ref_state[2, 0] - pre_state[2, 0]
            ref_state[2, 0] = pre_state[2, 0] + WrapToPi(diff)
            state_ref_list.append(ref_state)

        nom_s = np.hstack(state_pre_list)
        nom_u = cur_vel_array
        ref_s = np.hstack(state_ref_list)

        # if max(gear_list[1:]) < 0.001:
        #     gear_array = np.zeros(self.T)
        # else:
        gear_array = np.array(gear_list)

        ref_us = gear_array * speed_profile
        # Keep path lookahead while making the reverse speed target achievable.
        ref_us = np.maximum(ref_us, float(self.robot.speed_lower_bound[0, 0]))

        return nom_s, nom_u, ref_s, ref_us

    def _distances_to_stop(self):
        knots = np.hstack(self.cur_curve)
        distances = np.linalg.norm(np.diff(knots[:2], axis=1), axis=0)
        heading_changes = np.diff(knots[2])
        rotations = (distances <= 1.e-3) & (np.abs(np.arctan2(
            np.sin(heading_changes), np.cos(heading_changes))) > 1.e-6)
        arc = np.r_[0., np.cumsum(distances)]
        stops = np.r_[np.flatnonzero(rotations), len(arc) - 1]
        next_stop = stops[np.searchsorted(stops, np.arange(len(arc)))]
        return arc[next_stop] - arc

    def _edge_progress(self, index, state):
        if index + 1 >= len(self.cur_curve):
            return 0.
        a, b = self.cur_curve[index:index + 2]
        edge = b[:2, 0] - a[:2, 0]
        length = np.linalg.norm(edge)
        return 0. if length <= 1.e-8 else float(np.clip(
            (state[:2, 0] - a[:2, 0]) @ edge / length, 0., length))

    def _project_reference(self, state, start):
        best_index = start
        best = self.cur_curve[start][:3].copy()
        best_distance = np.linalg.norm(state[:2] - best[:2])
        for index in range(start, min(start + self.ind_range, len(self.cur_curve) - 1)):
            if self._is_rotation(index):
                break
            a, b = self.cur_curve[index:index + 2]
            edge = b[:2, 0] - a[:2, 0]
            length = np.linalg.norm(edge)
            if length <= 1.e-8:
                continue
            fraction = self._edge_progress(index, state) / length
            xy = a[:2, 0] + fraction * edge
            distance = np.linalg.norm(state[:2, 0] - xy)
            if distance < best_distance - 1.e-8:
                yaw = float(a[2, 0]) + fraction * self._angle_delta(float(a[2, 0]), float(b[2, 0]))
                best_index, best, best_distance = index, np.r_[xy, yaw][:, None], distance
        return best_index, best

    def _curvature_speed_limits(self, speed):
        if len(self.cur_curve) < 2:
            return None
        knots = np.hstack(self.cur_curve)
        delta = np.diff(knots[:3], axis=1)
        distance = np.linalg.norm(delta[:2], axis=0)
        angle = np.abs(np.arctan2(np.sin(delta[2]), np.cos(delta[2])))
        yaw_limit = float(self.robot.max_speed[1, 0])
        limits = np.full(distance.shape, speed, dtype=float)
        turning = (distance > 1.e-5) & (angle > 1.e-5)
        limits[turning] = np.minimum(speed, yaw_limit * distance[turning] / angle[turning])
        decel = float(self.robot.acce_bound[0, 0]) / self.dt
        for i in range(len(limits) - 2, -1, -1):
            limits[i] = min(limits[i], math.sqrt(limits[i + 1] ** 2 + 2. * decel * distance[i]))
        return limits

    def set_initial_path(self, path):

        '''
        set the initial path from the given path

        Args:
            path: list of points, each point is a numpy array of shape (4, 1)
        '''

        # An identical refresh must not discard already consumed segments.
        if self.initial_path is not None and len(path) == len(self.initial_path) and all(
                np.array_equal(a, b) for a, b in zip(path, self.initial_path)):
            return
        # Preserve only an unchanged traversed prefix on a compatible replan.
        old_curve = getattr(self, "curve_index", 0)
        old_point = getattr(self, "point_index", 0)
        old_curves = getattr(self, "curve_list", [])
        old_prefix = ([point.copy() for curve in old_curves[:old_curve] for point in curve] +
                      ([point.copy() for point in old_curves[old_curve][:old_point + 1]]
                       if old_curves else []))
        self.initial_path = [point.copy() for point in path]
        self.arrive_flag = False
        self.interval = self.cal_average_interval(path)
        self.split_path_with_gear()
        self.curve_index = 0
        self.point_index = 0
        if old_prefix and old_curve < len(self.curve_list):
            new_prefix = ([point for curve in self.curve_list[:old_curve] for point in curve] +
                          self.curve_list[old_curve][:old_point + 1])
            if len(new_prefix) == len(old_prefix):
                # A rotation-only prefix can be re-anchored without changing
                # which yaw edges were measured. An earlier translation must
                # retain its actual geometry to keep its path cursor.
                shifted_rotation = old_curve == 0 and old_point > 0 and all(
                    self._rotation_edge(a, b) for a, b in zip(old_prefix, old_prefix[1:]))
                shift = new_prefix[0][:2] - old_prefix[0][:2] if shifted_rotation else np.zeros((2, 1))
                same_prefix = all(
                    np.allclose(a[:2] + shift, b[:2], atol=1e-6, rtol=0) and
                    np.allclose(a[2:], b[2:], atol=1e-6, rtol=0)
                    for a, b in zip(old_prefix, new_prefix))
                # The next edge must also match, to avoid transferring progress
                # onto a different future turn at the same position.
                old = old_curves[old_curve]
                new = self.curve_list[old_curve]
                if old_point + 1 < len(old) and old_point + 1 < len(new):
                    a, b = old[old_point + 1], new[old_point + 1]
                    same_prefix &= (np.allclose(a[:2] + shift, b[:2], atol=1e-6, rtol=0) and
                                    np.allclose(a[2:], b[2:], atol=1e-6, rtol=0))
                else:
                    same_prefix = False
                if same_prefix:
                    self.curve_index, self.point_index = old_curve, old_point

    def project_translation_progress(self, state, previous_curves, previous_progress):
        """Carry a compatible translation cursor onto a re-sampled route."""
        curve_index, point_index = previous_progress
        if (self.curve_index, self.point_index) != (0, 0) or (curve_index, point_index) == (0, 0):
            return
        if curve_index >= len(previous_curves) or curve_index >= len(self.curve_list):
            return
        old = previous_curves[curve_index]
        new = self.curve_list[curve_index]
        if point_index + 1 >= len(old) or len(new) < 2:
            return
        a, b = old[point_index:point_index + 2]
        if self._rotation_edge(a, b) or np.sign(a[3, 0]) != np.sign(new[0][3, 0]):
            return
        tangent = (b[:2, 0] - a[:2, 0])
        if np.linalg.norm(tangent) <= 1e-8:
            return

        pos = state[:2, 0]
        old_delta = pos - a[:2, 0]
        allowed = max(self.interval, self.close_threshold)
        if abs(tangent[0] * old_delta[1] - tangent[1] * old_delta[0]) / np.linalg.norm(tangent) > allowed:
            return
        for i, (start, end) in enumerate(zip(new, new[1:])):
            if self._rotation_edge(start, end):
                return  # require measured progress through stationary yaw segments
            edge = end[:2, 0] - start[:2, 0]
            norm_sq = float(edge @ edge)
            if norm_sq <= 1e-16 or edge @ tangent <= 0.:
                continue
            offset = pos - start[:2, 0]
            fraction = float(offset @ edge / norm_sq)
            if 0. <= fraction <= 1. and np.linalg.norm(offset - fraction * edge) <= allowed:
                self.curve_index = curve_index
                self.point_index = i
                return

    def cal_average_interval(self, path):

        '''
        calculate the average interval of the given path

        Args:
            path: list of points, each point is a numpy array of shape (4, 1)
        '''

        n = len(path)

        if n < 2:
            return 0
        
        dist_sum = 0.0
        for point1, point2 in zip(path, path[1:]):
            x1, y1 = point1[0:2]
            x2, y2 = point2[0:2]
            dist_sum += math.hypot(x2 - x1, y2 - y1)

        return dist_sum / (n - 1)

    @staticmethod
    def _angle_delta(start, end):
        raw = end - start
        delta = math.atan2(math.sin(raw), math.cos(raw))
        # Preserve the sign of an explicitly directed half turn.
        if abs(abs(delta) - math.pi) < 1e-9:
            return math.copysign(math.pi, raw)
        return delta

    def _is_rotation(self, index):
        if getattr(self.robot, "kinematics", "diff") != "diff" or index >= len(self.cur_curve) - 1:
            return False
        a, b = self.cur_curve[index:index + 2]
        return self._rotation_edge(a, b)

    def _rotation_edge(self, a, b):
        if getattr(self.robot, "kinematics", "diff") != "diff":
            return False
        return (np.linalg.norm(a[:2] - b[:2]) <= 1e-3 and
                abs(self._angle_delta(float(a[2, 0]), float(b[2, 0]))) > 1e-6)

    def pending_rotation(self, state):
        """Return (end yaw, signed remaining angle) for the current turn run.

        Call closest_point first to consume measured progress. Later turns are
        not activated merely because their yaw matches the current state.
        """
        if not self._is_rotation(self.point_index):
            return None
        index = self.point_index
        start = float(self.cur_curve[index][2, 0])
        delta = self._angle_delta(start, float(self.cur_curve[index + 1][2, 0]))
        direction = np.sign(delta)
        remaining = delta - self._angle_delta(start, float(state[2, 0]))
        while self._is_rotation(index + 1):
            next_delta = self._angle_delta(float(self.cur_curve[index + 1][2, 0]),
                                           float(self.cur_curve[index + 2][2, 0]))
            if np.sign(next_delta) != direction:
                break
            remaining += next_delta
            index += 1
        return float(self.cur_curve[index + 1][2, 0]), float(remaining)

    def closest_point(self, state, threshold=0.1, ind_range=10):

        was_rotating = self._is_rotation(self.point_index)
        min_dis = inf
        cur_index = self.point_index

        start = max(cur_index, 0)
        end = min(cur_index + ind_range, len(self.cur_curve))

        for index in range(start, end):
            # Never search past an unconsumed stationary turn.
            if index > start and self._is_rotation(index - 1):
                break
            dis = distance(state[0:2], self.cur_curve[index][0:2])
            if index > start and self._is_rotation(index) and dis >= threshold:
                break  # A later turn activates when tracking reaches its anchor.

            if dis < min_dis:
                min_dis = dis
                self.point_index = index
                if dis < threshold:
                    break

        while self._is_rotation(self.point_index):
            a, b = self.cur_curve[self.point_index:self.point_index + 2]
            if not was_rotating and np.linalg.norm(state[:2] - a[:2]) >= threshold:
                break
            delta = self._angle_delta(float(a[2, 0]), float(b[2, 0]))
            progress = self._angle_delta(float(a[2, 0]), float(state[2, 0]))
            continuing = (self._is_rotation(self.point_index + 1) and np.sign(delta) ==
                          np.sign(self._angle_delta(float(b[2, 0]),
                              float(self.cur_curve[self.point_index + 2][2, 0]))))
            passed = np.sign(delta) * progress >= abs(delta)
            downstream = False
            if passed and not continuing and self.point_index + 2 < len(self.cur_curve):
                # A refreshed anchor can be behind a robot already travelling
                # on the following edge. Do not pull it back to a passed turn.
                edge = self.cur_curve[self.point_index + 2][:2, 0] - b[:2, 0]
                length = np.linalg.norm(edge)
                if length > 1.e-8:
                    offset = state[:2, 0] - b[:2, 0]
                    along = (offset @ edge) / length
                    downstream = (along > threshold and
                                  np.linalg.norm(offset - along * edge / length) <= threshold)
            if (abs(self._angle_delta(float(state[2, 0]), float(b[2, 0]))) <= self.yaw_arrive_threshold
                    or (passed and (continuing or downstream))):
                self.point_index += 1
                was_rotating = True
            else:
                break
        return min_dis

    def find_interaction_point(self, ref_state, ref_index, length):

        circle = np.squeeze(ref_state[0:2])

        while True:

            if ref_index > len(self.cur_curve) - 2:
                end_point = self.cur_curve[-1][0:3].copy()
                end_point[2] = WrapToPi(end_point[2])
                return end_point, ref_index

            if self._is_rotation(ref_index):
                return self.cur_curve[ref_index][0:3].copy(), ref_index
            cur_point = self.cur_curve[ref_index]
            next_point = self.cur_curve[ref_index + 1]
            segment = [np.squeeze(cur_point[0:2]), np.squeeze(next_point[0:2])]
            interaction_point = self.range_cir_seg(circle, length, segment)

            if interaction_point is not None:
                diff = WrapToPi(next_point[2, 0] - cur_point[2, 0])
                theta = WrapToPi(cur_point[2, 0] + diff / 2)
                state_ref = np.append(interaction_point, theta).reshape((3, 1))

                return state_ref, ref_index

            else:
                ref_index += 1

    def range_cir_seg(self, circle, r, segment):

        # find the intersection point between the circle and the segment

        assert (
            circle.shape == (2,)
            and segment[0].shape == (2,)
            and segment[1].shape == (2,)
        )

        sp = segment[0]
        ep = segment[1]

        d = ep - sp

        if np.linalg.norm(d) == 0:
            return None

        f = sp - circle

        a = d @ d
        b = 2 * f @ d
        c = f @ f - r**2

        discriminant = b**2 - 4 * a * c

        if discriminant < 0:
            return None
        else:

            # t1 = (-b - sqrt(discriminant)) / (2 * a)
            t2 = (-b + sqrt(discriminant)) / (2 * a)

            if t2 >= 0 and t2 <= 1:
                int_point = sp + t2 * d
                return int_point

            return None

    def check_arrive(
        self,
        state,
    ):

        self.init_check(state)  # check if the initial path is set
        self.closest_point(
            state, self.close_threshold, self.ind_range
        )  # find the closest point on the path

        if self.check_curve_arrive(state, self.arrive_threshold, self.arrive_index_threshold):
            
            if self.curve_index + 1 >= self.curve_number:
                
                if self.loop:
                    self.curve_index = 0
                    self.point_index = 0

                    print("Info: loop, reset the path")
                    # self.initial_path.reverse()
                    # self.split_path_with_gear()
                    return False
                else:
                    if not self.arrive_flag:
                        print("Info: arrive at the end of the path")
                        self.arrive_flag = True
                    return True
            else:
                self.curve_index += 1
                self.point_index = 0

        return False

    def check_curve_arrive(self, state, arrive_threshold=0.1, arrive_index_threshold=2):

        final_point = self.cur_curve[-1][0:2]
        arrive_distance = np.linalg.norm(state[0:2] - final_point)

        pending_rotation = any(self._is_rotation(i) for i in range(self.point_index, len(self.cur_curve) - 1))
        final_yaw_ok = (getattr(self.robot, "kinematics", "diff") != "diff" or self.curve_index + 1 < self.curve_number or
                        abs(self._angle_delta(float(state[2, 0]), float(self.cur_curve[-1][2, 0]))) <= self.yaw_arrive_threshold)
        return (arrive_distance < arrive_threshold and not pending_rotation and final_yaw_ok
                and self.point_index >= (len(self.cur_curve) - arrive_index_threshold - 2))

    def split_path_with_gear(self):
        """
        split initial path into multiple curves by gear
        """

        if not hasattr(self, "initial_path"):
            raise AttributeError("Object must have a 'initial_path' attribute")

        self.curve_list = []
        current_curve = []
        current_gear = self.initial_path[0][-1]

        for point in self.initial_path:
            if point[-1] != current_gear:
                # Retain a stationary turn that crosses a gear boundary.
                if current_curve and self._rotation_edge(current_curve[-1], point):
                    boundary = point.copy()
                    boundary[-1] = current_gear
                    current_curve.append(boundary)
                self.curve_list.append(current_curve)
                current_curve = []
                current_gear = point[-1]

            # Exact duplicate samples do not interrupt a continuous turn.
            if current_curve and np.array_equal(current_curve[-1], point):
                continue
            current_curve.append(point)

        # Append the last curve
        if current_curve:
            self.curve_list.append(current_curve)

    def init_path_with_state(self, state):

        assert len(self.waypoints) > 0, "Error: waypoints are not set"

        if isinstance(self.waypoints, list):
            self.waypoints = [state] + self.waypoints
        elif isinstance(self.waypoints, np.ndarray):
            self.waypoints = np.vstack([state, self.waypoints])

        if self.loop:
            self.waypoints = self.waypoints + [self.waypoints[0]]

        self.initial_path = self.cg.generate_curve(
            self.curve_style, self.waypoints, self.interval, self.min_radius, True
        )

        if self.curve_style == 'line':
            # Ensure consistent angles for line curve
            self._ensure_consistent_angles()

    def init_check(self, state):

        if self.initial_path is None:
            print("initial path is not set, generate path with the current state")
            self.set_ipath_with_state(state)

    def set_ipath_with_state(self, state):

        self.init_path_with_state(state[0:3])
        self.split_path_with_gear()
        # self.path_index = 0
        self.curve_index = 0
        self.point_index = 0

    def update_initial_path_from_goal(self, start, goal):

        if self.loop:
            waypoints = [start, goal, start]
        else:
            waypoints = [start, goal]

        self.initial_path = self.cg.generate_curve(
            self.curve_style, waypoints, self.interval, self.min_radius, True
        )
        
        if self.curve_style == 'line':
            # Ensure consistent angles for line curve
            self._ensure_consistent_angles()

        self.split_path_with_gear()
        # self.path_index = 0
        self.curve_index = 0
        self.point_index = 0
        self.waypoints = waypoints

    def set_ipath_with_waypoints(self, waypoints):
        self.initial_path = self.cg.generate_curve(
            self.curve_style, waypoints, self.interval, self.min_radius, True
        )
        
        if self.curve_style == 'line':
            # Ensure consistent angles for line curve
            self._ensure_consistent_angles()

        self.split_path_with_gear()
        # self.path_index = 0
        self.curve_index = 0
        self.point_index = 0
        self.waypoints = waypoints

    def motion_predict_model(self, robot_state, vel, wheel_base, sample_time):

        if self.robot.kinematics == "acker":
            next_state = self.ackermann_model(robot_state, vel, wheel_base, sample_time)

        elif self.robot.kinematics == "diff":
            next_state = self.diff_model(robot_state, vel, sample_time)
        
        elif self.robot.kinematics == "omni":
            next_state = self.omni_model(robot_state, vel, sample_time)

        return next_state

    def ackermann_model(self, car_state, vel, wheel_base, sample_time):

        assert car_state.shape == (3, 1) and vel.shape == (2, 1)

        phi = car_state[2, 0]

        v = vel[0, 0]
        psi = vel[1, 0]

        ds = np.array([[v * cos(phi)], [v * sin(phi)], [v * tan(psi) / wheel_base]])

        next_state = car_state + ds * sample_time

        # next_state[2, 0] = wraptopi(next_state[2, 0])

        return next_state

    def diff_model(self, robot_state, vel, sample_time):

        assert robot_state.shape == (3, 1) and vel.shape == (2, 1)

        phi = robot_state[2, 0]
        v = vel[0, 0]
        w = vel[1, 0]

        ds = np.array([[v * cos(phi)], [v * sin(phi)], [w]])

        next_state = robot_state + ds * sample_time

        # next_state[2, 0] = wraptopi(next_state[2, 0])

        return next_state
    
    def omni_model(self, robot_state, vel, sample_time):

        assert robot_state.shape[0] >= 2 and vel.shape == (2, 1)

        vx = vel[0, 0] * cos(vel[1, 0])
        vy = vel[0, 0] * sin(vel[1, 0])
        omni_vel = np.array([[vx], [vy], [0]])

        next_state = robot_state + sample_time * omni_vel
       
        return next_state

    @property
    def cur_waypoints(self):
        return self.waypoints

    @property
    def cur_curve(self):
        return self.curve_list[self.curve_index]

    @property
    def cur_point(self):
        return self.cur_curve[self.point_index]

    @property
    def curve_number(self):
        return len(self.curve_list)

    def default_turn_radius(self):

        if self.robot.kinematics == "acker":
            max_psi = self.robot.max_speed[1]
            default_radius = self.robot.L / tan(max_psi)  # radius =  wheelbase / tan(psi)
        else:
            default_radius = 0.0

        return default_radius

    def _ensure_consistent_angles(self):
        """
        Ensure that all points in the initial path have consistent angles.
        For line curves, angles should represent the direction of travel.
        """
        if self.initial_path is None or len(self.initial_path) < 2:
            return
        
        for i in range(len(self.initial_path) - 1):
            current_point = self.initial_path[i]
            next_point = self.initial_path[i + 1]
            
            dx = next_point[0, 0] - current_point[0, 0]
            dy = next_point[1, 0] - current_point[1, 0]
            
            theta = math.atan2(dy, dx)
            
            current_point[2, 0] = theta
        
        if len(self.initial_path) >= 2:
            self.initial_path[-1][2, 0] = self.initial_path[-2][2, 0]

    def trans_to_np_list(self, point_list):

        if point_list is None:
            return []

        return [np.c_[p] if isinstance(p, list) else p for p in point_list]
