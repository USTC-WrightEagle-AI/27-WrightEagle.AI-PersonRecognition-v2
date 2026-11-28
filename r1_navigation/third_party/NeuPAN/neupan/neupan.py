'''
neupan file is the main class for the NeuPan algorithm. It wraps the PAN class and provides a more user-friendly interface.

Developed by Ruihua Han
Copyright (c) 2025 Ruihua Han <hanrh@connect.hku.hk>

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
'''

import math
import time
import yaml
import torch
from neupan.robot import robot
from neupan.blocks import InitialPath, PAN
from neupan.blocks.initial_path import stopping_speed
from neupan import configuration
from neupan.util import time_it, file_check, get_transform
import numpy as np
import torch
from neupan.configuration import np_to_tensor, tensor_to_np, to_device
from math import cos, sin

def _control_sequences(controls):
    return [[int(np.sign(value)) for value in row if abs(value) > 0.02]
            for row in controls[:, :3]]


def _continuity_penalty(controls, intent, margin):
    sequences = _control_sequences(controls)
    reversals = sum(bool(seq) and old != 0 and seq[0] != old
                    for old, seq in zip(intent, sequences))
    switches = sum(sum(a != b for a, b in zip(seq, seq[1:])) for seq in sequences)
    return margin * (reversals + 0.25 * switches)


class neupan(torch.nn.Module):

    """
    Args:
        receding: int, the number of steps in the receding horizon.
        step_time: float, the time step in the MPC framework.
        ref_speed: float, the reference speed of the robot.
        device: str, the device to run the algorithm on. 'cpu' or 'cuda'.
        robot_kwargs: dict, the keyword arguments for the robot class.
        ipath_kwargs: dict, the keyword arguments for the initial path class.
        pan_kwargs: dict, the keyword arguments for the PAN class.
        adjust_kwargs: dict, the keyword arguments for the adjust class
        train_kwargs: dict, the keyword arguments for the train class
        time_print: bool, whether to print the forward time of the algorithm.
        collision_threshold: float, the threshold for the collision detection. If collision, the algorithm will stop.
    """

    def __init__(
        self,
        receding: int = 10,
        step_time: float = 0.1,
        ref_speed: float = 4.0,
        device: str = "cpu",
        robot_kwargs: dict = None,
        ipath_kwargs: dict = None,
        pan_kwargs: dict = None,
        adjust_kwargs: dict = None,
        train_kwargs: dict = None,
        **kwargs,
    ) -> None:
        super(neupan, self).__init__()

        # mpc parameters
        self.T = receding
        self.dt = step_time
        self.ref_speed = ref_speed

        configuration.device = torch.device(device)
        configuration.time_print = kwargs.get("time_print", False)
        self.collision_threshold = kwargs.get("collision_threshold", 0.1)
        # initialization
        self.cur_vel_array = np.zeros((2, self.T))
        self.robot = robot(receding, step_time, **robot_kwargs)

        self.ipath = InitialPath(
            receding, step_time, ref_speed, self.robot, **ipath_kwargs
        )
        self.goal_recovery_position_error = float(ipath_kwargs.get("goal_recovery_position_error_m", 0.))
        self.goal_recovery_yaw_error = float(ipath_kwargs.get("goal_recovery_yaw_error_rad", 0.))
        self.goal_recovery_timing_error = float(ipath_kwargs.get("goal_recovery_timing_error_sec", 0.))
        if any(not math.isfinite(value) or value < 0. for value in
               (self.goal_recovery_position_error, self.goal_recovery_yaw_error, self.goal_recovery_timing_error)):
            raise ValueError("invalid goal recovery uncertainty")
            
        pan_kwargs["adjust_kwargs"] = adjust_kwargs
        pan_kwargs["train_kwargs"] = train_kwargs
        self.dune_train_kwargs = train_kwargs

        self.pan = PAN(receding, step_time, self.robot, **pan_kwargs)
        self._fixed_dune_layer = self.pan.dune_layer
        self.candidate_avoidance_enabled = bool(pan_kwargs.get("candidate_avoidance_enabled", False))
        self.preferred_avoidance_side = 0
        self.preferred_avoidance_mode = None
        self.last_valid_avoidance_seed = None
        self._explicit_escape_preference = None
        self._goal_stop = None
        self._goal_recovery_cursor = 0
        self._route_rejoin = None
        self._blocked_route = None
        self.motion_intent = [0, 0]
        self.candidate_search_cursor = 0
        self.info = {"stop": False, "arrive": False, "collision": False}

    def set_dynamic_geometry(self, components, source_age_sec=0., *, chassis_height=None):
        """Install one immutable robot geometry snapshot for the next solve.

        The fixed-body DUNE remains available for an explicitly requested
        reset. The fixed chassis is always included with the supplied arm components.
        """
        from neupan.dynamic_geometry import DynamicGeometry
        from neupan.blocks.dynamic_dune import DynamicDUNE
        if self.pan.no_obs:
            raise ValueError("dynamic geometry requires obstacle optimization")
        chassis = np.asarray(self.robot.vertices, dtype=np.float64).T
        if chassis_height is not None:
            chassis = dict(polygon_xy=chassis, z_min=chassis_height[0],
                           z_max=chassis_height[1], uncertainty_rate_mps=0.)
        geometry = DynamicGeometry([chassis, *components],source_age_sec=source_age_sec)
        if isinstance(self.pan.dune_layer, DynamicDUNE):
            self.pan.dune_layer.geometry = geometry
            self.pan.dune_layer.inactive_distance = float(self.pan.nrmp_layer.d_max.detach().cpu().item()) + 1.
        else:
            self.pan.dune_layer = DynamicDUNE(geometry,self.dt,
                float(self.pan.nrmp_layer.d_max.detach().cpu().item())+1.)
        self.pan.dynamic_geometry = geometry
        return geometry

    def clear_dynamic_geometry(self):
        """Explicitly restore the original fixed-body distance model."""
        self.pan.dune_layer = self._fixed_dune_layer
        self.pan.dynamic_geometry = None

    @classmethod
    def init_from_yaml(cls, yaml_file, **kwargs):
        abs_path = file_check(yaml_file)

        with open(abs_path, "r") as f:
            config = yaml.safe_load(f)
            config.update(kwargs)

        config["robot_kwargs"] = config.pop("robot", dict())
        config["ipath_kwargs"] = config.pop("ipath", dict())
        config["pan_kwargs"] = config.pop("pan", dict())
        config["adjust_kwargs"] = config.pop("adjust", dict())
        config["train_kwargs"] = config.pop("train", dict())

        return cls(**config)

    @time_it("neupan forward")
    def forward(self, state, points, velocities=None,
                measured_velocity=None, point_heights=None, point_scope=None,
                terminal_controls=None, search_deadline=None, observed_state=None,
                route_goal=None, observed_route_only=False, observation_id=None,
                completion_goal=None, completion_tolerances=None, completion_observed=False,
                translation_observed=None, goal_pose_observed=None, terminal_point_error=None,
                terminal_prefix_observed=None, terminal_stop_latency=0., terminal_handoff=None, terminal_observed_at=None):
        """
        state: current state of the robot, matrix (3, 1), x, y, theta
        points: current input obstacle point positions, matrix (2, N), N is the number of obstacle points.
        velocities: current velocity of each obstacle point, matrix (2, N), N is the number of obstacle points. vx, vy
        """

        assert state.shape[0] >= 3
        if point_heights is not None:
            point_heights = np.asarray(point_heights, dtype=np.float64).reshape(-1)
            if points is None or point_heights.shape != (points.shape[1],) or np.isinf(point_heights).any():
                raise ValueError("point heights must match obstacle points")
        if point_scope is not None:
            point_scope = np.asarray(point_scope, dtype=np.uint8).reshape(-1)
            if points is None or point_scope.shape != (points.shape[1],) or np.any(point_scope > 2):
                raise ValueError("point scopes must match obstacle points")
        self.info["stop_reason"] = "none"
        retry_search = self.info.pop("candidate_search_deferred", False)
        self.info.pop("avoidance_candidates", None)
        self.info.pop("avoidance_side", None)
        self.info.pop("candidate_infeasible", None)
        self.info.pop("explicit_rotation_candidate", None)
        self.info.pop("route_tracking", None)
        self.info.pop("passed_turn_recovery", None)
        self.info.pop("passed_turn_checked_angle_rad", None)
        self.info.pop("passed_turn_unverified", None)
        self.info.pop("passed_turn_status", None)
        self.info.pop("goal_region_witness", None)
        self.info.pop("candidate_search_outcome", None)
        self.info.pop("goal_stop_rejection", None)
        self.info.pop("route_blocked_settled", None)
        observed = state if observed_state is None else observed_state
        terminal_start, terminal_velocity = state, measured_velocity
        terminal_motion = (measured_velocity, terminal_observed_at)
        if (terminal_handoff is not None and measured_velocity is not None and completion_goal is not None
                and np.linalg.norm(observed[:2] - np.asarray(completion_goal).reshape(3, 1)[:2])
                <= self.ipath.terminal_handover_distance and self.robot.kinematics == "diff"):
            terminal_start, terminal_velocity = self._terminal_handoff_prediction(
                observed, measured_velocity, terminal_handoff)
        path_arrived = self.ipath.check_arrive(observed)
        tail = None
        goal_region_witness = None
        continuing_goal_recovery = self._goal_stop is not None and self._goal_stop.get("stalled_turn", False)
        if completion_goal is not None and completion_tolerances is not None and not self.ipath.loop:
            goal = np.asarray(completion_goal).reshape(3, 1)
            distance = float(np.linalg.norm(observed[:2] - goal[:2]))
            angle = self.ipath._angle_delta(float(observed[2, 0]), float(goal[2, 0]))
            xy_tolerance, yaw_tolerance = completion_tolerances
            self.info["requested_goal_error"] = [distance, abs(angle)]
            arrive = distance <= xy_tolerance and abs(angle) <= yaw_tolerance
            if not arrive:
                geometry = getattr(self.pan, "dynamic_geometry", None)
                if (geometry is not None and velocities is None
                        and distance <= self.ipath.terminal_handover_distance):
                    goal_region_witness = geometry.chassis_blocks_goal_region(
                        goal, xy_tolerance, yaw_tolerance, points, point_heights, point_scope)
                if goal_region_witness is not None and measured_velocity is not None:
                    self.info["goal_region_witness"] = goal_region_witness
                    if np.any(np.abs(measured_velocity) > 1.e-6):
                        tail = self._swept_braking_candidate(
                            observed, np.zeros(self.T), measured_velocity,
                            (points, velocities, point_heights, point_scope), decision="goal_region_braking")
                    if tail is None:
                        self.info.update(arrive=False, stop=True, stop_reason="goal_region_blocked")
                        return np.zeros((2, 1)), self.info
                    state = observed
                route_ended = path_arrived or self.ipath.arrive_flag
                if (tail is None and continuing_goal_recovery
                        and (goal_pose_observed is not None or terminal_prefix_observed is not None)
                        and points is not None and terminal_controls is None
                        and (not observed_route_only or terminal_prefix_observed is not None)):
                    tail = self._near_goal_recovery(
                        terminal_start, goal, terminal_velocity, (points, velocities, point_heights, point_scope),
                        completion_tolerances, search_deadline, goal_pose_observed, observed_state=observed,
                        point_error=terminal_point_error, prefix_observed=terminal_prefix_observed,
                        stop_latency=terminal_stop_latency, observation_motion=terminal_motion)
                    if tail is not None:
                        state = terminal_start
                if (tail is None and distance <= xy_tolerance and completion_observed
                        and points is not None and measured_velocity is not None):
                    tail = self._requested_goal_turn(
                        observed, goal, measured_velocity, (points, velocities, point_heights, point_scope),
                        xy_tolerance, yaw_tolerance, search_deadline)
                    if tail is not None:
                        state = observed
                if tail is None and route_ended:
                    reason = ("route_end_outside_requested_goal" if distance > xy_tolerance
                              else "requested_goal_turn_unverified")
                    self.info.update(arrive=False, stop=True, stop_reason=reason)
                    return np.zeros((2, 1)), self.info
        else:
            arrive = path_arrived
            self.info.pop("requested_goal_error", None)
        if arrive:
            self._explicit_escape_preference = None
            self.info["arrive"] = True
            self.info["stop"] = False
            return np.zeros((2, 1)), self.info
        self.info["arrive"] = False
        compare_candidates = (self.candidate_avoidance_enabled and
                              self.robot.kinematics == "diff" and not self.pan.no_obs)
        explicit = (self.ipath.pending_rotation(observed)
                    if tail is None and compare_candidates and terminal_controls is None else None)
        if (tail is None and explicit is None and compare_candidates and terminal_controls is None
                and not observed_route_only and
                points is not None and measured_velocity is not None):
            explicit = self._recover_passed_turn(
                observed, measured_velocity, (points, velocities, point_heights, point_scope),
                deadline=search_deadline)
        passed_turn_unverified = self.info.get("passed_turn_unverified", False)
        if explicit is not None or passed_turn_unverified:
            # Turn progress and its braking rollout start at the same observed
            # pose. The extrapolated pose cannot consume the final yaw knot.
            state = observed
        nom_input_np = self.ipath.generate_nom_ref_state(
            state, self.cur_vel_array, self.ref_speed, measured_velocity)

        self._approach_limit = (self._approach_speed_limit(nom_input_np[3], measured_velocity)
                                if explicit is None and terminal_controls is None else None)
        full_points, full_heights, full_scope = points, point_heights, point_scope
        full_velocities = velocities
        heading_delta = (self._heading_target(state, nom_input_np[2], nom_input_np[3])
                         if compare_candidates and tail is None else None)
        if explicit is not None or heading_delta is not None:
            self.info["route_tracking"] = dict(
                decision="explicit_turn" if explicit is not None else "heading_alignment")
        if heading_delta is None and self.preferred_avoidance_mode == "heading":
            self.preferred_avoidance_side = 0
            self.preferred_avoidance_mode = None
        if tail is not None:
            direct = tail
        elif observed_route_only:
            direct = None
            if (compare_candidates and explicit is None and heading_delta is None
                    and measured_velocity is not None and full_points is not None
                    and self.pan.dynamic_geometry is not None):
                for fraction in (1., .5, .25):
                    if search_deadline is not None and time.monotonic() >= search_deadline:
                        break
                    direct = self._track_route_prefix(
                        observed, nom_input_np, measured_velocity,
                        (full_points, full_velocities, full_heights, full_scope),
                        distance_fraction=fraction, observed=translation_observed)
                    if direct is not None:
                        state = observed
                        break
            if direct is None:
                self.info.update(stop=True, stop_reason="terminal_observation_unavailable")
                return np.zeros((2, 1)), self.info
        elif terminal_controls is not None:
            direct = self._terminal_control_candidate(
                state, terminal_controls, full_points, full_heights, full_scope)
            if direct is None:
                self.info["stop"] = True
                self.info["stop_reason"] = "terminal_goal_blocked"
                return np.zeros((2, 1)), self.info
        else:
            direct = (self._explicit_rotation_candidate(state, explicit[1],
                        full_points, full_velocities, measured_velocity, full_heights, full_scope)
                      if explicit is not None else None)
            if explicit is None:
                self._explicit_escape_preference = None
                scene = (full_points, full_velocities, full_heights, full_scope)
                if (compare_candidates and not passed_turn_unverified and measured_velocity is not None
                        and full_points is not None and getattr(self.pan, "dynamic_geometry", None) is not None):
                    active_detour = (self.preferred_avoidance_side != 0 and
                                     self.preferred_avoidance_mode in ("forward", "reverse", "turn", "retreat"))
                    if active_detour or self._route_rejoin is not None:
                        direct = self._rejoin_active_route(
                            state, nom_input_np, measured_velocity, scene, search_deadline,
                            goal=route_goal, tolerances=completion_tolerances)
                    else:
                        self._route_rejoin = None
                    if direct is None and self._blocked_route and "reverse_corner" in self._blocked_route:
                        direct = self._continue_reverse_corner(state, nom_input_np, measured_velocity, scene)
                    if direct is None and route_goal is not None:
                        direct = self._goal_stop_candidate(
                            observed, state, route_goal, measured_velocity, scene, search_deadline)
                if (passed_turn_unverified and not continuing_goal_recovery and goal_pose_observed is not None
                        and completion_goal is not None and completion_tolerances is not None):
                    direct = self._near_goal_recovery(
                        terminal_start, completion_goal, terminal_velocity, scene,
                        completion_tolerances, search_deadline, goal_pose_observed, observed_state=observed,
                        point_error=terminal_point_error, prefix_observed=terminal_prefix_observed,
                        stop_latency=terminal_stop_latency, observation_motion=terminal_motion)
                    if direct is not None:
                        state = terminal_start
                if passed_turn_unverified and direct is None:
                    checked_angle = self.info.get("passed_turn_checked_angle_rad")
                    if (checked_angle is not None and self.info.get("passed_turn_status") == "search_budget"
                            and abs(checked_angle) > self.ipath.yaw_arrive_threshold):
                        direct = self._explicit_rotation_candidate(
                            state, checked_angle, full_points, full_velocities,
                            measured_velocity, full_heights, full_scope)
                        if direct is not None:
                            self.info["candidate_search_deferred"] = True
                            self.info.setdefault("route_tracking", {})["decision"] = "passed_turn_checked_prefix"
                if passed_turn_unverified and direct is None:
                    motion = np.asarray(measured_velocity, dtype=float).reshape(2)
                    if np.isfinite(motion).all() and np.any(np.abs(motion) > 1.e-6):
                        direct = self._swept_braking_candidate(
                            state, np.zeros(self.T), motion,
                            (full_points, full_velocities, full_heights, full_scope),
                            decision="passed_turn_braking")
                elif (direct is None and compare_candidates and measured_velocity is not None
                      and full_points is not None):
                    direct = self._approach_braking_candidate(
                        state, nom_input_np, measured_velocity,
                        (full_points, full_velocities, full_heights, full_scope))
                if passed_turn_unverified and direct is None:
                    self.info["stop"] = True
                    self.info["stop_reason"] = "passed_turn_rejoin_unverified"
                    if self.info.get("passed_turn_status") == "search_budget":
                        self.info["candidate_search_deferred"] = True
                    return np.zeros((2, 1)), self.info
                _, initial_error = self._route_projection(state[:2], nom_input_np[2])
                active_off_route = (self.preferred_avoidance_side in (-1, 1) and
                                    self.preferred_avoidance_mode in ("forward", "reverse", "turn", "retreat") and
                                    initial_error[0] > self.ipath.route_tracking_tolerance)
                if (direct is None and not active_off_route and compare_candidates and full_points is not None and measured_velocity is not None
                        and getattr(self.pan, "dynamic_geometry", None) is not None):
                    direct = self._track_route_prefix(
                        state, nom_input_np, measured_velocity,
                        (full_points, full_velocities, full_heights, full_scope))
                terminal_in_horizon = (
                    self.ipath.curve_index + 1 == self.ipath.curve_number
                    and np.linalg.norm(nom_input_np[2][:2, -1] - self.ipath.cur_curve[-1][:2, 0])
                    <= self.ipath.close_threshold
                )
                if (direct is None and terminal_in_horizon and not continuing_goal_recovery
                        and goal_pose_observed is not None and completion_goal is not None
                        and completion_tolerances is not None and full_points is not None):
                    direct = self._near_goal_recovery(
                        terminal_start if terminal_handoff is not None else state, completion_goal,
                        terminal_velocity, scene, completion_tolerances, search_deadline, goal_pose_observed,
                        observed_state=observed, point_error=terminal_point_error,
                        prefix_observed=terminal_prefix_observed, stop_latency=terminal_stop_latency, observation_motion=terminal_motion)
                    if direct is not None and terminal_handoff is not None:
                        state = terminal_start
                if (direct is None and heading_delta is not None and terminal_in_horizon
                        and self.preferred_avoidance_mode in (None, "heading")):
                    direct = self._explicit_rotation_candidate(
                        state, heading_delta, full_points, full_velocities, measured_velocity, full_heights, full_scope)
                    if direct is not None:
                        # A feasible turn already aligns the chassis with the
                        # current travel segment. The sweep includes braking from
                        # the measured velocity and the entire arm geometry.
                        self.info["explicit_rotation_candidate"]["seed_mode"] = "heading"
                        self.preferred_avoidance_side = int(np.sign(heading_delta))
                        self.preferred_avoidance_mode = "heading"
            elif direct is None:
                # Retain the chosen escape until this turn knot is consumed.
                # A clear scan can resume the turn while braking from the
                # actual velocity. If it is blocked again, test the same
                # escape first with the new geometry.
                direct = self._explicit_rotation_escape(
                    state, explicit[1], full_points, full_velocities, measured_velocity,
                    full_heights, full_scope, search_deadline=search_deadline)

        point_indices = None if points is None else np.arange(points.shape[1])
        self.info["dynamic_input_points"] = 0 if points is None else int(points.shape[1])
        if direct is None:
            # The 3-D observation can contain tens of thousands of returns. Limit
            # repeated candidate solves to real samples selected against the whole
            # initial horizon; retain spatial coverage and rank by live geometry.
            # The unabridged observation remains available to continuation checks.
            max_preselected = self.pan.dune_max_num * 2
            if (getattr(self.pan, "dynamic_geometry", None) is not None and points is not None and
                    max_preselected > 0 and points.shape[1] > max_preselected and velocities is None):
                # Cull only points whose component AABBs stay outside the nominal
                # horizon and configured soft influence range. Keep a coverage
                # sample; all original points are still checked against the final
                # candidate trajectories below.
                influence=float(self.pan.nrmp_layer.d_max.detach().cpu().item())
                near=self.pan.dynamic_geometry.trajectory_collision_candidates(
                    nom_input_np[2][:3,:],points,point_heights,point_scope,padding=influence,
                    sample_times=np.arange(nom_input_np[2].shape[1])*self.dt)
                coverage=np.linspace(0,points.shape[1]-1,self.pan.dune_max_num,dtype=np.int64)
                near[coverage]=True
                selected=np.flatnonzero(near)
                points=points[:,selected]
                point_indices=point_indices[selected]
                if point_heights is not None: point_heights=point_heights[selected]
                if point_scope is not None: point_scope=point_scope[selected]
            if (getattr(self.pan, "dynamic_geometry", None) is not None and points is not None and
                    max_preselected > 0 and points.shape[1] > max_preselected):
                point_tensor=np_to_tensor(points)
                point_velocity=(torch.zeros_like(point_tensor) if velocities is None else np_to_tensor(velocities))
                selected=self.pan.select_obstacle_indices(
                    np_to_tensor(nom_input_np[2]),point_tensor,point_velocity,max_preselected,self.dt,
                    robot_geometry=self.pan.dynamic_geometry,
                    point_heights=None if point_heights is None else np_to_tensor(point_heights),
                    point_scope=None if point_scope is None else to_device(torch.as_tensor(point_scope))).cpu().numpy()
                points=points[:,selected]
                point_indices=point_indices[selected]
                if velocities is not None: velocities=velocities[:,selected]
                if point_heights is not None: point_heights=point_heights[selected]
                if point_scope is not None: point_scope=point_scope[selected]
        self.info["dynamic_selected_points"] = 0 if points is None else int(points.shape[1])

        # convert to tensor
        nom_input_tensor = [np_to_tensor(n) for n in nom_input_np]
        obstacle_points_tensor = np_to_tensor(points) if points is not None else None
        point_velocities_tensor = (
            np_to_tensor(velocities) if velocities is not None else None
        )

        measured_velocity_tensor = (
            np_to_tensor(measured_velocity) if measured_velocity is not None else None
        )
        if direct is not None:
            self._blocked_route = None
            opt_state_tensor, opt_vel_tensor, opt_distance_tensor = direct
        elif compare_candidates and (heading_delta is not None or
                                   (points is not None and points.shape[1])):
            escape_diagnostics = (self.info.get('avoidance_candidates', [])[1:]
                                  if explicit is not None else [])
            opt_state_tensor, opt_vel_tensor, opt_distance_tensor = self._solve_candidates(
                state, nom_input_np, points, velocities, measured_velocity, point_heights, point_scope,
                full_points, full_heights, full_scope, heading_delta=heading_delta,
                ordinary_translation=(explicit is None), full_velocities=full_velocities,
                point_indices=point_indices, search_deadline=search_deadline,
                retry_search=retry_search, observed_state=observed, observation_id=observation_id,
                completion_goal=completion_goal, completion_tolerances=completion_tolerances)
            if escape_diagnostics:
                self.info['avoidance_candidates'][1:1] = escape_diagnostics
        else:
            self._blocked_route = None
            opt_state_tensor, opt_vel_tensor, opt_distance_tensor = self.pan(
                *nom_input_tensor, obstacle_points_tensor, point_velocities_tensor,
                measured_velocity_tensor,
                None if point_heights is None else np_to_tensor(point_heights),
                None if point_scope is None else to_device(torch.as_tensor(point_scope)),
            )

        opt_state_np, opt_vel_np = tensor_to_np(opt_state_tensor), tensor_to_np(
            opt_vel_tensor
        )

        # Shift the previous solution with the receding horizon. Reusing its
        # first knot forever can repeatedly choose a zero first command while
        # postponing all movement to the second knot.
        self.cur_vel_array = (np.hstack((opt_vel_np[:, 1:], opt_vel_np[:, -1:]))
                              if self.candidate_avoidance_enabled and opt_vel_np.shape[1] > 1
                              else opt_vel_np)

        self.info["state_tensor"] = opt_state_tensor
        self.info["vel_tensor"] = opt_vel_tensor
        self.info["distance_tensor"] = opt_distance_tensor
        self.info['ref_state_tensor'] = nom_input_tensor[2]
        self.info['ref_speed_tensor'] = nom_input_tensor[3]

        self.info["ref_state_list"] = [
            state[:, np.newaxis] for state in nom_input_np[2].T
        ]
        self.info["opt_state_list"] = [state[:, np.newaxis] for state in opt_state_np.T]

        candidate_checked = "avoidance_candidates" in self.info
        candidate_infeasible = self.info.get("candidate_infeasible", False)
        if self.info.get("route_blocked_settled"):
            self.info.update(stop=True, stop_reason="route_blocked_no_progress")
            return np.zeros((2, 1)), self.info
        # The original current-pose threshold blocks escape even when every
        # point is outside the model and a candidate moves clear. With the
        # internal candidate planner enabled, use its full-horizon feasibility;
        # otherwise retain the original threshold semantics.
        if candidate_infeasible or (self.check_stop() and not candidate_checked):
            self.info["stop"] = True
            self.info["stop_reason"] = ("candidate_infeasible" if candidate_infeasible
                                        else "collision_threshold")
            return np.zeros((2, 1)), self.info
        self.info["stop"] = False

        action = opt_vel_np[:, 0:1]

        if self.robot.kinematics == 'omni':
            vel = opt_vel_np[:, 0:1]
            vx = vel[0, 0] * cos(vel[1, 0])
            vy = vel[0, 0] * sin(vel[1, 0])
            action = np.array([[vx], [vy]])

            self.info['omni_linear_speed'] = vel[0, 0]
            self.info['omni_orientation'] = vel[1, 0]

        return action, self.info

    def _rollout_controls(self, state, controls, subdivisions=1):
        states = [np.asarray(state[:3], dtype=np.float64).reshape(3, 1).copy()]
        for t in range(controls.shape[1]):
            for _ in range(subdivisions):
                states.append(self.ipath.motion_predict_model(
                    states[-1], controls[:, t:t+1], self.robot.L, self.dt / subdivisions))
        return np.hstack(states)

    def validate_remaining_trajectory(self, state, controls, elapsed, points, velocities=None, with_reason=False, duration_sec=None, point_heights=None, point_scope=None, witness_out=None,
                                      point_error=None, terminal=False, certified_duration=None):
        """Re-evaluate a previously optimized control horizon with current observations.

        This is a NeuPAN geometry check, not a separate collision-distance policy.
        Callers must independently verify sensor/pose freshness, task identity,
        and authorization; passing this test alone cannot authorize motion.
        """
        state = np.asarray(state, dtype=np.float64)
        controls = np.asarray(controls, dtype=np.float64)
        if (state.shape != (3, 1) or controls.ndim != 2 or controls.shape[0] != 2 or
                not np.isfinite(state).all() or not np.isfinite(controls).all() or
                not np.isfinite(elapsed) or elapsed < 0. or self.dt <= 0.):
            raise ValueError("invalid_trajectory_continuation")
        def outcome(value, reason):
            return (value, reason) if with_reason else value
        if points is None:
            return outcome(None, "missing_scene")  # not an empty, clear scene
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] != 2 or not np.isfinite(points).all():
            raise ValueError("invalid_trajectory_obstacles")
        if velocities is not None:
            velocities = np.asarray(velocities, dtype=np.float64)
            if velocities.shape != points.shape or not np.isfinite(velocities).all():
                raise ValueError("invalid_trajectory_obstacle_velocity")
        if duration_sec is not None and (not np.isfinite(duration_sec) or duration_sec <= 0.):
            raise ValueError("invalid_continuation_duration")
        index = int(elapsed / self.dt)
        if index >= controls.shape[1]:
            return outcome(None, "horizon_expired")  # heartbeat cannot renew a horizon
        remaining = controls[:, index:]
        if not points.shape[1]:
            return outcome((remaining[:, 0].copy(), None), "validated")
        if self.pan.dune_layer is None:
            return outcome(None, "distance_model_unavailable")
        subdivisions = 3
        # The first knot is already partly elapsed. Propagate for exactly its
        # remaining duration before switching control; a full first knot can
        # trace a different and potentially unsafe path around an obstacle.
        first_duration = self.dt - (elapsed - index * self.dt)
        if terminal or point_error is not None:
            scene = points, velocities, point_heights, point_scope
            value, reason = self._validate_terminal_continuation(
                state, remaining, scene, first_duration, duration_sec, point_error, certified_duration, witness_out)
            return outcome(value, reason)
        trajectory = [state.copy()]
        times = [0.0]
        for k in range(remaining.shape[1]):
            interval = first_duration if k == 0 else self.dt
            if duration_sec is not None:
                interval = min(interval, duration_sec - times[-1])
                if interval <= 1e-12:
                    break
            for _ in range(subdivisions):
                trajectory.append(self.ipath.motion_predict_model(
                    trajectory[-1], remaining[:, k:k+1], self.robot.L, interval / subdivisions))
                times.append(times[-1] + interval / subdivisions)
        states = np.hstack(trajectory)
        # Every point is considered. A swept component AABB can prove
        # distant stationary points cannot intersect at the sampled poses;
        # points inside any box still get the exact geometric check.
        geometry = getattr(self.pan, "dynamic_geometry", None)
        all_points_evaluated = True
        original_points, original_heights, original_scope = points, point_heights, point_scope
        point_indices = np.arange(points.shape[1])
        if geometry is not None and velocities is None:
            possible = geometry.trajectory_collision_candidates(
                states, points, point_heights=point_heights, point_scope=point_scope,
                sample_times=np.asarray(times))
            if not np.any(possible):
                return outcome((remaining[:, 0].copy(), None), "validated")
            all_points_evaluated = bool(np.all(possible))
            points = points[:,possible]
            point_indices = point_indices[possible]
            if point_heights is not None: point_heights = np.asarray(point_heights)[possible]
            if point_scope is not None: point_scope = np.asarray(point_scope)[possible]
        distances = self._candidate_distances(states, points, velocities, sample_times=np.asarray(times),
                                              point_heights=point_heights, point_scope=point_scope)
        feasible = self._candidate_feasibility(distances)[0]
        if not feasible:
            if witness_out is not None and geometry is not None:
                witness_out.update(self._conflict_witness(distances, original_points, original_heights, original_scope, np.asarray(times), point_indices, geometry, states, velocities))
            return outcome(None, "obstacle_conflict")
        minimum = float(np.min(distances)) if all_points_evaluated else None
        return outcome((remaining[:, 0].copy(), minimum), "validated")

    def _validate_terminal_continuation(self, state, controls, scene, first_duration, duration,
                                        point_error, certified_duration, witness_out):
        intervals = np.full(controls.shape[1], self.dt)
        intervals[0] = first_duration
        if duration is not None:
            starts = np.r_[0., np.cumsum(intervals[:-1])]
            intervals = np.minimum(intervals, np.maximum(0., duration - starts))
        intervals = intervals[intervals > 1.e-12]
        controls = controls[:, :intervals.size]
        if not intervals.size:
            return None, "unavailable"
        geometry = getattr(self.pan, "dynamic_geometry", None)
        reach = (max(np.linalg.norm(poly, axis=1).max() for poly in geometry.components)
                 if geometry is not None else np.linalg.norm(self.robot.vertices, axis=0).max())
        _, _, margin, _ = self._goal_recovery_sweep(
            state, controls, scene, reach, point_error=point_error, intervals=intervals, witness_out=witness_out)
        if margin >= 0.:
            return (controls[:, 0].copy(), margin if np.isfinite(margin) else None), "validated"
        if certified_duration is not None and np.all(np.isfinite(self.robot.acce_bound)):
            # A shorter proof can retain the old command only while a
            # reachable braking tail fits. The controller may take up to
            # one planner interval to replace the last certified command.
            step = self.robot.acce_bound.ravel()
            for count in range(intervals.size - 1, 0, -1):
                last = controls[:, count - 1]
                n = int(np.ceil(np.max(np.abs(last) / step)))
                tail = np.sign(last[:, None]) * np.maximum(
                    0., np.abs(last[:, None]) - step[:, None] * np.arange(n + 1))
                profile = np.column_stack((controls[:, :count], tail))
                sampled = np.r_[intervals[:count], np.full(tail.shape[1], self.dt)]
                _, _, safe, _ = self._goal_recovery_sweep(
                    state, profile, scene, reach, point_error=point_error, intervals=sampled)
                if safe >= 0.:
                    certified_duration["seconds"] = float(intervals[:count].sum())
                    return (controls[:, 0].copy(), safe if np.isfinite(safe) else None), "validated"
        return None, "obstacle_conflict"

    def _candidate_distances(self, states, points, velocities=None, sample_dt=None, sample_times=None, point_heights=None, point_scope=None, *, with_normals=False):
        """Evaluate DUNE's dual distances along an actual dynamics rollout."""
        from neupan.configuration import to_device
        samples = np.asarray(points, dtype=np.float64)
        times = (np.arange(states.shape[1], dtype=np.float64) * (self.dt if sample_dt is None else sample_dt)
                 if sample_times is None else np.asarray(sample_times, dtype=np.float64))
        if times.shape != (states.shape[1],) or not np.isfinite(times).all():
            raise ValueError("invalid_candidate_sample_times")
        predicted = samples[None, :, :]
        if velocities is not None:
            predicted = predicted + times[:, None, None] * np.asarray(velocities)[None, :, :]
        dx = predicted[:, 0, :] - states[0, :, None]
        dy = predicted[:, 1, :] - states[1, :, None]
        c = np.cos(states[2, :])[:, None]
        s = np.sin(states[2, :])[:, None]
        local = np.stack((c * dx + s * dy, -s * dx + c * dy), axis=1)
        local = to_device(torch.as_tensor(local.transpose(1, 0, 2).reshape(2, -1), dtype=torch.float32))
        dune = self.pan.dune_layer
        if getattr(self.pan, "dynamic_geometry", None) is not None:
            heights = (None if point_heights is None else
                       np.tile(np.asarray(point_heights, dtype=np.float64).reshape(-1), states.shape[1]))
            scopes = (None if point_scope is None else
                      np.tile(np.asarray(point_scope,dtype=np.uint8).reshape(-1),states.shape[1]))
            distance, normals, _ = self.pan.dynamic_geometry.distance_and_normal(
                local.detach().cpu().numpy(), heights, scopes,
                np.repeat(times, samples.shape[1]))
            inactive=float(self.pan.nrmp_layer.d_max.detach().cpu().item())+1.
            distance[np.isposinf(distance)]=inactive
            distance = distance.reshape(states.shape[1], -1)
            if with_normals:
                return distance, normals.reshape(2, states.shape[1], -1)
            return distance
        with torch.no_grad():
            mu = dune.model(local.T).T
            mu = dune.project_dual_feasible(mu)
            distance = dune.cal_objective_distance(mu, local).reshape(states.shape[1], -1)
        return distance.detach().cpu().numpy()

    @staticmethod
    def _candidate_feasibility(distances):
        """Accept clear rollouts or an improving escape from existing overlap.

        Initially clear points must remain clear. For already-overlapping
        points, aggregate model penetration must not increase, and must be
        reduced by the end of the horizon. The only tolerance is float32
        numerical precision, scaled to the magnitude of the computation.
        """
        initial = distances[0]
        inside = initial < 0.0
        eps = np.finfo(np.float32).eps * max(1.0, float(np.max(np.abs(distances)))) * 16.0
        new_overlap = bool(np.any(distances[:, ~inside] < -eps)) if np.any(~inside) else False
        if np.any(inside):
            penetration_by_point = np.maximum(-distances[:, inside], 0.0)
            penetration = penetration_by_point.sum(axis=1)
            # Do not hide a serious worsening at one point behind clearance
            # gained at other points. A transient worsening must be no larger
            # than the net reduction in total penetration at that instant.
            worst_deepening = np.maximum(
                penetration_by_point - penetration_by_point[0], 0.0).max(axis=1)
            net_improvement = np.maximum(penetration[0] - penetration, 0.0)
        else:
            penetration = np.zeros(distances.shape[0])
            worst_deepening = net_improvement = penetration
        escaping = bool(np.any(inside) and not new_overlap and
                        np.all(penetration <= penetration[0] + eps) and
                        np.all(worst_deepening <= net_improvement + eps) and
                        penetration[-1] < penetration[0] - eps)
        feasible = bool(float(np.min(distances)) >= -eps or escaping)
        return (feasible, escaping, float(np.min(initial)),
                float(penetration[0]), float(penetration[-1]))

    @staticmethod
    def _conflict_witness(distances, points, heights, scopes, times, indices, geometry=None, states=None, velocities=None):
        initial = distances[0] < 0.0
        eps = np.finfo(np.float32).eps * max(1.0, float(np.max(np.abs(distances)))) * 16.0
        new = (distances < -eps) & ~initial[None, :]
        if np.any(new):
            t, col = np.argwhere(new)[0]
            kind = "first_new_overlap"
        else:
            t, col = np.unravel_index(np.argmin(distances), distances.shape)
            kind = "minimum"
        index = int(indices[col])
        component = None
        if geometry is not None and states is not None:
            predicted = points[:, index] if velocities is None else points[:, index] + times[t] * velocities[:, index]
            dx, dy = predicted - states[:2, t]
            c, sn = np.cos(states[2, t]), np.sin(states[2, t])
            local = np.asarray([[c*dx + sn*dy], [-sn*dx + c*dy]], dtype=np.float32)
            h = None if heights is None else [heights[index]]
            scope = None if scopes is None else [scopes[index]]
            distance, _, _, components = geometry.distance_and_normal(local, h, scope, [times[t]], return_component=True)
            if np.isclose(distance[0], distances[t, col], rtol=1.e-6, atol=1.e-7) and components[0] >= 0:
                component = int(components[0])
        return dict(point_index=index, point_xy=points[:, index].tolist(),
                    height=None if heights is None or np.isnan(heights[index]) else float(heights[index]),
                    scope=0 if scopes is None else int(scopes[index]),
                    time_sec=float(times[t]), sample_index=int(t),
                    signed_clearance=float(distances[t, col]), component_index=component, kind=kind)

    def _sweep_distances(self, dense, points, velocities, point_heights, point_scope, times, *, padding=0.0, witness_out=None, point_error=None, yaw_arc=0., nearest_out=None):
        if points is None or not points.shape[1]:
            return None
        geometry = getattr(self.pan, "dynamic_geometry", None)
        error_radius = None
        if point_error is not None:
            if point_error.shape != (3, points.shape[1]) or not np.isfinite(point_error).all() or np.any(point_error[0] < 0.):
                raise ValueError("invalid terminal obstacle uncertainty")
            error_radius = point_error[0] + np.linalg.norm(point_error[1:], axis=0)
            padding += float(error_radius.max(initial=0.))
        if geometry is not None and yaw_arc:
            padding += yaw_arc * max(np.linalg.norm(poly, axis=1).max() for poly in geometry.components)
        selected = np.ones(points.shape[1], dtype=bool)
        if geometry is not None and velocities is None:
            selected = geometry.trajectory_collision_candidates(
                dense, points, point_heights=point_heights, point_scope=point_scope,
                sample_times=times, padding=padding)
        if not np.any(selected):
            return None
        heights = None if point_heights is None else point_heights[selected]
        scopes = None if point_scope is None else point_scope[selected]
        project = geometry is not None and error_radius is not None and (yaw_arc or np.any(error_radius[selected]))
        evaluated = self._candidate_distances(
            dense, points[:, selected], None if velocities is None else velocities[:, selected],
            sample_times=times, point_heights=heights, point_scope=scopes,
            **({"with_normals": True} if project else {}))
        if project:
            distances, normals = evaluated
            allowance = self._terminal_surface_error(dense, normals, heights, scopes, times,
                                                      point_error[:, selected], error_radius[selected], geometry, yaw_arc)
            distances -= allowance
            if nearest_out is not None:
                t, col = np.unravel_index(np.argmin(distances), distances.shape)
                raw = distances[t:t + 1, col:col + 1] + allowance[t, col]
                nearest_out.update(self._conflict_witness(
                    raw, points, point_heights, point_scope, times[t:t + 1],
                    np.flatnonzero(selected)[col:col + 1], geometry, dense[:, t:t + 1], velocities))
                nearest_out.update(sample_index=int(t), kind="terminal_clearance",
                                   surface_and_heading_allowance_m=float(allowance[t, col]),
                                   adjusted_clearance_m=float(distances[t, col]))
        else:
            distances = evaluated
            if error_radius is not None:
                distances -= error_radius[selected]
        if (witness_out is not None and geometry is not None and np.min(distances) < 0. and
                not self._candidate_feasibility(distances)[0]):
            witness_out.update(self._conflict_witness(
                distances, points, point_heights, point_scope, times,
                np.flatnonzero(selected), geometry, dense, velocities))
        return distances

    @staticmethod
    def _terminal_surface_error(dense, normals, heights, scopes, times, error, radius, geometry, yaw_arc):
        # A convex component's supporting normal bounds distance along this
        # surface. For a union, use the full radius wherever components can
        # exchange which one is nearest as the observation shifts.
        eligible = np.zeros(radius.size, dtype=int)
        reaches = np.zeros(radius.size)
        latest = float(times[-1]) + geometry.source_age_sec
        for i, ((lo, hi), rate) in enumerate(zip(geometry.height_ranges, geometry.motion_rates)):
            margin = (rate or 0.) * latest
            matches = np.ones(radius.size, dtype=bool)
            if heights is not None:
                matches &= np.isnan(heights) | ((heights >= lo - margin) & (heights <= hi + margin))
            if scopes is not None:
                matches &= scopes != (1 if i else 2)
            eligible += matches
            if yaw_arc and np.any(matches):
                component_reach = np.linalg.norm(geometry.components[i], axis=1).max()
                reaches[matches] = np.maximum(reaches[matches], component_reach)
        cosine, sine = np.cos(dense[2, :, None]), np.sin(dense[2, :, None])
        x = cosine * error[1] + sine * error[2]
        y = -sine * error[1] + cosine * error[2]
        projected = error[0] + np.abs(normals[0] * x + normals[1] * y)
        return np.where(eligible == 1, projected, radius) + yaw_arc * reaches

    def _rotation_trajectory(self, state, remaining, points, velocities, measured_velocity,
                             point_heights, point_scope, *, prediction_time=0.0, complete=False):
        """Roll out and check a bounded rotation without changing planner state."""
        step = np.asarray(self.robot.acce_bound).reshape(2)
        limit = float(np.asarray(self.robot.max_speed).reshape(-1)[1])
        count = self.T
        if complete and limit > 0. and step[1] > 0.:
            count = max(count, math.ceil(abs(remaining) / (limit * self.dt)) +
                        math.ceil(limit / step[1]) + 1)
        rollout, controls, _, _ = self._heading_seed(
            state, remaining, measured_velocity, np.zeros(count), stop_at_target=True)
        dense = self._rollout_controls(state, controls, subdivisions=3)
        angles = dense[2, -1] - dense[2, 0]
        progress = float(abs(remaining) - abs(remaining - angles))
        times = prediction_time + np.arange(dense.shape[1]) * self.dt / 3
        d_max = float(self.pan.nrmp_layer.d_max.detach().cpu().item())
        minimum = float('inf')
        feasible, escaping, initial, initial_pen, final_pen = True, False, float('inf'), 0., 0.
        knot_min = np.full(count, d_max)
        witness = {}
        distances = self._sweep_distances(dense, points, velocities, point_heights, point_scope, times, witness_out=witness)
        if distances is not None:
            feasible, escaping, initial, initial_pen, final_pen = self._candidate_feasibility(distances)
            minimum = float(np.min(distances))
            knot_min = np.minimum(d_max, np.min(distances[3::3], axis=1))
        diagnostic = dict(side=int(np.sign(remaining)), seed_mode='explicit_rotation', cost=0.,
                          min_distance=minimum if np.isfinite(minimum) else None, obstacle_cost=0.,
                          feasible=feasible, escaping=escaping,
                          initial_minimum=initial if np.isfinite(initial) else None,
                          initial_penetration=initial_pen, final_penetration=final_pen,
                          progress=0., heading_progress_rad=progress,
                          remaining_yaw_rad=float(abs(remaining - angles)),
                          first_effort=float(np.max(np.abs(controls[:, 0]) / np.maximum(step, 1e-9))),
                          linearization_error=0., selected=False, conflict_witness=witness or None)
        return rollout, controls, knot_min, diagnostic

    def _recover_passed_turn(self, state, measured_velocity, scene, *, deadline=None):
        """Activate a passed pivot only after checking its full turn and rejoin."""
        path = self.ipath
        start = path.point_index
        turn = next ( (i for i in range(start, min(start + path.ind_range, len(path.cur_curve) - 1))
                     if path._is_rotation(i)), None)
        if turn is None or turn == 0:
            return None
        anchor = path.cur_curve[turn][:2, 0]
        before = path.cur_curve[turn - 1][:2, 0]
        tangent = anchor - before
        length = np.linalg.norm(tangent)
        if length <= 1.e-8:
            return None
        offset = state[:2, 0] - anchor
        along = offset @ tangent / length
        lateral = np.linalg.norm(offset - along * tangent / length)
        footprint = np.ptp(np.asarray(self.robot.vertices), axis=1)
        if (along <= path.close_threshold or along > float(footprint[0]) or
                lateral > float(footprint[1])):
            return None
        self.info["passed_turn_unverified"] = True
        # No intervening rotation is skipped; point_index changes only after
        # the entire maneuver has been validated against this observation.
        original = path.point_index
        path.point_index = turn
        try:
            pending = path.pending_rotation(state)
        finally:
            path.point_index = original
        if pending is None:
            self.info["passed_turn_status"] = "heading_unresolved"
            return None
        rotated, turn_controls, _, diagnostic = self._rotation_trajectory(
            state, pending[1], scene[0], scene[1], measured_velocity,
            scene[2], scene[3], complete=True)
        if (not diagnostic["feasible"] or
                diagnostic["remaining_yaw_rad"] > path.yaw_arrive_threshold):
            self.info["passed_turn_status"] = "rotation_unverified"
            return None
        self.info["passed_turn_checked_angle_rad"] = float(pending[1])
        end_turn = turn
        turn_sign = np.sign(pending[1])
        while path._is_rotation(end_turn):
            a, b = path.cur_curve[end_turn:end_turn + 2]
            delta = path._angle_delta(float(a[2, 0]), float(b[2, 0]))
            if np.sign(delta) != turn_sign:
                self.info["passed_turn_status"] = "intervening_rotation"
                return None
            end_turn += 1
        end = end_turn
        while end + 1 < len(path.cur_curve) and not path._is_rotation(end):
            end += 1
        if end <= end_turn:
            self.info["passed_turn_status"] = "no_downstream_translation"
            return None
        ref = np.hstack([p[:3] for p in path.cur_curve[end_turn:end + 1]])
        direction = np.sign(float(path.cur_curve[end_turn][-1, 0]))
        if direction == 0.:
            self.info["passed_turn_status"] = "no_downstream_translation"
            return None
        limits = path._curvature_speed_limits(self.ref_speed)[end_turn:end]
        maximum = (float(self.robot.max_speed[0, 0]) if direction > 0. else
                   -float(self.robot.speed_lower_bound[0, 0]))
        end_state = rotated[:, -1:]
        # Start with the original connection, then try a tangent-following
        # connection without returning to the pivot. Both must verify actual
        # downstream travel and its complete swept footprint.
        profiles = ((1., False), (.5, False), (.25, False), (.125, False),
                    (.5, True), (.25, True), (.125, True))
        for scale, follow_tangent in profiles:
            if deadline is not None and time.monotonic() >= deadline:
                self.info["passed_turn_status"] = "search_budget"
                return None
            speeds = direction * np.minimum(limits, maximum) * scale
            controls = self._reference_controls(
                end_state, ref, speeds, turn_controls[:, -1:], 3 * self.T,
                follow_tangent=follow_tangent)
            if controls is None:
                continue
            dense = self._rollout_controls(end_state, controls, subdivisions=3)
            arc, error = self._route_projection(dense[:2], ref)
            if error[-1] > path.route_tracking_tolerance or arc[-1] <= arc[0] + 1.e-5:
                continue
            times = turn_controls.shape[1] * self.dt + np.arange(dense.shape[1]) * self.dt / 3.
            distances = self._sweep_distances(dense, *scene, times)
            if distances is None or self._candidate_feasibility(distances)[0]:
                self.info["passed_turn_status"] = "tangent_rejoin" if follow_tangent else "verified_rejoin"
                break
        else:
            self.info["passed_turn_status"] = "rejoin_unverified"
            return None
        path.point_index = turn
        self.info.pop("passed_turn_unverified", None)
        self.info["passed_turn_recovery"] = True
        return pending

    def _approach_speed_limit(self, speeds, measured_velocity):
        """First-step route speed ceiling, including physically necessary braking."""
        if (not getattr(self.robot, "path_relative_cost", False) or measured_velocity is None
                or not np.any(np.abs(speeds) <= 1.e-6)):
            return None
        previous = np.asarray(measured_velocity, dtype=float).reshape(2)
        step = np.asarray(self.robot.acce_bound, dtype=float).reshape(2)
        if np.any(step <= 0.) or not np.isfinite(previous).all():
            return None
        moving = np.flatnonzero(np.abs(speeds) > 1.e-6)
        direction = (np.sign(speeds[moving[0]]) if moving.size else
                     np.sign(float(self.ipath.cur_point[-1, 0])))
        if direction == 0. or direction * previous[0] <= abs(speeds[0]) + step[0] + 1.e-6:
            return None
        return direction, max(abs(speeds[0]), direction * previous[0] - step[0])

    def _within_approach_limit(self, controls):
        limit = getattr(self, "_approach_limit", None)
        return limit is None or limit[0] * controls[0, 0] <= limit[1] + 1.e-5

    def _goal_stop_points(self, goal, state, measured):
        """Use the end of the current curve without skipping an intermediate turn."""
        path = self.ipath
        knots = np.hstack(path.cur_curve[path.point_index:])
        edges = np.diff(knots[:2], axis=1)
        lengths = np.linalg.norm(edges, axis=0)
        moving = np.flatnonzero(lengths > 1.e-6)
        if not moving.size and self._goal_stop is not None:
            return self._goal_stop["gear"], None, [(self._goal_stop["point"], None)]
        if not moving.size or any(path._is_rotation(path.point_index + i) for i in range(moving[-1])):
            return None, None, []
        last = moving[-1]
        gear = np.sign(float(knots[3, last]))
        tangent = edges[:, last] / lengths[last]
        incoming = math.atan2(tangent[1], tangent[0]) + (np.pi if gear < 0 else 0.)
        if (self._goal_stop is None and self.preferred_avoidance_side == 0 and
                abs(path._angle_delta(incoming, float(goal[2, 0]))) <= path.terminal_heading_tolerance and
                abs(path._angle_delta(float(state[2, 0]), float(goal[2, 0]))) <= path.terminal_bearing_tolerance):
            return None, None, []
        # Find where the route first enters the inner position disk. Keep a
        # small margin for the discrete rollout while leaving room to pivot.
        radius = .9 * path.goal_xy_tolerance
        arc = np.r_[0., np.cumsum(lengths[:last + 1])]
        route = knots[:3, :last + 2]
        intervals = []
        for i in moving:
            start = knots[:2, i]
            direction = edges[:, i] / lengths[i]
            offset = goal[:2, 0] - start
            projection = float(offset @ direction)
            cross_sq = float(offset @ offset) - projection ** 2
            if cross_sq > radius ** 2:
                continue
            inside = math.sqrt(max(0., radius ** 2 - cross_sq))
            lo, hi = max(0., projection - inside), min(lengths[i], projection + inside)
            if hi < lo:
                continue
            lo, hi = arc[i] + lo, arc[i] + hi
            if intervals and lo <= intervals[-1][1] + 1.e-8:
                intervals[-1] = intervals[-1][0], hi
            else:
                intervals.append((lo, hi))
        points = []
        if intervals:
            # The final connected interval may begin long after an earlier
            # pass near the same goal. Stop along the path we actually follow.
            lo, hi = intervals[-1]
            progress, _ = self._route_projection(state[:2], route)
            step = float(self.robot.acce_bound[0, 0])
            speed = max(0., gear * float(measured[0, 0]))
            if step > 0.:
                braking = np.maximum(0., speed - step * np.arange(1, math.ceil(speed / step) + 1))
                lo = max(lo, float(progress[0]) + self.dt * float(braking.sum()))
            if lo <= hi:
                for stop in (lo, (lo + hi) * .5, hi):
                    if points and stop - points[-1][1] < path.close_threshold * .25:
                        continue
                    point = np.array([np.interp(stop, arc, row) for row in route[:2]])
                    points.append((point, stop))
        if self._goal_stop is not None:
            point = self._goal_stop["point"]
            previous, distance = self._route_projection(point[:, None], route)
            if (distance[0] <= 1.e-6 or
                    (distance[0] <= path.close_threshold and
                     np.linalg.norm(point - state[:2, 0]) <= path.close_threshold)):
                points = [(p, stop) for p, stop in points if
                          np.linalg.norm(p - point) >= path.close_threshold * .25]
                points.insert(0, (point, float(previous[0])))
        return gear, (route, arc), points

    def _requested_goal_turn(self, state, goal, measured, scene, xy_limit, yaw_limit, deadline):
        """Finish the requested heading after the active route has ended."""
        angle = self.ipath._angle_delta(float(state[2, 0]), float(goal[2, 0]))
        previous = self._goal_stop
        if previous is not None and previous.get("completion_turn", False):
            direction = previous["turn_sign"]
            if np.sign(angle) != direction:
                angle += direction * 2. * np.pi
        for remaining in (angle, angle - np.sign(angle) * 2. * np.pi):
            if deadline is not None and time.monotonic() >= deadline:
                return None
            _, controls, _, checked = self._rotation_trajectory(
                state, remaining, *scene[:2], measured, *scene[2:], complete=True)
            if not checked["feasible"] or checked["remaining_yaw_rad"] > yaw_limit:
                continue
            dense = self._rollout_controls(state, controls, subdivisions=3)
            if np.max(np.linalg.norm(dense[:2] - goal[:2], axis=0)) > xy_limit:
                continue
            distances = self._sweep_distances(
                dense, *scene, np.arange(dense.shape[1]) * self.dt / 3.)
            self._goal_stop = {"turn_sign": float(np.sign(remaining)), "completion_turn": True,
                               "point": state[:2, 0].copy(), "gear": 1., "reference": None}
            return self._record_checked_controls(dense, controls, distances, "requested_goal_turn")
        return None

    def _goal_route_reference(self, route, point, stop, gear):
        ref, arc = route
        end = int(np.searchsorted(arc, stop, side="left"))
        if end < 1:
            return None
        if stop >= arc[end] - 1.e-8:
            trimmed = ref[:, :end + 1]
        else:
            yaw = np.interp(stop, arc, np.unwrap(ref[2]))
            trimmed = np.column_stack((ref[:, :end], np.r_[point, yaw]))
        limit = (float(self.robot.max_speed[0, 0]) if gear > 0 else
                 -float(self.robot.speed_lower_bound[0, 0]))
        profile = self.ipath._curvature_speed_limits(min(self.ref_speed, limit))
        return trimmed, gear * profile[self.ipath.point_index:self.ipath.point_index + end]

    def _goal_tracks_route(self, measured, dense, route, *, tolerance=None):
        """Check that a nominal stop follows the same continuous signed path."""
        progress, error = self._route_projection(dense[:2], route)
        _, entry = self._route_projection(measured[:2], route)
        tol = self.ipath.route_tracking_tolerance if tolerance is None else tolerance
        if error.max() > max(float(entry[0]), tol) + 1.e-6:
            return False
        advance = np.diff(progress)
        travel = np.linalg.norm(np.diff(dense[:2], axis=1), axis=0)
        return (np.all(advance >= -self.ipath.close_threshold * .25) and
                np.all(advance <= travel + error[:-1] + error[1:] + 1.e-5))

    def _ranked_goal_recovery_stops(self, state, goal, scene, radius, preferred):
        # Sample inside the acceptance disk. The terminal footprint only
        # orders the trials; every selected route still checks its whole sweep.
        delta = goal[:2, 0] - state[:2, 0]
        bearing = math.atan2(delta[1], delta[0])
        if scene[0] is not None and scene[1] is None and scene[0].shape[1]:
            offsets = goal[:2] - scene[0]
            nearest = int(np.argmin(np.linalg.norm(offsets, axis=0)))
            sampling_axis = math.atan2(offsets[1, nearest], offsets[0, nearest])
        else:
            sampling_axis = bearing + np.pi
        inset = radius - min(self.ipath.close_threshold * .25, radius * .1)
        angles = sampling_axis + np.arange(16) * (2. * np.pi / 16)
        unit = np.vstack((np.cos(angles), np.sin(angles)))
        stops = np.column_stack((goal[:2], *(goal[:2] + r * unit for r in (inset, .9 * inset, .8 * inset))))
        end_poses = np.vstack((stops, np.repeat(goal[2, 0], stops.shape[1])))
        if scene[1] is None:
            terminal = self._sweep_distances(end_poses, *scene, np.zeros(stops.shape[1]),
                                             padding=radius)
        else:
            terminal = None
        clearance = terminal.min(axis=1) if terminal is not None else np.zeros(stops.shape[1])
        bearings = np.arctan2(stops[1] - state[1, 0], stops[0] - state[0, 0])
        moving_heading = float(state[2, 0]) + (np.pi if preferred < 0. else 0.)
        steering = np.abs(np.arctan2(np.sin(bearings - moving_heading), np.cos(bearings - moving_heading)))
        order = np.lexsort((steering, -clearance))
        # Try both steering styles and some opposite-direction candidates
        # within a bounded batch, even when the first direction is blocked.
        alternatives = []
        for start in range(0, len(order), 8):
            group = order[start:start + 8]
            for gear, arc, factor in ((preferred, False, .4), (preferred, True, .4),
                                      (preferred, False, .25), (preferred, False, 1.),
                                      (-preferred, False, .4), (-preferred, True, .4)):
                alternatives.extend((stops[:, i], gear, arc, factor) for i in group)
        offset = self._goal_recovery_cursor % len(alternatives)
        return alternatives[offset:] + alternatives[:offset]

    @staticmethod
    def _goal_recovery_poses(state, linear, angular, dt):
        step_angle = angular * dt
        yaw = np.r_[float(state[2, 0]), state[2, 0] + np.cumsum(step_angle)]
        distance = linear * dt * np.sinc(step_angle / (2. * np.pi))
        mid = yaw[:-1] + step_angle / 2.
        return np.vstack((state[0, 0] + np.r_[0., np.cumsum(distance * np.cos(mid))],
                          state[1, 0] + np.r_[0., np.cumsum(distance * np.sin(mid))], yaw))

    def _goal_recovery_sweep(self, state, controls, scene, reach, *, partial=False, point_error=None,
                             intervals=None, witness_out=None, time_offset=0.):
        """Evaluate the continuous diff-drive sweep with a sampled distance bound."""
        yaw_arc = 2. * math.sin(min(self.goal_recovery_yaw_error, np.pi) / 2.)
        geometry = getattr(self.pan, "dynamic_geometry", None)
        component_yaw = yaw_arc if geometry is not None and point_error is not None else 0.
        position_margin = self.goal_recovery_position_error + (yaw_arc - component_yaw) * reach
        component_speed = (max((rate or 0. for rate in geometry.motion_rates), default=0.)
                           if geometry is not None else 0.)
        point_speed = np.linalg.norm(scene[1], axis=0).max(initial=0.) if scene[1] is not None else 0.
        for subdivisions in (3, 12):
            dt = (self.dt / subdivisions if intervals is None else
                  np.repeat(intervals / subdivisions, subdivisions))
            linear, angular = np.repeat(controls, subdivisions, axis=1)
            dense = self._goal_recovery_poses(state, linear, angular, dt)
            corner_speed = np.abs(linear) + reach * np.abs(angular)
            interval_speed = np.maximum(np.r_[0., corner_speed], np.r_[corner_speed, 0.])
            relative_speed = interval_speed + component_speed + point_speed
            spans = (dt if intervals is None else np.maximum(np.r_[0., dt], np.r_[dt, 0.]))
            margin = position_margin + relative_speed * (self.goal_recovery_timing_error + spans / 2.)
            times = time_offset + (np.arange(dense.shape[1]) * dt if intervals is None else np.r_[0., np.cumsum(dt)])
            distances = self._sweep_distances(dense, *scene, times, padding=float(margin.max()),
                                              point_error=point_error, yaw_arc=component_yaw,
                                              witness_out=witness_out, nearest_out=witness_out)
            if distances is None:
                return dense[:, ::subdivisions // 3], None, float("inf"), False
            clearance = distances.min(axis=1)
            remaining = clearance - margin
            robust = float(remaining.min())
            escaping = False
            if robust < 0. and remaining[0] < 0.:
                # If a new scan puts the current pose inside the uncertainty
                # envelope, permit actively clearing it without getting any
                # closer. The continuous nominal footprint must stay clear.
                nominal = clearance - relative_speed * spans / 2.
                improves = remaining[-1] > remaining[0] if partial else remaining[-1] >= 0.
                if improves and nominal.min() >= 0. and robust >= remaining[0] - 1.e-6:
                    robust = 0.
                    escaping = True
            if witness_out is not None and robust < 0.:
                witness_out["terminal_margin_m"] = robust
            if robust >= 0. or clearance.min() < -1.e-6:
                stride = subdivisions // 3
                return dense[:, ::stride], distances[::stride], robust, escaping
        stride = subdivisions // 3
        return dense[:, ::stride], distances[::stride], robust, escaping

    def _refine_goal_recovery(self, state, goal, measured, scene, radius, yaw_limit, deadline, preferred, point_error,
                              *, previous_controls=None, previous_change=None, turn_sign=0.):
        geometry = getattr(self.pan, "dynamic_geometry", None)
        if (geometry is None or scene[0] is None or not scene[0].size or scene[1] is not None
                or point_error is None or not np.any(point_error) or radius <= 1.5 * self.goal_recovery_position_error):
            return None
        pts, _, heights, scope = scene
        lo, hi = geometry.height_ranges[0]
        if not np.isfinite([lo, hi]).all() or heights is None:
            return None
        relevant = np.isfinite(heights) & (heights >= lo) & (heights <= hi)
        if scope is not None:
            relevant &= scope != 2
        vertices = self.robot.vertices
        reach = np.linalg.norm(vertices, axis=0).max()
        offset = pts - goal[:2]
        direction = goal[:2, 0] - state[:2, 0]
        length = np.linalg.norm(direction)
        tangent = direction / max(length, 1.e-6)
        station = np.clip((pts - state[:2]).T @ tangent, 0., length)
        distance = np.linalg.norm(pts - state[:2] - tangent[:, None] * station, axis=0)
        nearby = np.flatnonzero(relevant & (distance <= reach + radius) &
                                (np.linalg.norm(offset, axis=0) <= reach + radius + length))
        if not nearby.size:
            return None
        nearest = nearby[np.argmin(np.linalg.norm(offset[:, nearby], axis=0))]
        away = -offset[:, nearest]
        mag = np.linalg.norm(away)
        if mag <= 1.e-6:
            return None
        point = goal[:2, 0] + away * (radius - self.goal_recovery_position_error) / mag
        maximum = np.array([self.robot.max_speed[0, 0] if preferred > 0 else -self.robot.speed_lower_bound[0, 0],
                            self.robot.max_speed[1, 0]])
        if np.any(maximum <= 0.):
            return None
        seed = self._goal_stop_rollout(state, point, goal, preferred, measured, xy_tolerance=radius,
                                      yaw_tolerance=yaw_limit, speed_factor=.4)
        bearing = abs(self.ipath._angle_delta(float(state[2, 0]), float(goal[2, 0])))
        target_yaw_limit = min(yaw_limit, self.ipath.terminal_heading_tolerance)
        time_to_turn = max(0., bearing - target_yaw_limit) / maximum[1]
        time_to_move = 2. * math.sqrt(max(0., length - radius) / (self.robot.acce_bound[0, 0] / self.dt))
        count = max(self.T, math.ceil(max(time_to_turn, time_to_move) / self.dt) + 8)
        if previous_controls is not None and previous_controls.shape[1] >= 3:
            seed = previous_controls
        if seed is None:
            return None
        seed = np.pad(seed[:, :count], ((0, 0), (0, max(0, count - seed.shape[1]))))
        # The short optimizer uses a subset only to propose a candidate.
        # All points and body sections are used by the usual verifier.
        order = nearby[np.argsort(distance[nearby])]
        selected = order[:12]
        coverage = point_error[0, selected] + np.linalg.norm(point_error[1:, selected], axis=0)
        from neupan.terminal_rollout import refine_terminal_controls
        end = time.monotonic() + self.dt * .40
        settings = dict(footprint=vertices, limits=maximum, step_limit=self.robot.acce_bound.ravel(), dt=self.dt,
                        xy_limit=radius - 1.5 * self.goal_recovery_position_error, yaw_limit=target_yaw_limit,
                        pose_error=self.goal_recovery_position_error + 2. * reach * math.sin(self.goal_recovery_yaw_error / 2.),
                        timing_error=self.goal_recovery_timing_error, previous_change=previous_change, turn_sign=turn_sign,
                        deadline=end if deadline is None else min(deadline, end))
        nominal = refine_terminal_controls(state, goal, measured, seed, pts[:, selected], coverage, **settings)
        candidates = [nominal] if nominal is not None else []
        # The refined solution supplies a warm start for a shorter horizon.
        # Both candidates still face the same complete-geometry check.
        if nominal is not None and count >= self.T + 2 and time.monotonic() < settings["deadline"]:
            shorter = refine_terminal_controls(
                state, goal, measured, nominal[:, :-2], pts[:, selected], coverage, **settings)
            if shorter is not None:
                candidates.insert(0, shorter)
        return candidates

    def _terminal_handoff_prediction(self, observed, measured, handoff):
        """Advance through TF age and the active command's remaining hold."""
        target_v, target_w, pose_age, hold = map(float, handoff)
        if not np.isfinite([target_v, target_w, pose_age, hold]).all() or min(pose_age, hold) < 0.:
            raise ValueError("invalid terminal handoff")
        current = np.asarray(measured, dtype=float).reshape(2)
        start = self._goal_recovery_poses(observed, *current[:, None], pose_age)[:, -1:]
        if hold == 0.:
            return start, current[:, None]
        target = np.array([target_v, target_w])
        steps = max(1, math.ceil(hold / (self.dt / 12.)))
        dt = hold / steps
        velocities = []
        for _ in range(steps):
            decreasing = ((target * current < 0.) | (np.abs(target) < np.abs(current)))
            rate = np.where(decreasing, self.robot.max_decel.ravel(), self.robot.max_accel.ravel())
            nxt = current + np.clip(target - current, -rate * dt, rate * dt)
            velocities.append((current + nxt) * .5)
            current = nxt
        dense = self._goal_recovery_poses(start, *np.asarray(velocities).T, dt)
        return dense[:, -1:], current[:, None]

    def _terminal_stop_window(self, dense, controls, goal, tolerances, scene, reach, point_error,
                              *, stop_latency=0.):
        """Check settling when the goal checker first sends zero."""
        xy_limit, yaw_limit = tolerances
        xy = np.linalg.norm(dense[:2] - goal[:2], axis=0)
        theta = dense[2] - goal[2, 0]
        yaw = np.abs(np.arctan2(np.sin(theta), np.cos(theta)))
        inside = (xy <= xy_limit) & (yaw <= yaw_limit)
        if not inside.any():
            return None
        first = int(np.argmax(inside))
        spacing = self.dt / 3.
        finish = first * spacing
        checks = [(i * spacing, dense[:, i:i + 1], controls[:, min(max(0, i - 1) // 3, controls.shape[1] - 1)])
                  for i in np.flatnonzero(inside[first:first + 4]) + first]
        if first:
            # Recover the first eligible instant inside the sampling interval.
            # A live controller can observe the pose before the next knot.
            origin = dense[:, first - 1:first]
            speed = controls[:, (first - 1) // 3]
            lo, hi = 0., spacing
            for _ in range(7):
                t = (lo + hi) / 2.
                angle = speed[1] * t
                travel = speed[0] * t * np.sinc(angle / (2. * np.pi))
                mid = origin[2, 0] + angle / 2.
                state = origin + np.array([[travel * np.cos(mid)], [travel * np.sin(mid)], [angle]])
                err = self.ipath._angle_delta(float(state[2, 0]), float(goal[2, 0]))
                if np.linalg.norm(state[:2] - goal[:2]) <= xy_limit and abs(err) <= yaw_limit:
                    hi = t
                else:
                    lo = t
            angle = speed[1] * hi
            travel = speed[0] * hi * np.sinc(angle / (2. * np.pi))
            mid = origin[2, 0] + angle / 2.
            state = origin + np.array([[travel * np.cos(mid)], [travel * np.sin(mid)], [angle]])
            checks.insert(0, ((first - 1) * spacing + hi, state, speed))

        if not np.isfinite(stop_latency) or stop_latency < 0.:
            raise ValueError("invalid terminal stop latency")
        # Evaluate an immediate goal-checker response and a response that
        # leaves the last knot active until the estimated command handoff.
        stop_holds = (0., stop_latency) if stop_latency > 1.e-9 else (0.,)
        decel_models = (self.robot.acce_bound.ravel() / self.dt, self.robot.max_decel.ravel())
        for time_at_check, state, command in checks:
            for decel in decel_models:
                duration = float(np.max(np.abs(command) / decel))
                for hold in stop_holds:
                    if duration > 1.e-9:
                        steps = max(1, math.ceil(duration / spacing))
                        intervals = np.full(steps, duration / steps)
                        mid = np.cumsum(intervals) - intervals * .5
                        ramp = np.sign(command[:, None]) * np.maximum(
                            0., np.abs(command[:, None]) - decel[:, None] * mid)
                        if hold > 0.:
                            intervals = np.r_[hold, intervals]
                            ramp = np.column_stack((command, ramp))
                        settled, _, margin, _ = self._goal_recovery_sweep(
                            state, ramp, scene, reach, point_error=point_error,
                            intervals=intervals, time_offset=time_at_check)
                        if margin < 0.:
                            return None
                        stop = settled[:, -1:]
                    else:
                        stop = state
                    position = np.linalg.norm(stop[:2] - goal[:2])
                    angle = self.ipath._angle_delta(float(stop[2, 0]), float(goal[2, 0]))
                    if (position + self.goal_recovery_position_error > xy_limit + 1.e-7
                            or abs(angle) + self.goal_recovery_yaw_error > yaw_limit + 1.e-7):
                        return None
                    finish = max(finish, time_at_check + hold + duration)
        horizon = math.ceil(first / 3.)
        low_turn = np.count_nonzero((np.abs(controls[0, :horizon]) < .02) &
                                     (np.abs(controls[1, :horizon]) > .08)) * self.dt
        return finish, low_turn

    def _near_goal_recovery(self, state, goal, measured, scene, tolerances, deadline, observed,
                            *, observed_state=None, point_error=None, prefix_observed=None, stop_latency=0.,
                            observation_motion=None):
        """Check a complete local arrival when the remaining route cannot be rejoined."""
        goal = np.asarray(goal, dtype=float).reshape(3, 1)
        radius, yaw_limit = tolerances
        delta = goal[:2, 0] - state[:2, 0]
        observation = state if observed_state is None else observed_state
        distance = np.linalg.norm(goal[:2] - observation[:2])
        fixed = self._goal_stop
        committed = fixed is not None and fixed.get("stalled_turn", False)
        if (distance > self.ipath.terminal_handover_distance or measured is None
                or (distance <= radius and not committed) or self.robot.kinematics != "diff"):
            return None
        preferred = np.sign(float(measured[0, 0]))
        heading = float(state[2, 0])
        if abs(float(measured[0, 0])) <= self.robot.acce_bound[0, 0]:
            preferred = 1. if delta @ np.array([math.cos(heading), math.sin(heading)]) >= 0. else -1.
        geometry = getattr(self.pan, "dynamic_geometry", None)
        reach = (max(np.linalg.norm(poly, axis=1).max() for poly in geometry.components)
                 if geometry is not None else np.linalg.norm(self.robot.vertices, axis=0).max())

        previous_controls = None
        if committed and "controls" in fixed:
            ref = fixed["knots"]
            error = ref[:2, :-1] - state[:2]
            angle = ref[2, :-1] - heading
            gap = np.linalg.norm(error, axis=0) + reach * np.abs(np.arctan2(np.sin(angle), np.cos(angle)))
            knot = int(np.argmin(gap))
            remaining = fixed["controls"][:, knot:]
            if np.all(np.abs(remaining[:, 0] - measured.ravel()) <= self.robot.acce_bound.ravel() + 1.e-6):
                previous_controls = remaining

        observed_velocity, measured_at = observation_motion if observation_motion is not None else (measured, None)
        observed_velocity = np.asarray(observed_velocity).reshape(2)
        previous_change = None
        if committed and "measured_velocity" in fixed:
            previous_at = fixed.get("measured_at")
            interval = self.dt if measured_at is None or previous_at is None else measured_at - previous_at
            if 0. < interval <= 2. * self.dt:
                delta = (observed_velocity - fixed["measured_velocity"]) * self.dt / interval
                previous_change = np.clip(delta, -self.robot.acce_bound.ravel(), self.robot.acce_bound.ravel())
        best = None
        best_rank = None
        prefix = None
        trials_done = 0
        alternatives = None
        retained = int(previous_controls is not None)
        fallback = retained + 2 if committed else -1
        alternatives_start = retained + 2 + int(committed)
        refined_options = ()
        for trial in range(alternatives_start + 40):
            if deadline is not None and time.monotonic() >= deadline:
                break
            if retained <= trial < retained + 2:
                if trial == retained:
                    if committed and prefix_observed is not None:
                        partial = self._goal_recovery_observed_prefix(
                            state, goal, measured, scene, reach, point_error, fixed, previous_controls,
                            prefix_observed, tolerances)
                        if partial is not None:
                            fixed["measured_velocity"] = observed_velocity.copy()
                            fixed["measured_at"] = measured_at
                            fixed["used_partial"] = True
                            return self._record_checked_controls(*partial, "goal_recovery_prefix")
                    if observed is None:
                        break
                    refined_options = self._refine_goal_recovery(
                        state, goal, measured, scene, radius, yaw_limit, deadline, preferred, point_error,
                        previous_controls=previous_controls, previous_change=previous_change,
                        turn_sign=fixed["turn_sign"] if committed and fixed.get("used_partial") else 0.) or ()
                slot = trial - retained
                if slot >= len(refined_options):
                    if best is not None:
                        break
                    continue
                controls = refined_options[slot]
                point, gear, arc, factor, refined = goal[:2, 0], preferred, False, 1., True
            elif trial < retained or trial == fallback:
                controls = previous_controls if trial < retained else None
                point, gear = fixed["point"], fixed["gear"]
                arc, factor = fixed.get("arc", False), fixed.get("speed_factor", 1.)
                refined = controls is not None and fixed.get("refined", False)
            else:
                if alternatives is None:
                    alternatives = self._ranked_goal_recovery_stops(state, goal, scene, radius, preferred)
                point, gear, arc, factor = alternatives[trial - alternatives_start]
                trials_done += 1
                controls = None
                refined = False
            if controls is None:
                controls = self._goal_stop_rollout(
                    state, point, goal, gear, measured, xy_tolerance=radius, yaw_tolerance=yaw_limit,
                    arc=arc, speed_factor=factor)
            if controls is None or not np.any(np.abs(controls[:, 0]) > 1.e-6):
                continue
            duration = controls.shape[1]
            if duration < self.T:
                controls = np.pad(controls, ((0, 0), (0, self.T - duration)))
            end = self._goal_recovery_poses(state, *controls, self.dt)[:, -1:]
            finish_radius = radius - self.goal_recovery_position_error if refined else radius
            finish_observed = (np.linalg.norm(end[:2] - goal[:2]) <= finish_radius + 1.e-6
                               and abs(self.ipath._angle_delta(end[2, 0], goal[2, 0])) <= yaw_limit
                               and observed is not None and observed(end))
            # New candidates that end outside the observed region cannot
            # be used. Still sweep the active plan to recover a brake prefix.
            active_plan = trial < retained or trial == fallback
            if not finish_observed and not active_plan:
                continue
            dense, distances, margin, escaping = self._goal_recovery_sweep(
                state, controls, scene, reach, point_error=point_error)
            if margin < 0. and active_plan and prefix is None and prefix_observed is None:
                prefix = self._goal_recovery_brake_prefix(state, controls, scene, reach, point_error)
            if margin < 0. or not finish_observed:
                continue
            terminal_metrics = None
            if refined:
                terminal_metrics = self._terminal_stop_window(
                    dense, controls, goal, tolerances, scene, reach, point_error, stop_latency=stop_latency)
                if terminal_metrics is None:
                    continue
                point = dense[:2, -1]
            # Retain a checked maneuver between scans. Compare the two
            # refined horizons using the earliest settled pose and turning dwell.
            if terminal_metrics is None:
                rank = (gear == preferred, False, min(margin, self.goal_recovery_position_error), -duration, margin)
            else:
                finish, low_turn = terminal_metrics
                steps = min(4, duration)
                change = np.diff(np.column_stack((measured.ravel(), controls[:, :steps])), axis=1)
                reference = change[:, 0] if previous_change is None else previous_change
                jerk = np.diff(np.column_stack((reference, change)), axis=1)
                normalized = jerk / self.robot.acce_bound
                # Favour a larger uncertainty reserve and a gentler command
                # transition when candidates stop within the same time step.
                reserve = np.clip(margin / max(self.goal_recovery_position_error, 1.e-6), 0., 1.)
                transition = float(np.sum(normalized ** 2))
                rank = (gear == preferred, True, -math.ceil(finish / self.dt),
                        reserve - transition, -low_turn, -finish, margin)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = point, gear, arc, factor, dense, controls, distances, margin, duration, escaping, refined
            if (active_plan or math.isinf(margin) or
                    (refined and trial + 1 >= retained + len(refined_options))):
                break
        if best is None or (prefix is not None and best[1] != fixed["gear"]):
            self._goal_recovery_cursor += trials_done
            if prefix is not None:
                return self._record_checked_controls(*prefix, "goal_recovery_prefix")
            return None
        point, gear, arc, factor, dense, controls, distances, margin, duration, escaping, refined = best
        self._goal_stop = {"point": point.copy(), "gear": gear, "stalled_turn": True,
                           "turn_sign": float(np.sign(self.ipath._angle_delta(state[2, 0], goal[2, 0]))),
                           "reference": None, "arc": arc, "speed_factor": factor,
                           "controls": controls[:, :duration].copy(), "knots": dense[:, :3 * duration + 1:3].copy(),
                           "refined": refined, "measured_velocity": observed_velocity.copy(),
                           "measured_at": measured_at}
        self._goal_recovery_cursor = 0
        result = self._record_checked_controls(dense, controls, distances, "goal_recovery")
        self.info["route_tracking"].update(goal_recovery_arc=arc, goal_recovery_speed_factor=factor,
                                           goal_recovery_margin_m=margin,
                                           goal_recovery_escaping=escaping,
                                           goal_recovery_refined=refined)
        if point_error is not None and distances is not None:
            nearest = {}
            times = np.arange(dense.shape[1]) * self.dt / 3.
            self._sweep_distances(dense, *scene, times, padding=self.goal_recovery_position_error,
                                  point_error=point_error, yaw_arc=2. * math.sin(self.goal_recovery_yaw_error / 2.),
                                  nearest_out=nearest)
            if nearest:
                nearest["position_allowance_m"] = self.goal_recovery_position_error
                self.info["route_tracking"]["terminal_clearance_witness"] = nearest
        return result

    def _goal_recovery_observed_prefix(self, state, goal, measured, scene, reach, point_error,
                                       fixed, remaining, observed, tolerances):
        """Continue toward the same goal over the observable, brakeable part."""
        velocity = measured.ravel()
        step = self.robot.acce_bound.ravel()
        if not np.isfinite(step).all():
            return None
        yaw_error = self.ipath._angle_delta(float(state[2, 0]), float(goal[2, 0]))
        turn = float(np.sign(yaw_error))
        # Let an existing turn finish smoothly through the uncertainty in
        # when the arrival checker sees it.
        target_turn = turn * min(self.robot.max_speed[1, 0],
            stopping_speed(max(0., abs(yaw_error) - tolerances[1]), step[1], self.dt))
        if remaining is not None:
            target_turn = turn * min(abs(target_turn), max(0., turn * remaining[1, 0]))
        rotation = np.clip(target_turn, velocity[1] - step[1], velocity[1] + step[1])
        candidates = []
        if remaining is not None and remaining.shape[1] >= 2:
            pair = remaining[:, :2]
            x = fixed["gear"] * pair[0]
            speed = max(0., fixed["gear"] * velocity[0])
            # Do not accelerate into an isolated linear pulse. The next
            # certified knot must carry the new speed onward.
            if (x[0] <= speed + 1.e-6 or x[1] + 1.e-6 >= x[0]) and np.all(pair[1] * turn >= -1.e-6):
                candidates.append(pair)
        linear = velocity[0]
        for fraction in (.5, 1.):
            speed = np.sign(linear) * max(0., abs(linear) - step[0] * fraction)
            candidates.append(np.array([[speed], [rotation]]))
        rows = np.arange(1, self.T)
        best = None
        best_score = None
        for prefix in candidates:
            if np.max(np.abs(prefix[:, 0])) <= 1.e-6:
                continue
            last = prefix[:, -1]
            decel = np.sign(last[:, None]) * np.maximum(
                0., np.abs(last[:, None]) - step[:, None] * rows[:self.T - prefix.shape[1]])
            controls = np.column_stack((prefix, decel))
            if np.any(np.abs(controls[:, -1]) > 1.e-6):
                continue
            dense, distances, margin, _ = self._goal_recovery_sweep(
                state, controls, scene, reach, partial=True, point_error=point_error)
            if margin < 0. or not observed(dense):
                continue
            action = prefix[:, 0]
            progress = min(abs(yaw_error), turn * action[1] * self.dt) * reach
            approach = goal[:2, 0] - state[:2, 0]
            distance = np.linalg.norm(approach)
            direction = np.array([np.cos(state[2, 0]), np.sin(state[2, 0])])
            if distance > tolerances[0]:
                progress += action[0] * (direction @ approach) * self.dt / distance
            change = abs(action[0] - velocity[0]) + reach * abs(action[1] - velocity[1])
            score = (progress - .5 * self.dt * change, margin)
            if best_score is None or score > best_score:
                best_score = score
                best = dense, controls, distances
        return best

    def _goal_recovery_brake_prefix(self, state, controls, scene, reach, point_error):
        """Keep the first reachable action if it can still brake in observed space."""
        first = controls[:, 0]
        if not np.any(np.abs(first) > 1.e-6):
            return None
        step = self.robot.acce_bound.ravel()
        rows = np.arange(self.T - 1) + 1
        braking = np.sign(first[:, None]) * np.maximum(0., np.abs(first[:, None]) - step[:, None] * rows)
        continuation = np.column_stack((first, braking))
        dense, distances, margin, _ = self._goal_recovery_sweep(
            state, continuation, scene, reach, partial=True, point_error=point_error)
        return (dense, continuation, distances) if margin >= 0. else None

    def _goal_stop_rollout(self, state, target, goal, gear, measured, *, xy_tolerance=None,
                           yaw_tolerance=None, arc=False, speed_factor=1.):
        """Roll out the reachable stop and turn with the ordinary drive limits."""
        path = self.ipath
        position_limit = path.goal_xy_tolerance if xy_tolerance is None else xy_tolerance
        step = np.asarray(self.robot.acce_bound).reshape(2)
        if gear == 0. or np.any(step <= 0.):
            return None
        maximum = np.asarray(self.robot.max_speed).reshape(2)
        maximum_speed = (float(maximum[0]) if gear > 0 else
                         -float(self.robot.speed_lower_bound[0, 0]))
        maximum_speed *= speed_factor
        yaw_stop = path.yaw_arrive_threshold * .5
        if yaw_tolerance is not None:
            yaw_stop = max(yaw_stop, min(path.terminal_heading_tolerance,
                yaw_tolerance - self.goal_recovery_yaw_error - maximum[1] * self.goal_recovery_timing_error))
        pose = state.copy()
        speed = np.asarray(measured).reshape(2).copy()
        position_epsilon = min(path.close_threshold * .2, position_limit * .1)
        drive = target - pose[:2, 0]
        direction = drive / max(np.linalg.norm(drive), 1.e-8)
        center = goal[:2, 0] - pose[:2, 0]
        lead = np.sign(center[0] * direction[1] - center[1] * direction[0]) * path.terminal_bearing_tolerance
        controls = []
        turning = False
        turn_remaining = None
        turn_steps = math.ceil(2. * np.pi / (maximum[1] * self.dt)) if maximum[1] > 0. else 0
        for _ in range(2 * self.T + turn_steps):
            yaw = float(pose[2, 0])
            delta = target - pose[:2, 0]
            distance = float(np.linalg.norm(delta))
            goal_error = float(np.linalg.norm(goal[:2] - pose[:2]))
            if not turning and goal_error <= position_limit and (
                    distance <= position_epsilon or float(delta @ direction) <= 0.):
                turning = True
                turn_remaining = path._angle_delta(yaw, float(goal[2, 0]))
                if (self._goal_stop is not None and abs(turn_remaining) > np.pi - path.yaw_arrive_threshold
                        and self._goal_stop["turn_sign"] * turn_remaining < 0.):
                    turn_remaining += self._goal_stop["turn_sign"] * 2. * np.pi
            if turning:
                if goal_error > position_limit + 1.e-6:
                    return None
                angle = (turn_remaining if yaw_tolerance is None else
                         np.sign(turn_remaining) * max(0., abs(turn_remaining) - yaw_stop))
                if abs(turn_remaining) <= yaw_stop + 1.e-6 and np.all(np.abs(speed) <= 1.e-6):
                    return np.asarray(controls).T if controls else None
                linear = 0.
                if not arc and abs(speed[0]) > step[0]:
                    angle = 0.
            else:
                desired = math.atan2(delta[1], delta[0]) + (np.pi if gear < 0. else 0.)
                if arc:
                    desired += lead * min(1., distance / position_limit)
                angle = path._angle_delta(yaw, desired)
                remaining = distance - max(0., gear * speed[0]) * self.dt * .5
                if arc:
                    scale = max(0., 1. - abs(angle) / (2. * path.terminal_bearing_tolerance))
                    turn_speed = distance * maximum[1] / max(abs(angle), 1.e-8)
                    linear = gear * scale * min(maximum_speed, turn_speed, stopping_speed(remaining, step[0], self.dt))
                else:
                    bearing_limit = path.terminal_bearing_tolerance * (.5 if speed_factor < 1. else 1.)
                    linear = (gear * min(maximum_speed, stopping_speed(remaining, step[0], self.dt))
                              if abs(angle) <= bearing_limit else 0.)
            angle_budget = max(0., abs(angle) - max(0., np.sign(angle) * speed[1]) * self.dt * .5)
            angular = np.sign(angle) * min(maximum[1], stopping_speed(angle_budget, step[1], self.dt))
            speed = np.clip([linear, angular], speed - step, speed + step)
            controls.append(speed.copy())
            previous_yaw = yaw
            if yaw_tolerance is None:
                pose = path.motion_predict_model(pose, speed[:, None], self.robot.L, self.dt)
            else:
                dyaw = speed[1] * self.dt
                step_distance = speed[0] * self.dt * np.sinc(dyaw / (2. * np.pi))
                pose[:, 0] += [step_distance * math.cos(yaw + dyaw / 2.),
                               step_distance * math.sin(yaw + dyaw / 2.), dyaw]
            if turning:
                turn_remaining -= path._angle_delta(previous_yaw, float(pose[2, 0]))
        return None

    def _rejoin_curve(self, state, point, goal, gear, *, tangents=(.4, .4)):
        """Connect the current detour to the goal with both endpoint tangents."""
        origin = state[:2, 0]
        delta = point - origin
        distance = float(np.linalg.norm(delta))
        if distance <= self.ipath.close_threshold:
            return None
        start = gear * np.array([math.cos(state[2, 0]), math.sin(state[2, 0])])
        end = gear * np.array([math.cos(goal[2, 0]), math.sin(goal[2, 0])])
        if float(delta @ start) <= 0.:
            return None
        control_a = origin + start * distance * tangents[0]
        control_b = point - end * distance * tangents[1]
        u = np.linspace(0., 1., max(8, math.ceil(distance / self.ipath.close_threshold) + 1))
        t = 1. - u
        xy = (origin[:, None] * t ** 3 + 3. * control_a[:, None] * t ** 2 * u +
              3. * control_b[:, None] * t * u ** 2 + point[:, None] * u ** 3)
        tangent = 3. * ((control_a - origin)[:, None] * t ** 2 +
                        2. * (control_b - control_a)[:, None] * t * u +
                        (point - control_b)[:, None] * u ** 2)
        second = 6. * ((origin - 2. * control_a + control_b)[:, None] * t +
                       (control_a - 2. * control_b + point)[:, None] * u)
        norm = np.linalg.norm(tangent, axis=0)
        if np.any(norm <= 1.e-6):
            return None
        yaw = np.arctan2(tangent[1], tangent[0]) + (np.pi if gear < 0 else 0.)
        curvature = np.abs(tangent[0] * second[1] - tangent[1] * second[0]) / norm ** 3
        available_w = float(self.robot.max_speed[1, 0])
        maximum = (float(self.robot.max_speed[0, 0]) if gear > 0 else
                   -float(self.robot.speed_lower_bound[0, 0]))
        speeds = gear * np.minimum(min(self.ref_speed, maximum),
                                   available_w / np.maximum(curvature, 1.e-6))
        return np.vstack((xy, np.unwrap(yaw))), speeds[:-1]

    def _rejoin_active_route(self, state, nominal, measured, scene, deadline, *, goal=None, tolerances=None):
        """Join a downstream translation and verify travel beyond its join point."""
        prefix = self._translation_prefix(nominal[2], nominal[3])
        if prefix is None:
            self._route_rejoin = None
            return None
        ref, speeds = prefix
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ref[:2], axis=1), axis=0))]
        progress, error = self._route_projection(state[:2], ref)
        tolerance = self.ipath.route_tracking_tolerance
        yaw_ref = np.unwrap(ref[2])
        route_heading = float(np.interp(progress[0], arc, yaw_ref))
        heading_matches = abs(self.ipath._angle_delta(float(state[2, 0]), route_heading)) <= (
            self.ipath.terminal_bearing_tolerance)
        if error[0] <= tolerance:
            if self._route_rejoin is None:
                return None
            anchor_arc, _ = self._route_projection(self._route_rejoin[1][:, None], ref)
            if heading_matches and progress[0] + self.ipath.close_threshold >= anchor_arc[0]:
                self._route_rejoin = None
                return None
        gear = np.sign(speeds[0])
        width = float(np.ptp(self.robot.vertices[1]))
        speed = abs(float(measured[0, 0]))
        lead = max(width, float(error[0]), speed * self.dt)
        available = float(arc[-1] - progress[0])
        if available < 2. * self.ipath.close_threshold:
            return None
        curved = np.ptp(yaw_ref) > self.ipath.yaw_arrive_threshold
        # On a bend, a long tangent preview can cut the corner. Use it on
        # straight sections to begin straightening during the merge.
        preview_steps = 1 if curved else 3
        scales = (1., 1.5, 2., 3., 4.) if curved else (3., 4., 2., 1.5, 1.)
        candidates = tuple(dict.fromkeys(float(progress[0]) + min(lead * scale, available * .88)
                                         for scale in scales))
        if self._route_rejoin is not None:
            # After a detour, first test whether the recently cleared
            # section admits a nearer capture than the retained connection.
            candidates = tuple(sorted(candidates))

        def connections():
            if self._route_rejoin is not None and self._route_rejoin[0] == gear:
                _, anchor, joined, joined_speeds, *preview = self._route_rejoin
                previous, offset = self._route_projection(anchor[:, None], ref)
                suffix = joined[:, -1:]
                _, suffix_error = self._route_projection(suffix[:2], ref)
                if offset[0] <= tolerance and suffix_error[0] <= tolerance:
                    yield (max(float(previous[0]), float(progress[0])), anchor, joined, joined_speeds,
                           preview[0] if preview else 1)
            for join in candidates:
                if join + self.ipath.close_threshold >= arc[-1]:
                    continue
                index = int(np.searchsorted(arc, join, side="right"))
                anchor = np.array([np.interp(join, arc, row) for row in ref[:2]])
                yaw = float(np.interp(join, arc, yaw_ref))
                handles = ((.4, .4),) if curved else ((.4, .4), (.3, .52), (.5, .32))
                for tangents in handles:
                    curve = self._rejoin_curve(
                        state, anchor, np.r_[anchor, yaw][:, None], gear, tangents=tangents)
                    if curve is None:
                        continue
                    onramp, ramp_speed = curve
                    continuation = ref[:, index:].copy()
                    continuation[2] = np.unwrap(np.r_[onramp[2, -1], yaw_ref[index:]])[1:]
                    joined = np.column_stack((onramp, continuation))
                    distances = np.linalg.norm(np.diff(onramp[:2], axis=1), axis=0)
                    remaining = np.cumsum(distances[::-1])[::-1]
                    deceleration = float(self.robot.acce_bound[0, 0]) / self.dt
                    join_speed = abs(float(speeds[index - 1]))
                    approach_ceiling = np.sqrt(join_speed ** 2 + 2. * deceleration * remaining)
                    for factor in (1., .8, .65):
                        joined_speeds = np.r_[gear * np.minimum(np.abs(ramp_speed) * factor, approach_ceiling),
                                              speeds[index - 1:]]
                        yield join, anchor, joined, joined_speeds, preview_steps

        winner = None
        desired_clearance = float(self.pan.nrmp_layer.d_min.detach().cpu().item())
        # Use the configured distance and the path resolution to rank this
        # optional candidate. Unselected connections leave the live solver
        # free to follow or bypass using its ordinary candidates.
        clearance_floor = max(0., desired_clearance - self.ipath.route_tracking_tolerance)
        cutoff = time.monotonic() + self.dt * .65
        cutoff = cutoff if deadline is None else min(deadline, cutoff)
        attempts = 0
        retained_winner = None
        retained_peak = None
        for join, anchor, joined, joined_speeds, preview in connections():
            if time.monotonic() >= cutoff:
                break
            attempts += 1
            controls = self._reference_controls(state, joined, joined_speeds, measured,
                                                2 * self.T, follow_tangent=True,
                                                tangent_preview_steps=preview)
            if controls is None or not self._within_approach_limit(controls):
                continue
            if (self._opposing_distance(controls, gear, measured[0, 0]) > 1.e-5 or
                    not np.any(np.abs(controls[:, 0]) > 1.e-6)):
                continue
            dense = self._rollout_controls(state, controls, subdivisions=3)
            traveled, deviation = self._route_projection(dense[:2], ref)
            matching_yaw = np.cos(dense[2] - np.interp(traveled, arc, yaw_ref)) >= math.cos(
                self.ipath.terminal_bearing_tolerance)
            capture = np.flatnonzero((traveled >= join) & (deviation <= tolerance) & matching_yaw)
            if (not capture.size or np.any(deviation[capture[0]:] > tolerance) or
                    traveled[-1] < join + self.ipath.close_threshold):
                continue
            distances = self._sweep_distances(
                dense, *scene, np.arange(dense.shape[1]) * self.dt / 3., padding=clearance_floor)
            if distances is not None and float(np.min(distances)) < clearance_floor - 1.e-6:
                continue
            capture_time = capture[0] * self.dt / 3.
            rank = self._rejoin_rank(dense, deviation, float(error[0]), capture_time, join,
                                     goal, tolerances, float(arc[-1] - traveled[-1]))
            if distances is not None:
                clearance = float(np.min(distances))
                deficit = max(0., desired_clearance - clearance)
                rank = (rank[0] + deficit / max(abs(float(speeds[0])), self.ipath.close_threshold),
                        *rank[1:])
            result = rank, anchor, joined, joined_speeds, preview, dense, controls, distances
            if self._route_rejoin is not None and joined is self._route_rejoin[2]:
                retained_winner = result
                retained_peak = float(np.max(deviation))
                continue
            if retained_winner is not None:
                old_rank = retained_winner[0]
                if (capture_time + self.dt > old_rank[1] or rank[0] > old_rank[0] + self.dt
                        or np.max(deviation) > retained_peak + self.goal_recovery_position_error):
                    continue
                winner = result
                break  # A materially earlier, fully checked connection.
            if winner is None or rank < winner[0]:
                winner = result
        result = winner if winner is not None else retained_winner
        if result is not None:
            rank, anchor, joined, joined_speeds, preview, dense, controls, distances = result
            self._route_rejoin = (gear, anchor, joined, joined_speeds, preview)
            result = self._record_checked_controls(dense, controls, distances, "rejoin_route")
            self.info["route_tracking"].update(join_point=anchor.tolist(), join_arc_m=rank[2],
                                                rejoin_time_sec=rank[1], rejoin_trials=attempts)
            return result
        self._route_rejoin = None
        return None

    def _rejoin_rank(self, dense, deviation, initial_error, capture_time, join, goal, tolerances,
                     remaining_arc):
        travel_speed = max(float(self.robot.acce_bound[0, 0]), abs(self.ref_speed))
        turn_speed = max(float(self.robot.max_speed[1, 0]), 1.e-6)
        excess = max(0., float(np.max(deviation)) - initial_error)
        end_time = (dense.shape[1] - 1) * self.dt / 3.
        eta = end_time + remaining_arc / travel_speed
        stop = dense.shape[1] - 1
        if goal is not None:
            xy_limit, yaw_limit = tolerances or (self.ipath.goal_xy_tolerance,
                                                  self.ipath.terminal_bearing_tolerance)
            position_error = np.linalg.norm(dense[:2] - goal[:2], axis=0)
            yaw_error = np.abs(np.arctan2(np.sin(dense[2] - goal[2, 0]),
                                         np.cos(dense[2] - goal[2, 0])))
            terminal = np.flatnonzero((position_error <= xy_limit) & (yaw_error <= yaw_limit))
            if terminal.size:
                stop = int(terminal[0])
                eta = stop * self.dt / 3.
            else:
                eta = end_time + max(remaining_arc / travel_speed,
                                     (position_error[-1] - xy_limit) / travel_speed,
                                     (yaw_error[-1] - yaw_limit) / turn_speed)
        rotation = float(np.abs(np.diff(np.unwrap(dense[2, :stop + 1]))).sum())
        score = eta + excess / travel_speed + self.robot.smooth_weight * rotation / turn_speed
        return score, capture_time, join

    def _goal_rejoin_controls(self, state, goal, measured, reference, scene, *, rejoining=True):
        ref, speeds = reference
        controls = self._reference_controls(state, ref, speeds, measured, 2 * self.T,
                                            follow_tangent=True)
        if controls is None:
            return None
        poses = self._rollout_controls(state, controls)
        position = np.linalg.norm(poses[:2, 1:] - goal[:2], axis=0)
        stopped = np.all(np.abs(controls) <= 1.e-5, axis=0)
        reached = np.flatnonzero((position <= self.ipath.goal_xy_tolerance) & stopped)
        if not reached.size:
            return None
        index = reached[0] + 1
        if index == 1 and np.all(np.abs(measured) <= 1.e-5):
            index = 0  # Start a feasible pivot now, not after a redundant zero knot.
        pivot = poses[:, index:index + 1]
        angle = self.ipath._angle_delta(float(pivot[2, 0]), float(goal[2, 0]))
        if abs(angle) <= self.ipath.yaw_arrive_threshold:
            return controls[:, :index] if index else None
        # This connection should already leave the chassis nearly aligned.
        # Prefer a different feasible connection over adding a large pivot.
        if rejoining and abs(angle) > self.ipath.terminal_bearing_tolerance:
            return None
        _, rotation, _, check = self._rotation_trajectory(
            pivot, angle, *scene[:2], controls[:, index - 1:index] if index else measured, *scene[2:],
            prediction_time=index * self.dt, complete=True)
        if not check["feasible"] or check["remaining_yaw_rad"] > self.ipath.yaw_arrive_threshold:
            return None
        return np.hstack((controls[:, :index], rotation))

    def _goal_stop_candidate(self, state, anticipated, goal, measured, scene, deadline):
        path = self.ipath
        goal = np.asarray(goal, dtype=float).reshape(3, 1)
        position_error = float(np.linalg.norm(goal[:2] - state[:2]))
        detouring = (self.preferred_avoidance_side != 0 and
                      self.preferred_avoidance_mode in ("forward", "reverse", "turn", "retreat"))
        reachable = self.ref_speed * self.T * self.dt
        allow_rejoin = detouring and position_error < reachable
        if path.loop or path.curve_index + 1 != path.curve_number or (
                self._goal_stop is None and position_error > path.terminal_handover_distance and not allow_rejoin):
            self._goal_stop = None
            return None
        gear, route, points = self._goal_stop_points(goal, state, measured)
        if gear is None:
            return None
        if self._goal_stop is None and position_error <= .9 * path.goal_xy_tolerance:
            points.insert(0, (state[:2, 0].copy(), None))
        rejection = "no_reachable_stop"
        _, lateral_error = (self._route_projection(state[:2], route[0]) if route is not None
                            else (None, np.zeros(1)))
        allow_rejoin = allow_rejoin and lateral_error[0] > path.route_tracking_tolerance
        winner = None
        influence = float(self.pan.nrmp_layer.d_max.detach().cpu().item())
        for point, stop in points:
            if deadline is not None and time.monotonic() >= deadline:
                rejection = "budget_exhausted"
                break
            current = self._goal_stop
            same_stop = current is not None and np.array_equal(point, current["point"])
            steps = np.asarray(self.robot.acce_bound).reshape(2)
            reached_stop = np.linalg.norm(anticipated[:2, 0] - point) <= path.close_threshold * .25
            if route is not None and stop is not None and not (same_stop and current["reference"] is not None):
                progress, deviation = self._route_projection(anticipated[:2], route[0])
                reached_stop = reached_stop or (
                    stop - progress[0] <= path.close_threshold * .2 and
                    deviation[0] <= path.route_tracking_tolerance)
            at_stop = reached_stop and abs(float(measured[0, 0])) <= steps[0]
            pivoting = (position_error <= path.goal_xy_tolerance
                        and (at_stop or (same_stop and current.get("turning", False))))
            reference = (current["reference"] if same_stop
                         else self._rejoin_curve(state, point, goal, gear) if allow_rejoin else None)
            if pivoting:
                controls = self._goal_stop_rollout(anticipated, anticipated[:2, 0], goal, gear, measured)
                reference = None
            else:
                controls = (self._goal_rejoin_controls(anticipated, goal, measured, reference, scene)
                            if reference is not None else None)
            if controls is None and not pivoting:
                reference = None
                if position_error > path.terminal_handover_distance:
                    continue
                route_ref = (self._goal_route_reference(route, point, stop, gear)
                             if route is not None and stop is not None else None)
                if route_ref is not None:
                    headings = route_ref[0][2]
                    curved = np.any(np.cos(headings - headings[0]) < math.cos(path.yaw_arrive_threshold))
                    if curved:
                        controls = self._goal_rejoin_controls(
                            anticipated, goal, measured, route_ref, scene, rejoining=False)
                if controls is None:
                    controls = self._goal_stop_rollout(anticipated, point, goal, gear, measured)
                    if controls is not None and route_ref is not None:
                        # An aligned vehicle should start along its route, not
                        # turn towards a chord to a distant stop point.
                        entry_yaw = float(route_ref[0][2, 0])
                        aligned = abs(path._angle_delta(float(state[2, 0]), entry_yaw)) <= path.terminal_heading_tolerance
                        applied_error = float(np.linalg.norm(anticipated[:2] - goal[:2]))
                        if (aligned and applied_error > path.goal_xy_tolerance
                                and abs(controls[0, 0]) <= 1.e-6):
                            controls = None
            if controls is None:
                continue
            count = controls.shape[1]
            if count < self.T:
                controls = np.pad(controls, ((0, 0), (0, self.T - count)))
            dense = self._rollout_controls(anticipated, controls, subdivisions=3)
            if (reference is None and route is not None and stop is not None
                    and not self._goal_tracks_route(state, dense, route[0])):
                rejection = "stop_does_not_follow_route"
                continue
            times = np.arange(dense.shape[1]) * self.dt / 3.
            distances = self._sweep_distances(
                dense, *scene, times, padding=influence)
            if distances is not None and float(np.min(distances)) < -1.e-6:
                rejection = "stop_or_turn_overlap"
                continue
            if np.max(np.abs(anticipated[:3] - state[:3])) > 1.e-6:
                # Also check the observed start before trusting the predicted
                # command-application pose. Charge the advance only once.
                observed_rollout = self._rollout_controls(state, controls, subdivisions=3)
                observed_distances = self._sweep_distances(observed_rollout, *scene, times, padding=influence)
                if observed_distances is not None and float(np.min(observed_distances)) < -1.e-6:
                    rejection = "observed_stop_or_turn_unverified"
                    continue
            if deadline is not None and time.monotonic() >= deadline:
                rejection = "budget_exhausted"
                break
            clearance = influence if distances is None else min(influence, float(np.min(distances)))
            opposing = float(np.maximum(-gear * controls[0], 0.).sum()) * self.dt
            rank = (opposing > 1.e-6, opposing, -clearance, count)
            if winner is None or rank < winner[0]:
                winner = rank, point, reference, dense, controls, distances, count, pivoting
            if same_stop:
                break
        if winner is not None:
            _, point, reference, dense, controls, distances, count, pivoting = winner
            sign = np.sign(path._angle_delta(float(state[2, 0]), float(goal[2, 0])))
            self._goal_stop = {"point": point.copy(), "turn_sign": float(sign),
                               "gear": gear, "reference": reference, "turning": pivoting}
            decision = "goal_rejoin" if reference is not None else "goal_stop"
            result = self._record_checked_controls(dense, controls, distances, decision)
            self.info["route_tracking"].update(stop_point=point.tolist(), full_steps=count)
            return result
        if rejection != "budget_exhausted":
            self._goal_stop = None
        self.info["goal_stop_rejection"] = rejection
        return None

    def _approach_braking_candidate(self, state, nominal, measured_velocity, scene):
        """Respect the route's stop profile with a dynamically feasible swept rollout."""
        speeds = nominal[3]
        if self._approach_speed_limit(speeds, measured_velocity) is None:
            return None
        if (self.preferred_avoidance_side != 0
                and self.preferred_avoidance_mode in ("forward", "reverse", "turn", "retreat")):
            rejoining = self._track_route_prefix(
                state, nominal, measured_velocity, scene, decision="braking_rejoin")
            if rejoining is not None:
                return rejoining
        return self._swept_braking_candidate(
            state, speeds, measured_velocity, scene, decision="approach_braking")

    def _swept_braking_candidate(self, state, speeds, measured_velocity, scene, *, decision=None):
        previous = np.asarray(measured_velocity, dtype=float).reshape(2).copy()
        step = np.asarray(self.robot.acce_bound, dtype=float).reshape(2)
        controls = np.zeros((2, self.T))
        for i in range(self.T):
            desired = np.array([speeds[i], 0.])
            previous = np.clip(desired, previous - step, previous + step)
            controls[:, i] = previous
        dense = self._rollout_controls(state, controls, subdivisions=3)
        distances = self._sweep_distances(dense, *scene, np.arange(dense.shape[1]) * self.dt / 3.)
        if distances is not None and not self._candidate_feasibility(distances)[0]:
            return None
        if decision is None:
            return dense, controls, distances
        return self._record_checked_controls(dense, controls, distances, decision)

    def _record_checked_controls(self, dense, controls, distances, decision):
        d_max = float(self.pan.nrmp_layer.d_max.detach().cpu().item())
        minima = (np.full(self.T, d_max) if distances is None else
                  np.minimum(d_max, np.min(distances[3:3 * self.T + 1:3], axis=1)))
        clearance = float("inf") if distances is None else float(np.min(distances))
        self.pan.dune_layer.min_distance = clearance
        self.pan.dune_layer.obstacle_points = None
        self.pan.nrmp_layer.obstacle_points = None
        self.pan.current_nom_values = [None, None, None, None]
        self.info.update(candidate_infeasible=False, avoidance_side=0, avoidance_candidates=[
            dict(seed_mode=decision, feasible=True, selected=True,
                 min_distance=clearance)])
        self.info["route_tracking"] = dict(decision=decision, checked_clearance_m=clearance)
        return (np_to_tensor(dense[:, :3 * self.T + 1:3]), np_to_tensor(controls[:, :self.T]),
                np_to_tensor(minima.reshape(1, -1)))

    def _terminal_control_candidate(self, state, controls, points, heights, scopes):
        """Select the staged terminal candidate only after the ordinary swept check."""
        dense = self._rollout_controls(state, controls, subdivisions=3)
        times = np.arange(dense.shape[1]) * self.dt / 3.
        distances = self._sweep_distances(dense, points, None, heights, scopes, times)
        if distances is not None and not self._candidate_feasibility(distances)[0]:
            return None
        d_max = float(self.pan.nrmp_layer.d_max.detach().cpu().item())
        minima = (np.full(self.T, d_max) if distances is None else
                  np.minimum(d_max, np.min(distances[3::3], axis=1)))
        self.info["avoidance_candidates"] = [
            dict(seed_mode="terminal_pose", feasible=True, selected=True,
                 min_distance=None if distances is None else float(np.min(distances))),
        ]
        self.info["candidate_infeasible"] = False
        self.pan.current_nom_values = [None, None, None, None]
        self.pan.dune_layer.min_distance = float("inf") if distances is None else float(np.min(distances))
        self.pan.dune_layer.obstacle_points = None
        self.pan.nrmp_layer.obstacle_points = None
        return np_to_tensor(dense[:, ::3]), np_to_tensor(controls), np_to_tensor(minima.reshape(1, -1))

    def _explicit_rotation_candidate(self, state, remaining, points, velocities,
                                     measured_velocity, point_heights, point_scope):
        """Prefer the bounded rotation before opening the translation search."""
        rollout, controls, knot_min, diagnostic = self._rotation_trajectory(
            state, remaining, points, velocities, measured_velocity, point_heights, point_scope)
        self.info['explicit_rotation_candidate'] = diagnostic
        if not diagnostic["feasible"] or diagnostic["heading_progress_rad"] <= 1e-6:
            return None
        diagnostic["selected"] = True
        self.info['avoidance_candidates'] = [diagnostic]
        self.info['candidate_infeasible'] = False
        self.info['avoidance_side'] = int(np.sign(remaining))
        # This (1,T) clearance surrogate contains actual knot minima, capped at d_max.
        self.pan.dune_layer.min_distance = (float("inf") if diagnostic["min_distance"] is None
                                            else diagnostic["min_distance"])
        self.pan.dune_layer.obstacle_points = None
        self.pan.nrmp_layer.obstacle_points = None
        self.pan.current_nom_values = [None, None, None, None]
        return np_to_tensor(rollout), np_to_tensor(controls), np_to_tensor(knot_min.reshape(1, -1))

    def _retime_reverse_escape(self, previous, distance, step, reverse_limit):
        """Use the retreat distance to accelerate and leave room to stop."""
        if distance <= 0.0 or step[0] <= 0.0:
            return None
        controls = np.zeros((2, self.T))
        control = previous.copy()
        for i in range(self.T):
            remaining_steps = self.T - 1 - i
            # For speed v and n braking knots, stopping travel is
            # dt * (n*v - step[0]*n*(n-1)/2), including this knot.
            remaining_speed_sum = max(0.0, distance) / self.dt
            knots = max(1, int(np.ceil(
                (np.sqrt(1.0 + 8.0 * remaining_speed_sum / step[0]) - 1.0) / 2.0)))
            distance_bound = remaining_speed_sum / knots + step[0] * (knots - 1) / 2.0
            speed = min(reverse_limit, distance_bound, step[0] * remaining_steps)
            control = np.clip([-speed, 0.0], control - step, control + step)
            controls[:, i] = control
            distance += control[0] * self.dt
        if distance < -1e-7:
            return None
        return controls

    def _explicit_rotation_escape(self, state, remaining, points, velocities,
                                  measured_velocity, point_heights, point_scope, *, search_deadline=None):
        """Check the reposition and the possible remaining turn from its stopped end."""
        if points is None or not points.shape[1]:
            return None
        direct = self.info["explicit_rotation_candidate"]
        baseline = direct["min_distance"]
        baseline = float("inf") if baseline is None else baseline
        step = np.asarray(self.robot.acce_bound, dtype=float).reshape(2)
        limits = np.asarray(self.robot.max_speed, dtype=float).reshape(2)
        reverse_limit = -float(np.asarray(self.robot.speed_lower_bound).reshape(-1)[0])
        previous = (np.zeros(2) if measured_velocity is None else
                    np.asarray(measured_velocity, dtype=float).reshape(2))
        target = float(state[2, 0]) + remaining
        turn_direction = int(np.sign(remaining))
        preference = self._explicit_escape_preference
        preferred_mode = None
        if preference is not None:
            previous_target, previous_direction, previous_mode = preference
            target_change = abs(np.arctan2(np.sin(target - previous_target),
                                          np.cos(target - previous_target)))
            if turn_direction == previous_direction and target_change <= self.ipath.yaw_arrive_threshold:
                preferred_mode = previous_mode

        width = float(np.ptp(np.asarray(self.robot.vertices)[1, :]))
        duration = self.T * self.dt
        # From rest, consider shifting by at most one third of the chassis
        # width in this horizon. Existing actuator bounds govern braking first.
        speed = width / (3.0 * duration)
        curve_speed = min(limits[1], 2.0 / (3.0 * duration))
        times = np.arange(self.T * 3 + 1) * self.dt / 3
        d_max = float(self.pan.nrmp_layer.d_max.detach().cpu().item())
        modes = [(-1, 0), (1, 0), (-1, 1), (-1, -1), (1, 1), (1, -1)]
        if preferred_mode is not None:
            modes.remove(preferred_mode)
            modes.insert(0, preferred_mode)
        diagnostics = [direct]
        candidates = []
        profiles = [(mode, retimed) for mode in modes
                    for retimed in ((True, False) if mode == (-1, 0) else (False,))]
        for mode, retimed in profiles:
            if search_deadline is not None and len(diagnostics) > 1 and time.monotonic() >= search_deadline:
                break
            direction, curve = mode
            if curve and candidates:
                break
            if not retimed and mode == (-1, 0) and any(
                    c[0] and c[3] == mode for c in candidates):
                continue
            linear_limit = limits[0] if direction > 0 else reverse_limit
            if retimed:
                distance = min(speed, reverse_limit) * (self.T - 1) * self.dt
                controls = self._retime_reverse_escape(previous, distance, step, reverse_limit)
                if controls is None:
                    continue
            else:
                desired = np.array([direction * min(speed, linear_limit), curve * curve_speed])
                controls = np.zeros((2, self.T))
                control = previous.copy()
                for i in range(self.T):
                    braking_bound = step * (self.T - 1 - i)
                    target_control = np.clip(desired, -braking_bound, braking_bound)
                    control = np.clip(target_control, control - step, control + step)
                    controls[:, i] = control
            if np.max(np.abs(controls[:, -1])) > 1e-7:
                continue
            dense = self._rollout_controls(state, controls, subdivisions=3)
            rollout = dense[:, ::3]
            distances = self._sweep_distances(dense, points, velocities, point_heights, point_scope, times)
            if distances is None:
                distances = np.full((dense.shape[1], 1), d_max)
                minimum, initial = None, None
                feasible, escaping, initial_pen, final_pen = True, False, 0., 0.
            else:
                feasible, escaping, initial, initial_pen, final_pen = self._candidate_feasibility(distances)
                minimum = float(np.min(distances))
            end = rollout[:, -1:]
            displacement = float(np.linalg.norm(end[:2] - state[:2]))
            diagnostic = dict(side=direction, seed_mode="explicit_escape", cost=0.,
                              min_distance=minimum, obstacle_cost=0., feasible=feasible,
                              escaping=escaping, initial_minimum=initial,
                              initial_penetration=initial_pen, final_penetration=final_pen,
                              progress=displacement, heading_progress_rad=0.,
                              first_effort=float(np.max(np.abs(controls[:, 0]) / np.maximum(step, 1e-9))),
                              linearization_error=0., selected=False, escape_mode=list(mode),
                              escape_retimed=retimed)
            diagnostics.append(diagnostic)
            if not feasible or displacement <= 1e-4:
                continue
            end_remaining = remaining - float(end[2, 0] - state[2, 0])
            _, _, _, preview = self._rotation_trajectory(
                end, end_remaining, points, velocities, controls[:, -1:],
                point_heights, point_scope, prediction_time=duration, complete=True)
            clearance = preview["min_distance"]
            pivot = (preview["feasible"] and
                     preview["remaining_yaw_rad"] <= self.ipath.yaw_arrive_threshold)
            diagnostic.update(preview_feasible=pivot, preview_clearance=clearance)
            clearance = float("inf") if clearance is None else clearance
            improved = clearance > baseline + 1e-4
            if pivot or (escaping and improved):
                candidates.append((pivot, clearance, displacement, mode, controls, rollout, distances, diagnostic))
                if mode == preferred_mode and improved and (pivot or not retimed):
                    candidates = candidates[-1:]
                    break

        self.info["avoidance_candidates"] = diagnostics
        if not candidates:
            return None
        viable = [candidate for candidate in candidates if candidate[0]]
        if viable:
            best = min(viable, key=lambda candidate: (candidate[2], -candidate[1]))
        else:
            best = max(candidates, key=lambda candidate: (candidate[1], -candidate[2]))
        _, _, _, mode, controls, rollout, distances, diagnostic = best
        self._explicit_escape_preference = (target, turn_direction, mode)
        diagnostic["selected"] = True
        self.info["candidate_infeasible"] = False
        self.info["avoidance_side"] = mode[0]
        self.pan.dune_layer.min_distance = (float("inf") if diagnostic["min_distance"] is None
                                            else diagnostic["min_distance"])
        self.pan.dune_layer.obstacle_points = None
        self.pan.nrmp_layer.obstacle_points = None
        self.pan.current_nom_values = [None, None, None, None]
        knot_min = np.minimum(d_max, np.min(distances[3::3], axis=1))
        return np_to_tensor(rollout), np_to_tensor(controls), np_to_tensor(knot_min.reshape(1, -1))

    def _heading_target(self, state, ref, ref_speed):
        # Explicit stationary rotations have their own progress model.
        if self.ipath._is_rotation(self.ipath.point_index):
            return None
        endpoint = self.ipath.cur_curve[-1]
        near_terminal = (self.ipath.curve_index + 1 == self.ipath.curve_number and
                         np.linalg.norm(state[:2] - endpoint[:2]) < self.ipath.arrive_threshold)
        if near_terminal:
            target = float(endpoint[2, 0])
            threshold = self.ipath.yaw_arrive_threshold
        else:
            offsets = ref[:2, 1:] - ref[:2, :1]
            lengths = np.linalg.norm(offsets, axis=0)
            indices = np.flatnonzero(lengths > 1e-4)
            if not indices.size:
                return None
            speeds = np.asarray(ref_speed).reshape(-1)
            nonzero = speeds[np.abs(speeds) > 1e-4]
            if nonzero.size:
                speed = float(nonzero[0])
            else:
                gear = float(self.ipath.cur_point[-1, 0])
                if abs(gear) < 1e-4:
                    return None
                bounds = np.asarray(self.robot.max_speed).reshape(-1)
                limit = (float(bounds[0]) if gear > 0 else
                         -float(np.asarray(self.robot.speed_lower_bound).reshape(-1)[0]))
                speed = np.sign(gear) * min(abs(float(self.ref_speed)), limit)
                if abs(speed) < 1e-4:
                    return None
            vec = offsets[:, indices[0]]
            target = float(np.arctan2(vec[1], vec[0]) + (np.pi if speed < 0 else 0.0))
            # Heading change available while traversing this local reference.
            travel_time = min(self.T * self.dt, float(lengths.max()) / abs(speed))
            angular_limit = float(np.asarray(self.robot.max_speed).reshape(-1)[1])
            threshold = max(self.ipath.yaw_arrive_threshold, angular_limit * travel_time)
            if self.preferred_avoidance_mode == "heading":
                threshold = self.ipath.yaw_arrive_threshold
        delta = np.arctan2(np.sin(target - state[2, 0]), np.cos(target - state[2, 0]))
        if (abs(delta) > np.pi - 0.1 and self.preferred_avoidance_mode == "heading"
                and self.preferred_avoidance_side in (-1, 1)
                and np.sign(delta) != self.preferred_avoidance_side):
            delta += self.preferred_avoidance_side * 2 * np.pi
        return float(delta) if abs(delta) > threshold else None

    def _heading_seed(self, state, delta, measured_velocity, ref_speed, *, stop_at_target=False):
        count = len(ref_speed)
        controls = np.zeros((2, count), dtype=float)
        previous = (np.zeros(2) if measured_velocity is None else
                    np.asarray(measured_velocity, dtype=float).reshape(2))
        step = np.asarray(self.robot.acce_bound).reshape(2)
        limit = float(np.asarray(self.robot.max_speed).reshape(-1)[1])
        remaining = delta
        for i in range(count):
            desired_speed = min(limit, np.sqrt(max(0., 2 * step[1] / self.dt * abs(remaining))))
            if stop_at_target and step[1] > 0.:
                desired_speed = min(limit, stopping_speed(abs(remaining), step[1], self.dt))
            desired = np.sign(remaining) * desired_speed
            previous = np.clip(np.array([0., desired]), previous - step, previous + step)
            controls[:, i] = previous
            remaining -= previous[1] * self.dt
        rollout = self._rollout_controls(state, controls)
        ref = np.repeat(state[:3], count + 1, axis=1)
        ref[2] = rollout[2]
        return rollout, controls, ref, np.zeros_like(ref_speed)

    def _candidate_cost(self, state, rollout, controls, ref, ref_speed, points, velocities, measured_velocity=None, point_heights=None, point_scope=None, point_indices=None, witness_out=None):
        # Evaluate between optimizer knots too, so small obstacles are not
        # skipped when the robot translates or rotates over one solver step.
        subdivisions = 3
        dense = self._rollout_controls(state, controls, subdivisions=subdivisions)
        if points is None or points.shape[1] == 0:
            minimum, obstacle_cost = float("inf"), 0.0
            feasible, escaping = True, False
            initial_minimum = float("inf")
            initial_penetration = final_penetration = 0.0
            d_min = float(self.pan.nrmp_layer.d_min.detach().cpu().item())
        else:
            point_tensor = np_to_tensor(points)
            velocity_tensor = (torch.zeros_like(point_tensor) if velocities is None
                               else np_to_tensor(velocities))
            indices = self.pan.select_obstacle_indices(np_to_tensor(dense), point_tensor,
                        velocity_tensor, self.pan.dune_max_num, self.dt / subdivisions,
                        robot_geometry=getattr(self.pan, 'dynamic_geometry', None) or (self.robot.G, self.robot.h),
                        point_heights=None if point_heights is None else np_to_tensor(point_heights),
                        point_scope=None if point_scope is None else to_device(torch.as_tensor(point_scope))).cpu().numpy()
            sampled_velocities = None if velocities is None else velocities[:, indices]
            distances = self._candidate_distances(dense, points[:, indices], sampled_velocities,
                                                   sample_dt=self.dt / subdivisions,
                                                   point_heights=None if point_heights is None else point_heights[indices],
                                                   point_scope=None if point_scope is None else point_scope[indices])
            k = min(self.pan.nrmp_max_num, distances.shape[1])
            nearest = np.partition(distances, k - 1, axis=1)[:, :k]
            feasible, escaping, initial_minimum, initial_penetration, final_penetration = (
                self._candidate_feasibility(distances))
            minimum = float(np.min(distances))
            if witness_out is not None and not feasible and getattr(self.pan, "dynamic_geometry", None) is not None:
                witness_out.update(self._conflict_witness(distances, points, point_heights, point_scope, np.arange(dense.shape[1]) * self.dt / subdivisions, indices, self.pan.dynamic_geometry, dense, velocities))
                if point_indices is not None:
                    witness_out["point_index"] = int(point_indices[witness_out["point_index"]])
            d_min = float(self.pan.nrmp_layer.d_min.detach().cpu().item())
            violation = np.maximum(d_min - nearest, 0.0)
            obstacle_cost = 0.5 * float(self.pan.nrmp_layer.ro_obs) * np.square(violation).sum()
        q = self.pan.nrmp_layer.q_s.detach().cpu().numpy().reshape(-1)
        if q.size == 1:
            q = np.repeat(q, 3)
        delta = rollout - ref
        delta[2] = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
        tangent = np.vstack((np.cos(ref[2]), np.sin(ref[2])))
        along = np.sum(delta[:2] * tangent, axis=0)
        across = -delta[0] * tangent[1] + delta[1] * tangent[0]
        tracking = np.square(q[0] * along).sum() + np.square(q[1] * across).sum() + np.square(q[2] * delta[2]).sum()
        p = float(self.pan.nrmp_layer.p_u.detach().cpu().item())
        speed = np.square(p * (controls[0] - ref_speed)).sum()
        # Rank candidates using the same control continuity objective as the
        # optimizer, including the transition from actual measured velocity.
        previous = (controls[:, :1] if measured_velocity is None else
                    np.asarray(measured_velocity, dtype=float).reshape(2, 1))
        changes = np.diff(np.hstack((previous, controls)), axis=1)
        continuity = self.robot.smooth_weight * float(np.square(changes).sum())
        # When essentially stationary, avoid initiating a small motion away
        # from the route merely because two bypass solutions have similar
        # costs. This is a soft optimization cost, scaled by the configured
        # obstacle objective; retreat remains possible when it is useful.
        direction_cost = 0.0
        if measured_velocity is not None:
            reference = float(np.asarray(ref_speed).reshape(-1)[0])
            step = float(np.asarray(self.robot.acce_bound).reshape(-1)[0])
            if abs(reference) > 1e-9 and np.isfinite(step) and step > 0:
                stillness = max(0.0, 1.0 - abs(float(previous[0, 0])) / step)
                opposite = max(0.0, -np.sign(reference) * float(controls[0, 0])) / step
                direction_cost = float(self.pan.nrmp_layer.ro_obs) * d_min * d_min * stillness * opposite
        return (float(tracking + speed + obstacle_cost + continuity + direction_cost), minimum, float(obstacle_cost),
                feasible, escaping, initial_minimum, initial_penetration, final_penetration)

    def _avoidance_seed(self, state, original_ref, ref_speed, side, reverse_first=True, retreat_only=False, turn_first=False, deficit=None):
        # Generate an initial hypothesis inside NeuPAN, not a steering command.
        # Its scale follows the configured robot width and optimizer distance.
        extent = float(np.ptp(np.asarray(self.robot.vertices)[1, :]))
        d_max = float(self.pan.nrmp_layer.d_max.detach().cpu().item())
        amplitude = (extent + d_max if deficit is None else
                     min(extent, max(self.ipath.close_threshold, float(deficit))))
        route = original_ref[:2, -1] - np.asarray(state[:2, 0])
        heading = np.array([np.cos(state[2, 0]), np.sin(state[2, 0])])
        alignment = float(np.dot(route, heading))
        reference_sign = (-1.0 if alignment < 0.0 else 1.0)
        if deficit is not None:
            moving = ref_speed[np.abs(ref_speed) > 1e-6]
            if moving.size:
                reference_sign = float(np.sign(moving[0]))
        # Keep reverse bypass seeds offset through the shorter horizon:
        # returning to the center before clearing the obstacle causes stalling.
        phase = np.linspace(0.0, np.pi / 2.0 if reference_sign < 0 else np.pi, self.T + 1)
        ref = original_ref.copy()
        heading_ref = np.vstack((np.cos(original_ref[2]), np.sin(original_ref[2])))
        tangent = heading_ref
        if deficit is not None:
            displacement = np.gradient(original_ref[:2], axis=1) * reference_sign
            length = np.linalg.norm(displacement, axis=0)
            tangent = np.divide(displacement, length, out=heading_ref.copy(), where=length > 1e-9)
        ref[0] -= side * amplitude * np.sin(phase) * tangent[1]
        ref[1] += side * amplitude * np.sin(phase) * tangent[0]
        ref[2, 0] = original_ref[2, 0]
        # Gear changes rewrite path metadata; infer goal direction from path
        # geometry so a temporary reverse does not invert the bypass itself.
        # Reversing with the same yaw sign moves laterally in the opposite
        # direction. Match the seed heading and controls to the chosen side.
        ref[2] += reference_sign * side * amplitude * np.sin(phase)
        direction_limit = (float(self.robot.max_speed[0, 0]) if reference_sign > 0.0 else
                           -float(self.robot.speed_lower_bound[0, 0]))
        linear = min(abs(float(self.ref_speed)), direction_limit)
        angular = float(self.robot.max_speed[1, 0])
        controls = np.zeros((2, self.T), dtype=np.float64)
        controls[0, :] = reference_sign * linear * 0.7
        if reverse_first or retreat_only:
            controls[0, :max(1, self.T // 5)] = -reference_sign * linear * 0.4
        controls[1, :] = reference_sign * side * angular
        candidate_speed = np.full_like(ref_speed, reference_sign * linear)
        if retreat_only:
            controls[0, :] = -reference_sign * linear * 0.4
            controls[1, :] = reference_sign * side * angular * 0.4
            ref = self._rollout_controls(state, controls)
            candidate_speed = np.full_like(ref_speed, -reference_sign * linear * 0.4)
        elif turn_first:
            controls[0, :max(1, self.T // 3)] = 0.0
            ref = self._rollout_controls(state, controls)
            candidate_speed = controls[0].copy()
        return self._rollout_controls(state, controls), controls, ref, candidate_speed

    @staticmethod
    def _route_projection(points, ref_s):
        starts = ref_s[:2, :-1].T
        segments = np.diff(ref_s[:2], axis=1).T
        lengths = np.linalg.norm(segments, axis=1)
        offsets = points.T[:, None, :] - starts
        fractions = np.clip(np.sum(offsets * segments, axis=2) /
                            np.maximum(lengths ** 2, 1.e-12), 0., 1.)
        distances = np.linalg.norm(offsets - fractions[:, :, None] * segments, axis=2)
        nearest = np.argmin(distances, axis=1)
        rows = np.arange(len(nearest))
        arc = np.r_[0., np.cumsum(lengths)]
        return arc[nearest] + fractions[rows, nearest] * lengths[nearest], distances[rows, nearest]

    @staticmethod
    def _translation_prefix(ref_s, ref_us):
        # The following turn or gear is a separate motion. Extending the
        # tracking candidate through it can pull the nose off a clear exit.
        direction = np.sign(ref_us[0])
        if abs(ref_us[0]) <= 1.e-6:
            return None
        changes = np.flatnonzero(direction * ref_us <= 1.e-6)
        end = int(changes[0]) if changes.size else ref_us.size
        if (end < ref_us.size and abs(ref_us[end]) <= 1.e-6 and
                np.linalg.norm(ref_s[:2, end + 1] - ref_s[:2, end]) > 1.e-6):
            # The last translation can reach the anchor on a zero-speed
            # reference knot. Include its position before terminating.
            return ref_s[:, :end + 2], np.r_[ref_us[:end], ref_us[end - 1]]
        return ref_s[:, :end + 1], ref_us[:end]

    def _reference_controls(self, state, ref_s, ref_us, measured_velocity, steps, *, follow_tangent=False,
                            tangent_preview_steps=1):
        """Roll out a signed tracking candidate along a single route segment."""
        knots = ref_s[:2].T
        edges = np.diff(knots, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        arc = np.r_[0., np.cumsum(lengths)]
        if arc[-1] <= 1.e-6:
            return None
        last = int(np.flatnonzero(np.diff(arc) > 1.e-8)[-1])
        end_tangent = (knots[last + 1] - knots[last]) / (arc[last + 1] - arc[last])
        half_width = .5 * float(np.ptp(self.robot.vertices[1]))
        moving_edges = edges[lengths > 1.e-8]
        heading = np.arctan2(moving_edges[:, 1], moving_edges[:, 0])
        straight = np.all(np.cos(heading - heading[0]) >= math.cos(self.ipath.yaw_arrive_threshold))
        direction = np.sign(ref_us[0])
        step = np.asarray(self.robot.acce_bound, dtype=float).reshape(2)
        if np.any(step <= 0.):
            return None
        limits = np.asarray(self.robot.max_speed, dtype=float).reshape(2)
        pose = state[:3].copy()
        previous = np.asarray(measured_velocity, dtype=float).reshape(2).copy()
        controls = np.zeros((2, steps))
        arcs, _ = self._route_projection(pose[:2], ref_s)
        progress = float(arcs[0])
        for k in range(steps):
            remaining = arc[-1] - progress
            index = min(int(np.searchsorted(arc, progress, side="right")) - 1, ref_us.size - 1)
            ramp_travel = max(0., direction * previous[0]) * self.dt / 2.
            desired_speed = min(abs(ref_us[max(index, 0)]),
                                stopping_speed(remaining - ramp_travel, step[0], self.dt))
            linear = float(np.clip(direction * desired_speed, previous[0] - step[0], previous[0] + step[0]))
            lead = max(self.ipath.close_threshold, self.ipath.route_tracking_tolerance,
                       2. * abs(linear) * self.dt)
            if straight:
                # At low speed a very short lead amplifies centimetric
                # cross-track errors into an alternating steering correction.
                lead = max(lead, half_width)
            lookahead = min(arc[-1], progress + lead)
            target = np.array([np.interp(lookahead, arc, knots[:, i]) for i in range(2)])
            # Continue the final tangent as the lookahead reaches the end.
            # A short last segment should not amplify a small lateral error.
            beyond_end = max(0., lead - remaining)
            target += beyond_end * max(1., half_width / lead) * end_tangent
            offset = target - pose[:2, 0]
            distance_sq = float(offset @ offset)
            yaw = float(pose[2, 0])
            lateral = -np.sin(yaw) * offset[0] + np.cos(yaw) * offset[1]
            angular = (2. * linear * lateral / distance_sq if distance_sq > 1.e-8 else 0.)
            if follow_tangent:
                next_arc = min(arc[-1], progress + abs(linear) * self.dt * tangent_preview_steps)
                tangent = np.interp(progress, arc, ref_s[2])
                desired_heading = np.interp(next_arc, arc, ref_s[2])
                on_path = np.array([np.interp(progress, arc, knots[:, i]) for i in range(2)])
                cross = (pose[:2, 0] - on_path) @ np.array([-np.sin(tangent), np.cos(tangent)])
                correction = math.atan2(-direction * cross, max(half_width, lead))
                yaw_error = self.ipath._angle_delta(yaw, desired_heading + correction)
                angular = yaw_error / self.dt
            if straight:
                weight = self.robot.smooth_weight
                angular = (angular + weight * previous[1]) / (1. + weight)
            angular = float(np.clip(np.clip(angular, -limits[1], limits[1]),
                                    previous[1] - step[1], previous[1] + step[1]))
            previous[:] = linear, angular
            controls[:, k] = previous
            pose = self.ipath.motion_predict_model(pose, previous[:, None], self.robot.L, self.dt)
            arcs, _ = self._route_projection(pose[:2], ref_s)
            progress = max(progress, float(arcs[0]))
        return controls

    def _clear_avoidance_if_rejoined(self, state, reference):
        # A candidate can be heading back to the route while the observed pose
        # is still alongside an obstruction. Keep its side until actually back.
        _, error = self._route_projection(state[:2], reference)
        if error[0] <= self.ipath.route_tracking_tolerance:
            self.preferred_avoidance_side = 0
            self.preferred_avoidance_mode = None

    def _track_route_prefix(self, state, nominal, measured_velocity, scene, *, decision="follow_reference",
                            distance_fraction=1., observed=None):
        _, _, reference, speeds = nominal
        prefix = self._translation_prefix(reference, speeds)
        if prefix is None:
            return None
        ref_s, ref_us = prefix
        if distance_fraction < 1.:
            knots = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ref_s[:2], axis=1), axis=0))]
            arc, _ = self._route_projection(state[:2], ref_s)
            target = float(arc[0] + (knots[-1] - arc[0]) * distance_fraction)
            index = int(np.searchsorted(knots, target, side="left"))
            if index < 1:
                return None
            endpoint = np.array([np.interp(target, knots, row) for row in ref_s])
            ref_s, ref_us = np.column_stack((ref_s[:, :index], endpoint)), ref_us[:index]
        controls = self._reference_controls(state, ref_s, ref_us, measured_velocity, self.T)
        if controls is None:
            return None
        step = np.asarray(self.robot.acce_bound).reshape(2)
        effort = float(np.max(np.abs(controls[:, 0]) / step))
        if effort <= .05:
            return None
        rollout = self._rollout_controls(state, controls)
        control_tensor = np_to_tensor(controls)
        path_tensor = np_to_tensor(rollout)
        influence = float(self.pan.nrmp_layer.d_max.detach().cpu().item())
        diagnostic = {}
        checked = self._verified_route_tracking(
            state, {"escaping": False, "result": (path_tensor, control_tensor)}, ref_s, ref_us,
            measured_velocity, *scene, 0., padding=influence, diagnostic=diagnostic)
        if checked is None:
            if diagnostic:
                self.info.setdefault("route_tracking", {})["prefix_rejection"] = diagnostic
            return None
        if observed is not None and not observed(controls):
            return None
        clearance, progress = checked
        self.pan.dune_layer.min_distance = clearance
        self.pan.dune_layer.obstacle_points = None
        self.pan.nrmp_layer.obstacle_points = None
        self.pan.current_nom_values = [None, None, None, None]
        self._clear_avoidance_if_rejoined(state, ref_s)
        self.candidate_search_cursor = 0
        self.motion_intent = [seq[0] if seq else old
                              for seq, old in zip(_control_sequences(controls), self.motion_intent)]
        self.info["route_tracking"] = dict(decision=decision, tracking_prefix=True,
                                           checked_clearance_m=clearance, reference_clearance_m=clearance)
        self.info.update(candidate_infeasible=False, avoidance_side=0, avoidance_candidates=[
            dict(side=0, seed_mode=None, selected=True, feasible=True, escaping=False,
                 verified_route_tracking=True, tracker="route_prefix", min_distance=clearance,
                 progress=progress, first_effort=effort)])
        return path_tensor, control_tensor, np_to_tensor(np.full((1, self.T), clearance))

    def _verified_route_tracking(self, state, candidate, ref_s, ref_us, measured_velocity,
                                 points, velocities, point_heights, point_scope, desired, *,
                                 padding=None, diagnostic=None):
        """Return the verified clearance and path progress for a tracking candidate."""
        if candidate["escaping"] or points is None:
            return None
        trajectory, controls = map(tensor_to_np, candidate["result"][:2])
        if not self._within_approach_limit(controls):
            if diagnostic is not None:
                diagnostic["rejection"] = "approach_braking"
            return None
        moving = ref_us[np.abs(ref_us) > 1.e-6]
        if not moving.size:
            return None
        direction = np.sign(moving[0])
        previous = (controls[:, :1] if measured_velocity is None else
                    np.asarray(measured_velocity).reshape(2, 1))
        brake_step = float(self.robot.acce_bound[0, 0])
        settling = np.minimum(0., direction * previous[0, 0] + brake_step *
                             np.arange(1, controls.shape[1] + 1))
        if np.any(direction * controls[0] < settling - 1.e-5):
            if diagnostic is not None:
                diagnostic["rejection"] = "changes_route_direction"
            return None
        changes = np.abs(np.diff(np.hstack((previous, controls)), axis=1))
        if np.any(changes > np.asarray(self.robot.acce_bound).reshape(2, 1) + 1e-5):
            return None

        arc, error = self._route_projection(trajectory[:2], ref_s)
        progress = float(arc[-1] - arc[0])
        if progress <= 1.e-5:
            return None
        tolerance = self.ipath.route_tracking_tolerance
        if not (np.max(error) <= tolerance or
                (error[0] > tolerance and error[-1] < error[0] and
                 np.max(error) <= error[0] + tolerance)):
            if diagnostic is not None:
                diagnostic["rejection"] = "does_not_rejoin_reference"
            return None

        dense = self._rollout_controls(state, controls, subdivisions=3)
        times = np.arange(dense.shape[1]) * self.dt / 3
        radius = desired if padding is None else padding
        witness = {}
        distances = self._sweep_distances(dense, points, velocities,
                                          point_heights, point_scope, times, padding=radius,
                                          witness_out=witness if diagnostic is not None else None)
        clearance = radius if distances is None else float(np.min(distances))
        if clearance >= max(0., desired) - 1.e-6:
            return clearance, progress
        if diagnostic is not None:
            diagnostic["rejection"] = "swept_overlap" if clearance < -1.e-6 else "loses_reference_clearance"
            if witness:
                diagnostic["conflict_witness"] = witness
        return None

    def _track_clear_route(self, state, nominal, measured_velocity, scene, desired, influence, diagnostic):
        """Solve the pure tracking hypothesis, then check the observed full scene."""
        from diffcp.cone_program import SolverError

        _, _, ref, ref_speed = nominal
        measured = None if measured_velocity is None else np_to_tensor(measured_velocity)
        # A previous bypass can leave a nominal rollout on the wrong side
        # of the route. Use the reference itself for this tracking hypothesis.
        velocity = nominal[1]
        seed = ref.copy()
        seed[:, 0] = state[:3, 0]
        try:
            planned, controls, clearance_model = self.pan(
                np_to_tensor(seed), np_to_tensor(velocity), np_to_tensor(ref),
                np_to_tensor(ref_speed), None, None, measured)
        except SolverError:
            return None
        actual = tensor_to_np(controls)
        if not np.isfinite(actual).all() or not np.isfinite(tensor_to_np(planned)).all():
            return None
        rollout = self._rollout_controls(state, actual)
        result = (np_to_tensor(rollout), controls, clearance_model)
        checked = self._verified_route_tracking(
            state, {"escaping": False, "result": result}, ref, ref_speed,
            measured_velocity, *scene, desired, padding=influence, diagnostic=diagnostic)
        if checked is None:
            return None

        clearance, progress = checked
        step = np.asarray(self.robot.acce_bound).reshape(2)
        effort = float(np.max(np.abs(actual[:, 0]) / np.maximum(step, 1e-9)))
        if effort <= .05:
            return None
        cost = self._candidate_cost(
            state, rollout, actual, ref, ref_speed, None, None, measured_velocity)[0]
        self._clear_avoidance_if_rejoined(state, ref)
        self._blocked_route = None
        self.candidate_search_cursor = 0
        self.motion_intent = [seq[0] if seq else old
                              for seq, old in zip(_control_sequences(actual), self.motion_intent)]
        self.pan.dune_layer.min_distance = clearance
        diagnostic.update(decision="follow_reference", checked_clearance_m=clearance)
        self.info.update(candidate_infeasible=False, avoidance_side=0, avoidance_candidates=[
            dict(side=0, seed_mode=None, selected=True, feasible=True, escaping=False,
                 verified_route_tracking=True, min_distance=clearance, obstacle_cost=0.,
                 cost=cost, progress=progress, first_effort=effort,
                 linearization_error=float(np.max(np.linalg.norm(
                     rollout[:2] - tensor_to_np(planned)[:2], axis=0))))])
        return result

    def _opposing_distance(self, controls, direction, measured_speed):
        """Measure new motion against the route after unavoidable braking."""
        step = float(self.robot.acce_bound[0, 0])
        settling = np.minimum(0., direction * measured_speed + step * np.arange(1, controls.shape[1] + 1))
        new_motion = direction * controls[0] - settling
        first_progress = np.flatnonzero(new_motion > 1.e-5 / self.dt)
        end = int(first_progress[0]) if first_progress.size else len(new_motion)
        return float(-np.minimum(0., new_motion[:end]).sum() * self.dt)

    def _forward_reach(self, state, route_end, direction, route_direction, speed,
                       points, velocities, point_heights, point_scope, *, prediction_time=0.,
                       reference=None, steps=None, measured_velocity=None):
        """Measure verified progress from rest with the current body orientation."""
        if reference is not None:
            ref_s, ref_us = reference
            count = self.T if steps is None else steps
            if count <= 0:
                return 0.
            measured = np.zeros((2, 1)) if measured_velocity is None else measured_velocity
            controls = self._reference_controls(state, ref_s, ref_us, measured, count)
            if controls is None:
                return 0.
            dense = self._rollout_controls(state, controls, subdivisions=3)
            arc, error = self._route_projection(dense[:2], ref_s)
            tolerance = self.ipath.route_tracking_tolerance
            unsafe = error > max(tolerance, error[0])
            times = prediction_time + np.arange(dense.shape[1]) * self.dt / 3
            distances = self._sweep_distances(dense, points, velocities, point_heights, point_scope, times)
            if distances is not None:
                unsafe |= np.min(distances, axis=1) < -1.e-6
            conflicts = np.flatnonzero(unsafe)
            last = max(0, int(conflicts[0]) - 1) if conflicts.size else len(arc) - 1
            return float(arc[last] - arc[0])
        step = float(self.robot.acce_bound[0, 0])
        heading = np.array([np.cos(state[2, 0]), np.sin(state[2, 0])]) * direction
        alignment = float(np.dot(heading, route_direction))
        if alignment <= 0.:
            return 0.
        distance_left = float(np.dot(route_end - state[:2, 0], route_direction)) / alignment
        controls = np.zeros((2, self.T))
        previous = 0.
        for i in range(self.T):
            remaining = max(0., distance_left)
            desired = min(speed, remaining / self.dt, np.sqrt(2. * step / self.dt * remaining))
            previous = float(np.clip(desired, previous - step, previous + step))
            controls[0, i] = direction * previous
            distance_left -= previous * self.dt
        dense = self._rollout_controls(state, controls, subdivisions=3)
        times = prediction_time + np.arange(dense.shape[1]) * self.dt / 3
        distances = self._sweep_distances(dense, points, velocities, point_heights, point_scope, times)
        stop = dense.shape[1] - 1
        if distances is not None:
            conflicts = np.flatnonzero(np.min(distances, axis=1) < -1e-6)
            if conflicts.size:
                stop = max(0, int(conflicts[0]) - 1)
        return float(np.dot(dense[:2, stop] - state[:2, 0], route_direction))

    def _checked_route_retreat(self, candidate, state, direction, route_direction, route_end, speed,
                               measured_velocity, scene, baseline_reach, *, reference=None):
        """Try a short stopped retreat and check that it lets the next drive go further."""
        controls = tensor_to_np(candidate["result"][1])
        previous = (controls[:, 0] if measured_velocity is None else
                    np.asarray(measured_velocity).reshape(2))
        step = np.asarray(self.robot.acce_bound).reshape(2)
        commands = np.zeros_like(controls)
        drive_steps = max(1, self.T // 5)  # The same retreat prefix used by the existing seed.
        for i in range(self.T):
            desired = controls[:, i] if i < drive_steps else np.zeros(2)
            cap = step * (self.T - i - 1)
            previous = np.clip(np.clip(desired, -cap, cap), previous - step, previous + step)
            commands[:, i] = previous
        if np.any(np.abs(commands[:, -1]) > 1e-7):
            return None
        dense = self._rollout_controls(state, commands, subdivisions=3)
        times = np.arange(dense.shape[1]) * self.dt / 3
        distances = self._sweep_distances(dense, *scene, times)
        if distances is None:
            distances = np.full((dense.shape[1], 1),
                                float(self.pan.nrmp_layer.d_max.detach().cpu().item()))
        feasible, escaping, initial, initial_pen, final_pen = self._candidate_feasibility(distances)
        if not feasible:
            return None

        stopped = int(np.flatnonzero(np.all(np.abs(commands) <= 1e-7, axis=0) &
                                    (np.arange(self.T) >= drive_steps - 1))[0]) + 1
        end = dense[:, stopped * 3:stopped * 3 + 1]
        displacement = float(np.dot(end[:2, 0] - state[:2, 0], route_direction))
        if displacement >= -1e-5:
            return None
        reach = self._forward_reach(end, route_end, direction, route_direction, speed,
                                    *scene, prediction_time=stopped * self.dt,
                                    reference=reference, steps=self.T - stopped)
        route_displacement = displacement
        if reference is not None:
            arc, _ = self._route_projection(np.hstack((state[:2], end[:2])), reference[0])
            route_displacement = float(arc[1] - arc[0])
        gain = route_displacement + reach - baseline_reach
        candidate["retreat_forward_gain_m"] = gain
        # Different starting poses shift the sweep sample grid. A gain
        # within one sample's travel cannot establish a better approach.
        if gain <= speed * self.dt / 3:
            return None
        d_max = float(self.pan.nrmp_layer.d_max.detach().cpu().item())
        knots = np.minimum(d_max, np.min(distances[3::3], axis=1)).reshape(1, -1)
        candidate.update(result=(np_to_tensor(dense[:, ::3]), np_to_tensor(commands), np_to_tensor(knots)),
                         minimum=float(np.min(distances)), escaping=escaping, initial_minimum=initial,
                         initial_penetration=initial_pen, final_penetration=final_pen,
                         progress=displacement)
        return candidate

    def _blocked_route_motion(self, state, reference, measured, scene, conflict, desired, blocked):
        """Keep verified progress and braking ahead of general candidate search."""
        ref, speeds = reference
        direction = ref[:2, -1] - ref[:2, 0]
        length = float(np.linalg.norm(direction))
        if length <= 1.e-6:
            return None
        direction /= length
        sign = int(np.sign(speeds[0]))
        previous = blocked.get("conflict")
        opened = previous is not None and float((conflict - previous) @ direction) >= self.ipath.close_threshold
        forward = np.array([math.cos(state[2, 0]), math.sin(state[2, 0])])
        _, cross = self._route_projection(state[:2], ref)
        initial_reverse = (previous is None and sign < 0 and cross[0] <= self.ipath.route_tracking_tolerance
                           and sign * (forward @ direction) > math.cos(self.ipath.terminal_heading_tolerance))
        continuing = blocked.get("resuming") == sign
        if not (opened or continuing or initial_reverse):
            return None
        if opened:
            self.last_valid_avoidance_seed = None
            self.preferred_avoidance_side = 0
            self.preferred_avoidance_mode = None
        # Check a connection while the robot still has room to steer. A
        # brake-only prefix remains available if the bypass cannot be proved.
        if sign < 0:
            connection = self._reverse_corner_connection(state, reference, measured, scene, conflict)
            if connection is not None:
                self._blocked_route = dict(blocked, conflict=conflict, resuming=sign, state=state.copy(),
                                           reverse_corner=conflict.copy())
                return self._record_checked_controls(*connection, "reverse_corner_connection")
        result = self._resume_opened_route(state, reference, measured, scene, desired)
        if result is not None:
            self._blocked_route = dict(blocked, conflict=conflict, resuming=sign, state=state.copy(),
                                       count=blocked.get("count", 0), observation=blocked.get("observation"))
            return result
        if continuing and not opened and sign * measured[0, 0] > 1.e-6:
            result = self._swept_braking_candidate(
                state, np.zeros(self.T), measured, scene, decision="brake_on_opened_route")
            if result is not None:
                self._blocked_route = dict(
                    blocked, conflict=conflict,
                    committed_stop=not np.any(np.abs(tensor_to_np(result[1])[:, 0]) > 1.e-6))
                return result
        return None

    def _continue_reverse_corner(self, state, nominal, measured, scene):
        """Release an active shoulder bypass when straight tracking has usable reserve."""
        reference = self._translation_prefix(nominal[2], nominal[3])
        if reference is None or reference[1][0] >= 0.:
            self._blocked_route.pop("reverse_corner")
            return None
        ref, speeds = reference
        control = self._reference_controls(state, ref, speeds, measured, self.T)
        desired = float(self.pan.nrmp_layer.d_min.detach().cpu().item())
        if control is not None:
            dense = self._rollout_controls(state, control, subdivisions=3)
            distances = self._sweep_distances(
                dense, *scene, np.arange(dense.shape[1]) * self.dt / 3., padding=desired)
            if distances is None or np.min(distances) >= desired:
                self._blocked_route = None
                return None
        connection = self._reverse_corner_connection(
            state, reference, measured, scene, self._blocked_route["reverse_corner"])
        if connection is None:
            self._blocked_route.pop("reverse_corner")
            return None
        return self._record_checked_controls(*connection, "reverse_corner_connection")

    def _reverse_corner_connection(self, state, reference, measured, scene, conflict):
        """Check a small in-gear lateral connection before consuming the braking tail."""
        ref, speeds = reference
        if scene[1] is not None:
            return None
        start, stop = ref[:2, 0], ref[:2, -1]
        span = float(np.linalg.norm(stop - start))
        if span <= self.ipath.close_threshold:
            return None
        direction = (stop - start) / span
        normal = np.array([-direction[1], direction[0]])
        lateral = float(normal @ (conflict - start))
        dimensions = np.ptp(self.robot.vertices, axis=1)
        half_length, half_width = dimensions * .5
        # The general solver handles an obstacle covering the center of the
        # lane. This is a local connection around a shoulder intruding on it.
        if abs(lateral) < half_width * .5:
            return None
        gear = -1.
        stop_yaw = float(ref[2, -1])
        base_yaw = math.atan2(-direction[1], -direction[0])
        if abs(self.ipath._angle_delta(stop_yaw, base_yaw)) > self.ipath.terminal_bearing_tolerance:
            return None
        remaining = float(direction @ (stop - state[:2, 0]))
        obstacle = float(direction @ (conflict - state[:2, 0]))
        if remaining <= self.ipath.close_threshold or obstacle + half_length <= 0.:
            return None
        present = float(normal @ (state[:2, 0] - start))
        away = -float(np.sign(lateral))
        standoff = max(0., half_width - abs(lateral))
        resolution = self.ipath.close_threshold
        # The endpoint stays inside the existing goal allowance. A longer
        # reference can absorb the same offset and rejoin beyond the corner.
        reserve = float(self.pan.nrmp_layer.d_min.detach().cpu().item())
        reach = np.linalg.norm(self.robot.vertices, axis=0).max()
        geometry = getattr(self.pan, "dynamic_geometry", None)
        if geometry is not None:
            reach = max(np.linalg.norm(poly, axis=1).max() for poly in geometry.components)
        best = None
        for amount in (standoff + resolution, standoff + 1.5 * resolution,
                       min(self.ipath.goal_xy_tolerance, standoff + reserve)):
            offset = max(away * present, amount) * away
            # Follow the current tangent and then carry the offset through
            # the obstacle. The standard reference rollout handles speed.
            lead = min(remaining, max(half_length, obstacle - half_length * .5))
            anchor = state[:2, 0] + direction * lead + normal * (offset - present)
            curve = self._rejoin_curve(state, anchor, np.r_[anchor, base_yaw][:, None], gear)
            if curve is None:
                continue
            branch, limits = curve
            tail = stop + normal * offset
            if np.linalg.norm(tail - anchor) > 1.e-6:
                count = max(1, math.ceil(np.linalg.norm(tail - anchor) / resolution))
                tail_xy = np.linspace(anchor, tail, count + 1)[1:].T
                branch = np.column_stack((branch, np.vstack((tail_xy, np.full(count, base_yaw)))))
                limits = np.r_[limits, np.full(count, speeds[0])]
            controls = self._reference_controls(state, branch, limits, measured, 2 * self.T,
                                                follow_tangent=True)
            if (controls is None or controls[0, 0] >= -1.e-6 or
                    np.any(controls[0] > 1.e-6)):
                continue
            dense, distances, margin, _ = self._goal_recovery_sweep(state, controls, scene, reach)
            advance = direction @ (dense[:2, -1] - state[:2, 0])
            if (margin < 0. or advance < min(remaining, obstacle + half_length) - resolution or
                    np.linalg.norm(dense[:2, -1] - tail) > resolution):
                continue
            score = (min(margin, reserve) - abs(offset) * .35, margin, -abs(offset))
            if best is None or score > best[0]:
                best = score, dense, controls, distances
        return None if best is None else best[1:]

    def _resume_opened_route(self, state, reference, measured, scene, clearance):
        """Follow the newly available route arc and brake before the remaining obstacle."""
        ref_s, ref_us = reference
        controls = self._reference_controls(state, ref_s, ref_us, measured, self.T)
        if controls is None:
            return None
        dense = self._rollout_controls(state, controls, subdivisions=3)
        samples = np.arange(dense.shape[1]) * self.dt / 3.
        distances = self._sweep_distances(dense, *scene, samples, padding=clearance)
        if distances is None:
            return None
        unsafe = np.flatnonzero(np.min(distances, axis=1) < clearance - 1.e-6)
        if unsafe.size:
            if unsafe[0] == 0:
                return None
            arc, _ = self._route_projection(dense[:2, [0, unsafe[0] - 1]], ref_s)
            minimum_progress = self.ipath.close_threshold * .25 if abs(measured[0, 0]) <= 1.e-6 else 1.e-5
            if arc[1] - arc[0] <= minimum_progress:
                return None
            knots = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ref_s[:2], axis=1), axis=0))]
            end = int(np.searchsorted(knots, arc[1], side="left"))
            endpoint = np.array([np.interp(arc[1], knots, row) for row in ref_s])
            ref_s, ref_us = np.column_stack((ref_s[:, :end], endpoint)), ref_us[:end]
            controls = self._reference_controls(state, ref_s, ref_us, measured, self.T)
            if controls is None:
                return None
            dense = self._rollout_controls(state, controls, subdivisions=3)
        if (np.sign(ref_us[0]) * controls[0, 0] <= 1.e-6 or
                self._verified_route_tracking(
                    state, {"result": (np_to_tensor(dense[:, ::3]), np_to_tensor(controls)),
                            "escaping": False}, ref_s, ref_us, measured, *scene, clearance) is None):
            return None
        distances = self._sweep_distances(dense, *scene, samples)
        return self._record_checked_controls(dense, controls, distances, "resume_opened_route")

    def _solve_candidates(self, state, nominal, points, velocities, measured_velocity, point_heights=None,
                          point_scope=None, full_points=None, full_heights=None, full_scope=None,
                          heading_delta=None, ordinary_translation=True, full_velocities=None,
                          point_indices=None, search_deadline=None, retry_search=False,
                          observed_state=None, observation_id=None, completion_goal=None,
                          completion_tolerances=None):
        from diffcp.cone_program import SolverError
        nom_s, nom_u, ref_s, ref_us = nominal
        measured = None if measured_velocity is None else np_to_tensor(measured_velocity)
        obstacle = None if points is None or points.shape[1] == 0 else np_to_tensor(points)
        velocity = None if velocities is None else np_to_tensor(velocities)
        d_max = float(self.pan.nrmp_layer.d_max.detach().cpu().item())
        desired = float(self.pan.nrmp_layer.d_min.detach().cpu().item())
        moving_ref = ref_us[np.abs(ref_us) > 1e-6]
        route_mode = ordinary_translation and heading_delta is None and moving_ref.size > 0
        route_sign = int(np.sign(moving_ref[0])) if route_mode else 0
        articulated = getattr(self.pan, "dynamic_geometry", None) is not None
        route_prefix = self._translation_prefix(ref_s, ref_us) if route_mode and articulated else None
        reference_clearance = None
        tracking_floor = desired
        reference_witness = {}
        settled_fallback = None
        route_diagnostic = self.info.setdefault("route_tracking", {})
        route_diagnostic.setdefault("decision", "candidate_search")
        if route_mode and full_points is not None:
            checked = self._sweep_distances(
                ref_s, full_points, full_velocities, full_heights, full_scope,
                np.arange(ref_s.shape[1]) * self.dt, padding=d_max,
                witness_out=reference_witness if articulated else None)
            reference_clearance = float(np.min(checked)) if checked is not None and checked.size else float("inf")
            route_diagnostic["reference_clearance_m"] = (
                reference_clearance if np.isfinite(reference_clearance) else None)
            _, initial_error = self._route_projection(state[:2], ref_s)
            active_off_route = (self.preferred_avoidance_side in (-1, 1) and
                                self.preferred_avoidance_mode in ("forward", "reverse", "turn", "retreat") and
                                initial_error[0] > self.ipath.route_tracking_tolerance)
            if reference_clearance >= -1.e-6 and articulated and not active_off_route:
                # Keep the checked route's available clearance in a narrow
                # corridor. d_min still guides obstacle-aware alternatives.
                tracking_floor = min(desired, max(0., reference_clearance))
                tracking = self._track_clear_route(
                    state, nominal, measured_velocity,
                    (full_points, full_velocities, full_heights, full_scope),
                    tracking_floor, d_max, route_diagnostic)
                if tracking is not None:
                    return tracking
            elif reference_clearance < -1.e-6:
                route_diagnostic["rejection"] = "reference_swept_overlap"
                if reference_witness:
                    route_diagnostic["conflict_witness"] = reference_witness
                    blocked = self._blocked_route or {}
                    previous_conflict = blocked.get("conflict")
                    conflict = np.asarray(reference_witness["point_xy"])
                    scene = (full_points, full_velocities, full_heights, full_scope)
                    if route_prefix is not None and measured_velocity is not None:
                        resumed = self._blocked_route_motion(
                            state, route_prefix, measured_velocity, scene, conflict, desired, blocked)
                        if resumed is not None:
                            return resumed
                        if (blocked.get("committed_stop") and observation_id is not None and
                                np.linalg.norm(conflict - previous_conflict) <= self.ipath.close_threshold and
                                not np.any(np.abs(measured_velocity) > 1.e-5)):
                            settled_fallback = self._swept_braking_candidate(
                                state, np.zeros(self.T), measured_velocity, scene)
                            if settled_fallback is not None:
                                # An exact checked stop is already available.
                                # Leave time for packing and publishing it.
                                cutoff = time.monotonic() + self.dt * .65
                                search_deadline = cutoff if search_deadline is None else min(search_deadline, cutoff)

        ref_dist = (self._candidate_distances(ref_s, points, velocities,
                    point_heights=point_heights, point_scope=point_scope)
                    if obstacle is not None else np.empty((0, 0)))
        if reference_clearance is None:
            reference_clearance = float(np.min(ref_dist)) if ref_dist.size else float("inf")
        route_blocked = reference_clearance < -1e-6
        explore = reference_clearance < d_max
        observed_v = 0.0 if measured_velocity is None else float(np.asarray(measured_velocity).reshape(-1)[0])
        previous_side = self.preferred_avoidance_side
        reverse_first = not (previous_side in (-1, 1) and observed_v >= 0.0)
        queue = [(0, None, nom_s, nom_u, ref_s, ref_us)]
        seen = set()
        if heading_delta is not None:
            heading_seed = self._heading_seed(state, heading_delta, measured_velocity, ref_us)
            queue.append((int(np.sign(heading_delta)), "heading", *heading_seed))

        def enqueue(side, mode):
            key = (side, mode)
            if key not in seen:
                seen.add(key)
                seed_s, seed_u, seed_ref, seed_speed = self._avoidance_seed(
                    state, ref_s, ref_us, side, reverse_first=(mode == "reverse"),
                    retreat_only=(mode == "retreat"), turn_first=(mode == "turn"),
                    deficit=(max(0.0, desired - reference_clearance)
                             if route_mode and not route_blocked else None))
                if route_mode and not route_blocked:
                    # Seed the linearization on the alternate geometry while
                    # every solve still optimizes toward the original route.
                    seed_s = seed_ref.copy()
                    seed_s[:, 0] = state[:3, 0]
                queue.append((side, mode, seed_s, seed_u, seed_ref, seed_speed))

        initial_mode = "reverse" if reverse_first else "forward"
        if previous_side in (-1, 1) and self.preferred_avoidance_mode in ("forward", "reverse", "turn", "retreat"):
            initial_mode = self.preferred_avoidance_mode
        initial_seeds = []
        if explore:
            # Prepare both longitudinal directions; solve them only as needed.
            # The execution gear is not evidence that a direction is blocked.
            if articulated:
                # Explore one side per cycle for the larger articulated
                # geometry. Choose the side away from the most relevant
                # observed return; the rotating fallback explores the other
                # side if progress is not achieved.
                if previous_side in (-1,1):
                    side = previous_side
                elif ref_dist.size:
                    row,col = np.unravel_index(np.argmin(ref_dist),ref_dist.shape)
                    dx=points[0,col]-ref_s[0,row]
                    dy=points[1,col]-ref_s[1,row]
                    lateral=-np.sin(ref_s[2,row])*dx+np.cos(ref_s[2,row])*dy
                    side = (-1 if lateral > 0. else 1) if abs(lateral)>1.e-9 else (
                        1 if self.candidate_search_cursor % 2 == 0 else -1)
                else:
                    side = 1 if self.candidate_search_cursor % 2 == 0 else -1
                sides=(side,)
            else:
                sides = ((previous_side,) if previous_side in (-1, 1) else (1, -1))
            for side in sides:
                if route_mode:
                    initial_seeds.extend(seed for seed in ((side, "forward"), (-side, "forward"))
                                         if seed not in initial_seeds)
                elif articulated:
                    initial_seeds.extend(((side, "forward"), (side, "reverse")))
                else:
                    enqueue(side, "forward")
                    enqueue(side, "reverse")
        cached_seed = (self.last_valid_avoidance_seed
                       if articulated and route_mode and full_points is not None else None)
        _, route_error = self._route_projection(state[:2], ref_s)
        active_detour = (previous_side in (-1, 1) and route_error[0] > self.ipath.route_tracking_tolerance
                         and self.preferred_avoidance_mode in ("forward", "reverse", "turn", "retreat"))
        cached_route = cached_seed if route_blocked or active_detour else None
        if cached_route is not None:
            enqueue(*cached_route)
            queue.insert(0, queue.pop())
            initial_seeds = [seed for seed in initial_seeds if seed not in seen]
        # Re-solve the last selected avoidance hypothesis first on a new scan.
        # It is still checked against the current full geometry below.
        if articulated and explore and heading_delta is None and previous_side in (-1, 1) and self.preferred_avoidance_mode in ("forward", "reverse", "turn", "retreat"):
            if (not route_mode or self.preferred_avoidance_mode == "forward") and cached_route is None:
                enqueue(previous_side, self.preferred_avoidance_mode)
                queue.insert(1 if route_mode else 0, queue.pop())
                initial_seeds = [seed for seed in initial_seeds if seed not in seen]
        elif articulated and heading_delta is not None:
            # A useful heading hypothesis can avoid a separate nominal solve.
            queue.insert(0, queue.pop(1))
            cached = self.last_valid_avoidance_seed
            if explore and cached is not None:
                enqueue(*cached)
                # Re-evaluate the chosen escape before replacing it with a
                # different initial direction. Each new scan must still
                # prove that the escape reduces overlap or advances the turn.
                keep_escape = (self.preferred_avoidance_side, self.preferred_avoidance_mode) == cached
                queue.insert(0 if keep_escape else 1, queue.pop())
                initial_seeds = [seed for seed in initial_seeds if seed not in seen]
        # Try the other seed direction or bypass side when the first choice
        # is not feasible. These are optimization initializations only.
        first_side = previous_side if previous_side in (-1, 1) else 1
        alternate_mode = "forward" if initial_mode == "reverse" else "reverse"
        fallbacks = [(first_side, alternate_mode), (first_side, "turn"),
                     (first_side, "retreat"), (-first_side, initial_mode),
                     (-first_side, "turn"), (-first_side, alternate_mode),
                     (-first_side, "retreat")]
        candidates, last_error = [], None
        route_delta = ref_s[:2, -1] - ref_s[:2, 0]
        route_length = float(np.linalg.norm(route_delta))
        route_direction = (route_delta / route_length if route_length > 1e-9
                           else np.array([np.cos(state[2, 0]), np.sin(state[2, 0])]))
        footprint_width = float(np.ptp(np.asarray(self.robot.vertices)[1, :]))
        useful_progress = min(footprint_width, route_length * 0.25)
        scene = ((full_points, full_velocities, full_heights, full_scope) if full_points is not None
                 else (points, velocities, point_heights, point_scope))
        route_end = ref_s[:2, -1]
        speed = float(np.max(np.abs(moving_ref))) if route_mode else 0.
        baseline = None
        if route_mode and route_blocked:
            baseline = self._forward_reach(
                state, route_end, route_sign, route_direction, speed, *scene,
                reference=route_prefix, measured_velocity=measured_velocity)
            # A composite seed can already contain the return to forward travel.
            # Try it after the plain bypass hypotheses when those fail to pass.
            retreat_sides = sides if articulated else (first_side, -first_side)
            composite_seeds = [(side, "reverse") for side in retreat_sides]
            if articulated and baseline <= 0.:
                # A startup overlap prevents a straight departure. A seed
                # that starts by making room also tests the return to travel.
                initial_seeds = composite_seeds + initial_seeds
            else:
                initial_seeds.extend(composite_seeds)
        index = 0
        fallback_added = False
        compare_warm_start = (route_mode and explore and abs(observed_v) <= .02
                              and route_sign * nom_u[0, 0] < -.02)
        if compare_warm_start:
            enqueue(first_side, "forward")
            enqueue(first_side, "reverse")
        if cached_route is not None:
            # Rotate one untried bypass hypothesis per frame. The next scan
            # revisits the search with fresh geometry if this one cannot pass.
            alternatives = list(dict.fromkeys(initial_seeds + fallbacks))
            alternatives = [seed for seed in alternatives if seed not in seen]
            if alternatives:
                initial_seeds = [alternatives[self.candidate_search_cursor % len(alternatives)]]
            else:
                initial_seeds = []
            fallback_added = True
        try_opposite_heading = (obstacle is not None and heading_delta is not None
                                and abs(heading_delta) >= np.pi - 0.1)
        heading_goal = None if heading_delta is None else float(state[2, 0]) + heading_delta
        retry_search |= settled_fallback is not None and self.candidate_search_cursor > 0
        if retry_search and search_deadline is not None and explore and cached_route is None:
            # A previous scan used its budget before finding an advance.
            # Test a different hypothesis first on this new observation.
            alternatives = list(dict.fromkeys(initial_seeds + fallbacks))
            if alternatives:
                seed = alternatives[self.candidate_search_cursor % len(alternatives)]
                enqueue(*seed)
                position = next(i for i, entry in enumerate(queue) if entry[:2] == seed)
                queue.insert(0, queue.pop(position))
                initial_seeds = [entry for entry in initial_seeds if entry != seed]
        budget_cut = False
        previous_trial_sec = 0.
        while index < len(queue):
            trial_started = time.monotonic()
            if (candidates and search_deadline is not None and
                    trial_started + previous_trial_sec >= search_deadline):
                budget_cut = True
                break
            side, mode, seed_s, seed_u, seed_ref, seed_speed = queue[index]
            index += 1
            result_candidate = None
            follow_original = route_mode and (mode is None or not route_blocked)
            try:
                result = self.pan(np_to_tensor(seed_s), np_to_tensor(seed_u),
                                  np_to_tensor(ref_s if follow_original else seed_ref),
                                  np_to_tensor(ref_us if follow_original else seed_speed),
                                  obstacle, velocity, measured,
                                  None if point_heights is None else np_to_tensor(point_heights),
                                  None if point_scope is None else to_device(torch.as_tensor(point_scope)),
                                  saturate_clearance=route_mode and not route_blocked,
                                  **({"refinement_deadline": search_deadline} if settled_fallback is not None else {}))
                planned, controls, _ = result
                control_np = tensor_to_np(controls)
                planned_np = tensor_to_np(planned)
                if np.isfinite(control_np).all() and np.isfinite(planned_np).all():
                    rollout = self._rollout_controls(state, control_np)
                    witness = {}
                    (cost, minimum, obstacle_cost, feasible, escaping, initial_minimum,
                     initial_penetration, final_penetration) = self._candidate_cost(
                        state, rollout, control_np, ref_s, ref_us, points, velocities, measured_velocity, point_heights, point_scope, point_indices, witness)
                    geometry = getattr(self.pan, "dynamic_geometry", None)
                    full_sweep_checked = False
                    if geometry is not None and feasible and full_points is not None:
                        dense = self._rollout_controls(state, control_np, subdivisions=3)
                        exact = self._sweep_distances(
                            dense, full_points, full_velocities, full_heights, full_scope,
                            np.arange(dense.shape[1]) * self.dt / 3, witness_out=witness)
                        full_sweep_checked = True
                        if exact is not None:
                            (feasible, escaping, initial_minimum, initial_penetration,
                             final_penetration) = self._candidate_feasibility(exact)
                            minimum = min(minimum, float(np.min(exact)))
                    swept_feasible = feasible
                    if not self._within_approach_limit(control_np):
                        feasible = False
                    if np.isfinite(cost) and not np.isnan(minimum):
                        linearization_error = float(np.max(np.linalg.norm(
                            rollout[:2] - planned_np[:2], axis=0)))
                        # Expose the dynamically rolled trajectory that was
                        # evaluated, not the linearized intermediate states.
                        evaluated_result = (np_to_tensor(rollout), controls, result[2])
                        progress = float(np.dot(rollout[:2, -1] - rollout[:2, 0], route_direction))
                        step_bound = np.asarray(self.robot.acce_bound).reshape(2)
                        first_effort = float(np.max(np.abs(control_np[:, 0]) /
                                                    np.maximum(step_bound, 1e-9)))
                        result_candidate = dict(side=side, mode=mode, result=evaluated_result,
                            cost=cost, minimum=minimum, obstacle_cost=obstacle_cost, conflict_witness=witness or None,
                            feasible=feasible, swept_feasible=swept_feasible, full_sweep_checked=full_sweep_checked, escaping=escaping, initial_minimum=initial_minimum,
                            initial_penetration=initial_penetration, final_penetration=final_penetration,
                            progress=progress, first_effort=first_effort,
                            linearization_error=linearization_error,
                            dune_min=self.pan.dune_layer.min_distance,
                            dune_points=self.pan.dune_layer.obstacle_points,
                            nrmp_points=self.pan.nrmp_layer.obstacle_points,
                            nom_values=self.pan.current_nom_values)
                        if route_mode:
                            opposing_m = self._opposing_distance(control_np, route_sign, observed_v)
                            result_candidate.update(opposing_distance_m=opposing_m,
                                                    opposes_route=opposing_m > 1.e-5)
                        if heading_goal is not None:
                            error = np.arctan2(np.sin(heading_goal - rollout[2]),
                                               np.cos(heading_goal - rollout[2]))
                            result_candidate["heading_progress"] = float(abs(error[0]) - abs(error[-1]))
                        candidates.append(result_candidate)
            except SolverError as error:
                last_error = error
            previous_trial_sec = time.monotonic() - trial_started
            if mode == "heading" and try_opposite_heading:
                # Near a half turn, both directions approach the same yaw.
                # Try the other only if the first cannot make progress.
                try_opposite_heading = False
                # Optimizing around a blocked sweep can make the first
                # candidate feasible by moving sideways or retreating. A
                # different turn direction may still fit at this position.
                translation = (0.0 if result_candidate is None else float(np.max(
                    np.linalg.norm(rollout[:2] - seed_s[:2], axis=0))))
                if (result_candidate is None or not result_candidate["feasible"] or
                        result_candidate["heading_progress"] <= self.ipath.yaw_arrive_threshold or
                        translation > self.ipath.arrive_threshold):
                    alternate_delta = heading_delta - np.copysign(2 * np.pi, heading_delta)
                    alternate_seed = self._heading_seed(state, alternate_delta, measured_velocity, ref_us)
                    queue.insert(index, (-side, "heading", *alternate_seed))
            # A useful, clear turn and the nominal solve are enough for this
            # cycle. Save the articulated-geometry budget for the next scan
            # instead of solving translation bypasses after a successful turn.
            if (mode == "heading" and articulated and
                    result_candidate is not None and result_candidate["feasible"] and
                    not result_candidate["escaping"] and
                    result_candidate["heading_progress"] > self.ipath.yaw_arrive_threshold and
                    result_candidate["first_effort"] > 0.05 and
                    (index == len(queue) or queue[index][1] != "heading")):
                queue = queue[:index]
                explore = False
            if (route_mode and mode is None and not route_blocked and cached_seed is not None
                    and cached_seed not in seen and reference_clearance < desired
                    and result_candidate is not None and not result_candidate["feasible"]):
                # The geometric reference can fit while a dynamically reachable
                # trajectory toward it overlaps. Re-test the last bypass now
                # that the current rollout, rather than past preference, failed.
                route_blocked = True
                explore = True
                baseline = self._forward_reach(
                    state, route_end, route_sign, route_direction, speed, *scene,
                    reference=route_prefix, measured_velocity=measured_velocity)
                cached_route = cached_seed
                enqueue(*cached_route)
                queue.insert(index, queue.pop())
            # If the nominal solution already meets the configured desired
            # clearance and advances, extra seed solves cannot improve basic
            # feasibility. Avoid spending the freshness budget on redundant
            # candidates; a later scan can request alternatives again.
            if index == 1 and mode is None and candidates:
                nominal_candidate = candidates[-1]
                priority = (nominal_candidate["feasible"] and
                            nominal_candidate["minimum"] >= tracking_floor - 1.e-6 and
                            nominal_candidate["progress"] >= useful_progress and
                            nominal_candidate["first_effort"] > 0.05)
                if priority and route_mode:
                    verified = self._verified_route_tracking(
                        state, nominal_candidate, ref_s, ref_us, measured_velocity,
                        full_points, full_velocities, full_heights, full_scope, tracking_floor,
                        diagnostic=route_diagnostic)
                    priority = verified is not None
                    if priority:
                        route_diagnostic.pop("rejection", None)
                        route_diagnostic.pop("conflict_witness", None)
                        route_diagnostic.update(decision="rejoin_reference", checked_clearance_m=verified[0])
                if priority and not compare_warm_start:
                    queue = queue[:2] if heading_delta is not None else queue[:1]
                    explore = False
            # A reference may appear clear while its dynamically feasible
            # rollout approaches an obstacle. Also try alternate seeds after
            # a failed nominal solve instead of immediately aborting.
            if obstacle is not None and not explore and index == len(queue):
                explore = (not candidates or candidates[-1]["minimum"] < 0.0)
            # A trajectory that merely waits in front of the obstacle is not
            # a useful bypass. Try alternative seeds if every feasible candidate
            # makes little progress along the original route horizon.
            search_progress = max(useful_progress, baseline) if baseline is not None else useful_progress
            viable_progress = any(c["feasible"] and c["progress"] >= search_progress
                                  and c["first_effort"] > 0.05 and not c.get("opposes_route", False)
                                  for c in candidates)
            if (result_candidate is not None and result_candidate["full_sweep_checked"]
                    and result_candidate["feasible"] and baseline is not None
                    and result_candidate["progress"] > baseline + 1e-5
                    and result_candidate["first_effort"] > 0.05
                    and (not result_candidate.get("opposes_route", False) or cached_route == (side, mode))):
                explore = False
                break
            if (articulated and not route_mode and heading_delta is None and index == 1 and mode is not None
                    and result_candidate is not None and result_candidate["feasible"]
                    and result_candidate["progress"] >= useful_progress
                    and result_candidate["first_effort"] > 0.05):
                queue = queue[:index]
            if (articulated and heading_delta is not None and mode not in (None, "heading")
                    and result_candidate is not None and result_candidate["feasible"]
                    and result_candidate["first_effort"] > 0.05
                    and (result_candidate["heading_progress"] > self.ipath.yaw_arrive_threshold
                         or result_candidate["progress"] >= useful_progress > 0.0)):
                queue = queue[:index]
            passed_obstruction = route_blocked and baseline is not None and any(
                c["feasible"] and c["progress"] > baseline + 1e-5 and
                c["first_effort"] > 0.05 and c.get("opposes_route", False)
                for c in candidates)
            if (explore and index == len(queue) and not viable_progress and initial_seeds
                    and (not passed_obstruction or not articulated)):
                seed_side, seed_mode = initial_seeds.pop(0)
                enqueue(seed_side, seed_mode)
            elif (explore and index == len(queue) and not viable_progress and
                  not passed_obstruction and not fallback_added):
                # Keep planning within the command freshness window. Search
                # one additional hypothesis per cycle and rotate alternatives
                # across cycles rather than blocking on every possible seed.
                for offset in range(len(fallbacks)):
                    fallback_side, fallback_mode = fallbacks[(self.candidate_search_cursor + offset) % len(fallbacks)]
                    if (fallback_side, fallback_mode) not in seen:
                        enqueue(fallback_side, fallback_mode)
                        fallback_added = True
                        break
        if not candidates:
            if settled_fallback is not None:
                return self._checked_settled_stop(settled_fallback)
            if last_error is not None:
                raise last_error
            raise RuntimeError("NeuPAN candidate optimization produced no finite result")
        nonoverlap = [candidate for candidate in candidates if candidate["feasible"]]
        geometric_feasible = any(c.get("swept_feasible", c["feasible"]) for c in candidates)
        retreat_unproven = False
        if route_mode:
            if articulated and scene[0] is not None:
                departures = sorted((c for c in nonoverlap if c.get("opposes_route")),
                                    key=lambda c: c["cost"])
                for retreat in departures[:1]:
                    forward = self._same_direction_departure(
                        state, retreat, route_sign, route_direction, measured_velocity, scene)
                    if forward is not None:
                        nonoverlap.append(forward)
                        candidates.append(forward)
            along_route = [c for c in nonoverlap if not c.get("opposes_route", False)]
            advancing = [c for c in along_route
                         if c["progress"] > 1e-5 and c["first_effort"] > 0.05]
            has_retreat = any(c.get("opposes_route", False) for c in nonoverlap)
            passes_obstruction = (baseline is None or
                                  any(c["progress"] > baseline + 1e-5 for c in advancing))
            if advancing and (passes_obstruction or not has_retreat):
                nonoverlap = advancing
            elif has_retreat:
                if baseline is None:
                    baseline = self._forward_reach(
                        state, route_end, route_sign, route_direction, speed, *scene,
                        reference=route_prefix, measured_velocity=measured_velocity)
                opposing = sorted((c for c in nonoverlap if c.get("opposes_route", False)),
                                  key=lambda c: c["cost"])
                # A collision-free composite can already prove the return to
                # travel. Compare it with solved alternatives over the same
                # horizon, before testing a standalone retreat from rest.
                direct_progress = max((c["progress"] for c in advancing), default=0.)
                composite = []
                for candidate in opposing:
                    gain = candidate["progress"] - direct_progress
                    if route_blocked and gain > max(self.ipath.close_threshold * .25, speed * self.dt / 3.):
                        candidate["retreat_forward_gain_m"] = gain
                        composite.append(candidate)
                verified = []
                if not composite:
                    # Rotate which short retreat is validated first on later
                    # cycles instead of repeating the same unsuccessful proof.
                    if opposing:
                        offset = self.candidate_search_cursor % len(opposing)
                        opposing = opposing[offset:] + opposing[:offset]
                    for candidate in opposing:
                        retreat = self._checked_route_retreat(
                            candidate, state, route_sign, route_direction, route_end, speed,
                            measured_velocity, scene, baseline, reference=route_prefix)
                        if retreat is not None:
                            verified.append(retreat)
                            break
                    retreat_unproven = bool(opposing) and not verified
                nonoverlap = composite or verified or along_route
        best_progress = max((candidate["progress"] for candidate in nonoverlap), default=0.0)
        if (settled_fallback is not None and best_progress < self.ipath.close_threshold * .25
                and not any(c.get("retreat_forward_gain_m", 0.) > self.ipath.close_threshold * .25
                            for c in nonoverlap)):
            turn = (self._verified_turn_to_progress(nonoverlap, baseline, route_end, route_sign,
                                                    route_direction, speed, scene, route_prefix)
                    if baseline is not None else None)
            if turn is None:
                if budget_cut:
                    self.candidate_search_cursor += 1
                return self._checked_settled_stop(settled_fallback)
            nonoverlap = [turn]
            self._blocked_route = None
        if (route_blocked and route_mode and not budget_cut and measured_velocity is not None
                and reference_witness):
            observed = state if observed_state is None else observed_state
            escape_gain = max((c.get("retreat_forward_gain_m", 0.) for c in nonoverlap), default=0.)
            progress = max(best_progress, escape_gain)
            turn = (self._verified_turn_to_progress(nonoverlap, baseline, route_end,
                        route_sign, route_direction, speed, scene, route_prefix)
                    if progress < self.ipath.close_threshold * .25 and baseline is not None else None)
            if turn is not None:
                nonoverlap = [turn]
                self._blocked_route = None
            else:
                conflict = np.asarray(reference_witness["point_xy"], dtype=float)
                settled = self._blocked_route_candidate(
                    observed, measured_velocity, scene, progress, conflict, route_direction, observation_id)
                if settled is not None:
                    return settled
        else:
            self._blocked_route = None
        if (not nonoverlap and not budget_cut and scene[0] is not None and measured_velocity is not None
                and np.any(np.abs(measured_velocity) > 1.e-6)):
            observed = state if observed_state is None else observed_state
            braking = self._swept_braking_candidate(
                observed, np.zeros(self.T), measured_velocity, scene, decision="infeasible_braking")
            if braking is not None:
                if route_mode and float(measured_velocity[0, 0]) * route_sign < 0.:
                    prefix = self._translation_prefix(ref_s, ref_us)
                    if prefix is not None:
                        resumed = self._resume_after_braking(observed, braking, prefix, scene)
                        if resumed is not None:
                            return resumed
                return braking
        progress_goal = max(useful_progress, best_progress * 0.8)
        progressing = [candidate for candidate in nonoverlap
                       if candidate["progress"] >= progress_goal and candidate["first_effort"] > 0.05] if explore else []
        moving = [candidate for candidate in nonoverlap if candidate["first_effort"] > 0.05]
        pool = progressing or moving or nonoverlap or candidates
        if active_detour and route_mode and cached_route is not None:
            # Keep the active side only if this scan validates both its swept
            # trajectory and forward progress toward the route.
            continuing = []
            for candidate in pool:
                if ((candidate["side"], candidate["mode"]) != cached_route or
                        not candidate["feasible"] or not candidate["full_sweep_checked"] or
                        candidate["progress"] <= 1.e-5):
                    continue
                if self._verified_route_tracking(
                        state, candidate, ref_s, ref_us, measured_velocity,
                        full_points, full_velocities, full_heights, full_scope, 0.) is not None:
                    continuing.append(candidate)
            if continuing:
                pool = continuing
        if heading_delta is not None and nonoverlap:
            # A stopped rotation is not useful if a feasible turn or bypass
            # measurably improves the pose within the same horizon.
            advancing = [candidate for candidate in moving
                         if (candidate["heading_progress"] > self.ipath.yaw_arrive_threshold or
                             candidate["progress"] >= useful_progress > 0.0)]
            pool = advancing or moving or nonoverlap

            endpoint = self.ipath.cur_curve[-1]
            terminal = (self.ipath.curve_index + 1 == self.ipath.curve_number and
                        np.linalg.norm(state[:2] - endpoint[:2]) < self.ipath.arrive_threshold)
            q = self.pan.nrmp_layer.q_s.detach().cpu().numpy().reshape(-1)
            lateral_weight = float(q[min(1, q.size - 1)] ** 2)

            def heading_cost(candidate):
                trajectory = tensor_to_np(candidate["result"][0])
                error = np.arctan2(np.sin(heading_goal - trajectory[2]),
                                   np.cos(heading_goal - trajectory[2]))
                translation = trajectory[:2] - state[:2]
                controls = tensor_to_np(candidate["result"][1])
                previous = (controls[:, :1] if measured_velocity is None else
                            np.asarray(measured_velocity).reshape(2, 1))
                continuity = self.robot.smooth_weight * np.square(np.diff(np.hstack((previous, controls)), axis=1)).sum()
                along = route_direction @ translation
                lateral = translation - route_direction[:, None] * along
                translation_cost = (lateral_weight * np.square(translation).sum() if terminal else
                                    lateral_weight * np.square(lateral).sum() - np.maximum(along, 0.0).sum())
                return float(np.square(error).sum() + translation_cost
                             + candidate["obstacle_cost"] + continuity)
            base_cost = heading_cost
        else:
            base_cost = lambda candidate: candidate["cost"]
        # Use the optimizer's controls, not the seed name: seeds can converge
        # to a different motion. Ignore tiny measured jitter near rest.
        def control_signs(candidate):
            return _control_sequences(tensor_to_np(candidate["result"][1]))
        intent = list(self.motion_intent)
        if measured_velocity is not None:
            measured_controls = np.asarray(measured_velocity).reshape(2)
            for axis, threshold in enumerate((0.08, 0.12)):
                if abs(measured_controls[axis]) >= threshold:
                    intent[axis] = int(np.sign(measured_controls[axis]))
        if ordinary_translation and completion_goal is not None and completion_tolerances is not None:
            observed = state if observed_state is None else observed_state
            pool = self._prefer_final_approach(pool, observed, completion_goal, completion_tolerances, intent[0])
        raw_best = min(pool, key=base_cost)
        margin = max(0.1, abs(base_cost(raw_best)) * 0.1)
        def continuity_cost(candidate):
            controls = tensor_to_np(candidate["result"][1])
            return base_cost(candidate) + _continuity_penalty(controls, intent, margin)
        best = min(pool, key=continuity_cost)
        if best["feasible"]:
            sequences = control_signs(best)
            self.motion_intent = [seq[0] if seq else old for seq, old in zip(sequences, intent)]
        if heading_delta is not None and best["mode"] == "heading" and best["feasible"]:
            self.preferred_avoidance_side = best["side"]
            self.preferred_avoidance_mode = "heading"
        elif best["feasible"] and best["side"] and best["mode"] != "heading":
            self.preferred_avoidance_side = best["side"]
            self.preferred_avoidance_mode = best["mode"]
            if best["feasible"]:
                self.last_valid_avoidance_seed = (best["side"], best["mode"])
        elif not explore and not active_detour:
            self.preferred_avoidance_side = 0
            self.preferred_avoidance_mode = None
        self.info["candidate_infeasible"] = not bool(nonoverlap)
        self.info["candidate_search_outcome"] = (
            "budget_exhausted" if budget_cut else
            "swept_infeasible" if not geometric_feasible else
            "no_verified_forward_benefit" if (not nonoverlap or
                (route_mode and not any(c["progress"] > 1.e-5 and c["first_effort"] > .05
                                        for c in nonoverlap))) else "feasible")
        self.info["candidate_search_deferred"] = budget_cut and (
            not nonoverlap or best["first_effort"] <= 0.05)
        if self.info["candidate_search_deferred"] or retreat_unproven or (explore and not progressing):
            self.candidate_search_cursor += 1
        else:
            self.candidate_search_cursor = 0
        self.pan.dune_layer.min_distance = best["dune_min"]
        self.pan.dune_layer.obstacle_points = best["dune_points"]
        self.pan.nrmp_layer.obstacle_points = best["nrmp_points"]
        self.pan.current_nom_values = best["nom_values"]
        self.info["avoidance_candidates"] = [
            dict(side=c["side"], seed_mode=c["mode"], cost=c["cost"],
                 min_distance=c["minimum"] if np.isfinite(c["minimum"]) else None, obstacle_cost=c["obstacle_cost"],
                 conflict_witness=c.get("conflict_witness"), feasible=c["feasible"], escaping=c["escaping"], initial_minimum=c["initial_minimum"] if np.isfinite(c["initial_minimum"]) else None,
                 initial_penetration=c["initial_penetration"], final_penetration=c["final_penetration"],
                 progress=c["progress"], heading_progress_rad=c.get("heading_progress"),
                 first_effort=c["first_effort"], opposes_route=c.get("opposes_route"),
                 opposing_distance_m=c.get("opposing_distance_m"),
                 retreat_forward_gain_m=c.get("retreat_forward_gain_m"),
                 turn_forward_gain_m=c.get("turn_forward_gain_m"),
                 linearization_error=c["linearization_error"], selected=c is best)
            for c in candidates]
        if "explicit_rotation_candidate" in self.info:
            self.info["avoidance_candidates"].insert(0, self.info["explicit_rotation_candidate"])
        self.info["avoidance_side"] = best["side"]
        return best["result"]

    def _prefer_final_approach(self, pool, state, goal, tolerances, direction):
        """Among equally advancing verified approaches, keep the simpler signed motion."""
        path = self.ipath
        if path.curve_index + 1 != path.curve_number:
            return pool
        goal = np.asarray(goal).reshape(3, 1)
        initial_error = float(np.linalg.norm(state[:2] - goal[:2]))
        if initial_error > path.terminal_handover_distance:
            return pool
        advancing = []
        for candidate in pool:
            if not (candidate["feasible"] and candidate["full_sweep_checked"]):
                continue
            rollout, controls = map(tensor_to_np, candidate["result"][:2])
            error = float(np.linalg.norm(rollout[:2, -1:] - goal[:2]))
            if error > tolerances[0] and initial_error - error < path.close_threshold * .25:
                continue
            signs = [int(np.sign(v)) for v in controls[0] if abs(v) > .02]
            if not signs:
                continue
            changes = sum(a != b for a, b in zip(signs, signs[1:]))
            changes += int(bool(direction and direction != signs[0]))
            advancing.append((error, changes, candidate))
        if not advancing:
            return pool
        nearest = min(error for error, _, _ in advancing)
        # Prefer a capture over near misses. Otherwise use the existing path
        # sample resolution to compare genuinely similar progress.
        comparable = [entry for entry in advancing if entry[0] <= (
            tolerances[0] if nearest <= tolerances[0] else nearest + path.close_threshold)]
        fewest_changes = min(changes for _, changes, _ in comparable)
        return [candidate for _, changes, candidate in comparable if changes == fewest_changes]

    def _verified_turn_to_progress(self, candidates, baseline, end, sign, direction, speed, scene, reference):
        turns = [item for item in candidates if item["mode"] == "turn"
                 and item["full_sweep_checked"] and item["first_effort"] > .05]
        if not turns:
            return None
        turn = min(turns, key=lambda item: item["cost"])
        poses, controls = map(tensor_to_np, turn["result"][:2])
        change = self.ipath._angle_delta(float(poses[2, 0]), float(poses[2, -1]))
        if abs(change) < self.ipath.yaw_arrive_threshold:
            return None
        reach = self._forward_reach(
            poses[:, -1:], end, sign, direction, speed, *scene, reference=reference,
            prediction_time=controls.shape[1] * self.dt, measured_velocity=controls[:, -1:])
        gain = turn["progress"] + reach - baseline
        if gain <= max(speed * self.dt / 3., self.ipath.close_threshold * .25):
            return None
        turn["turn_forward_gain_m"] = gain
        return turn

    def _same_direction_departure(self, state, candidate, sign, direction, measured, scene):
        """Only remove an opposing nudge when the new trajectory still works."""
        old = tensor_to_np(candidate["result"][1])
        forward = np.flatnonzero(sign * old[0] > 1.e-5 / self.dt)
        if not forward.size:
            return None
        count = int(forward[0])
        if not count or candidate["opposing_distance_m"] > self.ipath.close_threshold:
            return None
        controls = old.copy()
        previous = np.zeros((2, 1)) if measured is None else np.asarray(measured).reshape(2, 1)
        brake = np.minimum(0., sign * previous[0, 0] + self.robot.acce_bound[0, 0] * np.arange(1, count + 1))
        controls[0, :count] = sign * np.maximum(brake, sign * controls[0, :count])
        if (np.max(np.abs(controls[:, 0])) <= 1.e-6 or
                np.any(np.abs(np.diff(np.hstack((previous, controls)), axis=1)) >
                       np.asarray(self.robot.acce_bound).reshape(2, 1) + 1.e-6)):
            return None
        dense = self._rollout_controls(state, controls, subdivisions=3)
        progress = float(direction @ (dense[:2, -1] - dense[:2, 0]))
        if progress <= 0. or progress + self.ipath.close_threshold * .25 < candidate["progress"]:
            return None
        times = np.arange(dense.shape[1]) * self.dt / 3.
        distances = self._sweep_distances(dense, *scene, times)
        if distances is not None and float(np.min(distances)) < -1.e-6:
            return None
        minimum = float("inf") if distances is None else float(np.min(distances))
        if minimum + self.ipath.close_threshold * .25 < candidate["minimum"]:
            return None
        d_max = float(self.pan.nrmp_layer.d_max.detach().cpu().item())
        minima = (np.full(self.T, d_max) if distances is None else
                  np.minimum(d_max, np.min(distances[3::3], axis=1)))
        result = np_to_tensor(dense[:, ::3]), np_to_tensor(controls), np_to_tensor(minima.reshape(1, -1))
        effort = float(np.max(np.abs(controls[:, 0]) / self.robot.acce_bound.reshape(2)))
        return dict(candidate, result=result, mode="forward", opposes_route=False, opposing_distance_m=0.,
                    progress=progress, minimum=minimum, dune_min=minimum, conflict_witness=None,
                    first_effort=effort, full_sweep_checked=True, dune_points=None, nrmp_points=None,
                    nom_values=[None, None, None, None])

    def _checked_settled_stop(self, braking):
        result = self._record_checked_controls(*braking, "route_blocked")
        self.info.update(route_blocked_settled=True, candidate_search_deferred=False,
                         candidate_search_outcome="no_verified_forward_benefit")
        return result

    def _blocked_route_candidate(self, observed, measured, scene, progress, conflict, direction, observation_id):
        """Quell numerical motion after repeated obstructed, unproductive solves."""
        path = self.ipath
        floor = path.close_threshold * .25
        current = self._blocked_route
        if progress >= floor:
            self._blocked_route = None
            return None
        if (current is None or "conflict" not in current or
                abs(float((conflict - current["conflict"]) @ direction)) >= path.close_threshold or
                np.linalg.norm(conflict - current["conflict"]) >= np.ptp(self.robot.vertices[1]) * .5 or
                np.linalg.norm(observed[:2] - current["state"][:2]) >= floor or
                abs(path._angle_delta(float(observed[2, 0]), float(current["state"][2, 0])))
                >= path.yaw_arrive_threshold):
            current = {"state": observed.copy(), "conflict": conflict.copy(), "count": 0,
                       "observation": None}
            self._blocked_route = current
        if observation_id is None or observation_id != current["observation"]:
            current["count"] += 1
            current["observation"] = observation_id
        if current["count"] < 3:
            return None
        result = self._swept_braking_candidate(
            observed, np.zeros(self.T), measured, scene, decision="route_blocked")
        if result is None:
            return None
        self.info["route_tracking"].update(verified_progress_m=progress, blocked_solves=current["count"])
        self.info["candidate_search_outcome"] = "no_verified_forward_benefit"
        self.info["route_blocked_settled"] = not np.any(np.abs(tensor_to_np(result[1])[:, 0]) > 1.e-6)
        return result

    def _resume_after_braking(self, state, braking, reference, scene):
        """Verify a stop and return to the active direction as one motion."""
        controls = tensor_to_np(braking[1])
        stopped = np.flatnonzero(np.all(np.abs(controls) <= 1.e-6, axis=0))
        if not stopped.size or stopped[0] + 1 >= self.T:
            return None
        count = int(stopped[0] + 1)
        settled = tensor_to_np(braking[0])[:, count:count + 1]
        drive = self._reference_controls(
            settled, *reference, controls[:, count - 1:count], self.T - count)
        if drive is None:
            return None
        controls = np.hstack((controls[:, :count], drive))
        dense = self._rollout_controls(state, controls, subdivisions=3)
        ref = reference[0]
        progress, error = self._route_projection(dense[:2], ref)
        if (progress[-1] <= progress[0] + self.ipath.close_threshold * .25 or
                error[-1] > self.ipath.route_tracking_tolerance):
            return None
        distances = self._sweep_distances(dense, *scene, np.arange(dense.shape[1]) * self.dt / 3.)
        if distances is not None and not self._candidate_feasibility(distances)[0]:
            return None
        return self._record_checked_controls(dense, controls, distances, "brake_and_rejoin")

    def check_stop(self):
        return self.min_distance < self.collision_threshold
    

    def scan_to_point(
        self,
        state: np.ndarray,
        scan: dict,
        scan_offset: list[float] = [0, 0, 0],
        angle_range: list[float] = [-np.pi, np.pi],
        down_sample: int = 1,
    ) -> np.ndarray | None:
        
        """
        input:
            state: [x, y, theta]
            scan: {}
                ranges: list[float], the range of the scan
                angle_min: float, the minimum angle of the scan
                angle_max: float, the maximum angle of the scan
                range_max: float, the maximum range of the scan
                range_min: float, the minimum range of the scan

            scan_offset: [x, y, theta], the relative position of the sensor to the robot state coordinate

        return point cloud: (2, n)
        """
        point_cloud = []

        ranges = np.array(scan["ranges"])
        angles = np.linspace(scan["angle_min"], scan["angle_max"], len(ranges))

        for i in range(len(ranges)):
            scan_range = ranges[i]
            angle = angles[i]

            if scan_range < (scan["range_max"] - 0.02) and scan_range > scan["range_min"]:
                if angle > angle_range[0] and angle < angle_range[1]:
                    point = np.array(
                        [[scan_range * cos(angle)], [scan_range * sin(angle)]]
                    )
                    point_cloud.append(point)

        if len(point_cloud) == 0:
            return None

        point_array = np.hstack(point_cloud)
        s_trans, s_R = get_transform(np.c_[scan_offset])
        temp_points = s_R @ point_array + s_trans

        trans, R = get_transform(state)
        points = (R @ temp_points + trans)[:, ::down_sample]

        return points

    def scan_to_point_velocity(
        self,
        state,
        scan,
        scan_offset=[0, 0, 0],
        angle_range=[-np.pi, np.pi],
        down_sample=1,
    ):
        """
        input:
            state: [x, y, theta]
            scan: {}
                ranges: list[float], the ranges of the scan
                angle_min: float, the minimum angle of the scan
                angle_max: float, the maximum angle of the scan
                range_max: float, the maximum range of the scan
                range_min: float, the minimum range of the scan
                velocity: list[float], the velocity of the scan

            scan_offset: [x, y, theta], the relative position of the sensor to the robot state coordinate

        return point cloud: (2, n)
        """
        point_cloud = []
        velocity_points = []

        ranges = np.array(scan["ranges"])
        angles = np.linspace(scan["angle_min"], scan["angle_max"], len(ranges))
        scan_velocity = scan.get("velocity", np.zeros((2, len(ranges))))

        # lidar_state = self.lidar_state_transform(state, np.c_[self.lidar_offset])
        for i in range(len(ranges)):
            scan_range = ranges[i]
            angle = angles[i]

            if scan_range < (scan["range_max"] - 0.02) and scan_range >= scan["range_min"]:
                if angle > angle_range[0] and angle < angle_range[1]:
                    point = np.array(
                        [[scan_range * cos(angle)], [scan_range * sin(angle)]]
                    )
                    point_cloud.append(point)
                    velocity_points.append(scan_velocity[:, i : i + 1])

        if len(point_cloud) == 0:
            return None, None

        point_array = np.hstack(point_cloud)
        s_trans, s_R = get_transform(np.c_[scan_offset])
        temp_points = s_R.T @ (
            point_array - s_trans
        )  # points in the robot state coordinate

        trans, R = get_transform(state)
        points = (R @ temp_points + trans)[:, ::down_sample]

        velocity = np.hstack(velocity_points)[:, ::down_sample]

        return points, velocity


    def train_dune(self):
        self.pan.dune_layer.train_dune(self.dune_train_kwargs)


    def reset(self):
        self._explicit_escape_preference = None
        self._goal_stop = None
        self._goal_recovery_cursor = 0
        self._route_rejoin = None
        self._blocked_route = None
        self.ipath.point_index = 0
        self.ipath.curve_index = 0
        self.ipath.arrive_flag = False
        self.info["stop"] = False
        self.info["arrive"] = False
        self.cur_vel_array = np.zeros_like(self.cur_vel_array)
        self.preferred_avoidance_side = 0
        self.preferred_avoidance_mode = None
        self.last_valid_avoidance_seed = None
        self.motion_intent = [0, 0]
        self.candidate_search_cursor = 0

    def set_initial_path(self, path):

        '''
        set the initial path from the given path
        path: list of [x, y, theta, gear] 4x1 vector, gear is -1 (back gear) or 1 (forward gear)
        '''

        self._explicit_escape_preference = None
        self._goal_stop = None
        self._goal_recovery_cursor = 0
        self._route_rejoin = None
        self._blocked_route = None
        self.info["arrive"] = False
        self.ipath.set_initial_path(path)

    def set_initial_path_from_state(self, state):
        """
        Args:
            states: [x, y, theta] or 3x1 vector

        """
        self.ipath.init_check(state)
    
    def set_reference_speed(self, speed: float):

        """
        Args:
            speed: float, the reference speed of the robot
        """

        self.ipath.ref_speed = speed
        self.ref_speed = speed
    
    def update_initial_path_from_goal(self, start, goal):

        """
        Args:
            start: [x, y, theta] or 3x1 vector
            goal: [x, y, theta] or 3x1 vector
        """

        self.ipath.update_initial_path_from_goal(start, goal)


    def update_initial_path_from_waypoints(self, waypoints):

        """
        Args:
            waypoints: list of [x, y, theta] or 3x1 vector
        """

        self.ipath.set_ipath_with_waypoints(waypoints)


    def update_adjust_parameters(self, **kwargs):

        """
        update the adjust parameters value: q_s, p_u, eta, d_max, d_min

        Args:
            q_s: float or list[float], the weight of the state cost. Can be a scalar or a 3-element list for x, y, theta dimensions.
                 Note: The q_s type must be aligned with the initial dimension. If initialized as scalar, only scalar updates are allowed;
                 if initialized as vector, only 3-element vector updates are allowed. Re-initialize the planner to switch types.
            p_u: float, the weight of the speed cost
            eta: float, the weight of the collision avoidance cost
            d_max: float, the maximum distance to the obstacle
            d_min: float, the minimum distance to the obstacle
        """

        self.pan.nrmp_layer.update_adjust_parameters_value(**kwargs)

    @property
    def min_distance(self):
        return self.pan.min_distance
    
    @property
    def dune_points(self):
        return self.pan.dune_points
    
    @property
    def nrmp_points(self):
        return self.pan.nrmp_points
    
    @property
    def initial_path(self):
        return self.ipath.initial_path
    
    @property
    def adjust_parameters(self):
        return self.pan.nrmp_layer.adjust_parameters
    
    @property
    def waypoints(self):

        '''
        Waypoints for generating the initial path
        '''

        return self.ipath.waypoints
    
    @property
    def opt_trajectory(self):

        '''
        MPC receding horizon trajectory under the velocity sequence
        return a list of state sequence, each state is a 3x1 vector
        '''

        return self.info["opt_state_list"]
    
    @property
    def ref_trajectory(self):

        '''
        Reference trajectory on the initial path
        return a list of state sequence, each state is a 3x1 vector
        '''

        return self.info["ref_state_list"]

    

    
