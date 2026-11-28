"""
PAN is the core class for the NeuPan algorithm. It is a proximal alternating-minimization network, consisting of NRMP and DUNE, that solves the optimization problem with numerous point-level collision avoidance constraints in each step. 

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

import torch
import numpy as np
import time
from neupan.blocks import NRMP, DUNE
from math import inf
from typing import Optional
from neupan.configuration import to_device, tensor_to_np

class PAN(torch.nn.Module):
    """
    Args:
        receding: int, the number of steps in the receding horizon.
        step_time: float, the time step in the MPC framework.
        robot: robot, the robot instance including the robot information.
        iter_num: int, the number of iterations in the PAN algorithm.
        dune_max_num: int, the maximum number of points considered in the DUNE model.
        nrmp_max_num: int, the maximum number of points considered in the NRMP model.
        dune_checkpoint: str, the checkpoint path for the DUNE model.
        iter_threshold: float, the threshold for the iteration to judge the convergence.
        adjust_kwargs: dict, the keyword arguments for the adjust class.
        train_kwargs: dict, the keyword arguments for the train class.
    """

    def __init__(
        self,
        receding=10,
        step_time=0.1,
        robot=None,
        iter_num=2,
        dune_max_num=100,
        nrmp_max_num=10,
        dune_checkpoint=None,
        iter_threshold=0.1,
        adjust_kwargs=None,
        train_kwargs=None,
        **kwargs,
    ) -> None:
        super(PAN, self).__init__()

        if adjust_kwargs is None:
            adjust_kwargs = dict()
        if train_kwargs is None:
            train_kwargs = dict()

        self.robot = robot
        self.T = receding
        self.dt = step_time

        self.iter_num = iter_num
        self.iter_threshold = iter_threshold
        self.nrmp_layer = NRMP(
            receding,
            step_time,
            robot,
            nrmp_max_num,
            eta=adjust_kwargs.get("eta", 10.0),
            d_max=adjust_kwargs.get("d_max", 1.0),
            d_min=adjust_kwargs.get("d_min", 0.1),
            q_s=adjust_kwargs.get("q_s", 1.0),
            p_u=adjust_kwargs.get("p_u", 1.0),
            ro_obs=adjust_kwargs.get("ro_obs", 400),
            bk=adjust_kwargs.get("bk", 0.1),
            solver=adjust_kwargs.get("solver", "ECOS"),
        )

        self.no_obs = (nrmp_max_num == 0 or dune_max_num == 0)
        self.nrmp_max_num = nrmp_max_num
        self.dune_max_num = dune_max_num

        if not self.no_obs:
            self.dune_layer = DUNE(
                receding,
                dune_checkpoint,
                robot,
                dune_max_num,
                train_kwargs,
            )
        else:
            self.dune_layer = None

        self.current_nom_values = [
            None,
            None,
            None,
            None,
        ]  # nom_s, nom_u, nom_lam, nom_mu

        self.printed = False
        self.last_sample_indices = None

    @staticmethod
    def select_obstacle_indices(nom_s, obs_points, point_velocities, max_num, dt, robot_geometry=None, point_heights=None, point_scope=None):
        """Keep high-impact points near the nominal horizon and spatial coverage.

        The same indices are used for obstacle velocities. Ranking is based on
        minimum predicted distance to the moving robot polygon, without a fixed
        distance cutoff; a quarter of the budget keeps deterministic scan coverage.
        The optional inequalities describe the actual planner robot geometry.
        """
        count = obs_points.shape[1]
        if count <= max_num:
            return torch.arange(count, device=obs_points.device)
        if hasattr(robot_geometry, "box_lower_bound") and count > 4 * max_num:
            # A conservative broad phase keeps points near every component
            # along the entire nominal horizon before exact geometry ranking.
            # It chooses existing samples and never relocates observations.
            times = torch.arange(nom_s.shape[1],device=obs_points.device,dtype=obs_points.dtype)*dt
            predicted = obs_points.unsqueeze(0)+times[:,None,None]*point_velocities.unsqueeze(0)
            delta = predicted-nom_s[:2,:].T.unsqueeze(2)
            c=torch.cos(nom_s[2,:])[:,None];sn=torch.sin(nom_s[2,:])[:,None]
            local=torch.stack((c*delta[:,0,:]+sn*delta[:,1,:],
                               -sn*delta[:,0,:]+c*delta[:,1,:]),dim=1)
            flat=local.permute(1,0,2).reshape(2,-1).detach().cpu().numpy()
            heights=(None if point_heights is None else
                     np.tile(point_heights.detach().cpu().numpy().reshape(-1),nom_s.shape[1]))
            scopes=(None if point_scope is None else
                    np.tile(point_scope.detach().cpu().numpy().reshape(-1),nom_s.shape[1]))
            sample_times=np.repeat(np.arange(nom_s.shape[1],dtype=float)*dt,count)
            lower=robot_geometry.box_lower_bound(flat,heights,scopes,sample_times).reshape(nom_s.shape[1],count).min(axis=0)
            keep=4*max_num
            coverage=np.unique(np.linspace(0,count-1,max(1,max_num//4),dtype=np.int64))
            lower[coverage]=np.inf
            important=np.argsort(lower,kind="stable")[:keep-len(coverage)]
            selected=np.sort(np.concatenate((coverage,important)))
            index=torch.as_tensor(selected,device=obs_points.device,dtype=torch.long)
            sub=PAN.select_obstacle_indices(nom_s,obs_points[:,index],point_velocities[:,index],
                max_num,dt,robot_geometry=robot_geometry,
                point_heights=None if point_heights is None else point_heights[index],
                point_scope=None if point_scope is None else point_scope[index])
            return index[sub]
        coverage_count = max(1, max_num // 4)
        coverage = torch.linspace(0, count - 1, coverage_count,
                                  device=obs_points.device).long().unique()
        # Account for point motion at each horizon state before ranking.
        times = torch.arange(nom_s.shape[1], device=obs_points.device,
                             dtype=obs_points.dtype) * dt
        predicted = obs_points.unsqueeze(0) + times[:, None, None] * point_velocities.unsqueeze(0)
        delta = predicted - nom_s[:2, :].T.unsqueeze(2)
        if robot_geometry is None:
            # Compatibility for geometry-free callers.
            risk = torch.sum(delta * delta, dim=1).amin(dim=0)
        elif hasattr(robot_geometry, "distance_and_normal"):
            c = torch.cos(nom_s[2, :])[:, None]
            s = torch.sin(nom_s[2, :])[:, None]
            local_x = c * delta[:, 0, :] + s * delta[:, 1, :]
            local_y = -s * delta[:, 0, :] + c * delta[:, 1, :]
            local = torch.stack((local_x, local_y), dim=1)
            flat = local.permute(1, 0, 2).reshape(2, -1).detach().cpu().numpy()
            heights = (None if point_heights is None else
                       point_heights.detach().cpu().numpy().reshape(-1).repeat(nom_s.shape[1])
                       .reshape(count, nom_s.shape[1]).T.reshape(-1))
            point_scope = (None if point_scope is None else
                         point_scope.detach().cpu().numpy().reshape(-1).repeat(nom_s.shape[1])
                         .reshape(count, nom_s.shape[1]).T.reshape(-1))
            sample_times = np.repeat(np.arange(nom_s.shape[1],dtype=float)*dt,count)
            distance, _, _ = robot_geometry.distance_and_normal(flat, heights, point_scope, sample_times)
            risk = torch.as_tensor(distance, dtype=obs_points.dtype,
                                   device=obs_points.device).reshape(nom_s.shape[1], count).amin(dim=0)
        else:
            # G x <= h is the same convex body used by NeuPAN, not a
            # separate obstacle cage. Normalize edge normals before ranking.
            # Evaluate each obstacle in every predicted robot orientation.
            g, h = robot_geometry
            g = torch.as_tensor(g, dtype=obs_points.dtype, device=obs_points.device)
            h = torch.as_tensor(h, dtype=obs_points.dtype, device=obs_points.device).reshape(-1)
            norms = torch.linalg.vector_norm(g, dim=1)
            if g.ndim != 2 or g.shape[1] != 2 or h.numel() != g.shape[0] or bool(torch.any(norms <= 0)):
                raise ValueError("invalid robot geometry for obstacle sampling")
            c = torch.cos(nom_s[2, :]).unsqueeze(1)
            s = torch.sin(nom_s[2, :]).unsqueeze(1)
            local_x = c * delta[:, 0, :] + s * delta[:, 1, :]
            local_y = -s * delta[:, 0, :] + c * delta[:, 1, :]
            local = torch.stack((local_x, local_y), dim=1)
            signed = (torch.einsum("ed,tdn->ten", g, local) - h[None, :, None]) / norms[None, :, None]
            risk = signed.amax(dim=1).amin(dim=0)
        risk = risk.clone()
        risk[coverage] = float("inf")
        important = torch.argsort(risk, stable=True)[:max_num - coverage.numel()]
        return torch.cat((coverage, important)).sort().values

    def forward(
        self, nom_s: torch.Tensor, nom_u: torch.Tensor, ref_s: torch.Tensor, ref_us: torch.Tensor,
        obs_points: torch.Tensor = None, point_velocities: torch.Tensor = None,
        measured_velocity: torch.Tensor = None, point_heights: torch.Tensor = None,
        point_scope: torch.Tensor = None, saturate_clearance: bool = False,
        refinement_deadline: float | None = None,
    ):
        """
        input:
            - nom_s: nominal state; (3, receding+1) 
            - nom_u: nominal control; (2, receding)
            - ref_states: reference trajectory; (3, receding+1)
            - ref_us: reference speed array;  (receding,)
            - obs_points: (2, number of obs points), point cloud, global coordinate
            - velocities: (2, number of obs points), velocity of each obs point

        output:
            - opt_vel: optimal velocity tensor; (2, receding)
            - opt_state: optimal state array  (3, receding+1)

        process:
        """

        has_obstacles = obs_points is not None and obs_points.shape[1] > 0
        if not has_obstacles and self.dune_layer is not None:
            self.dune_layer.min_distance = inf
            self.dune_layer.obstacle_points = None

        # Convergence history belongs to this solve, not a previous scan.
        self.current_nom_values = [None, None, None, None]
        selected_for_candidate = None
        previous_duration = 0.
        for i in range(self.iter_num):
            started = time.monotonic()
            if i and refinement_deadline is not None and started + previous_duration >= refinement_deadline:
                break
            if has_obstacles and not self.no_obs:
                point_flow_list, R_list, obs_points_list = self.generate_point_flow(
                    nom_s, obs_points, point_velocities, point_heights, point_scope,
                    selected_for_candidate)
                if getattr(self, "dynamic_geometry", None) is not None and selected_for_candidate is None:
                    # Reuse this candidate's risk sample across its refinement
                    # iterations; final candidate checks still use all inputs.
                    selected_for_candidate = self.last_sample_indices.to(obs_points.device)
                if getattr(self, "dynamic_geometry", None) is not None:
                    mu_list, lam_list, sort_point_list = self.dune_layer(
                        point_flow_list, R_list, obs_points_list, self.current_selected_heights,
                        self.current_selected_point_scope)
                else:
                    mu_list, lam_list, sort_point_list = self.dune_layer(
                        point_flow_list, R_list, obs_points_list)
            else:
                mu_list, lam_list, sort_point_list = [], [], []
                
            nom_s, nom_u, nom_distance = self.nrmp_layer(
                nom_s, nom_u, ref_s, ref_us, mu_list, lam_list, sort_point_list,
                measured_velocity, saturate_clearance=saturate_clearance,
            )

            if self.stop_criteria(nom_s, nom_u, mu_list, lam_list):
                break
            previous_duration = time.monotonic() - started

        return nom_s, nom_u, nom_distance


    def generate_point_flow(self, nom_s: torch.Tensor, obs_points: torch.Tensor, point_velocities: Optional[torch.Tensor]=None, point_heights: Optional[torch.Tensor]=None, point_scope: Optional[torch.Tensor]=None, selected_indices: Optional[torch.Tensor]=None):

        '''
        generate the point flow (robot coordinate), rotation matrix and obs points (global coordinate) list in each receding step

        Args:
            nom_s: (3, receding+1)
            obs_points: (2, n)
            point_velocities: (2, n), x,y vel

        Returns:
            point_flow_list: list of (2, n); robot coordinate
            R_list: list of (2, 2); rotation matrix
            obs_points_list: list of (2, n); global coordinate
        '''

        # down sample the obs points by dune max num 

        if point_velocities is None:
            point_velocities = torch.zeros_like(obs_points)

        indices = selected_indices
        if indices is None:
            indices = self.select_obstacle_indices(
                nom_s, obs_points, point_velocities, self.dune_max_num, self.dt,
                robot_geometry=getattr(self, 'dynamic_geometry', None) or (self.robot.G, self.robot.h),
                point_heights=point_heights, point_scope=point_scope)
        self.current_selected_point_scope = None if point_scope is None else point_scope[indices]
        self.current_selected_heights = None if point_heights is None else point_heights[indices]
        self.last_sample_indices = indices.detach().cpu()
        obs_points = obs_points[:, indices]
        point_velocities = point_velocities[:, indices]


        obs_points_list = []
        point_flow_list = []
        R_list = []

        for i in range(self.T+1):
            receding_obs_points = obs_points + i * (point_velocities * self.dt)
            obs_points_list.append(receding_obs_points) 
            p0, R = self.point_state_transform(nom_s[:, i], receding_obs_points)
            point_flow_list.append(p0)
            R_list.append(R)

        return point_flow_list, R_list, obs_points_list


    def point_state_transform(self, state: torch.Tensor, obs_points: torch.Tensor):

        '''
        transform the position of obstacle points to the robot coordinate system in each receding step
        
        input: 
            state: [x, y, theta] -- transition and rotation matrix
            obs_points: (2, n) -- point cloud

        output:
            p0: (2, n) point cloud in the robot coordinate system
            R: (2, 2) rotation matrix
        '''

        state = state.reshape((3, 1))
        trans = state[0:2]
        theta = state[2, 0]
        R = to_device(torch.tensor([[torch.cos(theta), -torch.sin(theta)], [torch.sin(theta), torch.cos(theta)]]))

        p0 = R.T @ (obs_points - trans)

        return p0, R
    

    def stop_criteria(self, nom_s, nom_u, mu_list, lam_list):

        '''
        stop criteria for the iteration
        '''

        if self.current_nom_values[0] is None:
            self.current_nom_values = [nom_s, nom_u, mu_list, lam_list]
            return False
        
        else:

            nom_s_diff = torch.norm(nom_s - self.current_nom_values[0])
            nom_u_diff = torch.norm(nom_u - self.current_nom_values[1])

            if len(mu_list) == 0 or len(self.current_nom_values[2]) == 0:
                diff = nom_s_diff**2 + nom_u_diff**2

            else:
                effect_num = min([mu_list[0].shape[1], self.current_nom_values[2][0].shape[1], self.nrmp_max_num])

                mu_diff = torch.norm( (torch.cat(mu_list)[:, :effect_num] - torch.cat(self.current_nom_values[2])[:, :effect_num] )) / effect_num
                lam_diff = torch.norm( (torch.cat(lam_list)[:, :effect_num]  - torch.cat(self.current_nom_values[3])[:, :effect_num]  )) / effect_num

                diff = mu_diff**2 + lam_diff**2

            self.current_nom_values = [nom_s, nom_u, mu_list, lam_list]

            return diff < self.iter_threshold

    @property
    def min_distance(self):

        if self.dune_layer is None or self.no_obs:
            return inf
        
        else:
            return self.dune_layer.min_distance
        
    @property
    def dune_points(self):
        
        if self.dune_layer is None or self.no_obs:
            return None
        else:
            return tensor_to_np(self.dune_layer.points)


    @property
    def nrmp_points(self):
        if self.nrmp_layer is None or self.no_obs:
            return None
        else:
            return tensor_to_np(self.nrmp_layer.points)

 
    def print_once(self, message):
        if not self.printed:
            print(message)
            self.printed = True
