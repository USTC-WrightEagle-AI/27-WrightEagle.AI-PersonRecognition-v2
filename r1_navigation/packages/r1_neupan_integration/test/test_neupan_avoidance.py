"""Offline regressions for NeuPAN's learned geometry and candidate planning."""
from pathlib import Path
import numpy as np
import pytest
import torch
import yaml
from neupan import neupan
from neupan.blocks.pan import PAN
from neupan.blocks.dune import DUNE
from neupan.robot.robot import robot
from r1_neupan_integration.scan_self_filter import combine_environment_and_projection

ROOT = Path(__file__).resolve().parents[3]


def config():
    c = yaml.safe_load((ROOT / 'packages/navigation_neupan_bridge/config/planner_r1_hw1.yaml').read_text())
    c['pan']['dune_checkpoint'] = str(ROOT / 'packages/r1_neupan_integration/config/models/dune_model_5000.pth')
    c['ipath']['loop'] = False
    return c


def planner():
    c = config()
    result = neupan(**{k:v for k,v in c.items() if k not in ('robot','ipath','pan','adjust')},
        robot_kwargs=c['robot'], ipath_kwargs=c['ipath'], pan_kwargs=c['pan'], adjust_kwargs=c['adjust'])
    result.set_initial_path([np.array([[x],[0.],[0.],[1.]]) for x in np.linspace(0.,4.,41)])
    return result


def test_hw1_motion_uses_planner_direction_and_smoother_without_gear_stop():
    p=ROOT / 'packages/navigation_neupan_bridge/config/robot_r1_hw1.yaml'
    bridge=yaml.safe_load(p.read_text())['n1_16_production_bridge']['ros__parameters']
    assert bridge['allow_reverse'] is True
    assert bridge['independent_reference_direction'] is True
    assert bridge['auto_gear_transition_enabled'] is False


def test_asymmetric_speed_bounds_apply_inside_neupan_optimization():
    import cvxpy as cp
    body=robot(receding=2,step_time=1.,kinematics="diff",length=.682,width=.532,
               max_speed=[.7,.25],max_acce=[1.,1.],max_reverse_speed=.3)
    body.define_variable(no_obs=True);body.state_parameter_define()
    body.para_s.value=np.zeros((3,3));body.para_measured_u.value=np.zeros((2,1))
    body.para_first_step_bound.value=np.ones((2,1))
    constraints=body.bound_su_constraints()
    forward=cp.Problem(cp.Maximize(body.indep_u[0,0]),constraints);forward.solve(solver="ECOS")
    assert forward.status == cp.OPTIMAL and body.indep_u.value[0,0] == pytest.approx(.7,abs=1e-6)
    reverse=cp.Problem(cp.Minimize(body.indep_u[0,0]),constraints);reverse.solve(solver="ECOS")
    assert reverse.status == cp.OPTIMAL and body.indep_u.value[0,0] == pytest.approx(-.3,abs=1e-6)
    values=body.generate_state_parameter_value(torch.zeros((3,3)),torch.zeros((2,2)),
        torch.zeros((3,3)),torch.zeros(2),measured_velocity=torch.tensor([[-.5],[0.]]))
    assert values[3][0,0].item() == pytest.approx(-.3)
    with pytest.raises(ValueError,match="max_reverse_speed"):
        robot(receding=2,step_time=1.,kinematics="diff",length=.682,width=.532,
              max_speed=[.7,.25],max_acce=[1.,1.],max_reverse_speed=.8)


def test_neupan_horizon_respects_forward_and_reverse_speed_limits():
    for direction in (1.,-1.):
        core=planner()
        core.set_initial_path([np.array([[x],[0.],[0.],[direction]])
                               for x in np.linspace(0.,direction*4.,41)])
        points=np.array([[4.],[4.]])
        action,info=core(np.zeros((3,1)),points,measured_velocity=np.zeros((2,1)))
        controls=info["vel_tensor"].detach().cpu().numpy()
        assert np.isfinite(action).all() and np.isfinite(controls).all()
        assert controls[0].max() <= .700001 and controls[0].min() >= -.300001
        reference=info["ref_speed_tensor"].detach().cpu().numpy()
        if direction>0:
            assert controls[0].max() > .6 and reference.max() == pytest.approx(.7)
        else:
            assert controls[0].min() < -.25 and reference.min() == pytest.approx(-.3)


def test_risk_sampling_retains_near_points_and_scan_coverage():
    points = torch.stack((torch.linspace(4.,8.,1000), torch.linspace(-3.,3.,1000)))
    points[:, 321] = torch.tensor([.2,.03])
    points[:, 654] = torch.tensor([.6,-.04])
    states = torch.tensor([[0., .5, 1.], [0., 0., 0.], [0., 0., 0.]])
    indices = PAN.select_obstacle_indices(states, points, torch.zeros_like(points), 80, .25)
    assert len(indices) == 80
    assert len(torch.unique(indices)) == 80
    assert {321, 654} <= set(indices.tolist())
    assert 0 in indices and 999 in indices


def test_risk_sampling_prioritizes_rear_corner_over_nearer_center_points():
    # Side clutter is closer to the robot origin, but a rear-corner return is
    # much closer to the physical boundary and must reach the optimizer.
    c = config(); body = robot(c['receding'], c['step_time'], **c['robot'])
    side = torch.stack((torch.zeros(300), torch.full((300,), .31)))
    corner = torch.stack((torch.full((300,), -.342), torch.full((300,), .265)))
    points = torch.cat((side, corner), dim=1)
    state = torch.zeros((3, 3))
    selected = PAN.select_obstacle_indices(state, points, torch.zeros_like(points), 20, .25,
                                             robot_geometry=(body.G, body.h))
    assert int((selected >= 300).sum()) >= 15
    # Rotating the body and the scene together must preserve selection.
    rotated = torch.stack((-points[1], points[0]))
    state[2, :] = np.pi / 2
    selected_rotated = PAN.select_obstacle_indices(state, rotated, torch.zeros_like(rotated), 20, .25,
                                                     robot_geometry=(body.G, body.h))
    assert set(selected.tolist()) == set(selected_rotated.tolist())


def test_dune_dual_outputs_obey_training_constraint():
    c = config(); r = robot(c['receding'], c['step_time'], **c['robot'])
    dune = DUNE(1, checkpoint=c['pan']['dune_checkpoint'], robot=r, dune_max_num=100)
    points = torch.tensor([[.35,.4,.5,.7,1.], [0.,.1,-.2,.2,0.]], dtype=torch.float32)
    mus, _, sorted_points = dune([points, points], [torch.eye(2), torch.eye(2)], [points, points])
    for mu in mus:
        assert torch.all(mu >= 0)
        assert float(torch.linalg.vector_norm(dune.G.T @ mu,dim=0).max()) <= 1.00001
    selected = sorted_points[0]
    learned = dune.cal_objective_distance(mus[0], selected).detach().numpy()
    exact = np.hypot(np.maximum(np.abs(selected[0].numpy())-.341,0),
                     np.maximum(np.abs(selected[1].numpy())-.266,0))
    assert np.all(learned <= exact + 1e-5)


def test_arm_projection_keeps_physical_returns():
    raw = np.array([[.731, .8], [.244, .0]])
    projected = np.array([[.731, .8], [.204, .0]])
    combined = combine_environment_and_projection(raw, projected)
    np.testing.assert_array_equal(combined[:, :2], raw)
    np.testing.assert_array_equal(combined[:, 2], projected[:, 0])


@pytest.mark.parametrize('offset,expected_side', [(0., None), (.18, -1), (-.18, 1)])
def test_solver_produces_a_nonlinear_collision_free_bypass(offset, expected_side):
    core = planner()
    points = np.vstack((np.full(11,1.),np.linspace(offset-.32,offset+.32,11)))
    state = np.zeros((3,1))
    action, info = core(state, points, measured_velocity=np.zeros((2,1)))
    assert not info['stop']
    assert np.isfinite(action).all()
    if expected_side is not None:
        assert core.preferred_avoidance_side == expected_side
    velocities = info['vel_tensor'].detach().numpy()
    states = core._rollout_controls(state, velocities, subdivisions=3)
    assert np.max(np.abs(states[1])) > .25
    assert states[0,-1] > .7
    for x,y,yaw in states.T:
        dx,dy = points[0]-x,points[1]-y
        local_x = np.cos(yaw)*dx + np.sin(yaw)*dy
        local_y = -np.sin(yaw)*dx + np.cos(yaw)*dy
        assert not np.any((np.abs(local_x)<.341) & (np.abs(local_y)<.266))


def test_clear_path_needs_no_detour_candidates():
    core=planner()
    action,info=core(np.zeros((3,1)),np.array([[3.,5.,7.],[3.,3.,3.]]),measured_velocity=np.zeros((2,1)))
    assert not info['stop']
    assert action[0,0] > 0
    assert len(info['avoidance_candidates']) == 1
    assert info['avoidance_side'] == 0
def test_nearby_but_clear_rollout_skips_redundant_solver_candidates():
    core = planner()
    action, info = core(np.zeros((3, 1)), np.array([[1.], [.7]]),
                        measured_velocity=np.zeros((2, 1)))
    assert not info["stop"]
    assert action[0, 0] > 0
    assert len(info["avoidance_candidates"]) == 1
    candidate = info["avoidance_candidates"][0]
    assert candidate["feasible"] and candidate["min_distance"] >= .25


def test_fast_approach_brakes_smoothly_with_actuator_dynamics():
    core = planner()
    wall = np.vstack((np.full(21, 2.), np.linspace(-.4, .4, 21)))
    state = np.zeros((3, 1))
    velocity = np.array([[.7], [0.]])
    samples = []
    for _ in range(20):
        action, info = core(state, wall, measured_velocity=velocity)
        assert not info["stop"]
        # Follow the configured downstream smoother's acceleration bounds.
        velocity[0, 0] += np.clip(action[0, 0] - velocity[0, 0], -.03, .04)
        velocity[1, 0] += np.clip(action[1, 0] - velocity[1, 0], -.08, .06)
        state = core.ipath.motion_predict_model(state, velocity, core.robot.L, .1)
        samples.append(float(velocity[0, 0]))
        dx, dy = wall[0] - state[0, 0], wall[1] - state[1, 0]
        yaw = state[2, 0]
        x = np.cos(yaw)*dx + np.sin(yaw)*dy
        y = -np.sin(yaw)*dx + np.cos(yaw)*dy
        assert not np.any((np.abs(x) < .341) & (np.abs(y) < .266))
    assert min(samples) > .2
    assert samples[0] < .7 and state[0, 0] > .7


def test_reverse_seed_turns_toward_its_selected_bypass_side():
    core = planner()
    state = np.zeros((3, 1))
    ref = np.vstack((np.linspace(0., -2., core.T + 1),
                     np.zeros(core.T + 1), np.zeros(core.T + 1)))
    _, controls, _, _ = core._avoidance_seed(
        state, ref, np.full(core.T, -.3), side=1, reverse_first=False)
    rollout = core._rollout_controls(state, controls)
    assert rollout[1, -1] > 0.


from r1_neupan_integration.command_stabilizer import GearTransitionConfig, GearTransitionGate


def test_closed_loop_bypass_with_real_gear_transitions():
    core = planner()
    points = np.vstack((np.full(11, 1.), np.linspace(-.32, .32, 11)))
    state = np.zeros((3, 1))
    velocity = np.zeros((2, 1))
    gate = GearTransitionGate(GearTransitionConfig(
        mismatch_deadband_mps=.025, confirm_cycles=5,
        opposite_direction_commit_cycles=4, stopped_speed_mps=.015,
        stop_timeout_sec=2.0))
    gear = 1
    transitions = 0
    peak_lateral = 0.
    for cycle in range(120):
        action, info = core(state, points, measured_velocity=velocity)
        if info['stop']:
            gate.reset()
            command = np.zeros((2, 1))
        else:
            decision = gate.decide(
                linear_x=float(action[0, 0]), angular_z=float(action[1, 0]),
                active_gear=gear, observed_linear_x=float(velocity[0, 0]),
                odom_fresh=True, now=cycle*.1)
            command = np.array([[decision.linear_x], [decision.angular_z]])
            if decision.request_gear is not None:
                gear = decision.request_gear
                transitions += 1
                previous = (core.preferred_avoidance_side,
                            core.preferred_avoidance_mode, core.candidate_search_cursor)
                core.set_initial_path([np.array([[x], [0.], [0.], [float(gear)]])
                                       for x in np.linspace(0., 4., 41)])
                core.reset()
                (core.preferred_avoidance_side, core.preferred_avoidance_mode,
                 core.candidate_search_cursor) = previous
        velocity = command
        state = core.ipath.motion_predict_model(state, velocity, core.robot.L, .1)
        x,y,yaw = state[:, 0]
        dx,dy = points[0]-x,points[1]-y
        local_x = np.cos(yaw)*dx + np.sin(yaw)*dy
        local_y = -np.sin(yaw)*dx + np.cos(yaw)*dy
        assert not np.any((np.abs(local_x)<.341) & (np.abs(local_y)<.266)), cycle
        peak_lateral = max(peak_lateral, abs(y))
    assert state[0, 0] > 2.0, state.ravel()
    assert peak_lateral > .3
    assert transitions <= 4

def test_planner_checkpoint_restores_avoidance_direction_and_search():
    from r1_neupan_integration.n1_15_whole_core import _planner_exact_state, _restore_planner_state
    core = planner()
    core.preferred_avoidance_side = -1
    core.preferred_avoidance_mode = 'retreat'
    core.candidate_search_cursor = 3
    core.motion_intent = [-1, 1]
    core.last_valid_avoidance_seed = (-1, "retreat")
    core.cur_vel_array[:, 0] = [-.12, .2]
    snapshot = _planner_exact_state(core)
    core.reset()
    _restore_planner_state(core, snapshot)
    assert core.preferred_avoidance_side == -1
    assert core.preferred_avoidance_mode == 'retreat'
    assert core.candidate_search_cursor == 3
    assert core.motion_intent == [-1, 1]
    assert core.last_valid_avoidance_seed == (-1, "retreat")
    np.testing.assert_allclose(core.cur_vel_array[:, 0], [-.12, .2])

def test_reverse_path_bypasses_obstacle_without_intersection():
    core = planner()
    core.set_initial_path([np.array([[x], [0.], [0.], [-1.]]) for x in np.linspace(0., -4., 41)])
    points = np.vstack((np.full(11, -1.), np.linspace(-.32, .32, 11)))
    state = np.zeros((3, 1))
    action, info = core(state, points, measured_velocity=np.zeros((2, 1)))
    assert not info['stop']
    from r1_neupan_integration.n1_15_whole_core import _planner_semantics
    trace = _planner_semantics(core)
    for name in ('dune_selected_points_map_xy', 'nrmp_selected_points_map_xy'):
        selected = np.asarray(trace[name])
        assert selected.ndim == 2 and selected.shape[1] == 2 and len(selected) > 0
        assert np.allclose(selected[:, 0], -1.)  # the reverse wall survived selection
    states = core._rollout_controls(state, info['vel_tensor'].detach().numpy(), subdivisions=3)
    # The one-horizon prediction should begin the bypass. The actual
    # receding-horizon controller is checked through completion below; with
    # .25 m desired clearance its first horizon need not finish the maneuver.
    assert states[0, -1] < -.5
    assert np.max(np.abs(states[1])) > .25
    for x, y, yaw in states.T:
        dx, dy = points[0]-x, points[1]-y
        local_x = np.cos(yaw)*dx + np.sin(yaw)*dy
        local_y = -np.sin(yaw)*dx + np.cos(yaw)*dy
        assert not np.any((np.abs(local_x)<.341) & (np.abs(local_y)<.266))


def test_reverse_wall_bypass_completes_with_replanning():
    core = planner()
    core.set_initial_path([np.array([[x], [0.], [0.], [-1.]])
                           for x in np.linspace(0., -4., 41)])
    wall = np.vstack((np.full(11, -1.), np.linspace(-.32, .32, 11)))
    state = np.zeros((3, 1))
    velocity = np.zeros((2, 1))
    for _ in range(80):
        action, info = core(state, wall, measured_velocity=velocity)
        assert not info["stop"]
        velocity[0, 0] += np.clip(action[0, 0] - velocity[0, 0], -.04, .03)
        velocity[1, 0] += np.clip(action[1, 0] - velocity[1, 0], -.08, .06)
        state = core.ipath.motion_predict_model(state, velocity, core.robot.L, .1)
        dx, dy = wall[0] - state[0, 0], wall[1] - state[1, 0]
        yaw = state[2, 0]
        local_x = np.cos(yaw)*dx + np.sin(yaw)*dy
        local_y = -np.sin(yaw)*dx + np.cos(yaw)*dy
        assert not np.any((np.abs(local_x) < .341) & (np.abs(local_y) < .266))
    assert state[0, 0] < -1.1
    assert abs(state[1, 0]) > .3


def test_continuation_scene_uses_scan_time_pose_without_warping_points():
    from r1_neupan_integration.trajectory_scene import project_scan_to_map
    local=np.array([[-.5,-.5],[0.,.2]])
    scan_pose=np.array([1.,2.,np.pi/2]);current_pose=np.array([1.3,2.1,np.pi/2])
    state,world=project_scan_to_map(local,scan_pose,current_pose)
    np.testing.assert_allclose(world,np.array([[1.,.8],[1.5,1.5]]),atol=1e-12)
    np.testing.assert_allclose(state[:,0],current_pose)
    np.testing.assert_allclose(np.linalg.norm(world[:,0]-world[:,1]),.2,atol=1e-12)
    with pytest.raises(ValueError):project_scan_to_map(local,scan_pose,[np.nan,0.,0.])


def test_time_aligned_scene_rejects_stale_or_mismatched_transforms():
    from r1_neupan_integration.trajectory_scene import make_time_aligned_scene
    points=np.array([[-.5],[0.]])
    def tf(stamp):return (1.,2.,0.,10.) if stamp is not None else (1.2,2.,0.,10.1)
    args=dict(local_points=points,scan_stamp_sec=10.,scan_received_monotonic=99.9,
              ros_now_sec=10.12,monotonic_now=100.,input_timeout=.5,lookup_pose=tf)
    scene=make_time_aligned_scene(**args)
    assert scene is not None
    np.testing.assert_allclose(scene['points'],[[.5],[2.]])
    np.testing.assert_allclose(scene['state'][:,0],[1.2,2.,0.])
    assert scene['pose_received_monotonic']==pytest.approx(99.98)
    assert make_time_aligned_scene(**dict(args,scan_stamp_sec=9.)) is None
    assert make_time_aligned_scene(**dict(args,lookup_pose=lambda stamp:(1.,2.,0.,9.))) is None
    assert make_time_aligned_scene(**dict(args,lookup_pose=lambda stamp:(1.,2.,0.,10. if stamp else 9.))) is None
    assert make_time_aligned_scene(**dict(args,scan_received_monotonic=99.)) is None


def test_continuation_rechecks_new_rear_wall_and_does_not_renew_horizon():
    core=planner();state=np.zeros((3,1))
    controls=np.vstack((np.full(4,-.2),np.zeros(4)))
    clear=np.vstack((np.full(11,-2.),np.linspace(-.4,.4,11)))
    wall=np.vstack((np.full(11,-.43),np.linspace(-.4,.4,11)))
    accepted=core.validate_remaining_trajectory(state,controls,.1,clear)
    assert accepted is not None and np.allclose(accepted[0],[-.2,0.])
    assert core.validate_remaining_trajectory(state,controls,.1,wall) is None
    assert core.validate_remaining_trajectory(state,controls,1.0,clear) is None
    assert core.validate_remaining_trajectory(state,controls,.1,None) is None


def test_terminal_continuation_rechecks_the_beam_surface_envelope():
    core = planner()
    core.set_dynamic_geometry([], chassis_height=(-.08, .25))
    state = np.zeros((3, 1))
    points = np.array([[.39], [0.]])
    controls = np.array([[.15] * 3, [0.] * 3])
    scene = dict(duration_sec=.25, point_heights=np.array([.2]), with_reason=True)
    action, outcome = core.validate_remaining_trajectory(state, controls, 0., points, **scene)
    assert action is not None and outcome == "validated"
    witness = {}
    covered = np.array([[0.], [.02], [0.]])
    action, outcome = core.validate_remaining_trajectory(
        state, controls, 0., points, **scene, point_error=covered, witness_out=witness)
    assert action is None and outcome == "obstacle_conflict"
    assert witness["point_index"] == 0


def test_terminal_continuation_shares_the_planner_pose_and_timing_margin():
    core = planner()
    core.set_dynamic_geometry([], chassis_height=(-.08, .25))
    state = np.zeros((3, 1))
    controls = np.array([[.15], [0.]])
    points = np.array([[.392], [0.]])
    heights = np.array([.2])
    scope = np.zeros(1, dtype=np.uint8)
    edge = np.array([[.004], [0.], [0.]])
    reach = np.linalg.norm(core.robot.vertices, axis=0).max()
    _, _, margin, _ = core._goal_recovery_sweep(state, controls, (points, None, heights, scope),
                                              reach, point_error=edge)
    witness = {}
    action, reason = core.validate_remaining_trajectory(
        state, controls, 0., points, duration_sec=.25, point_heights=heights,
        point_scope=scope, point_error=edge, terminal=True, with_reason=True, witness_out=witness)
    assert margin == pytest.approx(-.01336, abs=1.e-4)
    assert action is None and reason == "obstacle_conflict"
    assert witness["terminal_margin_m"] == pytest.approx(margin)


def test_terminal_stop_window_rejects_a_candidate_that_would_turn_past_tolerance():
    core = planner()
    goal = np.array([[.30], [0.], [0.]])
    scene = (None, None, None, None)
    reach = np.linalg.norm(core.robot.vertices, axis=0).max()
    tolerances = (.15, np.pi / 12.)
    for yaw, angular, expected in ((0., .07, True), (.13, .20, False)):
        start = np.array([[0.], [0.], [yaw]])
        controls = np.array([[.35, .35, .275, .2, .125, .05, 0.],
                             [angular, angular, angular - .10, -.05, -.1, -.1, 0.]])
        dense, _, _, _ = core._goal_recovery_sweep(start, controls, scene, reach)
        metrics = core._terminal_stop_window(dense, controls, goal, tolerances, scene, reach, None)
        assert (metrics is not None) is expected


def test_terminal_prefix_skips_an_isolated_forward_pulse():
    core = planner()
    state = np.zeros((3, 1))
    goal = np.array([[.32], [0.], [1.]])
    measured = np.array([[0.], [.24]])
    remaining = np.array([[.075, 0.], [.20, .18]])
    reach = np.linalg.norm(core.robot.vertices, axis=0).max()
    scene = (None, None, None, None)
    setup = (state, goal, measured, scene, reach, None, {"gear": 1.}, remaining)
    result = core._goal_recovery_observed_prefix(*setup, lambda _: True, (.15, np.pi / 12.))
    assert result is not None
    assert result[1][:, 0].tolist() == pytest.approx([0., .20])
    assert core._goal_recovery_observed_prefix(*setup, lambda _: False, (.15, np.pi / 12.)) is None


def test_terminal_handoff_advances_with_the_previous_output_and_drive_limits():
    core = planner()
    state = np.zeros((3, 1))
    start, velocity = core._terminal_handoff_prediction(state, [[.2], [0.]], (.30, 0., .05, .10))
    assert velocity[:, 0] == pytest.approx([.24, 0.])
    assert start[:, 0] == pytest.approx([.032, 0., 0.])


def test_terminal_stop_window_accounts_for_a_delayed_zero_command():
    core = planner()
    state = np.array([[0.], [0.], [.218]])
    goal = np.zeros((3, 1))
    controls = np.array([[0., 0., 0.], [.07, 0., 0.]])
    reach = np.linalg.norm(core.robot.vertices, axis=0).max()
    scene = (None, None, None, None)
    dense, _, _, _ = core._goal_recovery_sweep(state, controls, scene, reach)
    args = (dense, controls, goal, (.15, np.pi / 12.), scene, reach, None)
    assert core._terminal_stop_window(*args) is not None
    assert core._terminal_stop_window(*args, stop_latency=.10) is None


def test_terminal_continuation_only_certifies_a_prefix_with_room_to_brake():
    from r1_neupan_integration.trajectory_continuation import TrajectoryContinuation
    core = planner()
    core.set_dynamic_geometry([], chassis_height=(-.08, .25))
    validation = TrajectoryContinuation(core, clock=lambda: 0.)
    controls = np.array([[.2] * 4, [0.] * 4])
    reference = np.array([[0., .05, .10, .15, .20], [0.] * 5, [0.] * 5])
    validation.install(context=("task",), request_id=1, scan_counter=1, started_monotonic=10.,
                       controls=controls, reference_states=reference)
    options = dict(context=("task",), scan_counter=2, scan_received_monotonic=10.249,
                   pose_received_monotonic=10.249, now=10.25, input_timeout=.75,
                   state=reference[:, 1:2], points=np.array([[.558], [0.]]),
                   measured_velocity=controls[:, 0], terminal=True, point_heights=np.array([.20]))
    proof, reason = validation.validate_detailed(**options)
    assert reason == "validated"
    assert proof is not None and proof.phase_valid_until == pytest.approx(10.50)
    assert proof.linear_x == pytest.approx(.2)
    _, reason = validation.validate_detailed(**{**options, "scan_counter": 3,
                                                "points": np.array([[.552], [0.]])})
    assert reason == "obstacle_conflict"
    _, reason = validation.validate_detailed(**{**options, "scan_counter": 4,
                                                "measured_velocity": np.array([.2, .25])})
    assert reason == "motion_phase_unverified"


def test_continuation_rollout_uses_remaining_fraction_of_first_knot():
    from unittest.mock import patch
    core=planner();state=np.zeros((3,1))
    controls=np.array([[.2,-.2],[0.,0.]])
    points=np.array([[2.],[2.]])
    with patch.object(core,'_candidate_distances',return_value=np.ones((7,1))) as distances:
        result=core.validate_remaining_trajectory(state,controls,.1,points)
    assert result is not None
    states=distances.call_args.args[0]
    times=distances.call_args.kwargs['sample_times']
    assert times[3]==pytest.approx(.15) and times[-1]==pytest.approx(.4)
    assert states[0,3]==pytest.approx(.03)  # .2 m/s for .15 s, not .25 s
    assert states[0,-1]==pytest.approx(-.02)


def test_continuation_checks_only_the_certified_freshness_period():
    from unittest.mock import patch
    core=planner();state=np.zeros((3,1))
    controls=np.array([[.2,-.2,-.2],[0.,0.,0.]])
    points=np.array([[2.],[2.]])
    def distances(states, points, velocities, **kwargs):
        times=kwargs["sample_times"]
        # A later hypothetical obstacle must not veto this shorter grant.
        return np.where(times[:,None] > .30, -.1, 1.)
    with patch.object(core,"_candidate_distances",side_effect=distances) as checked:
        assert core.validate_remaining_trajectory(state,controls,.1,points,duration_sec=.2) is not None
        assert checked.call_args.kwargs["sample_times"][-1] == pytest.approx(.2)
        assert core.validate_remaining_trajectory(state,controls,.1,points) is None


def test_continuation_requires_new_fresh_scan_and_live_task_identity():
    from r1_neupan_integration.trajectory_continuation import TrajectoryContinuation
    core=planner();clock=lambda:100.0
    gate=TrajectoryContinuation(core,clock=clock)
    context=('authority','controller','attempt',3,4,'worker',7)
    state=np.zeros((3,1));controls=np.vstack((np.full(4,-.2),np.zeros(4)))
    clear=np.vstack((np.full(11,-2.),np.linspace(-.4,.4,11)))
    wall=np.vstack((np.full(11,-.43),np.linspace(-.4,.4,11)))
    gate.install(context=context,request_id=9,scan_counter=10,started_monotonic=99.8,controls=controls)
    args=dict(context=context,scan_counter=11,scan_received_monotonic=99.98,
              pose_received_monotonic=99.99,now=100.,input_timeout=.4,state=state,points=clear)
    accepted=gate.validate(**args)
    assert accepted is not None and accepted.plan_request_id==9 and accepted.validation_scan_counter==11
    assert accepted.plan_started_monotonic==99.8 and accepted.scan_received_monotonic==99.98
    assert gate.validate(**args) is None  # duplicate is never a new observation
    assert gate.validate(**dict(args,scan_counter=12,context=('other-attempt',))) is None
    assert gate.validate(**dict(args,scan_counter=12,points=wall)) is None
    assert gate.validate(**dict(args,scan_counter=13,scan_received_monotonic=99.0)) is None
    assert gate.validate(**dict(args,scan_counter=13,pose_received_monotonic=99.0)) is None
    gate.clear()
    assert gate.validate(**dict(args,scan_counter=13)) is None


def test_continuation_does_not_launder_slow_validation_or_cross_knot():
    from r1_neupan_integration.trajectory_continuation import TrajectoryContinuation
    from types import SimpleNamespace
    context=('attempt',)
    model=SimpleNamespace(dt=.25,validate_remaining_trajectory=lambda *args,**kwargs:((np.array([.2,0.]),.1),"validated"))
    controls=np.vstack((np.full(4,.2),np.zeros(4)))
    def attempt(*,plan_started,scan_received,input_timeout,duration):
        ticks=iter((1.,1.+duration))
        g=TrajectoryContinuation(model,clock=lambda:next(ticks))
        g.install(context=context,request_id=1,scan_counter=1,started_monotonic=plan_started,controls=controls)
        return g.validate(context=context,scan_counter=2,scan_received_monotonic=scan_received,
                          pose_received_monotonic=scan_received,now=100.,input_timeout=input_timeout,
                          state=np.zeros((3,1)),points=np.empty((2,0)))
    # Crossing a knot during successful validation is not a failure: the
    # proof covers the remaining certified freshness period.
    assert attempt(plan_started=99.76,scan_received=99.99,input_timeout=.5,duration=.02) is not None
    assert attempt(plan_started=99.9,scan_received=99.85,input_timeout=.2,duration=.06) is None
    accepted=attempt(plan_started=99.9,scan_received=99.95,input_timeout=.2,duration=.02)
    assert accepted is not None and accepted.validated_monotonic==pytest.approx(100.02)


def test_continuation_cancelled_during_validation_cannot_publish():
    import threading
    from r1_neupan_integration.trajectory_continuation import TrajectoryContinuation
    from types import SimpleNamespace
    entered=threading.Event();release=threading.Event();results=[]
    def validate(*args,**kwargs):
        entered.set();assert release.wait(2.)
        return (np.array([.2,0.]),.1),"validated"
    gate=TrajectoryContinuation(SimpleNamespace(dt=.25,validate_remaining_trajectory=validate),clock=lambda:100.)
    gate.install(context=('old',),request_id=1,scan_counter=1,started_monotonic=99.9,
                 controls=np.vstack((np.full(4,.2),np.zeros(4))))
    def run():
        results.append(gate.validate(context=('old',),scan_counter=2,scan_received_monotonic=99.99,
            pose_received_monotonic=99.99,now=100.,input_timeout=.5,
            state=np.zeros((3,1)),points=np.empty((2,0))))
    thread=threading.Thread(target=run);thread.start();assert entered.wait(2.)
    gate.clear();release.set();thread.join(2.)
    assert not thread.is_alive() and results==[None]


def test_continuation_proof_keeps_original_source_and_fresh_scan_times():
    from r1_neupan_integration.trajectory_continuation import (
        Continuation, make_trajectory_proof, make_trajectory_rejection)
    source={'schema':'r1_neupan_planner_source_v2','authority_boot_id':'authority',
        'controller_boot_id':'controller','navigation_attempt_id':'attempt','worker_boot_id':'worker',
        'worker_generation':7,'path_version':1,'goal_version':0,'request_id':1,'cycle_id':1,
        'scan_counter':1,'finite':True,'scan_receive_monotonic':99.9,'request_dispatched_monotonic':99.92,
        'worker_solve_end_monotonic':99.98,'planner_result_monotonic':100.,
        'command':{'linear_x':.1,'angular_z':.2}}
    context=('authority','controller','attempt','worker',7,1,0)
    c=Continuation(context,1,2,100.,100.28,100.28,100.3,100.31,.15,-.1,.05)
    p=make_trajectory_proof(source,c,1,100.32)
    assert p['plan_started_monotonic']==source['planner_result_monotonic']
    assert p['scan_receive_monotonic']==100.28 and p['validation_started_monotonic']==100.3
    assert p['command']=={'linear_x':.15,'angular_z':-.1}
    with pytest.raises(ValueError):make_trajectory_proof(source,c,1,100.30)
    with pytest.raises(ValueError):make_trajectory_proof(dict(source,request_id=2),c,1,100.32)
    event={'result':None,'scan_counter':3,'scan_receive_monotonic':100.34,
        'pose_receive_monotonic':100.34,'validation_started_monotonic':100.35,
        'validated_monotonic':100.36}
    rejection=make_trajectory_rejection(source,event,2,100.37)
    assert rejection['valid'] is False and rejection['scan_counter']==3
    with pytest.raises(ValueError):make_trajectory_rejection(source,dict(event,scan_counter=1),2,100.37)


def test_reverse_motion_near_rear_wall_recovers_without_body_crossing():
    # The current rearward velocity cannot reverse instantaneously. Verify
    # the actual optimized rollout, not merely its first command.
    core=planner()
    state=np.zeros((3,1)); measured=np.array([[-.2],[0.]])
    wall=np.vstack((np.full(41,-.43),np.linspace(-.5,.5,41)))
    action,info=core(state,wall,measured_velocity=measured)
    assert not info['stop'] and np.isfinite(action).all()
    controls=info['vel_tensor'].detach().numpy()
    dense=core._rollout_controls(state,controls,subdivisions=3)
    assert dense[0,-1] > 0.
    for x,y,yaw in dense.T:
        dx,dy=wall[0]-x,wall[1]-y
        local_x=np.cos(yaw)*dx+np.sin(yaw)*dy
        local_y=-np.sin(yaw)*dx+np.cos(yaw)*dy
        assert not np.any((np.abs(local_x)<.341)&(np.abs(local_y)<.266))
    from r1_neupan_integration.n1_15_whole_core import _planner_semantics
    tracking = info.get("route_tracking") or {}
    if tracking.get("decision") == "brake_and_rejoin":
        # The swept recovery reads the measured wall directly instead of a
        # DUNE sample. Its clearance must include the rearward braking arc.
        upper = .43 - .341
        assert 0. < tracking["checked_clearance_m"] <= upper
    else:
        trace = _planner_semantics(core)
        assert any(np.isclose(p[0], -.43) for p in trace['dune_selected_points_map_xy'])
        assert any(np.isclose(p[0], -.43) for p in trace['nrmp_selected_points_map_xy'])


def test_escape_feasibility_requires_improvement_without_new_overlap():
    classify = neupan._candidate_feasibility
    escaping = np.array([[-.05, .10], [-.04, .08], [-.01, .03]], dtype=np.float32)
    assert classify(escaping)[:2] == (True, True)
    worsens = np.array([[-.05, .10], [-.06, .08], [-.01, .03]], dtype=np.float32)
    assert classify(worsens)[:2] == (False, False)
    new_overlap = np.array([[-.05, .10], [-.04, -.01], [-.01, .03]], dtype=np.float32)
    assert classify(new_overlap)[:2] == (False, False)
    stationary = np.array([[-.05, .10], [-.05, .10], [-.05, .10]], dtype=np.float32)
    assert classify(stationary)[:2] == (False, False)
    masked_worsening = np.array([[-.10, -.10], [-.19, 0.], [-.19, 0.]], dtype=np.float32)
    assert classify(masked_worsening)[:2] == (False, False)


def test_projected_initial_overlap_can_escape_in_real_solver():
    core = planner()
    points = np.array([[.2185, .2185, .2247, .2247, .1901, .1901, 2.],
                       [.33, .2625, .3331, .2656, .3227, .2552, 2.]])
    state = np.zeros((3, 1))
    action, info = core(state, points, measured_velocity=np.zeros((2, 1)))
    assert not info['stop'], info
    assert np.linalg.norm(action) > 0.01
    selected = next(candidate for candidate in info['avoidance_candidates'] if candidate['selected'])
    assert selected['initial_minimum'] < 0.0
    assert selected['feasible'] and selected['escaping']
    assert selected['final_penetration'] < selected['initial_penetration']
    controls = info['vel_tensor'].detach().numpy()
    dense = core._rollout_controls(state, controls, subdivisions=3)
    assert core._candidate_feasibility(core._candidate_distances(dense, points, sample_dt=core.dt/3))[0]


def test_reverse_warm_start_can_recover_forward_and_compares_both_seeds():
    core = planner()
    core.cur_vel_array[0, :] = -.12
    # Close enough to exercise avoidance but offset so a forward route exists.
    points = np.vstack((np.full(11, 1.), np.linspace(.1, .74, 11)))
    action, info = core(np.zeros((3,1)), points, measured_velocity=np.zeros((2,1)))
    modes = {c["seed_mode"] for c in info["avoidance_candidates"]}
    assert {"forward", "reverse"} <= modes
    assert not info["stop"]
    assert action[0,0] > 0, (action, info["avoidance_candidates"])


def test_control_continuity_prefers_first_command_and_allows_necessary_reversal():
    from neupan.neupan import _continuity_penalty
    intent = [1, -1]
    stable = np.array([[.08, .1, .1], [-.08, -.1, -.1]])
    retreat_first = np.array([[-.075, .15, .2], [.075, -.15, -.2]])
    assert 1.05 + _continuity_penalty(stable, intent, .1) < 1.0 + _continuity_penalty(retreat_first, intent, .1)
    # When only the opposite direction is feasible, its finite penalty cannot veto it.
    assert np.isfinite(_continuity_penalty(retreat_first, intent, .1))


def test_route_refresh_accepts_resampling_but_detects_gear_change():
    from r1_neupan_integration.n1_15_whole_core import _route_direction_matches
    def path(xs, gears):
        return np.array([xs, np.zeros(len(xs)), np.zeros(len(xs)), gears])
    old = path([0, 1], [1, 1])
    assert _route_direction_matches(old, path([0, .4, 1], [1, 1, 1]))
    assert not _route_direction_matches(old, path([0, .4, 1], [-1, -1, -1]))
    assert not _route_direction_matches(np.empty((0, 0)), old)


def test_clear_original_route_beats_cached_reverse_detour():
    core = planner()
    core.set_dynamic_geometry([[[.49, -.40], [.70, -.40], [.70, -.31], [.49, -.31]]])
    core.preferred_avoidance_side = -1
    core.preferred_avoidance_mode = 'reverse'
    core.last_valid_avoidance_seed = (-1, 'reverse')
    x = np.linspace(.58, 2.35, 14)
    points = np.vstack((np.r_[x, x + .19], np.r_[np.full_like(x, .58), np.full_like(x, -.70)]))
    state = np.zeros((3, 1))
    action, info = core(state, points, measured_velocity=np.array([[.15], [0.]]))
    trajectory = core._rollout_controls(state, info['vel_tensor'].detach().cpu().numpy(), subdivisions=3)
    assert not info['stop'] and action[0, 0] > 0
    assert np.max(np.abs(trajectory[1])) < .08
    assert info['avoidance_candidates'][0]['side'] == 0
    assert info['avoidance_candidates'][0]['selected']
    assert info['avoidance_candidates'][0]['min_distance'] > .19


def test_articulated_corridor_follows_the_route_through_replanning():
    core = planner()
    core.set_dynamic_geometry([[[.49, -.40], [.70, -.40], [.70, -.31], [.49, -.31]]])
    core.preferred_avoidance_side = -1
    core.preferred_avoidance_mode = 'reverse'
    core.last_valid_avoidance_seed = (-1, 'reverse')
    x = np.linspace(.58, 2.35, 14)
    points = np.vstack((np.r_[x, x + .19], np.r_[np.full_like(x, .58), np.full_like(x, -.70)]))
    state = np.zeros((3, 1))
    velocity = np.array([[.15], [0.]])
    for _ in range(25):
        action, info = core(state, points, measured_velocity=velocity)
        assert not info['stop'] and action[0, 0] > .01
        sweep = core._rollout_controls(state, action, subdivisions=3)
        assert np.max(np.abs(sweep[1])) < .08
        assert np.min(core._candidate_distances(sweep, points, None)) > .19
        state, velocity = sweep[:, -1:], action
        if state[0, 0] >= 2.8:
            break
    assert state[0, 0] >= 2.8


def test_retreat_is_not_progress_if_it_leads_back_to_the_same_wall():
    core = planner()
    state = np.zeros((3, 1))
    controls = torch.zeros((2, core.T))
    controls[0] = -.1
    points = np.vstack((np.full(11, .63), np.linspace(-.32, .32, 11)))
    scene = (points, None, None, None)
    end = np.array([4., 0.])
    tangent = np.array([1., 0.])
    baseline = core._forward_reach(state, end, 1, tangent, .7, *scene)
    candidate = {'result': (None, controls, None)}
    assert core._checked_route_retreat(
        candidate, state, 1, tangent, end, .7, np.zeros((2, 1)), scene, baseline) is None


def test_elapsed_search_budget_returns_first_checked_trial_and_defers_alternatives():
    core = planner()
    core.set_dynamic_geometry([])
    state = np.zeros((3, 1))
    still = np.zeros((2, 1))
    wall = np.vstack((np.full(21, .45), np.linspace(-.7, .7, 21)))
    action, info = core(state, wall, measured_velocity=still, search_deadline=0.)
    assert len(info["avoidance_candidates"]) == 1
    # A wall that closes this first hypothesis must not become a wider
    # multi-candidate search on the old scan.
    assert info["candidate_search_deferred"]
    assert np.linalg.norm(action) < .015
    before = core.candidate_search_cursor
    _, info = core(state, wall, measured_velocity=still, search_deadline=0.)
    assert len(info["avoidance_candidates"]) == 1
    assert info["avoidance_candidates"][0]["seed_mode"] is not None
    assert core.candidate_search_cursor > before


@pytest.mark.parametrize("gear,speed", [(1., .35), (-1., -.25)])
def test_terminal_reference_plans_braking_on_the_global_route(gear, speed):
    core = planner()
    core.set_dynamic_geometry([])
    core.set_initial_path([np.array([[gear * x], [0.], [0.], [gear]])
                           for x in np.linspace(0., 4., 41)])
    core.ipath.point_index = 37
    state = np.array([[gear * 3.955], [0.], [0.]])
    observed = np.array([[gear * 3.80], [0.], [0.]])
    measured = np.array([[speed], [0.]])
    _, _, reference, target_speed = core.ipath.generate_nom_ref_state(
        state, np.repeat(measured, core.T, axis=1), core.ref_speed, measured)
    assert target_speed[0] * gear < .15
    assert np.max(reference[0] * gear) <= 4. + 1.e-9
    action, info = core(state, np.array([[4.], [2.]]), measured_velocity=measured,
                        observed_state=observed)
    assert not info["stop"] and not info["arrive"]
    assert 0. < action[0, 0] * gear <= abs(speed) - .07


def test_route_clearance_below_comfort_distance_does_not_force_a_detour():
    core = planner()
    core.set_dynamic_geometry([])
    core.last_valid_avoidance_seed = (1, "reverse")
    core.preferred_avoidance_side, core.preferred_avoidance_mode = 1, "reverse"
    x = np.linspace(.35, 2.8, 26)
    scene = np.vstack((np.tile(x, 2), np.repeat([.37, -.37], x.size)))
    state = np.zeros((3, 1))
    action, info = core(state, scene, measured_velocity=np.array([[.15], [0.]]))
    tracking = info["route_tracking"]
    assert 0. < tracking["reference_clearance_m"] < .15
    assert tracking["decision"] == "follow_reference"
    assert action[0, 0] > .15 and abs(action[1, 0]) < .005
    assert len(info["avoidance_candidates"]) == 1
    assert info["avoidance_candidates"][0]["verified_route_tracking"]


def test_along_route_prefix_stays_straight_until_the_turn_anchor(monkeypatch):
    core = planner()
    core.set_dynamic_geometry([])
    core.set_initial_path([
        *[np.array([[x], [0.], [0.], [1.]]) for x in np.linspace(0., 1.1, 23)],
        np.array([[1.1], [0.], [np.pi / 2], [1.]]),
        *[np.array([[1.1], [y], [np.pi / 2], [1.]]) for y in np.linspace(.1, 2., 20)],
    ])
    state = np.array([[.58], [0.], [0.]])
    measured = np.array([[.22], [0.]])
    x = np.linspace(0., 1.15, 24)
    scene = np.vstack((np.tile(x, 2), np.repeat([.32, -.32], x.size)))

    def unexpected_search(*args, **kwargs):
        raise AssertionError("a verified straight exit should not open the bypass search")

    monkeypatch.setattr(core, "_solve_candidates", unexpected_search)
    action, info = core(state, scene, measured_velocity=measured, observed_state=state)
    assert info["route_tracking"]["tracking_prefix"]
    assert action[0, 0] > 0. and abs(action[1, 0]) < 1.e-6
    trajectory = info["state_tensor"].detach().cpu().numpy()
    controls = info["vel_tensor"].detach().cpu().numpy()
    assert np.max(trajectory[0]) <= 1.1 + 1.e-5
    assert np.max(np.abs(trajectory[1])) < 1.e-5
    assert min(controls[0]) >= -1.e-5


def test_short_route_endpoint_does_not_amplify_a_small_lateral_error():
    core = planner()
    reference = np.array([[.80, .90, 1.00], [0., 0., 0.], [0., 0., 0.]])
    state = np.array([[.96], [.012], [0.]])
    measured = np.array([[.08], [0.]])
    controls = core._reference_controls(state, reference, np.array([.2, .15]), measured, core.T)
    assert controls[0, 0] > 0.
    assert -.10 < controls[1, 0] < 0.
    assert np.all(controls[0] >= -1.e-8)


def test_route_prefix_checks_live_wall_before_allowing_motion():
    core = planner()
    core.set_dynamic_geometry([])
    state = np.zeros((3, 1))
    wall = np.vstack((np.full(17, .8), np.linspace(-.65, .65, 17)))
    _, info = core(state, wall, measured_velocity=np.array([[.15], [0.]]))
    diagnostic = info["route_tracking"]
    assert not diagnostic.get("tracking_prefix")
    assert diagnostic["prefix_rejection"]["rejection"] == "swept_overlap"
    assert diagnostic["prefix_rejection"]["conflict_witness"]["signed_clearance"] < 0.

@pytest.mark.parametrize('gear,speed', [(1., .52), (-1., -.28)])
def test_approach_braking_uses_measured_velocity_and_sweeps_full_scene(gear, speed):
    core = planner()
    core.set_dynamic_geometry([])
    core.set_initial_path([np.array([[gear*x], [0.], [0.], [gear]])
                           for x in np.linspace(0., 1., 11)])
    measured = np.array([[speed], [0.]])
    speeds = np.zeros(core.T)
    speeds[:2] = gear * .1
    nominal = (None, None, None, speeds)
    state = np.zeros((3, 1))
    clear = (np.array([[3.], [3.]]), None, None, None)
    result = core._approach_braking_candidate(state, nominal, measured, clear)
    assert result is not None
    controls = result[1].detach().cpu().numpy()
    assert controls[0, 0] == pytest.approx(speed - gear * core.robot.acce_bound[0, 0])
    assert np.all(np.abs(np.diff(np.r_[speed, controls[0]])) <= core.robot.acce_bound[0, 0] + 1.e-6)
    blocked = (np.array([[gear*.40], [0.]]), None, None, None)
    assert core._approach_braking_candidate(state, nominal, measured, blocked) is None


def test_high_speed_before_turn_selects_swept_braking():
    core = planner()
    core.set_dynamic_geometry([])
    core.set_initial_path([
        *[np.array([[x], [0.], [0.], [1.]]) for x in np.linspace(0., 1., 21)],
        np.array([[1.], [0.], [.47], [1.]]),
        *[np.array([[1. + x*np.cos(.47)], [x*np.sin(.47)], [.47], [1.]])
          for x in np.linspace(.05, 1., 20)],
    ])
    state = np.array([[.78], [.18], [0.]])
    measured = np.array([[.52], [0.]])
    action, info = core(state, np.array([[3.], [3.]]), measured_velocity=measured,
                        observed_state=state)
    assert info['route_tracking']['decision'] == 'approach_braking'
    assert action[0, 0] == pytest.approx(.52 - core.robot.acce_bound[0, 0])


def test_fallback_cannot_accelerate_when_approaching_a_stop(monkeypatch):
    core = planner()
    core.set_dynamic_geometry([])
    core.set_initial_path([
        *[np.array([[x], [0.], [0.], [1.]]) for x in np.linspace(0., 1., 21)],
        np.array([[1.], [0.], [.47], [1.]]),
        np.array([[1.5], [.254], [.47], [1.]]),
    ])
    # Exercise the ordinary tracking / optimizer fallback after the dedicated
    # braking rollout could not be used.
    monkeypatch.setattr(core, '_approach_braking_candidate', lambda *args: None)
    state = np.array([[.78], [.18], [0.]])
    measured = np.array([[.52], [0.]])
    action, info = core(state, np.array([[3.], [3.]]), measured_velocity=measured,
                        observed_state=state)
    assert info['stop'] or action[0, 0] <= .52 - core.robot.acce_bound[0, 0] + 1.e-5


def test_detour_preference_survives_until_observed_rejoin():
    core = planner()
    core.preferred_avoidance_side, core.preferred_avoidance_mode = 1, 'forward'
    reference = np.array([[0., 1., 2.], [0., 0., 0.], [0., 0., 0.]])
    core._clear_avoidance_if_rejoined(np.array([[.8], [.2], [0.]]), reference)
    assert (core.preferred_avoidance_side, core.preferred_avoidance_mode) == (1, 'forward')
    core._clear_avoidance_if_rejoined(np.array([[1.], [.02], [0.]]), reference)
    assert (core.preferred_avoidance_side, core.preferred_avoidance_mode) == (0, None)



def test_passed_turn_requires_complete_turn_and_checked_forward_rejoin():
    core = planner()
    core.set_dynamic_geometry([])
    core.set_initial_path([
        *[np.array([[x], [0.], [0.], [1.]]) for x in np.linspace(0., 1., 21)],
        np.array([[1.], [0.], [.47], [1.]]),
        *[np.array([[1. + x*np.cos(.47)], [x*np.sin(.47)], [.47], [1.]])
          for x in np.linspace(.05, 3., 60)],
    ])
    core.ipath.point_index = 19
    state = np.array([[1.55], [0.], [0.]])
    still = np.zeros((2, 1))
    before = core.ipath.point_index
    blocked = (np.array([[1.55], [0.]]), None, None, None)
    assert core._recover_passed_turn(state, still, blocked) is None
    assert core.ipath.point_index == before
    clear = (np.array([[10.], [10.]]), None, None, None)
    assert core._recover_passed_turn(state, still, clear) is not None
    assert core.ipath._is_rotation(core.ipath.point_index)
    core.ipath.point_index = before
    import time
    action, info = core(state, clear[0], measured_velocity=still, observed_state=state,
                       search_deadline=time.monotonic() - 1.)
    assert info['passed_turn_status'] == 'search_budget'
    assert info['candidate_search_deferred']
    assert info['route_tracking']['decision'] == 'passed_turn_checked_prefix'
    assert action[1, 0] > 0.
    assert core.ipath.point_index == before
    downstream_wall = (np.vstack((np.full(15, 2.25), np.linspace(-.2, .8, 15))), None, None, None)
    assert core._recover_passed_turn(state, still, downstream_wall) is None
    assert core.ipath.point_index == before


def test_passed_turn_recovery_never_skips_opposite_turn_or_distant_knot():
    core = planner()
    core.set_dynamic_geometry([])
    path = [*[np.array([[x], [0.], [0.], [1.]]) for x in np.linspace(0., 1., 21)],
            np.array([[1.], [0.], [.47], [1.]]),
            np.array([[1.], [0.], [0.], [1.]]),
            np.array([[2.], [0.], [0.], [1.]])]
    core.set_initial_path(path)
    core.ipath.point_index = 19
    scene = (np.array([[10.], [10.]]), None, None, None)
    assert core._recover_passed_turn(np.array([[1.55], [0.], [0.]]), np.zeros((2, 1)), scene) is None
    assert core.ipath.point_index == 19
    core.ipath.point_index = 0
    assert core._recover_passed_turn(np.array([[1.55], [0.], [0.]]), np.zeros((2, 1)), scene) is None
    assert core.ipath.point_index == 0


def test_passed_turn_blocked_rejoin_stops_instead_of_returning_to_anchor():
    core = planner()
    core.set_dynamic_geometry([])
    core.set_initial_path([
        *[np.array([[x], [0.], [0.], [1.]]) for x in np.linspace(0., 1., 21)],
        np.array([[1.], [0.], [.47], [1.]]),
        *[np.array([[1. + x*np.cos(.47)], [x*np.sin(.47)], [.47], [1.]])
          for x in np.linspace(.05, 3., 60)],
    ])
    core.ipath.point_index = 19
    state = np.array([[1.55], [0.], [0.]])
    wall = np.vstack((np.full(15, 2.25), np.linspace(-.2, .8, 15)))
    action, info = core(state, wall, measured_velocity=np.zeros((2, 1)), observed_state=state)
    assert info['stop'] and info['stop_reason'] == 'passed_turn_rejoin_unverified'
    assert np.linalg.norm(action) == 0.

    core.ipath.point_index = 19
    measured = np.array([[-.17], [-.24]])
    action, info = core(state, wall, measured_velocity=measured, observed_state=state)
    assert info['route_tracking']['decision'] == 'passed_turn_braking'
    assert not info['stop']
    expected = np.minimum(0., measured + core.robot.acce_bound)
    np.testing.assert_allclose(action, expected, atol=1.e-6)


def test_turn_inside_requested_goal_disk_before_route_progress_is_complete():
    core = planner()
    core.set_dynamic_geometry([])
    state = np.array([[0.08], [0.], [0.]])
    goal = np.array([[0.], [0.], [np.pi / 2]])
    action, info = core(state, np.array([[10.], [10.]]), measured_velocity=np.zeros((2, 1)),
                        observed_state=state, completion_goal=goal,
                        completion_tolerances=(.15, np.pi / 12), completion_observed=True)
    assert not info['stop'] and not info['arrive']
    assert info['route_tracking']['decision'] == 'requested_goal_turn'
    assert abs(action[0, 0]) < 1.e-6 and action[1, 0] > 0.


def test_final_approach_keeps_one_direction_for_comparable_verified_candidates():
    from neupan.configuration import np_to_tensor
    core = planner()
    start = np.array([[3.65], [0.], [0.]])
    goal = np.array([[4.], [0.], [0.]])

    def candidate(end, linear, checked=True):
        rollout = np.array([[3.65] * (len(linear) - 1) + [end], [0.] * len(linear), [0.] * len(linear)])
        controls = np_to_tensor(np.array([linear, [0.] * len(linear)]))
        clearance = np_to_tensor(np.full((1, len(linear)), .2))
        return dict(feasible=True, full_sweep_checked=checked, result=(np_to_tensor(rollout), controls, clearance))

    straight = candidate(3.89, [.04, .1, .15, .1])
    shuttle = candidate(3.92, [-.04, -.04, .12, .15])
    closer_unchecked = candidate(4., [.04, .1, .15, .1], checked=False)
    assert core._prefer_final_approach([shuttle, straight, closer_unchecked], start, goal, (.15, .26), 1) == [straight]
    short = candidate(3.7, [.04, .1, .1, .05])
    assert core._prefer_final_approach([shuttle, short], start, goal, (.15, .26), 1) == [shuttle]


@pytest.mark.parametrize("amplitude", [.09, .14, .18])
def test_clear_curved_goal_keeps_moving_along_route_before_pivot(amplitude):
    core = planner()
    core.set_dynamic_geometry([])
    x = np.linspace(0., .45, 46)
    y = amplitude * np.sin(np.pi * x / .45)
    heading = np.arctan(amplitude * np.pi / .45 * np.cos(np.pi * x / .45))
    route = np.vstack((x, y, heading))
    goal = np.array([[.45], [0.], [-.40]])
    signed = np.vstack((np.column_stack((route, goal)), np.ones(x.size + 1)))
    core.set_initial_path([signed[:, i:i + 1] for i in range(signed.shape[1])])
    state = route[:, :1].copy()
    velocity = np.zeros((2, 1))
    far = np.array([[3.], [3.]])
    if amplitude == .14:
        action, info = core(state, far, measured_velocity=velocity, observed_state=state,
                            route_goal=goal, search_deadline=0.)
        assert info["goal_stop_rejection"] == "budget_exhausted"
        assert action[0, 0] > .02 and not info["stop"]
        core.reset()
    for cycle in range(60):
        action, info = core(state, far, measured_velocity=velocity, observed_state=state,
                            route_goal=goal)
        if cycle == 0:
            assert action[0, 0] > .02
        assert not info["stop"]
        assert np.linalg.norm(action) > 1.e-6
        state = core.ipath.motion_predict_model(state, action, core.robot.L, core.dt)
        velocity = action
        _, error = core._route_projection(state[:2], route)
        assert error[0] <= core.ipath.route_tracking_tolerance
        yaw_error = abs(core.ipath._angle_delta(float(state[2, 0]), float(goal[2, 0])))
        if np.linalg.norm(state[:2] - goal[:2]) <= .15 and yaw_error <= np.pi / 12:
            break
    else:
        pytest.fail(f"failed to complete the final pivot at {state.ravel()}")


def test_blocked_confirmation_counts_fresh_observations_of_the_same_conflict():
    core = planner()
    state = np.zeros((3, 1))
    still = np.zeros((2, 1))
    scene = (np.array([[1.], [0.]]), None, None, None)
    blocked = np.array([1., 0.])
    direction = np.array([1., 0.])
    for observation_id in (1, 1, 1, 2):
        assert core._blocked_route_candidate(state, still, scene, .001, blocked,
                                             direction, observation_id) is None
    moved = blocked + np.array([.10, 0.])
    for observation_id in (3, 4):
        assert core._blocked_route_candidate(state, still, scene, .001, moved,
                                             direction, observation_id) is None
    assert core._blocked_route_candidate(state, still, scene, .001, moved,
                                         direction, 5) is not None
    assert core._blocked_route_candidate(state, still, scene, .10, moved,
                                         direction, 6) is None
    assert core._blocked_route is None


def test_regular_terminal_handover_cannot_replace_a_clear_bowed_route_with_a_chord():
    from r1_neupan_integration.terminal_approach import follows_current_route

    core = planner()
    x = np.linspace(0., .42, 22)
    phase = 2. * np.pi * x / .42
    y = .065 * (1. - np.cos(phase))
    yaw = np.arctan(.065 * 2. * np.pi / .42 * np.sin(phase))
    route = np.vstack((x, y, yaw, np.ones(x.size)))
    core.set_initial_path([route[:, i:i + 1] for i in range(x.size)])
    state = route[:3, :1]
    chord = np.array([[0., .42], [0., 0.], [0., 0.], [1., 1.]])
    assert follows_current_route(core, state, route)
    assert not follows_current_route(core, state, chord)


@pytest.mark.parametrize('offset', [.08, .12, .149, .151])
def test_requested_goal_must_be_reached_independently_of_the_route_tail(offset):
    core = planner()
    core.set_initial_path([np.array([[x], [0.], [0.], [1.]])
                           for x in np.linspace(0., .33, 12)])
    state = np.array([[.33], [0.], [0.]])
    goal = np.array([[.33 + offset], [0.], [.6]])
    points = np.array([[2., -2., -2., 2.], [2., 2., -2., -2.]])
    previous = np.zeros((2, 1))
    options = dict(completion_goal=goal, completion_tolerances=(.15, np.pi / 12.))
    action, info = core(state, points, measured_velocity=previous, **options)
    assert not info['arrive'] and not np.any(action)
    if offset > .15:
        assert info['stop_reason'] == 'route_end_outside_requested_goal'
        return

    assert info['stop_reason'] == 'requested_goal_turn_unverified'
    for _ in range(24):
        action, info = core(state, points, measured_velocity=previous,
                            completion_observed=True, **options)
        previous = action
        if info['arrive']:
            break
        assert not info['stop'] and abs(action[0, 0]) < 1.e-7 and action[1, 0] > 0., info
        state[2, 0] += core.dt * action[1, 0]
    assert info['arrive'] and abs(state[2, 0] - goal[2, 0]) <= np.pi / 12.


def test_partial_observation_keeps_a_shorter_verified_translation():
    core = planner()
    core.set_dynamic_geometry([])
    state = np.zeros((3, 1))
    outer_points = np.array([[2., 2., -2., -2.], [2., -2., -2., 2.]])
    maximum_observed_arc = 1.1
    observed_arcs = []

    def observed(controls):
        dense = core._rollout_controls(state, controls, subdivisions=3)
        observed_arcs.append(float(dense[0, -1]))
        return observed_arcs[-1] <= maximum_observed_arc

    action, info = core(state, outer_points, measured_velocity=np.zeros((2, 1)),
                        observed_route_only=True, translation_observed=observed)
    assert not info['stop']
    assert action[0, 0] > 0.
    assert observed_arcs[0] > maximum_observed_arc >= observed_arcs[-1]
    assert info['vel_tensor'][0, -1].item() == pytest.approx(0., abs=1.e-5)


def test_goal_region_clearance_accounts_for_all_yaws_and_chassis_height():
    core = planner()
    core.set_dynamic_geometry([], chassis_height=(-.08278, .2525))
    goal = np.array([[3.0777], [-.3264], [-3.0363]])
    post = np.array([[3.13], [-.219]])
    geometry = core.pan.dynamic_geometry
    tolerances = (.15, np.pi / 12)
    assert geometry.chassis_blocks_goal_region(goal, *tolerances, post, np.array([.20]), np.array([0]))
    assert geometry.chassis_blocks_goal_region(goal, *tolerances, post, np.array([.267]), np.array([0])) is None
    assert geometry.chassis_blocks_goal_region(goal, *tolerances, post, np.array([np.nan]), np.array([0])) is None
    assert geometry.chassis_blocks_goal_region(goal, *tolerances, post, np.array([.20]), np.array([2])) is None
    state = np.array([[3.1803], [-.7965], [1.4790]])
    action, info = core(state, post, point_heights=np.array([.2]), observed_state=state,
                        measured_velocity=np.zeros((2, 1)), completion_goal=goal,
                        completion_tolerances=tolerances)
    assert info['stop_reason'] == 'goal_region_blocked' and not info['arrive']
    assert info['goal_region_witness']['point_xy'] == [3.13, -.219]
    np.testing.assert_array_equal(action, np.zeros((2, 1)))


def test_separate_low_points_can_cover_the_goal_region_together():
    core = planner()
    core.set_dynamic_geometry([], chassis_height=(-.08278, .2525))
    geometry = core.pan.dynamic_geometry
    goal = np.zeros((3, 1))
    tolerances = (.15, np.pi / 12)
    points = np.array([[-.22, .22], [0., 0.]])
    heights = np.full(2, .2)
    assert geometry.chassis_blocks_goal_region(goal, *tolerances, points[:, :1], heights[:1], None) is None
    assert geometry.chassis_blocks_goal_region(goal, *tolerances, points[:, 1:], heights[1:], None) is None
    covered = geometry.chassis_blocks_goal_region(goal, *tolerances, points, heights, None)
    assert covered["covered_by_point_indices"] == [0, 1]
    assert geometry.chassis_blocks_goal_region(goal, *tolerances, points, [0.2, 0.3], None) is None


def test_near_goal_recovery_commits_a_verified_pose_and_direction():
    core = planner()
    core.set_dynamic_geometry([])
    state = np.array([[0.], [0.], [0.]])
    goal = np.array([[.36], [0.], [np.pi / 3]])
    points = (np.array([[10.], [10.]]), None, None, None)
    measured = np.zeros((2, 1))
    arguments = (goal, measured, points, (.15, np.pi / 12), None)
    assert core._near_goal_recovery(state, *arguments, lambda end: False) is None
    result = core._near_goal_recovery(state, *arguments, lambda end: True)
    assert result is not None
    candidate = core._goal_stop.copy()
    assert core._near_goal_recovery(state, *arguments, lambda end: True) is not None
    assert candidate['gear'] == core._goal_stop['gear']
    np.testing.assert_array_equal(candidate['point'], core._goal_stop['point'])

    # Being within the position tolerance must not replace a maneuver that
    # still needs to brake and finish its verified final heading.
    inside = np.array([[.23], [0.], [0.]])
    assert core._near_goal_recovery(inside, *arguments, lambda end: True) is not None
    assert candidate["gear"] == core._goal_stop["gear"]
    np.testing.assert_array_equal(candidate["point"], core._goal_stop["point"])


def test_continuation_proof_cannot_cross_an_unobserved_reversal():
    from r1_neupan_integration.trajectory_continuation import TrajectoryContinuation
    core = planner()
    engine = TrajectoryContinuation(core, clock=lambda: 0.)
    controls = np.array([[-.075, -.150, -.075, 0., .075, .15], [0.] * 6])
    state = np.zeros((3, 1))
    route = core._rollout_controls(state, controls)
    engine.install(context=('attempt',), request_id=10, scan_counter=20,
                   started_monotonic=10., controls=controls, reference_states=route)
    common = dict(context=('attempt',), input_timeout=.75, points=np.empty((2, 0)),
                  measured_velocity=np.zeros((2, 1)))
    proof, reason = engine.validate_detailed(**common, scan_counter=21, scan_received_monotonic=10.40,
        pose_received_monotonic=10.40, now=10.5, state=route[:, 2:3])
    assert reason == 'validated' and proof.phase_valid_until == 11.
    proof, reason = engine.validate_detailed(**common, scan_counter=22, scan_received_monotonic=10.99,
        pose_received_monotonic=10.99, now=11.01, state=state)
    assert proof is None and reason == 'motion_phase_unverified'
    proof, reason = engine.validate_detailed(**common, scan_counter=23, scan_received_monotonic=11.015,
        pose_received_monotonic=11.015, now=11.02, state=route[:, 4:5])
    assert reason == 'validated' and proof.linear_x == pytest.approx(.075)
