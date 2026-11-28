"""Regression tests for the production approach worker and CAD height model."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest
from neupan.dynamic_geometry import DynamicGeometry

from r1_neupan_integration.arm_geometry_snapshot import ArmGeometrySnapshot
from r1_neupan_integration.n1_16_bridge import ProductionWholeCoreClient
from r1_neupan_integration.obstacle_scene import assemble_scene
from r1_neupan_integration.terminal_approach import (
    TerminalProgress, admissible_pose, observed_approach, terminal_controls,
)


def test_terminal_prefix_checks_new_sweep_with_the_current_planar_scan():
    from r1_neupan_integration.terminal_approach import observed_terminal_prefix
    base = [[-.34, -.26], [.34, -.26], [.34, .26], [-.34, .26]]
    geometry = DynamicGeometry([base])
    start = np.zeros((3, 1))
    dense = np.array([[0., .08], [0., 0.], [0., .08]])
    angles = np.linspace(-np.pi, np.pi, 240, endpoint=False)
    scan = 2. * np.array([np.cos(angles), np.sin(angles)])
    assert observed_terminal_prefix(geometry, start, dense, scan, None, .05)
    gap = abs(angles) > .40
    assert not observed_terminal_prefix(geometry, start, dense, scan[:, gap], None, .05)


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'packages/navigation_neupan_bridge/config'


def body_model():
    model = json.loads((CONFIG / 'r1_body_height.json').read_text())
    return model, {
        'schema': 'r1_arm_geometry_v1', 'stamp_ns': 1_000_000_000,
        'sequence': 1, 'geometry_version': 1, 'components': model['base_sections'],
    }


def test_height_model_uses_original_low_returns_and_preserves_planar_rear_evidence():
    model, payload = body_model()
    received = time.monotonic()
    snapshot = ArmGeometrySnapshot.decode(payload, received)
    previous = ArmGeometrySnapshot.decode(dict(payload, stamp_ns=900_000_000), received)
    chassis = dict(polygon_xy=[[-.341, -.266104], [.341, -.266104],
                               [.341, .265896], [-.341, .265896]],
                   z_min=model['chassis_z_m'][0], z_max=model['chassis_z_m'][1],
                   uncertainty_rate_mps=0.)
    geometry = DynamicGeometry([chassis, *snapshot.planner_components(previous)])
    assert all(np.max(np.abs(poly)) < .35 for poly in geometry.components)
    # One fused winner can conceal a lower hit. The original returns must be
    # tested independently at both heights and in exactly the reported XY.
    front = np.array([[-.27, -.27, 0.], [.23, .23, 0.], [.42, .20, .42]])
    rear = np.array([[-.32], [0.], [.267]])
    xyz, heights, scope, _ = assemble_scene(
        np.column_stack((front[:2, 0], rear[:2, 0])), front, rear,
        arm_geometry=geometry, fused_heights=np.array([.42, .267]),
        rear_winner=np.array([False, True]))
    np.testing.assert_array_equal(xyz[:, 2:5], front[:2])
    assert scope.tolist() == [1, 1, 0, 0, 0, 0]
    assert np.isnan(heights[1])
    d, _, _, component = geometry.distance_and_normal(
        xyz, heights, scope, return_component=True)
    assert d[1] < 0 and component[1] == 0  # rear planar wall
    assert d[2] > 0                       # high shelf outside upper shell
    assert d[3] < 0 and component[3] == 0  # low obstacle at same XY
    assert d[4] < 0 and component[4] > 0   # shelf in upper body


def test_terminal_requires_coverage_in_the_approach_and_rotation_sectors():
    state = np.zeros((3, 1))
    goal = np.array([[.6], [0.], [0.]])
    scan = np.array([[1., 1., 1., -1., -1.], [-.2, 0., .2, .2, -.2]])
    low = np.ones(scan.shape[1], dtype=bool)
    assert observed_approach(state, goal, scan, low, .27, .05)
    low[0] = False
    assert not observed_approach(state, goal, scan, low, .27, .05)
    low[0] = True
    goal[2] = math.pi
    assert observed_approach(state, goal, scan, low, .27, .05)
    low[-1] = False
    assert not observed_approach(state, goal, scan, low, .27, .05)


def test_approach_admission_and_progress_use_measured_pose():
    config = SimpleNamespace(
        goal_xy_tolerance=.10, terminal_handover_distance=.50,
        terminal_heading_tolerance=math.radians(10), terminal_bearing_tolerance=math.radians(15),
        close_threshold=.05, yaw_arrive_threshold=.05, terminal_progress_timeout=3.)
    state = np.zeros((3, 1))
    goal = np.array([[.49], [0.], [0.]])
    assert admissible_pose(config, state, goal)
    for position, angle in [((.51, 0.), 0.), ((-.40, 0.), 0.), ((.35, .20), 0.),
                            ((.49, 0.), math.radians(11.))]:
        assert not admissible_pose(config, state, np.array([*position, angle])[:, None])
    assert admissible_pose(config, state, np.array([[.08], [0.], [math.pi]]))

    progress = TerminalProgress(config, state, goal, 100.)
    assert not progress.exhausted(np.array([[.04], [0.], [0.]]), goal, 102.)
    # Returning to a previous pose and turning in alternating directions
    # cannot extend the deadline away from the goal.
    assert not progress.exhausted(np.array([[.01], [0.], [.08]]), goal, 104.)
    assert progress.exhausted(np.array([[.04], [0.], [-.08]]), goal, 105.1)


def _step_terminal(pose, speed, _wheelbase, dt):
    v, w = speed[:, 0]
    yaw = pose[2, 0]
    return pose + dt * np.array([[v * math.cos(yaw)], [v * math.sin(yaw)], [w]])


def _terminal_planner():
    return SimpleNamespace(
        T=20, dt=.25,
        robot=SimpleNamespace(acce_bound=np.array([[.075], [.15]]),
                              max_speed=np.array([[.7], [.25]]),
                              speed_lower_bound=np.array([[-.3], [-.25]]), L=0.),
        ipath=SimpleNamespace(yaw_arrive_threshold=.05, goal_xy_tolerance=.10,
                              close_threshold=.05, terminal_bearing_tolerance=math.radians(15),
                              motion_predict_model=_step_terminal))


def test_terminal_brakes_for_application_delay_before_position_overshoots():
    planner = _terminal_planner()
    goal = np.array([[.36], [0.], [0.]])
    path = np.array([[0., .36], [0., 0.], [0., 0.], [1., 1.]])
    state = np.zeros((3, 1))
    speed = np.array([[.26], [0.]])
    queued = speed.copy()
    track = []
    turn = None
    for _ in range(16):
        delayed_state = _step_terminal(state, queued, 0., planner.dt)
        controls, turn = terminal_controls(
            planner, state, path, speed, goal, turn, anticipated_state=delayed_state)
        # One cycle of command delay and an acceleration-limited base ramp.
        state = _step_terminal(state, (speed + queued) * .5, 0., planner.dt)
        speed, queued = queued, controls[:, :1]
        track.append(state[0, 0])
        assert np.all(np.abs(controls[1]) < 1.e-8)
    assert max(track) <= goal[0, 0] + .01
    assert goal[0, 0] - .1 <= state[0, 0] <= goal[0, 0] + .01


def test_terminal_half_turn_keeps_its_direction_when_yaw_noisily_crosses_pi():
    planner = _terminal_planner()
    target = np.array([[0.], [0.], [0.]])
    path = np.array([[0., 0.], [0., 0.], [-math.pi, 0.], [1., 1.]])
    speed = np.zeros((2, 1))
    turn = None
    for yaw in (-math.pi + .01, math.pi - .01, -math.pi + .02):
        state = np.array([[0.], [0.], [yaw]])
        controls, turn = terminal_controls(planner, state, path, speed, target, turn)
        assert controls[1, 0] > 0.
        assert np.all(controls[0] == 0.)


def test_worker_retains_momentum_and_restarts_terminal_state_for_a_new_attempt(tmp_path):
    model, payload = body_model()
    checkpoint = ROOT/'packages/r1_neupan_integration/config/models/dune_model_5000.pth'
    worker = ProductionWholeCoreClient(
        str(tmp_path), str(CONFIG/'planner_r1_hw1.yaml'), str(checkpoint), {}, None,
        torch_intraop=1, torch_interop=1, warmup_count=0, timeout_sec=8.)
    state = np.zeros((3, 1))
    points = np.array([[1.8, 1.8, -1.8, -1.8], [1.8, -1.8, -1.8, 1.8]])
    x = np.linspace(-.15, .45, 17)
    global_path = np.vstack((x, np.zeros_like(x), np.zeros_like(x), np.ones_like(x)))
    goal = global_path[:3, -1:]
    sequence = 0

    def solve(path, version, execution, observed, measured, target=None):
        nonlocal sequence
        sequence += 1
        solution, record = worker.solve(
            state, points, path, version, sequence, float(sequence), cycle_id=sequence,
            goal=goal if target is None else target, goal_version=version,
            navigation_loop_mode='terminal', execution_key=('authority', 'controller', execution),
            terminal_observed=observed, measured_velocity=measured,
            dynamic_geometry=dict(snapshot=payload,
                                  previous_snapshot=dict(payload, stamp_ns=900_000_000),
                                  chassis_height=model['chassis_z_m'],
                                  received_monotonic=time.monotonic()),
            point_heights=np.full(4, .20), point_scope=np.zeros(4, dtype=np.uint8))
        return solution['action'][:, :1], record['info']

    try:
        worker.startup(global_path, state, points, 1, navigation_loop_mode='terminal')
        velocity = np.array([[.25], [0.]])
        first, info = solve(global_path, 1, 'moving', False, velocity)
        assert not info['terminal_approach'] and first[0, 0] > .15
        second, info = solve(global_path, 1, 'moving', True, first)
        assert info['terminal_approach'] and second[0, 0] > .15, (second, info)
        assert abs(second[0, 0] - first[0, 0]) <= .07501
        # A late same-attempt Smac revision is deliberately very different.
        revised = global_path.copy()
        revised[1, :-1] = .7
        third, info = solve(revised, 2, 'moving', False, second)
        assert info['terminal_approach'] and third[0, 0] > .15, (third, info)

        state[0, 0] = -.16
        _, info = solve(revised, 2, 'moving', True, second)
        assert info['terminal_approach']
        _, info = solve(revised, 2, 'moving', True, second)
        assert info['terminal_fallback'] and not info['terminal_approach']
        state[:] = 0.

        still = np.zeros((2, 1))
        direct = np.vstack((np.repeat(goal, 2, axis=1), np.ones((1, 2))))
        _, info = solve(direct, 3, 'new-uuid-same-goal', False, still)
        assert info['terminal_preview_deferred'] and not info['terminal_approach']
        travel, info = solve(direct, 3, 'new-uuid-same-goal', True, still)
        assert 0. < travel[0, 0] <= .07501 and info['terminal_approach'], (travel, info)

        angle = np.array([[0.], [0.], [math.pi]])
        turn_only = np.vstack((np.repeat(angle, 2, axis=1), np.ones((1, 2))))
        velocity = still
        peak = 0.
        for _ in range(80):
            velocity, info = solve(turn_only, 4, 'turn-in-place', True, velocity, angle)
            if info['arrive']:
                break
            assert info['terminal_approach'] and not info['stop'], info
            assert abs(velocity[0, 0]) < 1.e-6 and abs(velocity[1, 0]) > 0.
            state[2, 0] += .25 * velocity[1, 0]
            peak = max(peak, abs(state[2, 0]))
        assert peak > 2.8 and info['arrive'], (state, info)
    finally:
        worker.close()


@pytest.mark.parametrize("transient_block", [False, True])
def test_table_approach_finishes_inside_original_pose_tolerance(tmp_path, transient_block):
    model, payload = body_model()
    checkpoint = ROOT/'packages/r1_neupan_integration/config/models/dune_model_5000.pth'
    worker = ProductionWholeCoreClient(
        str(tmp_path), str(CONFIG/'planner_r1_hw1.yaml'), str(checkpoint), {}, None,
        torch_intraop=1, torch_interop=1, warmup_count=0, timeout_sec=8.)
    state = np.array([[-1.18], [-.415], [-3.13699269]])
    goal = np.array([[-1.26547], [-.393277], [-2.72372]])
    path = np.vstack((np.repeat(goal, 2, axis=1), np.ones((1, 2))))
    wall = np.linspace(-.95, .05, 41)
    points = np.column_stack((np.vstack((np.full(wall.size, -1.65), wall)),
                              np.array([[.5, .5], [.6, -1.4]])))
    velocity = np.zeros((2, 1))
    directions = set()
    committed = False
    try:
        worker.startup(path, state, points, 1, navigation_loop_mode='terminal')
        # The recorded pose was outside the angular gate and cannot enter via
        # any fallback candidate, even with a goal-only request.
        recorded = np.array([[-1.10424209], [-.43491286], [-3.13699269]])
        _, refusal = worker.solve(
            recorded, points, path, 1, 0, 0., cycle_id=0, goal=goal, goal_version=1,
            navigation_loop_mode='terminal', execution_key=('recorded',),
            terminal_observed=True, measured_velocity=velocity,
            terminal_rays=np.arange(points.shape[1]), terminal_extents=(.266, .341),
            dynamic_geometry=dict(snapshot=payload, previous_snapshot=dict(payload, stamp_ns=900_000_000),
                                  chassis_height=model['chassis_z_m'], received_monotonic=time.monotonic()),
            point_heights=np.full(points.shape[1], .20), point_scope=np.zeros(points.shape[1], dtype=np.uint8))
        assert not refusal['info']['terminal_approach']
        for cycle in range(1, 81):
            blocked_frame = transient_block and cycle == 2
            scene = (np.column_stack((points, np.vstack((np.full(wall.size, -1.52), wall))))
                     if blocked_frame else points)
            solution, record = worker.solve(
                state, scene, path, 1, cycle, float(cycle), cycle_id=cycle,
                goal=goal, goal_version=1, navigation_loop_mode='terminal',
                execution_key=('authority', 'controller', 'table'),
                terminal_observed=True, measured_velocity=velocity,
                terminal_rays=np.arange(scene.shape[1]), terminal_extents=(.266, .341),
                dynamic_geometry=dict(snapshot=payload,
                                      previous_snapshot=dict(payload, stamp_ns=900_000_000),
                                      chassis_height=model['chassis_z_m'],
                                      received_monotonic=time.monotonic()),
                point_heights=np.full(scene.shape[1], .20),
                point_scope=np.zeros(scene.shape[1], dtype=np.uint8))
            info = record['info']
            committed |= info['terminal_approach']
            if blocked_frame:
                assert info['terminal_approach'] and info['terminal_preview_deferred'], info
                assert info['stop_reason'] == 'terminal_goal_blocked', info
                continue  # A rejected horizon does not supply a new command.
            position_error, yaw_error = TerminalProgress.errors(state, goal)
            if position_error <= .10 and yaw_error <= .05:
                break
            assert not info['arrive'], (position_error, yaw_error, info)
            assert info['terminal_approach'] and not info['stop'], (state, info)
            velocity = solution['action'][:, :1]
            v, w = velocity[:, 0]
            dt = record['semantic']['planner_step_time_sec']
            yaw = state[2, 0]
            state[:, 0] += dt * np.array([v * math.cos(yaw), v * math.sin(yaw), w])
            if abs(v) > .01:
                directions.add(np.sign(v))
        assert committed and position_error <= .10 and yaw_error <= .05, (state, info)
        assert not directions  # Already inside the position disk: finish the turn in place.
        print(f'table replay: xy={position_error:.4f} m, heading={math.degrees(yaw_error):.2f} deg, '
              f'motion directions={sorted(directions)}')
    finally:
        worker.close()


def test_all_candidates_respect_measured_admission_and_turn_progress_baseline():
    from r1_neupan_integration.terminal_approach import terminal_references, TerminalTurn
    planner = _terminal_planner()
    cfg = planner.ipath
    cfg.terminal_handover_distance = .5
    cfg.terminal_heading_tolerance = math.radians(10)
    cfg.terminal_progress_timeout = 3.
    state = np.zeros((3, 1))
    goal = np.array([[.46], [0.], [math.radians(155)]])
    assert list(terminal_references(planner, state, goal, np.zeros((2, 1)), state)) == []
    goal = np.array([[.097], [0.], [math.pi]])
    progress = TerminalProgress(cfg, state, goal, 0.)
    turn = TerminalTurn.start(0., math.pi, 0., cfg.yaw_arrive_threshold)
    assert not progress.exhausted(state, goal, 2., turn=turn, measured=np.array([[.08], [0.]]))
    assert not progress.exhausted(state, goal, 4., turn=turn, measured=np.zeros((2, 1)))
    for now, yaw in [(6., .1), (8., .2), (10., .3)]:
        turn = turn.at(yaw)
        pose = np.array([[0.], [0.], [yaw]])
        assert not progress.exhausted(pose, goal, now, turn=turn, measured=np.zeros((2, 1)))
    assert progress.exhausted(pose, goal, 13.1, turn=turn, measured=np.zeros((2, 1)))
    assert progress.exit_reason == 'progress_timeout_turn'


def test_route_goal_keeps_the_same_pivot_across_a_short_observation_gap(tmp_path):
    import yaml

    model, payload = body_model()
    checkpoint = ROOT / 'packages/r1_neupan_integration/config/models/dune_model_5000.pth'
    config = CONFIG / 'planner_r1_hw1.yaml'
    pan = yaml.safe_load(config.read_text())['pan']
    worker = ProductionWholeCoreClient(
        str(tmp_path), str(config), str(checkpoint), pan, None,
        torch_intraop=1, torch_interop=1, warmup_count=0, timeout_sec=8.)
    goal = np.array([[.44], [0.], [math.radians(25.)]])
    x = np.linspace(0., .44, 13)
    path = np.column_stack((np.vstack((x, np.zeros_like(x), np.zeros_like(x), np.ones_like(x))),
                            np.r_[goal[:, 0], 1.]))
    state = np.zeros((3, 1))
    still = np.zeros((2, 1))
    y = np.linspace(-.7, .7, 29)
    wall = np.vstack((np.full(y.size, .82), y))

    def solve(cycle, observed, points, velocity, rays=None):
        return worker.solve(
            state, points, path, 1, cycle, float(cycle), cycle_id=cycle,
            goal=goal, goal_version=1, navigation_loop_mode='terminal',
            execution_key=('one',), terminal_observed=observed, measured_velocity=velocity,
            terminal_rays=rays, terminal_extents=None if rays is None else (.266, .341),
            dynamic_geometry=dict(snapshot=payload, chassis_height=model['chassis_z_m'],
                                  received_monotonic=time.monotonic()),
            point_heights=np.full(points.shape[1], .20),
            point_scope=np.zeros(points.shape[1], dtype=np.uint8))

    try:
        worker.startup(path, state, wall, 1, navigation_loop_mode='terminal')
        out, first = solve(1, True, wall, still)
        assert first['info']['route_tracking']['decision'] == 'goal_stop'
        assert not first['info']['terminal_approach']
        pivot = first['info']['route_tracking']['stop_point']
        velocity = out['action']
        state[0, 0] += .25 * velocity[0, 0]
        _, missing = solve(2, False, wall, velocity)
        assert missing['info']['terminal_preview_deferred']
        assert missing['info']['stop_reason'] == 'terminal_observation_unavailable'
        out, partial = solve(3, False, wall, velocity, np.arange(y.size))
        assert not partial['info']['terminal_preview_deferred']
        assert partial['info']['route_tracking']['decision'] == 'follow_reference'
        assert out['action'][0, 0] > 0.
        rear_only = np.column_stack((wall, np.vstack((np.full(y.size, -1.3), y))))
        _, wrong_side = solve(4, False, rear_only, velocity, np.arange(y.size, 2 * y.size))
        assert wrong_side['info']['terminal_preview_deferred']
        _, resumed = solve(5, True, wall, velocity)
        assert resumed['info']['route_tracking']['stop_point'] == pivot
        assert not resumed['info']['stop']
        # A new obstacle outside the current body but inside the planned turn
        # must invalidate the selected pivot even after an earlier good scan.
        state[0, 0] = pivot[0]
        turn_obstacle = np.column_stack((wall, [[pivot[0] + .04], [.279]]))
        _, blocked = solve(6, True, turn_obstacle, still)
        tracking = blocked['info']['route_tracking'] or {}
        if tracking.get('decision') == 'goal_stop':
            assert tracking['stop_point'] != pivot
        else:
            assert blocked['info']['goal_stop_rejection'] == 'stop_or_turn_overlap'
    finally:
        worker.close()


@pytest.mark.parametrize('side', [-1., 1.])
def test_raw_rays_must_cross_the_swept_arm_from_the_real_sensor(side):
    from r1_neupan_integration.terminal_approach import observed_component_sweeps

    chassis = dict(polygon_xy=[[-.34, -.26], [.34, -.26], [.34, .26], [-.34, .26]],
                   z_min=0., z_max=.40, uncertainty_rate_mps=0.)
    arm = dict(polygon_xy=[[-.05, side * .30], [.05, side * .30],
                          [.05, side * .55], [-.05, side * .55]],
               z_min=.45, z_max=.55, uncertainty_rate_mps=0.)
    geometry = DynamicGeometry([chassis, arm])
    dense = np.vstack((np.linspace(0., .20, 13), np.zeros(13), np.zeros(13)))
    yy, zz = np.meshgrid(side * np.arange(.225, .625, .025), [.425, .475, .525, .575])
    origins = np.vstack((np.full(yy.size, .8), yy.ravel(), zz.ravel()))
    hits = np.vstack((np.full(yy.size, -.8), yy.ravel(), zz.ravel()))
    ray = np.vstack((origins, hits))

    def covered(values):
        return observed_component_sweeps(geometry, dense, values, .05)

    assert covered(ray)
    assert not covered(ray * [[1.], [-1.], [1.], [1.], [-1.], [1.]])
    planar = ray.copy()
    planar[[2, 5]] = .25
    assert not covered(planar)
    occluded = ray.copy()
    occluded[3] = .32
    assert not covered(occluded)
    assert not covered(np.hstack((ray, occluded)))
    assert not covered(None)
    assert observed_component_sweeps(DynamicGeometry([chassis]), dense, None, .05)

    diagnostics = {}
    recent_blocker = occluded.copy()
    recent_blocker[3] = .175
    previous_clear = np.vstack((ray, np.full(ray.shape[1], -.1), np.zeros(ray.shape[1])))
    blocked = np.vstack((recent_blocker, np.zeros(ray.shape[1]), np.zeros(ray.shape[1])))
    combined = np.hstack((previous_clear, blocked))
    assert not observed_component_sweeps(geometry, dense, combined, .05, diagnostic=diagnostics)
    assert diagnostics['component_index'] == 1
    assert diagnostics['reason'] in ('first_return_occlusion', 'occupied')
    assert len(diagnostics['cell_map_xy_base_height_m']) == 3

    combined[6, :ray.shape[1]] = 0.
    combined[6, ray.shape[1]:] = -.1
    assert observed_component_sweeps(geometry, dense, combined, .05, diagnostic=diagnostics)
    assert not diagnostics


def test_worker_uses_requested_goal_yaw_after_the_smaller_planner_endpoint(tmp_path):
    checkpoint = ROOT/'packages/r1_neupan_integration/config/models/dune_model_5000.pth'
    worker = ProductionWholeCoreClient(
        str(tmp_path), str(CONFIG/'planner_r1_hw1.yaml'), str(checkpoint), {}, None,
        torch_intraop=1, torch_interop=1, warmup_count=0, timeout_sec=8.)
    state = np.array([[.33], [0.], [0.]])
    goal = np.array([[.45], [0.], [.6]])
    points = np.array([[2., -2., -2., 2.], [2., 2., -2., -2.]])
    x = np.linspace(0., .33, 12)
    path = np.vstack((x, np.zeros_like(x), np.zeros_like(x), np.ones_like(x)))

    def solve(sequence, observed):
        return worker.solve(
            state, points, path, 1, sequence, float(sequence), cycle_id=sequence,
            goal=goal, goal_version=1, completion_tolerances=(.15, math.pi / 12.),
            navigation_loop_mode='terminal', terminal_state=state,
            execution_key=('authority', 'controller', 'attempt'),
            terminal_observed=observed, terminal_rays=np.arange(points.shape[1]),
            terminal_extents=(.266, .341), measured_velocity=np.zeros((2, 1)))

    try:
        worker.startup(path, state, points, 1, navigation_loop_mode='terminal')
        result, record = solve(1, False)
        assert record['info']['stop_reason'] == 'requested_goal_turn_unverified'
        assert record['info']['terminal_preview_deferred']
        assert not np.any(result['action'])
        result, record = solve(2, True)
        assert not record['info']['arrive']
        assert record['info']['route_tracking']['decision'] == 'requested_goal_turn'
        assert result['action'][0, 0] == pytest.approx(0.)
        assert result['action'][1, 0] > 0.
        state[2, 0] = goal[2, 0]
        _, record = solve(3, True)
        assert record['info']['arrive']
    finally:
        worker.close()
