"""Explicit rotation should survive duplicate samples and a gear transition."""

from types import SimpleNamespace
from pathlib import Path
import json

import numpy as np

from neupan.blocks.initial_path import InitialPath


def test_duplicate_and_gear_boundary_preserve_rotation():
    robot = SimpleNamespace(
        kinematics="diff",
        max_speed=np.array([[1.0], [0.5]]),
        acce_bound=np.array([[0.1], [0.1]]),
        speed_lower_bound=np.array([[-1.0], [-0.5]]),
        L=0.5,
    )

    def waypoint(yaw, gear=1):
        return np.array([[0.0], [0.0], [yaw], [gear]])

    def pose(yaw):
        return np.array([[0.0], [0.0], [yaw]])

    path = InitialPath(10, 0.25, 0.5, robot)
    path.set_initial_path([
        waypoint(0.0),
        waypoint(0.4),
        waypoint(0.4),
        waypoint(0.8, -1),
        waypoint(1.2, -1),
    ])

    assert not path.check_arrive(pose(0.5))
    assert path.curve_index == 0
    assert path.point_index == 1
    assert not path.check_arrive(pose(0.8))
    assert path.curve_index == 1
    assert not path.check_arrive(pose(1.1))
    assert path.check_arrive(pose(1.18))


def test_implicit_turn_selects_heading_seed_before_translation():
    from test_neupan_avoidance import planner

    core = planner()
    core.set_initial_path([
        np.array([[0.0], [0.0], [0.0], [1.0]]),
        *[np.array([[0.0], [y], [np.pi / 2], [1.0]])
          for y in np.linspace(0.1, 1.5, 15)],
    ])
    action, info = core(np.zeros((3, 1)), None, measured_velocity=np.zeros((2, 1)))
    selected = [c for c in info['avoidance_candidates'] if c['selected']]
    assert len(selected) == 1 and selected[0]['seed_mode'] == 'heading'
    assert abs(action[0, 0]) < 1e-4
    assert action[1, 0] > 0.01


def test_distant_corner_does_not_trigger_implicit_turn():
    from test_neupan_avoidance import planner

    core = planner()
    core.set_initial_path([
        *[np.array([[x], [0.0], [0.0], [1.0]]) for x in np.linspace(0.0, 3.0, 31)],
        *[np.array([[3.0], [y], [np.pi / 2], [1.0]]) for y in np.linspace(0.1, 1.0, 10)],
    ])
    action, info = core(np.zeros((3, 1)), None, measured_velocity=np.zeros((2, 1)))
    assert all(c['seed_mode'] != 'heading' for c in info.get('avoidance_candidates', []))
    assert action[0, 0] > 0.01


def path_obj(path):
    p = InitialPath.__new__(InitialPath)
    p.robot = SimpleNamespace(kinematics='diff')
    p.initial_path = None
    p.yaw_arrive_threshold = .05
    p.set_initial_path(path)
    return p


def point(x, yaw):
    return np.array([[x], [0.], [np.deg2rad(yaw)], [1.]])


def test_recorded_path_and_wrap():
    sample = json.loads(Path(__file__).with_name('rotation_progress_p17.json').read_text())
    raw = np.asarray(sample['initial_path'])
    p = path_obj([raw[:, i:i+1] for i in range(raw.shape[1])])
    state = np.asarray(sample['state'])
    p.closest_point(state)
    assert p.point_index >= 1
    assert p.pending_rotation(state) is None
    a = path_obj([point(0, 170), point(0, -170), point(1, -170)])
    state = np.array([[.36], [0.], [np.deg2rad(179)]])
    a.closest_point(state)
    assert np.isclose(a.pending_rotation(state)[1], np.deg2rad(11))
    a.closest_point(np.array([[.36], [0.], [np.deg2rad(-169)]]))
    assert a.point_index == 1
    assert a.pending_rotation(state) is None
    shifted = [point(.2, 170), point(.2, -170), point(1.2, -170)]
    a.set_initial_path(shifted)
    assert a.point_index == 1
    b = path_obj([point(0, 0), point(1, 0), point(1, 90)])
    b.closest_point(np.array([[.8], [0.], [np.pi/2]]))
    assert b.point_index == 0
    assert b.pending_rotation(state) is None
    assert np.isclose(InitialPath._angle_delta(0, -np.pi), -np.pi)


def test_short_route_pivots_before_running_translation_search(monkeypatch):
    from test_neupan_avoidance import planner

    core = planner()
    core.set_initial_path([
        np.array([[0.0], [y], [np.pi / 2], [1.0]])
        for y in np.linspace(0., .45, 10)
    ])

    def unexpected_translation(*args, **kwargs):
        raise AssertionError("a feasible pivot should resolve this cycle")

    monkeypatch.setattr(core, "_solve_candidates", unexpected_translation)
    action, info = core(np.zeros((3, 1)), None, measured_velocity=np.zeros((2, 1)))
    assert info["explicit_rotation_candidate"]["selected"]
    assert action[0, 0] == 0.
    assert action[1, 0] > 0.


def test_translation_waits_for_the_observed_end_of_an_explicit_turn():
    from test_neupan_avoidance import planner

    core = planner()
    core.set_initial_path([point(0., 0.), point(0., 35.), point(1., 35.)])
    observed = np.array([[0.], [0.], [np.deg2rad(28.)]])
    predicted = np.array([[0.], [0.], [np.deg2rad(36.)]])
    still = np.zeros((2, 1))
    action, info = core(predicted, None, measured_velocity=still, observed_state=observed)
    assert core.ipath.point_index == 0
    assert info["route_tracking"]["decision"] == "explicit_turn"
    assert action[0, 0] == 0. and action[1, 0] > 0.

    overshot = np.array([[0.], [0.], [np.deg2rad(40.)]])
    action, _ = core(overshot, None, measured_velocity=still, observed_state=overshot)
    assert core.ipath.point_index == 0
    assert action[0, 0] == 0. and action[1, 0] < 0.
