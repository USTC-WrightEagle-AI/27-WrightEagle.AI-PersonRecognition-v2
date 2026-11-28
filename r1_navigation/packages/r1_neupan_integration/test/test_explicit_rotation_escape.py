"""Synthetic closed-loop explicit turn around an extended arm."""
import numpy as np
from test_neupan_avoidance import planner


def _turn_at_corner():
    core = planner()
    core.set_dynamic_geometry([
        [[-.34, -.265], [.34, -.265], [.34, .265], [-.34, .265]],
        [[.49, -.085], [.71, -.085], [.71, .085], [.49, .085]],
    ])
    core.set_initial_path([
        np.array([[0.], [0.], [0.], [1.]]),
        np.array([[0.], [0.], [np.pi / 2], [1.]]),
        *[np.array([[0.], [y], [np.pi / 2], [1.]]) for y in np.linspace(.1, 1., 10)],
    ])
    return core


def test_blocked_turn_retreats_then_pivots_without_overlap():
    core = _turn_at_corner()
    obstacle = np.array([[.56], [.33]])
    state, measured = np.zeros((3, 1)), np.zeros((2, 1))
    modes, actions = [], []
    for _ in range(50):
        action, info = core(state, obstacle, measured_velocity=measured)
        assert not info["stop"]
        selected = [c for c in info["avoidance_candidates"] if c["selected"]]
        assert len(selected) == 1 and selected[0]["feasible"]
        modes.append(selected[0]["seed_mode"])
        actions.append(action.copy())
        dense = core._rollout_controls(state, action, subdivisions=3)
        assert core._candidate_distances(dense, obstacle, sample_dt=core.dt / 3).min() >= -1e-6
        state = core.ipath.motion_predict_model(state, action, core.robot.L, core.dt)
        measured = action
        if state[2, 0] >= np.pi / 2 - core.ipath.yaw_arrive_threshold:
            break
    assert state[2, 0] >= np.pi / 2 - core.ipath.yaw_arrive_threshold
    assert modes[0] == "explicit_escape" and "explicit_rotation" in modes
    pivot = modes.index("explicit_rotation")
    assert all(m == "explicit_escape" for m in modes[:pivot])
    assert all(a[0, 0] < 0 for a in actions[:pivot])
    assert max(-a[0, 0] for a in actions[:pivot]) >= .10
    assert all(m == "explicit_rotation" for m in modes[pivot:])
    assert np.linalg.norm(state[:2]) < .2
    action, info = core(state, obstacle, measured_velocity=measured)
    assert not info["stop"] and core.ipath.point_index >= 1
    assert action[0, 0] > .025

def test_a_clear_observation_does_not_discard_the_active_turn_escape():
    core = _turn_at_corner()
    state, still = np.zeros((3, 1)), np.zeros((2, 1))
    obstacle = np.array([[.56], [.33]])
    control, info = core(state, obstacle, measured_velocity=still)
    assert not info["stop"] and control[0, 0] < 0.
    retained = core._explicit_escape_preference
    assert retained is not None
    _, info = core(state, np.array([[5.], [5.]]), measured_velocity=control)
    assert not info["stop"]
    assert core._explicit_escape_preference == retained
    control, info = core(state, obstacle, measured_velocity=control)
    assert not info["stop"] and control[0, 0] < 0.
    assert core._explicit_escape_preference == retained
