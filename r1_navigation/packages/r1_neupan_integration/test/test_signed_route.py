"""Direction inference through the installed NeuPAN reference-path entry point."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from neupan.blocks.initial_path import InitialPath
from r1_neupan_integration.n1_15_whole_core import _resolve_route_gears, _set_path


ROOT = Path(__file__).resolve().parents[3]


def test_live_reverse_path_uses_negative_hw1_reference_speed():
    # Captured from the 33728d5 live /neupan_execution_context.
    route = np.array([
        [-0.824998913, 0.575000225, 2.677945137],
        [-0.763728771, 0.538693461, 2.677945137],
        [-0.708237132, 0.494050822, 2.356194496],
        [-0.659651621, 0.441977151, 2.356194496],
        [-0.618957956, 0.383526833, 2.034443855],
        [-0.586981637, 0.319890052, 2.034443855],
        [-0.564371163, 0.252354651, 2.034443855],
        [-0.547682625, 0.183076696, 2.034443855],
        [-0.522658211, 0.116398838, 2.034443855],
        [-0.488412910, 0.053952243, 2.034443855],
        [-0.445644049, -0.002995084, 2.356194496],
        [-0.395218328, -0.053289580, 2.356194496],
        [-0.338158086, -0.095908904, 2.677945137],
        [-0.275621464, -0.129987884, 2.677945137],
        [-0.208876468, -0.154836822, 2.677945137],
        [-0.139279604, -0.169950653, -3.141592566],
        [-0.074998902, -0.174999787, -3.141592566],
    ]).T
    ipath, config = make_hw1_path()
    resolved = _set_path(SimpleNamespace(set_initial_path=ipath.set_initial_path), route)
    np.testing.assert_array_equal(resolved[:3], route)
    np.testing.assert_array_equal(resolved[3], np.full(route.shape[1], -1.))
    _, _, _, speeds = ipath.generate_nom_ref_state(
        route[:, :1], np.zeros((2, config["receding"])), config["ref_speed"])
    assert speeds.min() == -0.3


def test_inference_preserves_explicit_signs_and_stationary_turns():
    route = np.array([[0., 1., 0., 1.], [0., 0., 0., 0.], [0., 0., 0., 0.]])
    np.testing.assert_array_equal(_resolve_route_gears(route)[3], [1., -1., 1., 1.])
    explicit = np.vstack((route, [-1., -1., 1., 1.]))
    np.testing.assert_array_equal(_resolve_route_gears(explicit), explicit)

    turn = np.array([[0., 0., 0., -1.], [0., 0., 0., 0.], [0., .5, 1., 1.]])
    ipath, config = make_hw1_path()
    resolved = _set_path(SimpleNamespace(set_initial_path=ipath.set_initial_path), turn)
    np.testing.assert_array_equal(resolved[:3], turn)
    _, _, _, speeds = ipath.generate_nom_ref_state(
        turn[:, :1], np.zeros((2, config["receding"])), config["ref_speed"])
    np.testing.assert_array_equal(speeds, np.zeros(config["receding"]))


def make_hw1_path():
    config = yaml.safe_load((ROOT / "packages/navigation_neupan_bridge/config/planner_r1_hw1.yaml").read_text())
    bounds = config["robot"]
    robot = SimpleNamespace(
        kinematics="diff",
        L=bounds["length"],
        max_speed=np.array(bounds["max_speed"]).reshape(2, 1),
        acce_bound=np.array(bounds["max_acce"]).reshape(2, 1) * config["step_time"],
        speed_lower_bound=np.array([-bounds["max_reverse_speed"], -bounds["max_speed"][1]]).reshape(2, 1),
    )
    return InitialPath(config["receding"], config["step_time"], config["ref_speed"],
                       robot, **config["ipath"]), config


def test_same_direction_progress_projects_onto_resampled_path():
    ipath, _ = make_hw1_path()

    def path(samples, gear=1.):
        return [np.array([[x], [0.], [0.], [gear]]) for x in samples]

    ipath.set_initial_path(path(np.linspace(0., 1., 11)))
    previous = ipath.curve_list
    progress = (0, 5)
    ipath.curve_index, ipath.point_index = progress
    state = np.array([[.54], [.01], [0.]])
    ipath.set_initial_path(path(np.linspace(0., 1., 21)))
    ipath.project_translation_progress(state, previous, progress)
    assert (ipath.curve_index, ipath.point_index) == (0, 10)

    ipath.set_initial_path(path(np.linspace(0., 1., 21), gear=-1.))
    ipath.project_translation_progress(state, previous, progress)
    assert (ipath.curve_index, ipath.point_index) == (0, 0)
