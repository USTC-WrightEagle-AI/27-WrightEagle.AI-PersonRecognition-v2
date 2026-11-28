import math
import numpy as np
from r1_neupan_integration.route_preview_worker import _route_progress


def pose(x=0., y=0., yaw=0.):
    return np.array([[x], [y], [yaw]])


def test_forward_reverse_and_unproductive_motion():
    forward = np.array([[0., 1.], [0., 0.], [0., 0.]])
    assert _route_progress(forward, [pose(), pose(.05), pose(.1)], .05)
    assert not _route_progress(forward, [pose(.2), pose(.15), pose(.1)], .05)
    assert not _route_progress(forward, [pose(), pose(0., .05), pose(0., .1)], .05)
    # Heading toward a translation segment alone is not route progress.
    assert not _route_progress(forward, [pose(yaw=.5), pose(yaw=.3), pose(yaw=.1)], .05)
    # A single excursion followed by a return cannot authorize a handover.
    assert not _route_progress(forward, [pose(), pose(.1), pose(.2), pose(.1), pose()], .05)
    # Nearby, non-adjacent route branches must not create apparent progress.
    loop = np.array([[0., 2., 2., 0., 0.], [0., 0., .01, .01, 1.], [0., 0., 0., 0., 0.]])
    assert not _route_progress(loop, [pose(1., .004), pose(1., .006), pose(.9, .008)], .05)
    reverse = np.array([[0., -1.], [0., 0.], [0., 0.]])
    assert _route_progress(reverse, [pose(), pose(-.05), pose(-.1)], .05)


def test_turn_and_wrong_direction():
    route = np.array([[0., 0., 0.], [0., 0., 1.], [0., math.pi / 2, math.pi / 2]])
    assert _route_progress(route, [pose(), pose(yaw=.1), pose(yaw=.2)], .05)
    assert not _route_progress(route, [pose(), pose(yaw=-.1), pose(yaw=-.2)], .05)
    assert not _route_progress(route, [pose(), pose(yaw=.2), pose(yaw=.1), pose()], .05)


def test_live_planner_preview_accepts_forward_and_reverse():
    from pathlib import Path
    import torch
    from r1_neupan_integration.n1_15_whole_core import _build_planner
    from r1_neupan_integration.route_preview_worker import _probe_progress
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[3]
    planner = _build_planner(str(root / 'packages/navigation_neupan_bridge/config/planner_r1_hw1.yaml'),
                             str(root / 'packages/r1_neupan_integration/config/models/dune_model_5000.pth'), {}, None)
    planner.ipath.loop = False
    points = np.array([[3., 3., -3., -3.], [3., -3., 3., -3.]])
    for direction in (1., -1.):
        path = np.array([[0., direction], [0., 0.], [0., 0.]])
        assert _probe_progress(planner, path, pose(), points, np.zeros((2, 1)),
                               np.full(4, .2), np.zeros(4, dtype=np.uint8))
    # Recorded offset entry: nearest projection switches at two bends even
    # though the robot follows a continuous, forward trajectory.
    offset = np.array([[0., 1., 2.4, 4.], [0., .55, .6, 0.], [0., 0., 0., 0.]])
    assert _probe_progress(planner, offset, pose(.56), points, np.zeros((2, 1)),
                           np.full(4, .2), np.zeros(4, dtype=np.uint8))
