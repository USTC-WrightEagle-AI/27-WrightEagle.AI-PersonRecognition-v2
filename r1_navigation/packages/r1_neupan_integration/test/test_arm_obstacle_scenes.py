"""Concurrency and freshness tests for read-only 3-D scene preprocessing."""
import struct
import threading
import time
from types import SimpleNamespace
import numpy as np
from r1_neupan_integration.arm_obstacle_scenes import LatestArmObstacleScenes


def cloud(sec,x):
    field=lambda name,offset:SimpleNamespace(name=name,offset=offset,datatype=7,count=1)
    return SimpleNamespace(fields=[field("x",0),field("y",4),field("z",8)],
        width=1,height=1,point_step=12,row_step=12,data=struct.pack("<fff",x,0.,.5),
        is_bigendian=False,header=SimpleNamespace(frame_id="lidar",stamp=SimpleNamespace(sec=sec,nanosec=0)))


def test_source_timestamps_are_not_refreshed_and_invalid_updates_are_ignored():
    worker=LatestArmObstacleScenes(lambda frame,stamp:np.eye(4))
    try:
        assert worker.submit("front",cloud(100,1.),received_monotonic=10.)
        end=time.monotonic()+2
        while "front" not in worker.snapshot() and time.monotonic()<end:time.sleep(.01)
        first=worker.snapshot()["front"]
        assert first["stamp_ns"]==100_000_000_000 and first["received_monotonic"]==10.
        assert worker.submit("front",cloud(99,4.),received_monotonic=20.)
        time.sleep(.1)
        assert worker.snapshot()["front"]["stamp_ns"]==100_000_000_000
        np.testing.assert_array_equal(worker.snapshot()["front"]["points"],[[1.],[0.],[.5]])
    finally:
        assert worker.close()


def test_late_transform_recovers_the_exact_frame_without_refreshing_it():
    first_attempt = threading.Event()
    tf_available = threading.Event()
    result_ready = threading.Event()

    def lookup(frame, stamp):
        if 101_000_000_000 <= stamp < 102_000_000_000 and not tf_available.is_set():
            first_attempt.set()
            raise LookupError("transform has not arrived")
        return np.eye(4)

    worker = LatestArmObstacleScenes(lookup, on_ready=result_ready.set)
    try:
        assert worker.submit("front", cloud(100, 1.), received_monotonic=10.)
        assert result_ready.wait(1.)
        result_ready.clear()
        assert worker.submit("front", cloud(101, 2.), received_monotonic=11.)
        assert first_attempt.wait(1.)
        assert worker.snapshot((101_000_000_000, 0), exact=True) == {}
        tf_available.set()
        assert result_ready.wait(1.)
        first = worker.snapshot((100_000_000_000, 0), exact=True)["front"]
        second = worker.snapshot((101_000_000_000, 0), exact=True)["front"]
        assert first["received_monotonic"] == 10.
        assert second["received_monotonic"] == 11.
        np.testing.assert_array_equal(second["points"], [[2.], [0.], [.5]])
    finally:
        assert worker.close()


def test_blocked_front_transform_does_not_delay_exact_rear_observation():
    front_entered = threading.Event()
    release_front = threading.Event()
    ready = threading.Event()

    def lookup(frame, stamp):
        if frame == "lidar":
            front_entered.set()
            assert release_front.wait(2.)
        return np.eye(4)

    rear = SimpleNamespace(
        ranges=[1.], angle_min=0., angle_increment=.1, time_increment=0., range_min=.1, range_max=9.,
        header=SimpleNamespace(frame_id="rear", stamp=SimpleNamespace(sec=100, nanosec=0)))
    worker = LatestArmObstacleScenes(lookup, on_ready=ready.set)
    try:
        assert worker.submit("front", cloud(100, 1.), received_monotonic=10.)
        assert front_entered.wait(1.)
        assert worker.submit("rear", rear, received_monotonic=10.01)
        assert ready.wait(1.)
        pair = worker.snapshot((100_000_000_000, 100_000_000_000), exact=True)
        assert set(pair) == {"rear"}
        assert pair["rear"]["received_monotonic"] == 10.01
        np.testing.assert_array_equal(pair["rear"]["points"], [[1.], [0.], [0.]])
        ready.clear()
        release_front.set()
        assert ready.wait(1.)
        pair = worker.snapshot((100_000_000_000, 100_000_000_000), exact=True)
        assert set(pair) == {"front", "rear"}
        assert pair["front"]["received_monotonic"] == 10.
    finally:
        release_front.set()
        assert worker.close()


def test_fused_scan_waits_for_matching_sources_before_binding(monkeypatch):
    from r1_neupan_integration import n1_16_node
    from r1_neupan_integration.n1_15_node import ProcessedScanIdentity

    clock = [10.02]
    sources = {}
    monkeypatch.setattr(n1_16_node.time, "monotonic", lambda: clock[0])
    scan_stamp = 100_000_000_000
    source_stamps = (scan_stamp, scan_stamp + 5_000_000)
    ranges = np.array([1.], dtype=np.float32)
    encoded = (int(ranges.view(np.uint32)[0]) << 32) | 2
    bridge = SimpleNamespace(
        _uses_fused_origins=True,
        _bound_fused_origins=(-1, None),
        _last_accepted_scan_stamp_ns=scan_stamp,
        _fused_origins={scan_stamp: [scan_stamp, *source_stamps, encoded]},
        _arm_obstacle_scenes=SimpleNamespace(snapshot=lambda stamps, *, exact, share_points: dict(sources)),
        latest_scan_ranges=ranges,
        latest_scan_beam_indices=np.array([0]),
        latest_scan_receive_monotonic=10.,
    )
    bind = n1_16_node.N116Node._origins_for_processed_scan
    scan = ProcessedScanIdentity(3, scan_stamp, 10., ranges)
    assert bind(bridge, scan) is n1_16_node._FUSED_SCENE_PENDING
    assert bridge._bound_fused_origins == (-1, None)
    assert bridge._scene_waiting_scan == 3
    sources.update(front={"stamp_ns": source_stamps[0]}, rear={"stamp_ns": source_stamps[1]})
    clock[0] = 10.04
    bound = bind(bridge, scan)
    assert bound[0][0] == source_stamps
    assert bound[1] == sources
    assert bridge._scene_waiting_scan is None
    sources.clear()
    assert bind(bridge, scan) is bound


def test_visibility_window_keeps_only_past_rays_with_an_exact_fusion_anchor():
    worker = LatestArmObstacleScenes(lambda frame, stamp: np.eye(4), with_origins=True)
    try:
        for stamp in (98, 99, 100, 101):
            assert worker.submit("front", cloud(stamp, 1.))
            stop = time.monotonic() + 1.
            while not worker.snapshot((stamp * 10**9, 1), exact=True) and time.monotonic() < stop:
                time.sleep(.005)
        window = worker.visibility_window((100 * 10**9, 100 * 10**9), 10**9)
        assert [frame['stamp_ns'] for frame in window['front']] == [99 * 10**9, 100 * 10**9]
        assert not worker.visibility_window((102 * 10**9, 102 * 10**9), 10**9)
    finally:
        assert worker.close()


def test_beam_support_respects_surface_height_source_and_recent_geometry():
    from r1_neupan_integration.obstacle_scene import beam_edge_uncertainty, extend_beam_edges

    points = np.array([[0., .01, .02, .03, .08], [0., 0., 0., 0., 0.]])
    heights = np.array([.20, .20, .40, .40, .40])
    origins = np.array([2, 2, 2, 3, 3])
    values = beam_edge_uncertainty(points, heights, np.arange(5), origins, np.ones(5), .01)
    assert values[1, 0] > .009
    assert values[1, 1] > .009
    assert not np.any(values[1:, 2:])
    assert np.all(values[0, 2:] > .004)

    observations = np.zeros((8, 4))
    observations[3] = [-.016, -.018, -.019, -.019]
    observations[5] = [.20, .20, .40, .20]
    observations[6] = [-.05, -.4, -.05, -.05]
    observations[7, 3] = 1
    adjusted = extend_beam_edges(points, heights, origins, values, observations, .15)
    np.testing.assert_allclose(adjusted[1, 0], .016)
    np.testing.assert_array_equal(adjusted[1:, 2:], values[1:, 2:])
    np.testing.assert_array_equal(points[0], [0., .01, .02, .03, .08])
