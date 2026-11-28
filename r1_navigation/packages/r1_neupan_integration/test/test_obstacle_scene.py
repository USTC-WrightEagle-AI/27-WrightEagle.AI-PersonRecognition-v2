import numpy as np
import pytest
from r1_neupan_integration.obstacle_scene import assemble_scene
from neupan.dynamic_geometry import DynamicGeometry


def test_scene_retains_points_and_separate_known_heights():
    scan=np.array([[1.,-2.],[.2,.4]])
    cloud=np.array([[1.],[.2],[1.5]])
    rear=np.array([[-2.],[.4],[.3]])
    geometry=DynamicGeometry([[[-.3,-.2],[.3,-.2],[.3,.2],[-.3,.2]],
        dict(polygon_xy=[[.4,.4],[.7,.4],[.7,.6],[.4,.6]],z_min=0.,z_max=1.5)])
    p,z,base,complete=assemble_scene(scan,cloud,rear,base_z_world=.1,arm_geometry=geometry,visibility_proven=True)
    np.testing.assert_array_equal(p[:,:2],scan)
    np.testing.assert_array_equal(p[:,2:],np.hstack((cloud[:2],rear[:2])))
    assert np.isnan(z[:2]).all()
    np.testing.assert_allclose(z[2:],[1.4,.2])
    assert base.tolist()==[1,1,2,2] and complete


def test_missing_sensor_keeps_fused_scan_for_arm_as_well():
    p,z,base,complete=assemble_scene(np.array([[1.],[2.]]),
                                      np.array([[1.],[2.],[3.]]),None)
    assert not complete and base.tolist()==[0,2]
    assert np.isnan(z[0])
    with pytest.raises(ValueError):
        assemble_scene(np.array([[1.],[2.]]),np.array([[1.],[np.nan],[3.]]),None)



def test_arm_observations_outside_all_measured_arm_heights_are_omitted():
    geometry=DynamicGeometry([[[-.3,-.2],[.3,-.2],[.3,.2],[-.3,.2]],
        dict(polygon_xy=[[.4,.4],[.7,.4],[.7,.6],[.4,.6]],z_min=1.,z_max=1.2,uncertainty_rate_mps=0.)])
    scan=np.array([[1.],[.5]])
    cloud=np.array([[1.,1.],[.5,.5],[.2,1.1]])
    rear=np.empty((3,0))
    points,z,scope,complete=assemble_scene(scan,cloud,rear,arm_geometry=geometry,visibility_proven=True)
    assert complete and points.shape[1]==2
    np.testing.assert_allclose(z[1:],[1.1])
    assert scope.tolist()==[1,2]


def test_sensor_matching_uses_original_timestamps_not_new_receipt():
    from r1_neupan_integration.obstacle_scene import select_sensor_scenes
    points=np.zeros((3,1))
    snapshot={"front":{"stamp_ns":1000000000,"points":points,"received_monotonic":999.},
              "rear":{"stamp_ns":1050000000,"points":points,"received_monotonic":999.}}
    front,rear=select_sensor_scenes(snapshot,1000000000,1100000000,.1,.2)
    assert front is points and rear is points
    front,rear=select_sensor_scenes(snapshot,1000000000,1300000000,.1,.2)
    assert front is None and rear is None
    front,rear=select_sensor_scenes(snapshot,1000000000,1100000000,.01,.2)
    assert front is points and rear is None


def test_receiving_both_sensors_does_not_prove_arm_height_visibility():
    geometry=DynamicGeometry([[[-.3,-.2],[.3,-.2],[.3,.2],[-.3,.2]],
        dict(polygon_xy=[[.4,.4],[.7,.4],[.7,.6],[.4,.6]],z_min=1.,z_max=1.2)])
    scan=np.array([[1.],[.5]])
    empty=np.empty((3,0))
    _,_,scope,complete=assemble_scene(scan,empty,empty,arm_geometry=geometry)
    assert not complete and scope.tolist()==[0]


def test_obstacle_height_is_relative_to_actual_base_orientation():
    pose=np.eye(4)
    pose[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]]
    pose[:3,3]=[0.,2.,3.]
    # World y=1.5 is +.5 along the tilted base z axis.
    cloud=np.array([[1.],[1.5],[3.]])
    _,z,_,_=assemble_scene(np.empty((2,0)),cloud,None,base_pose_world=pose)
    assert z[0] == pytest.approx(.5)


def test_future_arm_height_and_unknown_motion_preserve_observations():
    base=[[-.3,-.2],[.3,-.2],[.3,.2],[-.3,.2]]
    arm=dict(polygon_xy=[[.4,.4],[.7,.4],[.7,.6],[.4,.6]],z_min=1.,z_max=1.2,uncertainty_rate_mps=.2)
    cloud=np.array([[1.,1.],[.5,.5],[1.45,1.9]])
    counts = []
    points, _, _, _ = assemble_scene(
        np.empty((2,0)), cloud, arm_geometry=DynamicGeometry([base,arm]),
        horizon_sec=1.5, source_counts=counts)
    assert points.shape[1] == 1
    assert counts == [0, 1, 0]
    arm["uncertainty_rate_mps"]=None
    points,_,_,_=assemble_scene(np.empty((2,0)),cloud,arm_geometry=DynamicGeometry([base,arm]),horizon_sec=1.5)
    assert points.shape[1] == 2


def test_paired_fused_beams_keep_chassis_and_use_original_height_for_arm():
    from r1_neupan_integration.obstacle_scene import fused_beam_heights, paired_beam_origins

    chassis = [[-.3, -.2], [.3, -.2], [.3, .2], [-.3, .2]]
    arm = dict(polygon_xy=[[.4, .3], [.7, .3], [.7, .6], [.4, .6]],
               z_min=.7, z_max=.9, uncertainty_rate_mps=0.)
    geometry = DynamicGeometry([chassis, arm])
    ranges = np.array([.6, .65, .1, .4], dtype=np.float32)
    source_codes = np.array([3, 12, 4, 8], dtype=np.uint64)
    words = (ranges.view(np.uint32).astype(np.uint64) << np.uint64(32)) | source_codes
    stamps = np.array([100_000_000, 105_000_000, 100_000_000], dtype=np.uint64)
    data = np.concatenate((stamps, words))
    kept = np.array([0, 1, 2])
    origins = paired_beam_origins(data, 100_000_000, ranges, kept)
    front = dict(stamp_ns=105_000_000, source_indices=np.array([1, 5]),
                 points=np.array([[.1, .63], [0., .48], [.1, .8]]))
    rear = dict(stamp_ns=100_000_000, source_indices=np.array([0]),
                points=np.array([[.5], [.45], [.267]]))
    heights = fused_beam_heights(origins, front, rear, 0., None)
    scan = np.array([[.5, .62, .1], [.45, .47, 0.]])
    points, z, scope, _ = assemble_scene(
        scan, front["points"], rear["points"], arm_geometry=geometry, fused_heights=heights)
    np.testing.assert_array_equal(points[:, :3], scan)
    np.testing.assert_array_equal(points[:, 3:], front["points"][:2, 1:2])
    np.testing.assert_allclose(z, [.267, .8, .1, .8])
    assert scope.tolist() == [1, 1, 1, 2]
    distances, _, _ = geometry.distance_and_normal(points, z, scope)
    assert distances[0] > 0.   # Low rear return clears the arm.
    assert distances[2] < 0.   # The low return still constrains the chassis.
    assert distances[3] < 0.   # The original high return still constrains the arm.

    wrong_range = ranges.copy()
    wrong_range[0] += .01
    origins = paired_beam_origins(data, 100_000_000, wrong_range, kept)
    heights = fused_beam_heights(origins, front, rear, 0., None)
    assert np.isnan(heights[0])
    assert np.isnan(fused_beam_heights(origins, dict(front, stamp_ns=105_000_001),
                                     None, 0., None)).all()
