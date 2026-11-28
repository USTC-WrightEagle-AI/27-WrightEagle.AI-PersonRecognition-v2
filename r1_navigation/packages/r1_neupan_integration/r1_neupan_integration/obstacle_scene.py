"""Assemble an obstacle scene without relocating observations."""
from __future__ import annotations
import numpy as np


def paired_beam_origins(data, scan_stamp_ns, ranges, indices):
    """Decode only origins paired to the accepted scan's stamp and exact ranges."""
    words = np.asarray(data, dtype=np.uint64)
    ranges = np.asarray(ranges, dtype=np.float32)
    if (words.ndim != 1 or words.size != ranges.size + 3 or
            int(words[0]) != scan_stamp_ns or min(words[1:3]) != words[0]):
        return None
    entries = words[3:][indices]
    expected = (entries >> np.uint64(32)).astype(np.uint32)
    encoded = entries.astype(np.uint32)
    encoded[expected != ranges[indices].view(np.uint32)] = 0
    return (int(words[1]), int(words[2])), encoded


def beam_edge_uncertainty(points, heights, beam_indices, origins, ranges, angle_increment):
    """Per-return radial error and along-surface support in map XY."""
    points = np.asarray(points)
    result = np.zeros((3, points.shape[1]))
    if points.shape[1] == 0 or not np.isfinite(angle_increment) or angle_increment <= 0.:
        return result
    valid = origins >= 2
    width = np.where(valid, ranges * np.sin(angle_increment * .5), 0.)
    edges = np.diff(points, axis=1)
    gap = np.linalg.norm(edges, axis=0)
    pair_width = width[:-1] + width[1:]
    height_step = np.abs(np.diff(heights))
    compatible_height = ((np.isfinite(height_step) & (height_step <= pair_width)) |
                         (np.isnan(heights[:-1]) & np.isnan(heights[1:])))
    same_surface = (valid[:-1] & valid[1:] & ((origins[:-1] & 1) == (origins[1:] & 1)) &
                    (np.diff(beam_indices) == 1) & compatible_height &
                    (np.abs(np.diff(ranges)) <= pair_width) & (gap <= 1.25 * pair_width) & (gap > 1.e-6))
    left = np.r_[False, same_surface]
    right = np.r_[same_surface, False]
    direction = np.divide(edges, gap, out=np.zeros_like(edges), where=same_surface)
    tangent = np.column_stack((np.zeros(2), direction)) + np.column_stack((direction, np.zeros(2)))
    norm = np.linalg.norm(tangent, axis=0)
    # A run's end can lie up to the next beam along its observed surface.
    # Isolated or ambiguous returns retain a disk instead of joining space.
    # A sharp corner does not define a common tangent.
    both = left & right
    usable = (norm > .5) & (~both | (norm >= 2. * np.cos(np.pi / 12.)))
    extent = np.where(both, width, 2. * width)
    result[0] = np.where(usable, 0., np.where(both, 2. * width, width))
    result[1:] = np.divide(tangent * extent, norm, out=np.zeros_like(tangent), where=usable)
    return result


def extend_beam_edges(points, heights, origins, error, observations, maximum_age):
    """A recent, matching observation may extend the observed surface interval."""
    from scipy.spatial import cKDTree

    result = error.copy()
    reach = np.linalg.norm(error[1:], axis=0)
    for source in (0, 1):
        current = np.flatnonzero((reach > 0.) & np.isfinite(heights) & ((origins & 1) == source))
        recent = observations[:, (observations[7] == source) & (observations[6] < 0.) &
                              (observations[6] >= -maximum_age)]
        if not current.size or not recent.shape[1]:
            continue
        tree = cKDTree(recent[3:5].T)
        neighbors = tree.query_ball_point(points[:, current].T, reach[current] * 2.)
        for index, candidates in zip(current, neighbors):
            if not candidates:
                continue
            offset = recent[3:5, candidates] - points[:, index:index + 1]
            unit = error[1:, index] / reach[index]
            projection = np.abs(unit @ offset)
            cross_track = np.abs(unit[0] * offset[1] - unit[1] * offset[0])
            same_surface = ((cross_track <= reach[index] / 2.) &
                            (np.abs(recent[5, candidates] - heights[index]) <= reach[index]))
            extension = max(reach[index], float(projection[same_surface].max(initial=0.)))
            result[1:, index] = unit * extension
    return result


def fused_beam_heights(origins, front, rear, base_z, base_pose):
    """Resolve winners to the same stamped observations supplied to arm geometry."""
    if origins is None:
        return None
    stamps, encoded = origins
    heights = np.full(encoded.shape, np.nan)
    for source, (stamp, record) in enumerate(zip(stamps, (front, rear))):
        if record is None or record["stamp_ns"] != stamp:
            continue
        raw = record["source_indices"]
        if not raw.size:
            continue
        beams = np.flatnonzero((encoded >= 2) & ((encoded & 1) == source))
        source_indices = (encoded[beams] >> 1) - 1
        rows = np.minimum(np.searchsorted(raw, source_indices), raw.size - 1)
        found = raw[rows] == source_indices
        heights[beams[found]] = _base_heights(record["points"][:, rows[found]], base_z, base_pose)
    return heights


def _base_heights(xyz, base_z, pose):
    return (xyz[2] - base_z if pose is None else
            pose[:3, 2] @ (xyz - pose[:3, 3:4]))


def assemble_scene(scan_xy, cloud_world_xyz=None, rear_world_xyz=None, base_z_world=0., arm_geometry=None,
                   visibility_proven=False, base_pose_world=None, horizon_sec=None, *,
                   source_counts=None, fused_heights=None, rear_winner=None):
    """Combine planar evidence with original height-tagged returns.

    Unpaired fused beams retain unknown height. Rear planar winners are
    chassis evidence as well as having their original 3-D sample.
    """
    if horizon_sec is not None and (not np.isfinite(horizon_sec) or horizon_sec < 0.):
        raise ValueError("invalid arm prediction horizon")
    scan = np.asarray(scan_xy,dtype=np.float64)
    if scan.ndim != 2 or scan.shape[0] != 2 or not np.isfinite(scan).all():
        raise ValueError("invalid fused scan")
    if not np.isfinite(base_z_world):
        raise ValueError("invalid robot base height")
    pose = None if base_pose_world is None else np.asarray(base_pose_world,dtype=np.float64)
    if pose is not None and (pose.shape != (4,4) or not np.isfinite(pose).all()):
        raise ValueError("invalid robot base pose")
    clouds=[]
    for value in (cloud_world_xyz,rear_world_xyz):
        if value is None:
            clouds.append(None)
        else:
            xyz=np.asarray(value,dtype=np.float64)
            if xyz.ndim != 2 or xyz.shape[0] != 3 or not np.isfinite(xyz).all():
                raise ValueError("invalid timestamp-aligned obstacle cloud")
            clouds.append(xyz)
    # Receiving both topics is not proof that every arm-height ray was
    # observed. Only an explicit coverage certificate can downgrade a 2-D
    # obstacle to chassis-only.
    complete=all(x is not None for x in clouds) and arm_geometry is not None and visibility_proven
    scan_heights = (np.full(scan.shape[1], np.nan) if fused_heights is None else
                    np.asarray(fused_heights, dtype=float))
    if scan_heights.shape != (scan.shape[1],) or np.isinf(scan_heights).any():
        raise ValueError("invalid fused beam heights")
    finite_chassis = arm_geometry is not None and np.isfinite(arm_geometry.height_ranges[0]).all()
    scan_scope = (complete | np.isfinite(scan_heights)).astype(np.uint8)
    if rear_winner is not None and finite_chassis:
        # A single rear scan plane does not observe lower obstacles. Keep
        # its horizontal collision evidence for the chassis independently.
        rear_winner = np.asarray(rear_winner, dtype=bool) & np.isfinite(scan_heights)
        scan_heights = np.where(rear_winner, np.nan, scan_heights)
    arrays = [scan]
    height = [scan_heights]
    scope = [scan_scope]
    if source_counts is not None:
        source_counts.append(scan.shape[1])
    for xyz in clouds:
        if xyz is None:
            if source_counts is not None:
                source_counts.append(0)
            continue
        z = _base_heights(xyz, base_z_world, pose)
        if arm_geometry is not None:
            # The height interval comes from each measured component, never
            # from a generic fixed collision or braking distance.
            relevant=np.zeros(z.shape,dtype=bool)
            first_component = 0 if finite_chassis else 1
            for (zmin, zmax), rate in zip(arm_geometry.height_ranges[first_component:],
                                         arm_geometry.motion_rates[first_component:]):
                # Unknown motion or horizon must never imply clear space.
                if rate is None or (rate > 0. and horizon_sec is None):
                    relevant[:] = True
                    break
                margin=rate * (arm_geometry.source_age_sec + (horizon_sec or 0.))
                relevant |= (z >= zmin-margin) & (z <= zmax+margin)
            xyz=xyz[:,relevant]
            z=z[relevant]
        if source_counts is not None:
            source_counts.append(xyz.shape[1])
        arrays.append(xyz[:2,:].copy())
        height.append(z)
        scope.append(np.full(xyz.shape[1], 0 if finite_chassis else 2, dtype=np.uint8))
    return np.hstack(arrays),np.concatenate(height),np.concatenate(scope),complete



def describe_obstacle_witness(witness, sources, geometry):
    """Attach observation identity and robot frame to an indexed conflict."""
    index = witness.get("point_index")
    if type(index) is int and index >= 0:
        for source, stamp_ns, count in sources:
            if index < count:
                witness.update(observation_source=source, observation_stamp_ns=stamp_ns)
                break
            index -= count
    component = witness.get("component_index")
    if component == 0:
        witness["component_frame"] = "chassis"
    elif type(component) is int and geometry is not None:
        frames = geometry["snapshot"]["components"]
        if 1 <= component <= len(frames):
            witness["component_frame"] = frames[component - 1]["frame"]
    if geometry is not None:
        witness["geometry_stamp_ns"] = geometry["snapshot"]["stamp_ns"]


def select_sensor_scenes(snapshot, scan_stamp_ns, now_ns, max_skew_sec, max_age_sec, return_records=False):
    """Match both auxiliary sensors using source stamps, never receipt time."""
    if (type(scan_stamp_ns) is not int or type(now_ns) is not int or
            scan_stamp_ns <= 0 or now_ns < scan_stamp_ns or
            not np.isfinite(max_skew_sec) or max_skew_sec < 0 or
            not np.isfinite(max_age_sec) or max_age_sec <= 0):
        return None,None
    result=[]
    for kind in ("front","rear"):
        item=snapshot.get(kind)
        stamp=item.get("stamp_ns") if isinstance(item,dict) else None
        if (type(stamp) is not int or stamp <= 0 or stamp > now_ns or
                (now_ns-stamp)*1e-9 > max_age_sec or
                abs(stamp-scan_stamp_ns)*1e-9 > max_skew_sec):
            result.append(None)
        else:
            result.append(item if return_records else item["points"])
    return tuple(result)
