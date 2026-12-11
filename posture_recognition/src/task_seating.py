"""Verify chair occupancy and seated guest identities for Task 1."""
import asyncio
import math
import time

from collections import deque

API_VERSION = "task_seating_v1"


class SkillError(RuntimeError):
    """Chair perception cannot provide a verified observation."""


def _inside_seat(point, seat):
    x, y = seat["center"]
    return math.hypot(point[0] - x, point[1] - y) <= seat["radius_m"]


def seating(people, seats, visible, posture_fresh):
    result = {seat["id"]: "unknown" for seat in seats}
    if not posture_fresh:
        return result

    positions = [person.get("map_xyz") for person in people]
    all_positions_known = all(point is not None for point in positions)
    for seat in seats:
        seat_id = seat["id"]
        if any(point is not None and _inside_seat(point, seat) for point in positions):
            result[seat_id] = "occupied"
        elif visible.get(seat_id) and all_positions_known:
            result[seat_id] = "free"
    return result


class SeatObservations:
    def __init__(self, seats, ros, observe_people, journal):
        self.seats = seats
        self.ros = ros
        self.observe_people = observe_people
        self.log = journal

    async def observe_seats(self):
        snapshots = []
        last_stamp = None
        deadline = time.monotonic() + 6
        while len(snapshots) < 3 and time.monotonic() < deadline:
            frame = self.ros.body_frame()
            if frame is not None and (last_stamp is None or frame.observed_at > last_stamp):
                visible = {seat["id"]: self.ros.seat_visible(seat) for seat in self.seats}
                snapshots.append(seating(frame.people, self.seats, visible, True))
                last_stamp = frame.observed_at
            await asyncio.sleep(0.15)
        if len(snapshots) < 3:
            raise SkillError("NO_FRESH_SEAT_OBSERVATIONS")

        result = {}
        for seat in self.seats:
            seat_id = seat["id"]
            first = snapshots[0][seat_id]
            result[seat_id] = first if all(frame[seat_id] == first for frame in snapshots) else "unknown"
        self.log.emit("SEAT_OBSERVATIONS", seats=result)
        return result

    def _seated_people(self):
        result = {}
        ambiguous = set()
        for body in self.observe_people() or []:
            identity = body.get("identity_id")
            face_stamp, body_stamp = body.get("identity_observed_at"), body["observed_at"]
            position = body.get("map_xyz")
            if (not identity or position is None or face_stamp is None or body.get("pose") != "sitting"
                    or body.get("conf", 0) < .5 or not 0 <= body_stamp - face_stamp <= .8):
                continue
            seats = [seat["id"] for seat in self.seats if _inside_seat(position, seat)]
            if len(seats) == 1:
                if identity in result:
                    ambiguous.add(identity)
                result[identity] = (seats[0], body["source_id"], body["person_id"]), body_stamp, face_stamp
        return {identity: evidence for identity, evidence in result.items() if identity not in ambiguous}

    async def verify_seated(self, person_id, seat_id, timeout_s):
        associations = await self.reidentify([person_id], timeout_s, required_seat=seat_id)
        self.log.emit("SEATED_VERIFIED", person_id=person_id, seat_id=associations[person_id])

    async def reidentify(self, ids, timeout_s, *, required_seat=None):
        deadline = time.monotonic() + timeout_s
        hits = {identity: [] for identity in ids}
        while time.monotonic() < deadline:
            observed = self._seated_people()
            for identity, history in hits.items():
                if identity not in observed:
                    history.clear()
                    continue
                track, body_stamp, face_stamp = observed[identity]
                seat = track[0]
                if required_seat and seat != required_seat:
                    history.clear()
                    continue
                if history and history[-1][0] != track:
                    history.clear()
                if not history or (body_stamp > history[-1][1] and face_stamp > history[-1][2]):
                    history.append((track, body_stamp, face_stamp))

            if all(len(history) >= 3 for history in hits.values()):
                seats = {identity: history[-1][0][0] for identity, history in hits.items()}
                if len(set(seats.values())) == len(ids):
                    self.log.emit("REIDENTIFICATION_VERIFIED", associations=seats)
                    return seats
            await asyncio.sleep(0.1)
        raise TimeoutError("SEATED_IDENTITY_NOT_VERIFIED")


def transform_xyz(point,translation,quaternion):
    if len(point)!=3 or not all(math.isfinite(v) for v in (*point,*translation,*quaternion)):
        raise SkillError("INVALID_TF_POINT")
    x,y,z,w=quaternion
    norm=math.sqrt(x*x+y*y+z*z+w*w)
    if not .99<=norm<=1.01:
        raise SkillError("INVALID_TF_QUATERNION")
    x,y,z,w=x/norm,y/norm,z/norm,w/norm
    px,py,pz=point
    tx=2*(y*pz-z*py)
    ty=2*(z*px-x*pz)
    tz=2*(x*py-y*px)
    return [px+w*tx+y*tz-z*ty+translation[0],py+w*ty+z*tx-x*tz+translation[1],pz+w*tz+x*ty-y*tx+translation[2]]


def angle_delta(a,b):
    return math.atan2(math.sin(a-b),math.cos(a-b))


def _plane(points, is_aligned, threshold, random):
    import numpy as np

    indices = random.integers(len(points), size=(192, 3))
    a, b, c = points[indices].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    norms = np.linalg.norm(normals, axis=1)
    good = norms > 1e-5
    normals[good] /= norms[good, None]
    good &= is_aligned(normals)
    if not good.any():
        return None
    normals, origins = normals[good], a[good]
    errors = abs(np.einsum("pd,kd->pk", points, normals) - np.sum(origins * normals, axis=1))
    best = np.argmin(np.sum(np.minimum(errors / threshold, 1.), axis=0))
    inliers = errors[:, best] < threshold
    if inliers.sum() < 55:
        return None
    origin = points[inliers].mean(axis=0)
    _, _, directions = np.linalg.svd(points[inliers] - origin, full_matrices=False)
    normal = directions[-1]
    if not is_aligned(normal[None, :])[0]:
        return None
    return origin, normal, inliers


def _seat_for_back(points, back, random):
    import numpy as np

    origin, normal, backrest = back
    normal = normal if normal[0] >= 0 else -normal
    horizontal = np.linalg.norm(normal[:2])
    rear_axis = normal[:2] / horizontal
    side_axis = np.array([-rear_axis[1], rear_axis[0]])
    left, right = np.quantile(backrest[:, :2] @ side_axis, [.06, .94])
    z0, z1 = np.quantile(backrest[:, 2], [.05, .95])
    if not .24 <= right - left <= .65 or z1 - z0 < .16:
        return None

    side = points[:, :2] @ side_axis
    depth = (origin - points) @ normal / horizontal
    nearby = points[(points[:, 2] >= .22) & (points[:, 2] < .55) &
                    (side > left - .05) & (side < right + .05) & (depth > .07) & (depth < .67)]
    if len(nearby) < 65:
        return None
    seat = _plane(nearby, lambda n: abs(n[:, 2]) > .88, .026, random)
    if seat is None:
        return None
    surface = nearby[seat[2]]
    depth = (origin - surface) @ normal / horizontal
    near, front = np.quantile(depth, [.10, .94])
    w0, w1 = np.quantile(surface[:, :2] @ side_axis, [.08, .92])
    if not .29 <= front <= .66 or front - near < .105 or w1 - w0 < .21:
        return None

    height = np.median(surface[:, 2])
    back_at_seat = origin[:2] @ rear_axis - normal[2] * (height - origin[2]) / horizontal
    mid_side = (w0 + w1) / 2
    center = mid_side * side_axis + (back_at_seat - front / 2) * rear_axis
    if abs(center[1]) > .26:
        return None
    return center


def estimate_center(clouds):
    """Return center x/y in base_link from time-separated groups of XYZ points."""
    import numpy as np

    def fit(frames):
        points = np.concatenate(frames)
        x, y, z = points.T
        points = points[(x > .55) & (x < 2.2) & (abs(y) < .46) & (z > .22) & (z < 1.04)]
        _, indices = np.unique(np.floor(points / .014).astype(np.int32), axis=0, return_index=True)
        points = points[indices]
        remains = points[points[:, 2] > .55]
        random = np.random.default_rng(531)
        candidates = []
        for _ in range(5):
            if len(remains) < 65:
                break
            back = _plane(remains, lambda n: (abs(n[:, 0]) > .63) & (abs(n[:, 2]) < .42), .035, random)
            if back is None:
                break
            origin, normal, inliers = back
            center = _seat_for_back(points, (origin, normal, remains[inliers]), random)
            if center is not None and all(math.dist(center, other) > .14 for other in candidates):
                candidates.append(center)
            remains = remains[~inliers]
        if len(candidates) != 1:
            raise SkillError("SEAT_LIDAR_NO_UNIQUE_CHAIR: Face an empty chair and ensure the seat and backrest are unobstructed.")
        return candidates[0]

    middle = len(clouds) // 2
    if middle < 6:
        raise SkillError("SEAT_LIDAR_INSUFFICIENT_FRAMES")
    a, b = fit(clouds[:middle]), fit(clouds[middle:])
    agreement = math.dist(a, b)
    if agreement > .06:
        raise SkillError("SEAT_LIDAR_CENTER_UNSTABLE: Chair centers from the two point cloud segments differ by more than 6 cm.")
    return ((a + b) / 2).tolist(), agreement


def seat_visible(ros,seat):
        """Require current depth clearance through the seat's torso-height region."""
        import numpy as np
        depth,info=ros.latest("depth",.5),ros.latest("camera_info",3)
        if depth is None or info is None:
            return False
        try:
            stamp=ros.stamp(depth)
            if not 0<=time.time()-stamp<=.5:
                return False
            x,y,z=ros.xyz([*seat["center"],1.0],"map",stamp,depth.header.frame_id)
            if z<.3:
                return False
            xu,yu=x/z,y/z
            # Invert the inverse-Brown mapping iteratively to find raw image pixels.
            xd,yd=xu,yu
            coeff=list(info.d)
            if len(coeff)!=5:
                return False
            k1,k2,p1,p2,k3=coeff
            for _ in range(8):
                r2=xd*xd+yd*yd
                f=1+k1*r2+k2*r2*r2+k3*r2*r2*r2
                if abs(f)<.2:
                    return False
                xd=(xu-2*p1*xd*yd-p2*(r2+2*xd*xd))/f
                yd=(yu-2*p2*xd*yd-p1*(r2+2*yd*yd))/f
            u,v=int(info.k[0]*xd+info.k[2]),int(info.k[4]*yd+info.k[5])
            if not (16<=u<depth.width-16 and 16<=v<depth.height-16):
                return False
            enc=depth.encoding.lower()
            if enc not in ("16uc1","32fc1"):
                return False
            dtype=np.dtype((">" if depth.is_bigendian else "<")+("u2" if enc=="16uc1" else "f4"))
            arr=np.ndarray((depth.height,depth.width),dtype=dtype,buffer=depth.data,strides=(depth.step,dtype.itemsize))
            patch=arr[v-12:v+13,u-12:u+13].astype(float)*(.001 if enc=="16uc1" else 1.)
            valid=patch[np.isfinite(patch)&(patch>.3)]
            return bool(valid.size>=patch.size*.8 and np.quantile(valid,.1)>z+.15)
        except Exception:
            return False

def _base_pose_at(buffer, stamp):
    transform = buffer.lookup_transform("map", "base_link", stamp).transform
    position, q = transform.translation, transform.rotation
    yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
    return position.x, position.y, yaw


async def lidar_seat_center(ros, pose, timeout):
        import numpy as np
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.time import Time
        from sensor_msgs.msg import PointCloud2
        from sensor_msgs_py.point_cloud2 import read_points
        from tf2_ros import TransformException

        recent = deque(maxlen=8)
        clouds = []
        start = time.time()
        last_stamp = start - .20
        deadline = time.monotonic() + timeout

        def receive(message):
            with ros.lock:
                recent.append(message)

        def check_pose(x, y, yaw):
            if (math.hypot(x - pose.x, y - pose.y) > .03 or
                    abs(angle_delta(yaw, pose.yaw)) > .04):
                raise SkillError("SEAT_LIDAR_BASE_POSE_CHANGED: Stop the robot completely before retrying.")

        subscription = ros.node.create_subscription(
            PointCloud2, "/r1_arm_self_filter_3d/cloud", receive, qos_profile_sensor_data
        )
        try:
            while len(clouds) < 20 and time.monotonic() < deadline:
                await asyncio.sleep(.05)
                if ros.map_id != pose.map_epoch or not ros.base_is_stopped():
                    raise SkillError("SEAT_LIDAR_REQUIRES_SAME_MAP_AND_STOPPED_BASE")
                now = time.time()
                with ros.lock:
                    message = next((cloud for cloud in recent
                                    if ros.stamp(cloud) > last_stamp + .20
                                    and 0 <= now - ros.stamp(cloud) <= .5), None)
                if message is None:
                    continue
                stamp = Time.from_msg(message.header.stamp)
                try:
                    base_x, base_y, base_yaw = _base_pose_at(ros.tf, stamp)
                    lidar = ros.tf.lookup_transform("base_link", message.header.frame_id, stamp).transform
                except TransformException:
                    continue
                check_pose(base_x, base_y, base_yaw)
                last_stamp = ros.stamp(message)
                raw = read_points(message, field_names=("x", "y", "z"), skip_nans=True)
                points = np.column_stack([raw[axis] for axis in ("x", "y", "z")])
                t, q = lidar.translation, lidar.rotation
                rotation = [transform_xyz(axis, (0, 0, 0), (q.x, q.y, q.z, q.w)) for axis in np.eye(3)]
                clouds.append(points @ rotation + (t.x, t.y, t.z))
        finally:
            ros.node.destroy_subscription(subscription)

        if not clouds:
            raise SkillError("SEAT_LIDAR_NO_FRESH_CLOUD_WITH_TF: Check the 3D LiDAR point cloud and localization.")
        center, agreement = estimate_center(clouds)
        sample = ros.sample(tf_wait_s=.25)
        if (sample is None or not sample.localization_healthy or sample.pose.map_epoch != pose.map_epoch
                or not ros.base_is_stopped()):
            raise SkillError("SEAT_LIDAR_REQUIRES_FRESH_LOCALIZATION_AND_STOPPED_BASE")
        check_pose(sample.pose.x, sample.pose.y, sample.pose.yaw)
        x, y = center
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        return [pose.x + c*x - s*y, pose.y + s*x + c*y], agreement
