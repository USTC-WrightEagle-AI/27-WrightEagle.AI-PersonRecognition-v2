#!/usr/bin/python3
"""Restore the recorded navigation pose through the existing AR5 controllers."""

import argparse
import json
import math
import signal
from pathlib import Path
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

from action_msgs.msg import GoalStatus, GoalStatusArray
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from r1_neupan_runtime.action import EnsureNavigationArmPose

SIDES = ("left", "right")
JOINTS = tuple(f"joint{i}" for i in range(1, 8))
CONTROLLER = "position_joint_trajectory_controller"
ACTION = "/ensure_navigation_arm_pose"
ACTIVE = {GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING}
POSITION_TOLERANCE = .01
STATIONARY_VELOCITY = .02
JOINT_FRESHNESS = .5
REQUEST_TIMEOUT = 165.


class PoseError(RuntimeError):
    pass


def load_pose():
    path = Path(get_package_share_directory("navigation_2d")) / "config/navigation_arm_pose.json"
    config = json.loads(path.read_text())
    targets = config["positions_rad"]
    if tuple(config["joint_names"]) != JOINTS:
        raise ValueError("Unexpected navigation arm joint order")
    if set(targets) != set(SIDES) or any(
        len(p) != len(JOINTS) or any(type(x) not in (int, float) or not math.isfinite(x) for x in p)
        for p in targets.values()
    ):
        raise ValueError("Invalid navigation arm pose")
    return targets


def trajectory(current, target, robot_description):
    """Use the slow joint interpolation and joint limits of the AR5 return tool."""
    description = ET.fromstring(robot_description)
    travel = [b - a for a, b in zip(current, target)]
    durations = []
    for name, a, b, delta in zip(JOINTS, current, target, travel):
        limit = description.find(f"joint[@name='{name}']/limit")
        if limit is None:
            raise PoseError(f"no joint limits for {name}")
        lower, upper, speed = (float(limit.get(k, "nan")) for k in ("lower", "upper", "velocity"))
        if not (all(map(math.isfinite, (lower, upper, speed))) and speed > 0
                and lower - .001 <= a <= upper + .001 and lower <= b <= upper):
            raise PoseError(f"{name} outside controller joint limits")
        if abs(delta) > math.pi:
            raise PoseError(f"{name} requires a separate route (>180 degrees)")
        durations.append(1.875 * abs(delta) / min(.15, speed))
    duration = max(20, math.ceil(max(durations)))
    if duration > 60:
        raise PoseError("arm trajectory exceeds the existing 60-second return range")
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = list(JOINTS)
    count = duration * 10
    for i in range(count + 1):
        u = i / count
        s = 10*u**3 - 15*u**4 + 6*u**5
        ds = (30*u**2 - 60*u**3 + 30*u**4) / duration
        dds = (60*u - 180*u**2 + 120*u**3) / duration**2
        point = JointTrajectoryPoint()
        point.positions = list(target) if i == count else [a+s*d for a,d in zip(current, travel)]
        point.velocities = [ds*d for d in travel]
        point.accelerations = [dds*d for d in travel]
        point.time_from_start.sec, point.time_from_start.nanosec = divmod(500_000_000 + i*100_000_000, 10**9)
        goal.trajectory.points.append(point)
    return goal, duration


class NavigationArmPose(Node):
    def __init__(self, interrupted):
        super().__init__("navigation_arm_pose")
        self.interrupted = interrupted
        self.targets = load_pose()
        self.group = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.busy = False
        self.samples = {}
        self.arm_active = dict.fromkeys(SIDES, False)
        self.base_sample = None
        self.base_stopped_since = None
        self.trajectory_clients = {}
        self.controllers = {}
        self.descriptions = {}
        for side in SIDES:
            action = f"/{side}/{CONTROLLER}/follow_joint_trajectory"
            manager = f"/{side}/controller_manager"
            self.create_subscription(
                JointState, f"/{side}/joint_states",
                lambda msg, key=side: self.joint_state(key, msg), qos_profile_sensor_data,
            )
            self.create_subscription(
                GoalStatusArray, action + "/_action/status",
                lambda msg, key=side: self.trajectory_status(key, msg),
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
            self.trajectory_clients[side] = ActionClient(self, FollowJointTrajectory, action, callback_group=self.group)
            self.controllers[side] = self.create_client(ListControllers, manager+"/list_controllers", callback_group=self.group)
            self.descriptions[side] = self.create_client(GetParameters, manager+"/get_parameters", callback_group=self.group)
        self.create_subscription(Odometry, "/odom", self.odometry, qos_profile_sensor_data)
        self.server = ActionServer(
            self, EnsureNavigationArmPose, ACTION, self.execute,
            goal_callback=self.accept_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=self.group,
        )

    def joint_state(self, side, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        with self.lock:
            if (len(msg.name) != len(JOINTS) or set(msg.name) != set(JOINTS)
                    or len(msg.position) != len(msg.name) or not all(map(math.isfinite, msg.position))):
                self.samples.pop(side, None)
                return
            if not -.1 <= (self.get_clock().now().nanoseconds-stamp)*1e-9 <= JOINT_FRESHNESS:
                return
            indices = [msg.name.index(j) for j in JOINTS]
            q = tuple(msg.position[i] for i in indices)
            previous = self.samples.get(side)
            if previous is not None and stamp <= previous[0]:
                return
            speed = None
            if len(msg.velocity) == len(indices) and all(map(math.isfinite, msg.velocity)):
                speed = max(abs(msg.velocity[i]) for i in indices)
            elif previous is not None and 0 < (dt := (stamp-previous[0])*1e-9) <= JOINT_FRESHNESS:
                speed = max(abs(a-b) for a,b in zip(q,previous[2])) / dt
            self.samples[side] = (stamp, time.monotonic(), q, speed)

    def trajectory_status(self, side, msg):
        with self.lock:
            self.arm_active[side] = any(s.status in ACTIVE for s in msg.status_list)

    def odometry(self, msg):
        twist = msg.twist.twist
        speed = (twist.linear.x, twist.linear.y, twist.angular.z)
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if not -.1 <= (self.get_clock().now().nanoseconds-stamp)*1e-9 <= .5:
            return
        now = time.monotonic()
        still = all(math.isfinite(v) and abs(v) <= STATIONARY_VELOCITY for v in speed)
        with self.lock:
            fresh = self.base_sample is not None and now-self.base_sample <= .5
            self.base_sample = now
            if not still:
                self.base_stopped_since = None
            elif not fresh or self.base_stopped_since is None:
                self.base_stopped_since = now

    def poses(self):
        now, ros_now = time.monotonic(), self.get_clock().now().nanoseconds
        with self.lock:
            if any(self.arm_active.values()):
                return None
            return {
                side: sample[2] for side, sample in self.samples.items()
                if now - sample[1] <= JOINT_FRESHNESS
                and -.1 <= (ros_now-sample[0])*1e-9 <= JOINT_FRESHNESS
                and sample[3] is not None and sample[3] <= STATIONARY_VELOCITY
            }

    def at_target(self, side, q):
        return max(abs(a-b) for a,b in zip(q,self.targets[side])) <= POSITION_TOLERANCE

    def stationary_base(self):
        now = time.monotonic()
        with self.lock:
            return (self.base_sample is not None and self.base_stopped_since is not None
                    and now-self.base_sample <= .5 and now-self.base_stopped_since >= .2)

    def accept_goal(self, _):
        with self.lock:
            if self.busy or self.interrupted.is_set():
                return GoalResponse.REJECT
            self.busy = True
        return GoalResponse.ACCEPT

    def wait(self, goal, until, timeout, reason, *, moving=False):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not goal.is_cancel_requested and not self.interrupted.is_set():
            if moving and not self.stationary_base():
                raise PoseError("base moved or odometry became stale during arm trajectory")
            result = until()
            if result is not None:
                return result
            if time.monotonic() >= deadline:
                raise PoseError(reason)
            time.sleep(.02)
        raise PoseError("arm pose request canceled")

    def service(self, goal, client, request, side):
        self.wait(goal, lambda: True if client.service_is_ready() else None, 4., f"{side}: controller service unavailable")
        future = client.call_async(request)
        try:
            reply = self.wait(goal, lambda: future.result() if future.done() else None, 5., f"{side}: controller service timeout")
        finally:
            if not future.done():
                client.remove_pending_request(future)
        return reply

    def controller_ready(self, goal, side):
        def states():
            response = self.service(goal, self.controllers[side], ListControllers.Request(), side)
            if any(c.name != CONTROLLER and c.state == "active" and c.claimed_interfaces
                   for c in response.controller):
                raise PoseError(f"{side}: another controller owns arm motion")
            return any(c.name == CONTROLLER and c.state == "active" for c in response.controller)

        if not states():
            config = Path(get_package_share_directory("rokae_dual_arm_bringup")) / "config/trajectory_controller.yaml"
            spawner = Path(get_package_prefix("controller_manager")) / "lib/controller_manager/spawner"
            process = subprocess.Popen([
                str(spawner), CONTROLLER, "--controller-manager", f"/{side}/controller_manager",
                "--param-file", str(config), "--controller-manager-timeout", "10",
                "--service-call-timeout", "10",
            ])
            try:
                status = self.wait(goal, process.poll, 22., f"{side}: trajectory controller did not start")
                if status != 0 and not states():
                    raise PoseError(f"{side}: trajectory controller activation failed ({status})")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=2.)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        self.wait(goal, lambda: True if self.trajectory_clients[side].server_is_ready() else None, 4.,
                  f"{side}: FollowJointTrajectory server unavailable")

    def move_arm(self, goal, side, current):
        request = GetParameters.Request(names=["robot_description"])
        reply = self.service(goal, self.descriptions[side], request, side)
        if len(reply.values) != 1 or reply.values[0].type != ParameterType.PARAMETER_STRING:
            raise PoseError(f"{side}: hardware controller robot description unavailable")
        command, duration = trajectory(current, self.targets[side], reply.values[0].string_value)
        if goal.is_cancel_requested or self.interrupted.is_set() or not self.stationary_base():
            raise PoseError("base must be stationary before arm motion")
        client = self.trajectory_clients[side]
        send = client.send_goal_async(command)
        arm_handle = None
        successful = False

        def cancel_when_acknowledged(future):
            try:
                arm = future.result()
                if arm is not None and arm.accepted:
                    return arm.cancel_goal_async()
            except Exception as exc:
                self.get_logger().error(f"{side}: unable to cancel arm goal: {exc}")
            return None

        try:
            arm_handle = self.wait(goal, lambda: send.result() if send.done() else None, 5.,
                                   f"{side}: arm goal acknowledgement timeout", moving=True)
            if not arm_handle.accepted:
                raise PoseError(f"{side}: arm controller rejected trajectory")
            future = arm_handle.get_result_async()
            reply = self.wait(goal, lambda: future.result() if future.done() else None, duration+7.,
                              f"{side}: arm trajectory timed out", moving=True)
            if reply.status != GoalStatus.STATUS_SUCCEEDED or reply.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
                raise PoseError(f"{side}: arm trajectory failed: {reply.result.error_string}")
            successful = True
        finally:
            if not successful:
                deadline = time.monotonic() + 3.
                while rclpy.ok() and not send.done() and time.monotonic() < deadline:
                    time.sleep(.02)
                if send.done():
                    cancel = cancel_when_acknowledged(send)
                    while rclpy.ok() and cancel is not None and not cancel.done() and time.monotonic() < deadline:
                        time.sleep(.02)
                else:
                    send.add_done_callback(cancel_when_acknowledged)

    def execute(self, goal):
        try:
            def stable_pair():
                q = self.poses()
                return q if q is not None and len(q) == len(SIDES) else None

            q = self.wait(goal, stable_pair, 3., "no fresh stationary feedback for both arms")
            pending = [side for side in SIDES if not self.at_target(side, q[side])]
            if pending:
                for side in pending:
                    self.controller_ready(goal, side)
                self.wait(goal, lambda: True if self.stationary_base() else None, 5., "base has not stopped")
                for side in pending:
                    q = self.wait(goal, stable_pair, 3., "arms are already moving or feedback was lost")
                    if not self.at_target(side, q[side]):
                        goal.publish_feedback(EnsureNavigationArmPose.Feedback(phase=f"moving_{side}"))
                        self.move_arm(goal, side, q[side])

            def confirmed():
                current = stable_pair()
                if current and all(self.at_target(side,current[side]) for side in SIDES):
                    return True
                return None

            self.wait(goal, confirmed, 3., "joint feedback did not confirm the recorded navigation pose")
            if goal.is_cancel_requested or self.interrupted.is_set():
                raise PoseError("arm pose request canceled")
            goal.succeed()
            return EnsureNavigationArmPose.Result(ready=True, reason="repositioned" if pending else "already_at_pose")
        except Exception as exc:
            self.get_logger().error(f"Navigation pose failed: {exc}")
            if goal.is_cancel_requested:
                goal.canceled()
            else:
                goal.abort()
            return EnsureNavigationArmPose.Result(ready=False, reason=str(exc))
        finally:
            with self.lock:
                self.busy = False


def startup():
    node = Node("navigation_arm_pose_startup")
    client = ActionClient(node, EnsureNavigationArmPose, ACTION)
    handle = None
    request = None
    completed = False
    try:
        if not client.wait_for_server(timeout_sec=12.):
            raise PoseError("navigation arm pose action not available")
        request = client.send_goal_async(EnsureNavigationArmPose.Goal())
        rclpy.spin_until_future_complete(node, request, timeout_sec=5.)
        if not request.done() or (handle := request.result()) is None or not handle.accepted:
            raise PoseError("startup arm pose request not accepted")
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(node, result, timeout_sec=REQUEST_TIMEOUT)
        if not result.done():
            raise PoseError("startup arm pose request timed out")
        reply = result.result()
        completed = True
        if reply.status != GoalStatus.STATUS_SUCCEEDED or not reply.result.ready:
            raise PoseError(reply.result.reason)
        node.get_logger().info(f"Navigation arm pose ready: {reply.result.reason}")
        return 0
    except (PoseError, KeyboardInterrupt) as exc:
        node.get_logger().error(f"Startup arm pose failed: {exc}")
        return 1
    finally:
        if not completed and rclpy.ok():
            if handle is None and request is not None:
                rclpy.spin_until_future_complete(node, request, timeout_sec=2.)
                if request.done():
                    handle = request.result()
            if handle is not None and handle.accepted:
                rclpy.spin_until_future_complete(node, handle.cancel_goal_async(), timeout_sec=2.)
        client.destroy()
        node.destroy_node()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--startup-client", action="store_true")
    args, ros_args = parser.parse_known_args()
    if args.startup_client:
        rclpy.init(args=ros_args)
        try:
            return startup()
        finally:
            rclpy.try_shutdown()

    # Keep the executor alive briefly on shutdown so arm cancellations can
    # reach controllers that are owned by another bringup process.
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    interrupted = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: interrupted.set())
    try:
        server = NavigationArmPose(interrupted)
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(server)
        try:
            while not interrupted.is_set():
                executor.spin_once(timeout_sec=.1)
            deadline = time.monotonic() + 4.
            while server.busy and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.05)
        finally:
            executor.shutdown()
            server.server.destroy()
            for client in server.trajectory_clients.values():
                client.destroy()
            server.destroy_node()
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
