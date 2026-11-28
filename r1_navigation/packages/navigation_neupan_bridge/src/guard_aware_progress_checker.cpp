// Copyright 2026 R1 navigation
// SPDX-License-Identifier: BSD-3-Clause

#include "navigation_neupan_bridge/guard_aware_progress_checker.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>
#include "pluginlib/class_list_macros.hpp"

namespace navigation_neupan_bridge
{

void GuardAwareProgressChecker::initialize(
  const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent,
  const std::string & plugin_name)
{
  const auto node = parent.lock();
  if (!node) {
    throw std::runtime_error("unable to lock controller server for progress checker");
  }
  clock_ = node->get_clock();
  const auto guard_status_topic = node->declare_parameter<std::string>(
    plugin_name + ".guard_status_topic", "/r1_collision_guard/status");
  guard_block_reason_ = node->declare_parameter<std::string>(
    plugin_name + ".guard_block_reason", "immediate_braking_trajectory_blocked");
  guard_status_timeout_sec_ = node->declare_parameter<double>(
    plugin_name + ".guard_status_timeout_sec", 0.20);
  command_epsilon_ = node->declare_parameter<double>(
    plugin_name + ".command_epsilon", 0.005);
  required_movement_radius_ = node->declare_parameter<double>(
    plugin_name + ".required_movement_radius", 0.01);
  required_movement_angle_ = node->declare_parameter<double>(
    plugin_name + ".required_movement_angle", 0.0175);
  movement_time_allowance_sec_ = node->declare_parameter<double>(
    plugin_name + ".movement_time_allowance", 60.0);
  max_guarded_block_time_sec_ = node->declare_parameter<double>(
    plugin_name + ".max_guarded_block_time_sec", 300.0);
  const auto neupan_semantics_topic = node->declare_parameter<std::string>(
    plugin_name + ".neupan_semantics_topic", "/neupan_semantics");
  neupan_semantics_timeout_sec_ = node->declare_parameter<double>(
    plugin_name + ".neupan_semantics_timeout_sec", 0.50);
  neupan_infeasible_fail_sec_ = node->declare_parameter<double>(
    plugin_name + ".neupan_infeasible_fail_sec", 5.0);
  max_neupan_wait_sec_ = node->declare_parameter<double>(
    plugin_name + ".max_neupan_wait_sec", 30.0);
  if (guard_status_timeout_sec_ <= 0.0 || command_epsilon_ < 0.0 ||
    required_movement_radius_ < 0.0 || required_movement_angle_ < 0.0 ||
    movement_time_allowance_sec_ <= 0.0 || max_guarded_block_time_sec_ < 0.0 ||
    neupan_semantics_timeout_sec_ <= 0.0 || neupan_infeasible_fail_sec_ <= 0.0 ||
    max_neupan_wait_sec_ <= 0.0)
  {
    throw std::invalid_argument("invalid guard-aware progress checker configuration");
  }
  guard_status_sub_ = node->create_subscription<std_msgs::msg::String>(
    guard_status_topic, rclcpp::QoS(20),
    std::bind(&GuardAwareProgressChecker::guardStatusCallback, this, std::placeholders::_1));
  route_sub_ = node->create_subscription<nav_msgs::msg::Path>(
    "/neupan_active_path", rclcpp::QoS(1).transient_local(),
    [this](nav_msgs::msg::Path::SharedPtr path) {
      std::lock_guard<std::mutex> lock(mutex_);
      route_ = std::move(*path);
      route_replaced_ = true;
    });
  neupan_semantics_sub_ = node->create_subscription<std_msgs::msg::String>(
    neupan_semantics_topic, rclcpp::QoS(20),
    std::bind(&GuardAwareProgressChecker::neupanSemanticsCallback, this, std::placeholders::_1));
}

void GuardAwareProgressChecker::neupanSemanticsCallback(
  const std_msgs::msg::String::SharedPtr message)
{
  NeupanInfeasibility infeasibility;
  NeupanWait wait;
  try {
    const auto payload = nlohmann::json::parse(message->data);
    const auto info = payload.at("info");
    const bool stop = info.at("stop").get<bool>();
    const auto dune_min = payload.at("dune").at("min_distance_m");
    const double dune_min_m =
      dune_min.is_number() ? dune_min.get<double>() : 0.0;
    // Diagnose the optimizer response; no external obstacle policy drives it.
    infeasibility.active = stop && dune_min_m < 0.0;
    infeasibility.dune_min_m = dune_min_m;
    wait.active = stop && !info.value("arrive", false) && !infeasibility.active;
  } catch (const std::exception &) {
    infeasibility.active = false;
    wait.active = false;
  }
  infeasibility.received = clock_->now();
  wait.received = infeasibility.received;
  std::lock_guard<std::mutex> lock(mutex_);
  infeasibility.started = infeasibility.active && neupan_infeasibility_.active &&
    (infeasibility.received - neupan_infeasibility_.received).seconds() <=
    neupan_semantics_timeout_sec_ ? neupan_infeasibility_.started : infeasibility.received;
  neupan_infeasibility_ = infeasibility;
  wait.started = wait.active && neupan_wait_.active &&
    (wait.received - neupan_wait_.received).seconds() <=
    neupan_semantics_timeout_sec_ ? neupan_wait_.started : wait.received;
  neupan_wait_ = wait;
}

int GuardAwareProgressChecker::neupanWaitState(const rclcpp::Time & now) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!neupan_wait_.active || neupan_wait_.received.nanoseconds() == 0 ||
    (now - neupan_wait_.received).seconds() > neupan_semantics_timeout_sec_)
  {
    return 0;
  }
  return (now - neupan_wait_.started).seconds() <= max_neupan_wait_sec_ ? 1 : -1;
}

bool GuardAwareProgressChecker::isNeupanInfeasible(const rclcpp::Time & now) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (neupan_infeasibility_.received.nanoseconds() == 0 ||
    (now - neupan_infeasibility_.received).seconds() > neupan_semantics_timeout_sec_)
  {
    return false;
  }
  return neupan_infeasibility_.active &&
         (now - neupan_infeasibility_.started).seconds() >= neupan_infeasible_fail_sec_;
}

void GuardAwareProgressChecker::guardStatusCallback(const std_msgs::msg::String::SharedPtr message)
{
  GuardStatus status;
  try {
    const auto payload = nlohmann::json::parse(message->data);
    if (payload.value("schema", "") != "r1_collision_guard_status_v1") {
      throw std::runtime_error("schema_invalid");
    }
    status.state = payload.at("state").get<std::string>();
    status.reason = payload.at("reason").get<std::string>();
    status.requested_linear_x = payload.at("requested_linear_x").get<double>();
    status.requested_angular_z = payload.at("requested_angular_z").get<double>();
    status.output_linear_x = payload.at("output_linear_x").get<double>();
    status.output_angular_z = payload.at("output_angular_z").get<double>();
    status.valid = std::isfinite(status.requested_linear_x) &&
      std::isfinite(status.requested_angular_z) && std::isfinite(status.output_linear_x) &&
      std::isfinite(status.output_angular_z);
  } catch (const std::exception &) {
    status.valid = false;
  }
  status.received = clock_->now();
  std::lock_guard<std::mutex> lock(mutex_);
  guard_status_ = std::move(status);
}

bool GuardAwareProgressChecker::isGuardBlocking(const rclcpp::Time & now) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!guard_status_.valid || guard_status_.received.nanoseconds() == 0 ||
    (now - guard_status_.received).seconds() > guard_status_timeout_sec_)
  {
    return false;
  }
  return guard_status_.state == "STOP" && guard_status_.reason == guard_block_reason_ &&
         (std::abs(guard_status_.requested_linear_x) > command_epsilon_ ||
         std::abs(guard_status_.requested_angular_z) > command_epsilon_) &&
         std::abs(guard_status_.output_linear_x) <= command_epsilon_ &&
         std::abs(guard_status_.output_angular_z) <= command_epsilon_;
}

geometry_msgs::msg::Pose2D GuardAwareProgressChecker::toPose2D(
  const geometry_msgs::msg::PoseStamped & pose)
{
  geometry_msgs::msg::Pose2D result;
  result.x = pose.pose.position.x;
  result.y = pose.pose.position.y;
  const auto & q = pose.pose.orientation;
  result.theta = std::atan2(
    2.0 * (q.w * q.z + q.x * q.y),
    1.0 - 2.0 * (q.y * q.y + q.z * q.z));
  return result;
}

double GuardAwareProgressChecker::normalizeAngle(const double angle)
{
  return std::atan2(std::sin(angle), std::cos(angle));
}

bool GuardAwareProgressChecker::movedEnough(const geometry_msgs::msg::Pose2D & pose) const
{
  return std::hypot(pose.x - baseline_pose_.x, pose.y - baseline_pose_.y) >
         required_movement_radius_ || std::abs(normalizeAngle(pose.theta - baseline_pose_.theta)) >
         required_movement_angle_;
}

std::optional<bool> GuardAwareProgressChecker::advancedOnRoute(
  const geometry_msgs::msg::PoseStamped & stamped)
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (route_.poses.size() < 2 || route_.header.frame_id != stamped.header.frame_id) {
    return std::nullopt;
  }
  if (route_replaced_) {
    best_arc_.reset();
    route_replaced_ = false;
  }
  const auto pose = toPose2D(stamped);
  double best_distance = std::numeric_limits<double>::infinity();
  double arc = 0.0, length = 0.0;
  std::optional<double> rotation;
  for (std::size_t i = 1; i < route_.poses.size(); ++i) {
    const auto from = toPose2D(route_.poses[i - 1]);
    const auto to = toPose2D(route_.poses[i]);
    const double dx = to.x - from.x;
    const double dy = to.y - from.y;
    const double segment = std::hypot(dx, dy);
    const double fraction = segment > 1.e-6 ? std::clamp(
      ((pose.x - from.x) * dx + (pose.y - from.y) * dy) / (segment * segment), 0., 1.) : 0.;
    const double distance = std::hypot(pose.x - from.x - fraction * dx, pose.y - from.y - fraction * dy);
    const bool pivot = segment <= 1.e-6 &&
      std::abs(normalizeAngle(to.theta - from.theta)) > required_movement_angle_;
    if (distance < best_distance - 1.e-6 ||
      (pivot && std::abs(distance - best_distance) <= 1.e-6 && std::abs(length - arc) <= 1.e-6))
    {
      best_distance = distance;
      arc = length + fraction * segment;
      rotation = pivot ? std::optional<double>(to.theta) : std::nullopt;
    }
    length += segment;
  }
  const auto goal = toPose2D(route_.poses.back());
  if (length - arc <= required_movement_radius_) {rotation = goal.theta;}
  bool advanced = best_arc_ && arc > *best_arc_ + required_movement_radius_;
  if (!best_arc_ || advanced) {best_arc_ = arc;}
  if (rotation) {
    const double error = std::abs(normalizeAngle(*rotation - pose.theta));
    if (!turn_target_ ||
      std::abs(normalizeAngle(*rotation - *turn_target_)) > required_movement_angle_)
    {
      turn_target_ = rotation;
      best_turn_error_ = error;
    } else if (error < *best_turn_error_ - required_movement_angle_) {
      best_turn_error_ = error;
      advanced = true;
    }
  }
  return advanced;
}

void GuardAwareProgressChecker::resetBaseline(
  const geometry_msgs::msg::Pose2D & pose, const rclcpp::Time & now)
{
  baseline_pose_ = pose;
  baseline_time_ = now;
  baseline_pose_set_ = true;
}

bool GuardAwareProgressChecker::check(geometry_msgs::msg::PoseStamped & current_pose)
{
  const auto now = clock_->now();
  const auto pose = toPose2D(current_pose);
  if (isNeupanInfeasible(now)) {
    std::lock_guard<std::mutex> lock(mutex_);
    RCLCPP_WARN(rclcpp::get_logger("neupan_progress_checker"),
      "progress failure: neupan_infeasible duration=%.3f dune_min_m=%.4f",
      (now - neupan_infeasibility_.started).seconds(), neupan_infeasibility_.dune_min_m);
    return false;
  }
  const int wait_state = neupanWaitState(now);
  if (wait_state < 0) {
    RCLCPP_WARN(rclcpp::get_logger("neupan_progress_checker"),
      "progress failure: neupan_stopped_without_arrival exceeded %.3f sec", max_neupan_wait_sec_);
    return false;
  }
  if (wait_state > 0) {
    resetBaseline(pose, now);
    return true;
  }
  if (isGuardBlocking(now)) {
    if (!guard_blocked_since_set_) {
      guard_blocked_since_ = now;
      guard_blocked_since_set_ = true;
    }
    if (max_guarded_block_time_sec_ > 0.0 &&
      (now - guard_blocked_since_).seconds() > max_guarded_block_time_sec_)
    {
      RCLCPP_WARN(rclcpp::get_logger("neupan_progress_checker"),
        "progress failure: guard_blocked exceeded %.3f sec", max_guarded_block_time_sec_);
      return false;
    }
    resetBaseline(pose, now);
    return true;
  }
  guard_blocked_since_set_ = false;
  const auto route_progress = advancedOnRoute(current_pose);
  if (!baseline_pose_set_ || route_progress.value_or(movedEnough(pose))) {
    resetBaseline(pose, now);
    return true;
  }
  const bool within_allowance = (now - baseline_time_).seconds() <= movement_time_allowance_sec_;
  if (!within_allowance) {
    RCLCPP_WARN(rclcpp::get_logger("neupan_progress_checker"),
      "progress failure: insufficient_odometry_motion elapsed=%.3f displacement_m=%.4f yaw_change_rad=%.4f",
      (now - baseline_time_).seconds(), std::hypot(pose.x - baseline_pose_.x, pose.y - baseline_pose_.y),
      std::abs(normalizeAngle(pose.theta - baseline_pose_.theta)));
  }
  return within_allowance;
}

void GuardAwareProgressChecker::reset()
{
  std::lock_guard<std::mutex> lock(mutex_);
  neupan_infeasibility_ = NeupanInfeasibility{};
  neupan_wait_ = NeupanWait{};
  best_arc_.reset();
  best_turn_error_.reset();
  turn_target_.reset();
  baseline_pose_set_ = false;
  guard_blocked_since_set_ = false;
}

}  // namespace navigation_neupan_bridge

PLUGINLIB_EXPORT_CLASS(
  navigation_neupan_bridge::GuardAwareProgressChecker, nav2_core::ProgressChecker)
