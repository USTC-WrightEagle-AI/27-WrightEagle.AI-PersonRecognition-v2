#include <array>
#include <initializer_list>

#include <gtest/gtest.h>
#include "navigation_neupan_bridge/path_replan_distance.hpp"
#include "navigation_neupan_bridge/route_update_gate.hpp"
using namespace navigation_neupan_bridge;
TEST(PathReplanDistance, PrefixProgressDoesNotResetSparseRoute) {
 nav_msgs::msg::Path route;
 geometry_msgs::msg::PoseStamped pose;
 route.poses.push_back(pose); pose.pose.position.x=2; route.poses.push_back(pose);
 geometry_msgs::msg::Point p; p.x=1;
 EXPECT_NEAR(distanceToRoute(p,route),0.0,1e-9);
 p.y=0.10; EXPECT_LT(distanceToRoute(p,route),0.15);
 p.y=0.18; EXPECT_GT(distanceToRoute(p,route),0.15);
}
TEST(PathReplanDistance, DuplicateRotationPosesAndRouteEnd) {
 nav_msgs::msg::Path route; geometry_msgs::msg::PoseStamped pose;
 route.poses.push_back(pose); route.poses.push_back(pose);
 geometry_msgs::msg::Point p; p.x=0.3;
 EXPECT_NEAR(distanceToRoute(p,route),0.3,1e-9);
 pose.pose.position.x=1; route.poses.push_back(pose); p.x=1.2;
 EXPECT_NEAR(distanceToRoute(p,route),0.2,1e-9);
}

TEST(PathReplanDistance, DetectsBendAheadOfUnchangedStart) {
 nav_msgs::msg::Path current, candidate;
 geometry_msgs::msg::PoseStamped pose;
 current.poses.push_back(pose);
 pose.pose.position.x=2; current.poses.push_back(pose);
 pose.pose.position.x=0; candidate.poses.push_back(pose);
 pose.pose.position.x=0.4; candidate.poses.push_back(pose);
 pose.pose.position.x=0.6; pose.pose.position.y=0.3; candidate.poses.push_back(pose);
 EXPECT_GT(forwardRouteDeviation(candidate,current),0.15);
}
TEST(PathReplanDistance, PrefixTrimmingAndTinyReplanStayStable) {
 nav_msgs::msg::Path current, candidate;
 geometry_msgs::msg::PoseStamped pose;
 current.poses.push_back(pose);
 pose.pose.position.x=2; current.poses.push_back(pose);
 pose.pose.position.x=0.5; pose.pose.position.y=0.02; candidate.poses.push_back(pose);
 pose.pose.position.x=1.5; candidate.poses.push_back(pose);
 EXPECT_LT(forwardRouteDeviation(candidate,current),0.15);
}

namespace
{
nav_msgs::msg::Path makePath(std::initializer_list<std::array<double, 3>> knots)
{
  nav_msgs::msg::Path path;
  for (const auto & knot : knots) {
    geometry_msgs::msg::PoseStamped pose;
    pose.pose.position.x = knot[0];
    pose.pose.position.y = knot[1];
    pose.pose.orientation.z = std::sin(knot[2] * 0.5);
    pose.pose.orientation.w = std::cos(knot[2] * 0.5);
    path.poses.push_back(pose);
  }
  return path;
}

bool shouldUpdate(
  const nav_msgs::msg::Path & old, const nav_msgs::msg::Path & candidate,
  double x, double y)
{
  geometry_msgs::msg::Pose robot;
  robot.position.x = x;
  robot.position.y = y;
  return routeChangesAhead(candidate, old, robot, 0.05, 2.5);
}
}  // namespace

TEST(RouteUpdate, UsesFirstMaterialCandidateAfterDeviation)
{
  const auto old = makePath({{0, 0, 0}, {3, 0, 0}});
  const auto candidate = makePath({{0.5, 0.5, 0}, {1.5, 0.5, 0}, {3, 0, 0}});
  EXPECT_TRUE(shouldUpdate(old, candidate, 0.5, 0.5));
}

TEST(RouteUpdate, TrimmingAndOneCellDoNotReplaceTheRoute)
{
  const auto old = makePath({{0, 0, 0}, {3, 0, 0}});
  const auto candidate = makePath({{1, 0.05, 0}, {2, 0.05, 0}, {3, 0, 0}});
  EXPECT_FALSE(shouldUpdate(old, candidate, 1, 0));
}

TEST(RouteUpdate, DetectsChangeAheadDespiteSharedStart)
{
  const auto old = makePath({{0, 0, 0}, {3, 0, 0}});
  const auto candidate = makePath({{0, 0, 0}, {0.5, 0, 0}, {1, 0.3, 0}, {3, 0, 0}});
  EXPECT_TRUE(shouldUpdate(old, candidate, 0, 0));
}

TEST(RouteUpdate, DefersAChangeBeyondTheCurrentPreview)
{
  const auto old = makePath({{0, 0, 0}, {5, 0, 0}});
  const auto candidate = makePath({{0, 0, 0}, {3, 0, 0}, {4, 0.3, 0}, {5, 0, 0}});
  EXPECT_FALSE(shouldUpdate(old, candidate, 0, 0));
  EXPECT_TRUE(shouldUpdate(old, candidate, 1.5, 0));
}

TEST(RouteUpdate, DetectsReverseOnTheSameCenterline)
{
  const double pi = std::acos(-1.0);
  const auto old = makePath({{0, 0, 0}, {3, 0, 0}});
  const auto candidate = makePath({{0, 0, pi}, {3, 0, 0}});
  EXPECT_TRUE(shouldUpdate(old, candidate, 0, 0));
}

TEST(RouteUpdate, DetectsInPlaceRotationBeforeTranslation)
{
  const auto old = makePath({{0, 0, 0}, {3, 0, 0}});
  const auto candidate = makePath({{0, 0, 1.0}, {0, 0, 0}, {3, 0, 0}});
  EXPECT_TRUE(shouldUpdate(old, candidate, 0, 0));
}

namespace
{
nav_msgs::msg::Path makePathWithStartYaw(
  std::initializer_list<std::array<double, 3>> knots)
{
  return makePath(knots);
}

bool shouldUpdateWithPose(
  const nav_msgs::msg::Path & old, const nav_msgs::msg::Path & candidate,
  double x, double y, double yaw_rad, double grid = 0.10, double lookahead = 1.0)
{
  geometry_msgs::msg::Pose robot;
  robot.position.x = x;
  robot.position.y = y;
  robot.orientation.z = std::sin(yaw_rad * 0.5);
  robot.orientation.w = std::cos(yaw_rad * 0.5);
  return routeChangesAhead(candidate, old, robot, grid, lookahead);
}
}  // namespace

TEST(RouteUpdate, IgnoresMovedStartResamplingAndShortReconnectionPrefix)
{
  // HW1-like local costmap parameters (grid = 0.10 m, lookahead = 1.0 m).
  const auto published = makePath({
    {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {3.0, 0.0, 0.0}});
  // Densely resampled candidate starting at moved, laterally offset pose (0.4, 0.22)
  // that smoothly reconnects back onto the published centerline within ~0.45 m.
  const auto reconnecting = makePath({
    {0.4, 0.22, -0.3}, {0.6, 0.14, -0.3}, {0.8, 0.03, -0.1},
    {1.0, 0.0, 0.0}, {1.25, 0.0, 0.0}, {1.5, 0.0, 0.0},
    {2.0, 0.0, 0.0}, {3.0, 0.0, 0.0}});
  EXPECT_FALSE(shouldUpdateWithPose(published, reconnecting, 0.4, 0.22, -0.2, 0.10, 1.0));

  // Opposite-side obstacle bypass from an offset pose must STILL be detected as material.
  const auto pub_left = makePath({
    {0.0, 0.0, 0.0}, {0.8, 0.35, 0.0}, {1.6, 0.0, 0.0}, {3.0, 0.0, 0.0}});
  const auto cand_right = makePath({
    {0.2, -0.05, -0.3}, {0.8, -0.35, 0.0}, {1.6, 0.0, 0.0}, {3.0, 0.0, 0.0}});
  EXPECT_TRUE(shouldUpdateWithPose(pub_left, cand_right, 0.2, -0.05, -0.1, 0.10, 1.0));
}

TEST(RouteUpdate, TracksInPlaceRotationProgressAndDetectsMidLookaheadTurns)
{
  const auto pub = makePath({
    {0.0, 0.0, 0.0}, {0.0, 0.0, 0.75}, {0.0, 0.0, 1.5}, {3.0, 0.0, 1.5}});
  // Robot halfway through the initial rotation (yaw = 0.8 -> remaining 0.8 -> 1.5).
  const auto remaining = makePath({
    {0.0, 0.0, 0.8}, {0.0, 0.0, 1.5}, {3.0, 0.0, 1.5}});
  EXPECT_FALSE(shouldUpdateWithPose(pub, remaining, 0.0, 0.0, 0.8, 0.10, 1.0));

  // Initial turn finished at target yaw 1.5.
  const auto finished = makePath({{0.0, 0.0, 1.5}, {3.0, 0.0, 1.5}});
  EXPECT_FALSE(shouldUpdateWithPose(pub, finished, 0.0, 0.0, 1.5, 0.10, 1.0));

  // Opposite rotation direction must switch immediately.
  const auto reversed_turn = makePath({
    {0.0, 0.0, 0.0}, {0.0, 0.0, -1.5}, {3.0, 0.0, -1.5}});
  EXPECT_TRUE(shouldUpdateWithPose(pub, reversed_turn, 0.0, 0.0, 0.0, 0.10, 1.0));

  // Newly inserted mid-lookahead in-place turn at x=0.5 must be detected.
  const auto straight = makePath({{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 1.0, 1.57}});
  const auto mid_turn = makePath({
    {0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.0, 1.57}, {0.5, 1.0, 1.57}});
  EXPECT_TRUE(shouldUpdateWithPose(straight, mid_turn, 0.0, 0.0, 0.0, 0.10, 1.0));
}

TEST(RouteUpdate, DetectsMidLookaheadReverseGearSegment)
{
  const double pi = std::acos(-1.0);
  const auto forward = makePath({
    {0.0, 0.0, 0.0}, {0.4, 0.0, 0.0}, {1.2, 0.0, 0.0}});
  const auto reverse_mid = makePath({
    {0.0, 0.0, 0.0}, {0.4, 0.0, pi}, {1.2, 0.0, pi}});
  EXPECT_TRUE(shouldUpdateWithPose(forward, reverse_mid, 0.0, 0.0, 0.0, 0.10, 1.0));
}
