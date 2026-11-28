#ifndef NAVIGATION_NEUPAN_BRIDGE__ROUTE_UPDATE_GATE_HPP_
#define NAVIGATION_NEUPAN_BRIDGE__ROUTE_UPDATE_GATE_HPP_

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "navigation_neupan_bridge/path_replan_distance.hpp"

namespace navigation_neupan_bridge
{
namespace route_update
{

struct Segment
{
  geometry_msgs::msg::Point start;
  geometry_msgs::msg::Point end;
  int direction;
  std::size_t start_index{0};
  std::size_t end_index{0};
};

struct RotationEvent
{
  geometry_msgs::msg::Point position;
  double start_yaw{0.0};
  double end_yaw{0.0};
  double turn{0.0};
  double arc_s{0.0};
  bool near_start{false};
};

inline double yaw(const geometry_msgs::msg::Quaternion & q)
{
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

inline double normalizeAngle(double angle)
{
  return std::atan2(std::sin(angle), std::cos(angle));
}

inline double projection(const geometry_msgs::msg::Point & point, const Segment & segment)
{
  const double dx = segment.end.x - segment.start.x;
  const double dy = segment.end.y - segment.start.y;
  const double squared_length = dx * dx + dy * dy;
  return squared_length > 1e-12 ?
    std::clamp(((point.x - segment.start.x) * dx + (point.y - segment.start.y) * dy) /
      squared_length, 0.0, 1.0) : 0.0;
}

inline geometry_msgs::msg::Point interpolate(const Segment & segment, double t)
{
  auto point = segment.start;
  point.x += t * (segment.end.x - segment.start.x);
  point.y += t * (segment.end.y - segment.start.y);
  return point;
}

inline double distance(
  const geometry_msgs::msg::Point & a, const geometry_msgs::msg::Point & b)
{
  return std::hypot(a.x - b.x, a.y - b.y);
}

inline std::vector<Segment> forwardSection(
  const nav_msgs::msg::Path & route, const geometry_msgs::msg::Pose & pose, double length)
{
  std::vector<Segment> segments;
  std::size_t nearest = 0;
  double fraction = 0.0;
  double minimum = std::numeric_limits<double>::infinity();
  for (std::size_t i = 1; i < route.poses.size(); ++i) {
    const auto & start = route.poses[i - 1].pose;
    const auto & end = route.poses[i].pose;
    if (distance(start.position, end.position) <= 1e-6) {continue;}
    const double heading = std::atan2(end.position.y - start.position.y,
      end.position.x - start.position.x);
    const int direction = std::cos(heading - yaw(start.orientation)) >= 0.0 ? 1 : -1;
    segments.push_back({start.position, end.position, direction, i - 1, i});
    const auto & segment = segments.back();
    const double t = projection(pose.position, segment);
    const double offset = distance(pose.position, interpolate(segment, t));
    if (offset < minimum) {
      nearest = segments.size() - 1;
      fraction = t;
      minimum = offset;
    }
  }
  if (segments.empty()) {return segments;}
  segments.erase(segments.begin(), segments.begin() + nearest);
  segments.front().start = interpolate(segments.front(), fraction);
  std::size_t count = 0;
  for (auto & segment : segments) {
    const double span = distance(segment.start, segment.end);
    if (span > length) {segment.end = interpolate(segment, length / span);}
    ++count;
    length -= span;
    if (length <= 0.0) {break;}
  }
  segments.resize(count);
  return segments;
}

struct SectionMatch
{
  double nearest{std::numeric_limits<double>::infinity()};
  double same_direction{std::numeric_limits<double>::infinity()};
  bool same_gear{false};
};

inline SectionMatch matchPoint(
  const geometry_msgs::msg::Point & point, const Segment & segment,
  const std::vector<Segment> & other)
{
  SectionMatch match;
  for (const auto & reference : other) {
    const double offset = distance(point, interpolate(reference, projection(point, reference)));
    match.nearest = std::min(match.nearest, offset);
    if (segment.direction == reference.direction) {
      match.same_gear = true;
      const double direction_alignment =
        (segment.end.x - segment.start.x) * (reference.end.x - reference.start.x) +
        (segment.end.y - segment.start.y) * (reference.end.y - reference.start.y);
      if (direction_alignment > 0.0) {
        match.same_direction = std::min(match.same_direction, offset);
      }
    }
  }
  return match;
}

inline bool sectionDiffers(
  const std::vector<Segment> & route, const std::vector<Segment> & other, double grid)
{
  double progress = 0.0;
  for (const auto & segment : route) {
    const double length = distance(segment.start, segment.end);
    const auto samples = std::max(1, static_cast<int>(std::ceil(length / grid)));
    for (int sample = 1; sample <= samples; ++sample) {
      const double t = static_cast<double>(sample) / samples;
      const auto point = interpolate(segment, t);
      // Leave the first cell to robot pose/connector quantization.
      if (progress + length * t <= grid) {continue;}
      const auto match = matchPoint(point, segment, other);
      if (match.nearest > grid + 1e-9 || match.same_direction > grid + 1e-9) {return true;}
    }
    progress += length;
  }
  return false;
}

inline double totalLength(const std::vector<Segment> & route)
{
  double total = 0.0;
  for (const auto & seg : route) {total += distance(seg.start, seg.end);}
  return total;
}

inline std::optional<double> arcProgressAlong(
  const std::vector<Segment> & route, const geometry_msgs::msg::Point & target, double grid)
{
  double progress = 0.0;
  double best_dist = std::numeric_limits<double>::infinity();
  double best_s = 0.0;
  for (const auto & seg : route) {
    const double len = distance(seg.start, seg.end);
    const double t = projection(target, seg);
    const double d = distance(target, interpolate(seg, t));
    if (d < best_dist) {
      best_dist = d;
      best_s = progress + len * t;
    }
    progress += len;
  }
  return best_dist <= grid + 1e-9 ? std::optional<double>(best_s) : std::nullopt;
}

inline bool corridorDiffers(
  const std::vector<Segment> & next, const std::vector<Segment> & current,
  const geometry_msgs::msg::Pose & pose, double grid, double lookahead)
{
  if (!sectionDiffers(next, current, grid) && !sectionDiffers(current, next, grid)) {
    return false;
  }
  const double pose_offset = distance(pose.position, current.front().start);
  const double cand_start_offset = distance(pose.position, next.front().start);
  const double max_connector_offset = std::max(grid, std::min(0.35, 0.45 * lookahead));
  if (cand_start_offset > grid + 1e-9 || pose_offset <= grid + 1e-9 ||
    pose_offset > max_connector_offset)
  {
    return true;
  }
  const double total_next = totalLength(next);
  const double max_connector_len =
    std::min(0.6 * lookahead, std::max(2.0 * grid, pose_offset * 3.0 + grid));
  const double prefix_cap = pose_offset + grid + 1e-9;

  bool rejoined = false;
  double rejoin_s = 0.0;
  geometry_msgs::msg::Point rejoin_point = next.front().start;
  double progress = 0.0;
  for (const auto & segment : next) {
    const double length = distance(segment.start, segment.end);
    const auto samples = std::max(1, static_cast<int>(std::ceil(length / grid)));
    for (int sample = 1; sample <= samples; ++sample) {
      const double t = static_cast<double>(sample) / samples;
      const double s = progress + length * t;
      const auto point = interpolate(segment, t);
      const auto match = matchPoint(point, segment, current);
      if (!match.same_gear) {return true;}
      if (!rejoined) {
        if (s > grid && match.nearest <= grid + 1e-9 && match.same_direction <= grid + 1e-9) {
          rejoined = true;
          rejoin_s = s;
          rejoin_point = point;
        } else {
          if (match.nearest > prefix_cap) {return true;}
          if (s > max_connector_len) {return true;}
        }
      } else {
        if (match.nearest > grid + 1e-9 || match.same_direction > grid + 1e-9) {return true;}
      }
    }
    progress += length;
  }
  if (!rejoined || rejoin_s > max_connector_len || total_next <= 1e-9) {return true;}

  const auto current_rejoin_s = arcProgressAlong(current, rejoin_point, grid);
  if (!current_rejoin_s) {return true;}
  double cur_progress = 0.0;
  for (const auto & segment : current) {
    const double length = distance(segment.start, segment.end);
    const auto samples = std::max(1, static_cast<int>(std::ceil(length / grid)));
    for (int sample = 1; sample <= samples; ++sample) {
      const double t = static_cast<double>(sample) / samples;
      const double s = cur_progress + length * t;
      const auto point = interpolate(segment, t);
      const auto match = matchPoint(point, segment, next);
      if (!match.same_gear) {return true;}
      if (s < *current_rejoin_s - 1e-9) {
        if (match.nearest > prefix_cap) {return true;}
      } else {
        if (match.nearest > grid + 1e-9 || match.same_direction > grid + 1e-9) {return true;}
      }
    }
    cur_progress += length;
  }
  return false;
}

inline std::vector<RotationEvent> forwardRotations(
  const nav_msgs::msg::Path & route, const geometry_msgs::msg::Pose & pose,
  double grid, double lookahead, double turn_tol)
{
  struct RawCluster
  {
    std::size_t start_idx{0};
    std::size_t end_idx{0};
    geometry_msgs::msg::Point position;
    double start_yaw{0.0};
    double end_yaw{0.0};
    double turn{0.0};
  };
  std::vector<RawCluster> clusters;
  std::vector<Segment> segments;
  std::size_t nearest = 0;
  double fraction = 0.0;
  double minimum = std::numeric_limits<double>::infinity();

  for (std::size_t i = 1; i < route.poses.size(); ++i) {
    const auto & a = route.poses[i - 1].pose;
    const auto & b = route.poses[i].pose;
    if (distance(a.position, b.position) <= 1e-6) {
      const double ya = yaw(a.orientation);
      const double yb = yaw(b.orientation);
      const double delta = normalizeAngle(yb - ya);
      if (!clusters.empty() && clusters.back().end_idx == i - 1 &&
        distance(clusters.back().position, a.position) <= 1e-6)
      {
        clusters.back().end_idx = i;
        clusters.back().end_yaw = yb;
        clusters.back().turn += delta;
      } else {
        clusters.push_back({i - 1, i, a.position, ya, yb, delta});
      }
    } else {
      const double heading = std::atan2(b.position.y - a.position.y, b.position.x - a.position.x);
      const int direction = std::cos(heading - yaw(a.orientation)) >= 0.0 ? 1 : -1;
      segments.push_back({a.position, b.position, direction, i - 1, i});
      const auto & seg = segments.back();
      const double t = projection(pose.position, seg);
      const double offset = distance(pose.position, interpolate(seg, t));
      if (offset < minimum) {
        nearest = segments.size() - 1;
        fraction = t;
        minimum = offset;
      }
    }
  }

  std::vector<RotationEvent> events;
  if (segments.empty()) {
    for (const auto & cluster : clusters) {
      if (std::abs(cluster.turn) > turn_tol &&
        distance(cluster.position, pose.position) <= std::max(grid, 0.1))
      {
        events.push_back({cluster.position, cluster.start_yaw, cluster.end_yaw,
          cluster.turn, 0.0, true});
      }
    }
    return events;
  }

  const auto start_point = interpolate(segments[nearest], fraction);
  const std::size_t nearest_start_idx = segments[nearest].start_index;
  std::vector<double> vertex_arc(route.poses.size(), -1.0);
  double accum = 0.0;
  for (std::size_t s = nearest; s < segments.size(); ++s) {
    const auto seg_start = (s == nearest) ? start_point : segments[s].start;
    accum += distance(seg_start, segments[s].end);
    vertex_arc[segments[s].end_index] = accum;
    if (accum > lookahead) {break;}
  }

  for (const auto & cluster : clusters) {
    if (std::abs(cluster.turn) <= turn_tol) {continue;}
    if (cluster.end_idx <= nearest_start_idx) {
      // Only treat the pivot turn right under the active projection point as current.
      if (distance(cluster.position, start_point) <= 1e-6) {
        events.push_back({cluster.position, cluster.start_yaw, cluster.end_yaw,
          cluster.turn, 0.0, true});
      }
      continue;
    }
    double arc = -1.0;
    if (cluster.start_idx == nearest_start_idx &&
      distance(cluster.position, start_point) <= 1e-6)
    {
      arc = 0.0;
    } else if (vertex_arc[cluster.start_idx] >= 0.0) {
      arc = vertex_arc[cluster.start_idx];
    }
    if (arc >= 0.0 && arc <= lookahead + 1e-9) {
      events.push_back({cluster.position, cluster.start_yaw, cluster.end_yaw,
        cluster.turn, arc, arc <= grid + 1e-9});
    }
  }
  return events;
}

inline bool sameRemainingInitialTurn(
  const RotationEvent & cand, const RotationEvent & pub, double turn_tol)
{
  if (cand.turn * pub.turn <= 0.0) {return false;}
  if (std::abs(normalizeAngle(cand.end_yaw - pub.end_yaw)) > turn_tol) {return false;}
  if (std::abs(cand.turn) > std::abs(pub.turn) + turn_tol) {return false;}
  double remaining = normalizeAngle(pub.end_yaw - cand.start_yaw);
  if (std::abs(pub.turn) >= M_PI - turn_tol && remaining * pub.turn <= 0.0) {
    remaining += std::copysign(2.0 * M_PI, pub.turn);
  }
  return std::abs(cand.turn - remaining) <= turn_tol;
}

inline bool rotationsDiffer(
  const nav_msgs::msg::Path & candidate, const nav_msgs::msg::Path & published,
  const geometry_msgs::msg::Pose & pose, double grid, double lookahead)
{
  const double turn_tol = std::max(0.02, grid / lookahead);
  const auto cand_events = forwardRotations(candidate, pose, grid, lookahead, turn_tol);
  const auto pub_events = forwardRotations(published, pose, grid, lookahead, turn_tol);

  std::optional<RotationEvent> cand_init, pub_init;
  std::vector<RotationEvent> cand_fwd, pub_fwd;
  for (const auto & e : cand_events) {
    if (e.near_start && !cand_init) {cand_init = e;}
    else {cand_fwd.push_back(e);}
  }
  for (const auto & e : pub_events) {
    if (e.near_start && !pub_init) {pub_init = e;}
    else {pub_fwd.push_back(e);}
  }

  if (cand_init && !pub_init) {return true;}
  if (!cand_init && pub_init) {
    const double cand_start_yaw = yaw(candidate.poses.front().pose.orientation);
    if (std::abs(normalizeAngle(cand_start_yaw - pub_init->end_yaw)) > turn_tol) {return true;}
  } else if (cand_init && pub_init) {
    if (!sameRemainingInitialTurn(*cand_init, *pub_init, turn_tol)) {return true;}
  }

  const double pos_tol = std::max(2.0 * grid, 0.25);
  std::vector<bool> matched(pub_fwd.size(), false);
  for (const auto & c : cand_fwd) {
    bool found = false;
    for (std::size_t j = 0; j < pub_fwd.size(); ++j) {
      if (matched[j]) {continue;}
      if (distance(c.position, pub_fwd[j].position) <= pos_tol &&
        std::abs(c.turn - pub_fwd[j].turn) <= turn_tol &&
        std::abs(normalizeAngle(c.end_yaw - pub_fwd[j].end_yaw)) <= turn_tol)
      {
        matched[j] = true;
        found = true;
        break;
      }
    }
    if (!found) {return true;}
  }
  for (std::size_t j = 0; j < pub_fwd.size(); ++j) {
    if (!matched[j]) {return true;}
  }
  return false;
}

}  // namespace route_update

inline bool routeChangesAhead(
  const nav_msgs::msg::Path & candidate, const nav_msgs::msg::Path & published,
  const geometry_msgs::msg::Pose & pose, double grid, double lookahead)
{
  if (candidate.poses.empty() || published.poses.empty() ||
    !std::isfinite(grid) || grid <= 0.0 || !std::isfinite(lookahead) || lookahead <= grid)
  {return false;}
  using namespace route_update;
  if (rotationsDiffer(candidate, published, pose, grid, lookahead)) {return true;}
  const auto next = forwardSection(candidate, pose, lookahead);
  const auto current = forwardSection(published, pose, lookahead);
  if (next.empty() || current.empty()) {return next.empty() != current.empty();}
  return corridorDiffers(next, current, pose, grid, lookahead);
}

}  // namespace navigation_neupan_bridge

#endif  // NAVIGATION_NEUPAN_BRIDGE__ROUTE_UPDATE_GATE_HPP_
