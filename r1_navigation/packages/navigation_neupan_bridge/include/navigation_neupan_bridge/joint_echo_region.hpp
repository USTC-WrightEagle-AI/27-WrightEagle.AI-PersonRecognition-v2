// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

namespace navigation_neupan_bridge
{

inline std::vector<std::pair<std::string, std::string>> articulatedMeshPairs()
{
  std::vector<std::pair<std::string, std::string>> pairs;
  for (const std::string side : {"left_", "right_"}) {
    auto parent = side + "base";
    for (int index = 1; index <= 7; ++index) {
      auto child = side + "link" + std::to_string(index);
      pairs.emplace_back(parent, child);
      parent = std::move(child);
    }
    const std::string gripper = side == "left_" ? "L_omniPicker_" : "R_omniPicker_";
    for (const std::string finger : {"narrow", "wide"}) {
      parent = gripper + "base_link";
      for (int index = 1; index <= 3; ++index) {
        auto child = gripper + "hand_" + finger + std::to_string(index) + "_Link";
        pairs.emplace_back(parent, child);
        parent = std::move(child);
      }
      pairs.emplace_back(gripper + "base_link", gripper + "hand_" + finger + "_loop_Link");
    }
  }
  return pairs;
}

struct JointEchoRegion
{
  Eigen::AlignedBox3d local_bounds;
  Eigen::AlignedBox3d sensor_bounds;
  Eigen::Isometry3d sensor_to_link;
  double padding_squared;
  std::size_t link;
  std::size_t joint;

  static std::optional<JointEchoRegion> make(
    const Eigen::AlignedBox3d & mesh, const Eigen::Isometry3d & sensor_to_link,
    const Eigen::Vector3d & joint_in_sensor, double padding, std::size_t link, std::size_t joint)
  {
    // Trim the mesh bounds around the actual joint before adding padding.
    // This is deliberately a volume test, including the gaps between meshes.
    constexpr double joint_half_width = .065;
    const Eigen::Vector3d pivot = sensor_to_link * joint_in_sensor;
    const Eigen::Vector3d extent = Eigen::Vector3d::Constant(joint_half_width);
    const Eigen::AlignedBox3d clipped(
      mesh.min().cwiseMax(pivot - extent), mesh.max().cwiseMin(pivot + extent));
    if (clipped.isEmpty()) {return std::nullopt;}

    const Eigen::Isometry3d link_to_sensor = sensor_to_link.inverse();
    const Eigen::Vector3d center = link_to_sensor * clipped.center();
    const Eigen::Vector3d half_width =
      link_to_sensor.linear().cwiseAbs() * (clipped.sizes() * .5) +
      Eigen::Vector3d::Constant(padding);
    return JointEchoRegion{
      clipped, Eigen::AlignedBox3d(center - half_width, center + half_width),
      sensor_to_link, padding * padding, link, joint};
  }

  bool contains(const Eigen::Vector3d & point) const
  {
    return sensor_bounds.contains(point) &&
           local_bounds.squaredExteriorDistance(sensor_to_link * point) <= padding_squared + 1.e-12;
  }
};

}  // namespace navigation_neupan_bridge
