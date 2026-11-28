// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "navigation_neupan_bridge/convex_footprint_contains.hpp"

namespace navigation_neupan_bridge
{

class BaseVolumeSlice
{
public:
  BaseVolumeSlice(const std::vector<double> & xy, double z_min, double z_max, double padding)
  {
    if (!std::isfinite(z_min) || !std::isfinite(z_max) || z_min >= z_max ||
      !std::isfinite(padding) || padding < 0. ||
      !convexFootprintContains(xy, xy, 0., 0., 0.))
    {
      throw std::invalid_argument("invalid_base_volume_slice");
    }

    lower_ = {std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::infinity(), z_min - padding};
    upper_ = {-lower_[0], -lower_[1], z_max + padding};
    double twice_area = 0.;
    for (std::size_t i = 0; i < xy.size(); i += 2) {
      const std::size_t j = (i + 2) % xy.size();
      twice_area += xy[i] * xy[j + 1] - xy[j] * xy[i + 1];
      lower_[0] = std::min(lower_[0], xy[i] - padding);
      lower_[1] = std::min(lower_[1], xy[i + 1] - padding);
      upper_[0] = std::max(upper_[0], xy[i] + padding);
      upper_[1] = std::max(upper_[1], xy[i + 1] + padding);
    }
    const double orientation = twice_area > 0. ? 1. : -1.;
    for (std::size_t i = 0; i < xy.size(); i += 2) {
      const std::size_t j = (i + 2) % xy.size();
      const double nx = orientation * (xy[j + 1] - xy[i + 1]);
      const double ny = orientation * (xy[i] - xy[j]);
      // The shifted edges and the X/Y bounds together describe the
      // Minkowski sum with an axis-aligned padding square.
      planes_.push_back({nx, ny, nx * xy[i] + ny * xy[i + 1] +
        padding * (std::abs(nx) + std::abs(ny))});
    }
  }

  bool contains(double x, double y, double z) const
  {
    constexpr double epsilon = 1.e-10;
    if (x < lower_[0] - epsilon || x > upper_[0] + epsilon ||
      y < lower_[1] - epsilon || y > upper_[1] + epsilon ||
      z < lower_[2] - epsilon || z > upper_[2] + epsilon)
    {
      return false;
    }
    for (const auto & plane : planes_) {
      if (plane[0] * x + plane[1] * y > plane[2] + epsilon) {return false;}
    }
    return true;
  }

private:
  std::array<double, 3> lower_, upper_;
  std::vector<std::array<double, 3>> planes_;
};

}  // namespace navigation_neupan_bridge
