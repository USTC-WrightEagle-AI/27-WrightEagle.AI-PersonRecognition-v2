// SPDX-License-Identifier: BSD-3-Clause
#include <gtest/gtest.h>
#include "navigation_neupan_bridge/base_volume_filter.hpp"

using navigation_neupan_bridge::BaseVolumeSlice;

TEST(BaseVolumeFilter, PadsEachAxisAndIncludesTheSolidInterior)
{
  const BaseVolumeSlice slice({-.34, -.26, .34, -.26, .34, .26, -.34, .26}, -.08, .25, .05);
  EXPECT_TRUE(slice.contains(.0, .0, .15));
  EXPECT_TRUE(slice.contains(.39, .31, .30));
  EXPECT_TRUE(slice.contains(-.39, -.31, -.13));
  EXPECT_FALSE(slice.contains(.3901, .0, .15));
  EXPECT_FALSE(slice.contains(.0, -.3101, .15));
  EXPECT_FALSE(slice.contains(.0, .0, .3001));
  EXPECT_FALSE(slice.contains(.0, .0, -.1301));
}

TEST(BaseVolumeFilter, ExpandsChamferedSlicesWithoutUsingTheirWholeBoundingBox)
{
  for (const auto & xy : {std::vector<double>{0., 0., 1., 0., 0., 1.},
      std::vector<double>{0., 1., 1., 0., 0., 0.}})
  {
    const BaseVolumeSlice slice(xy, .30, .36, .05);
    EXPECT_TRUE(slice.contains(.55, .55, .35));
    EXPECT_FALSE(slice.contains(.551, .55, .35));
    EXPECT_FALSE(slice.contains(.9, .9, .35));
    EXPECT_FALSE(slice.contains(.2, .2, .411));
  }
}
