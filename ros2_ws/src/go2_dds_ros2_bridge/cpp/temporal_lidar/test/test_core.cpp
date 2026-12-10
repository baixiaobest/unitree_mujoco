#include "core.hpp"
#include "decode.hpp"
#include <cstring>
#include <gtest/gtest.h>
using namespace temporal;
using Msg = sensor_msgs::msg::PointCloud2;
Msg cloud(bool big = false) {
  Msg m;
  m.header.stamp.sec = 100;
  m.header.frame_id = "lidar";
  m.width = 2;
  m.height = 2;
  m.point_step = 16;
  m.row_step = 40;
  m.is_bigendian = big;
  m.data.resize(80);
  for (int j = 0; j < 4; ++j) {
    sensor_msgs::msg::PointField f;
    f.name = std::array<std::string, 4>{"x", "y", "z", "time"}[j];
    f.offset = j * 4;
    f.datatype = 7;
    f.count = 1;
    m.fields.push_back(f);
  }
  for (int r = 0; r < 2; ++r)
    for (int c = 0; c < 2; ++c)
      for (int j = 0; j < 4; ++j) {
        float v = j == 3 ? float(r * 2 + c) * .01f : float(j + r + c);
        std::array<uint8_t, 4> b;
        std::memcpy(b.data(), &v, 4);
        if (big)
          std::reverse(b.begin(), b.end());
        std::memcpy(m.data.data() + r * 40 + c * 16 + j * 4, b.data(), 4);
      }
  return m;
}
TEST(Decode, PaddedRowsEndianAndLayoutCache) {
  Decoder d;
  auto a = d.decode(cloud(), "time", 1, "map"),
       b = d.decode(cloud(true), "time", 1, "map");
  ASSERT_EQ(a.points.size(), 4u);
  EXPECT_TRUE(a.points[3].isApprox(b.points[3]));
  EXPECT_EQ(a.end, b.end);
  EXPECT_EQ(d.layout_builds, 2u);
  d.decode(cloud(true), "time", 1, "map");
  EXPECT_EQ(d.layout_builds, 2u);
  auto m = cloud();
  std::swap(m.fields[0], m.fields[1]);
  auto changed = d.decode(m, "time", 1, "map");
  EXPECT_TRUE(changed.points[0].isApprox(a.points[0]));
}
TEST(Decode, RejectMalformed) {
  Decoder d;
  auto m = cloud();
  m.data.resize(70);
  EXPECT_THROW(d.decode(m, "time", 1, "map"), std::invalid_argument);
  m = cloud();
  m.row_step = 1;
  EXPECT_THROW(d.decode(m, "time", 1, "map"), std::invalid_argument);
  m = cloud();
  m.fields.pop_back();
  EXPECT_THROW(d.decode(m, "time", 1, "map"), std::invalid_argument);
  m = cloud();
  m.fields[0].offset = 15;
  EXPECT_THROW(d.decode(m, "time", 1, "map"), std::invalid_argument);
  m = cloud();
  m.width = 0;
  EXPECT_THROW(d.decode(m, "time", 1, "map"), std::invalid_argument);
}
TEST(Decode, FailedLayoutDoesNotCorruptCachedLayout) {
  for (uint32_t offset : {4u, 1024u}) {
    Decoder d;
    const auto valid = cloud();
    const auto expected = d.decode(valid, "time", 1, "map");
    auto malformed = valid;
    malformed.point_step = 2048;
    malformed.fields[0].offset = offset;
    malformed.fields
        .pop_back(); // Reject after accepting a changed X selection.
    EXPECT_THROW(d.decode(malformed, "time", 1, "map"), std::invalid_argument);
    EXPECT_EQ(d.layout_builds, 1u);
    // Repeated rejection and a different late validation failure are also safe.
    malformed.fields.push_back(valid.fields.back());
    malformed.fields.back().datatype = 99;
    EXPECT_THROW(d.decode(malformed, "time", 1, "map"), std::invalid_argument);
    const auto recovered = d.decode(valid, "time", 1, "map");
    EXPECT_EQ(d.layout_builds, 1u); // The original cache entry is reused.
    ASSERT_EQ(recovered.points.size(), expected.points.size());
    for (size_t i = 0; i < expected.points.size(); ++i)
      EXPECT_TRUE(recovered.points[i].isApprox(expected.points[i])) << i;
    EXPECT_EQ(recovered.offsets, expected.offsets);
    EXPECT_EQ(recovered.start, expected.start);
    EXPECT_EQ(recovered.end, expected.end);
    auto changed = valid;
    std::swap(changed.fields[0].offset, changed.fields[1].offset);
    const auto replaced = d.decode(changed, "time", 1, "map");
    EXPECT_EQ(d.layout_builds, 2u);
    EXPECT_EQ(replaced.points[0].x(), expected.points[0].y());
  }
}
TEST(Decode, ColdRejectionAndTimeFieldIdentity) {
  Decoder d;
  auto m = cloud();
  EXPECT_THROW(d.decode(m, "missing", 1, "map"), std::invalid_argument);
  EXPECT_EQ(d.layout_builds, 0u);
  auto first = d.decode(m, "time", 1, "map");
  auto second = d.decode(m, "z", 1, "map");
  EXPECT_NE(first.offsets, second.offsets);
  EXPECT_EQ(d.layout_builds, 2u);
}
TEST(Decode, InvalidTimeFiniteFilteringAndOverflow) {
  Decoder d;
  auto m = cloud();
  float bad = -.1f;
  std::memcpy(m.data.data() + 12, &bad, 4);
  EXPECT_THROW(d.decode(m, "time", 1, "map"), std::invalid_argument);
  m = cloud();
  bad = 1e30f;
  std::memcpy(m.data.data() + 12, &bad, 4);
  EXPECT_THROW(d.decode(m, "time", 1, "map"), std::invalid_argument);
  m = cloud();
  bad = std::numeric_limits<float>::quiet_NaN();
  std::memcpy(m.data.data(), &bad, 4);
  EXPECT_EQ(d.decode(m, "time", 1, "map").points.size(), 3u);
  EXPECT_THROW(point_stamp(INT64_MAX - 1, .1), std::invalid_argument);
}
TEST(Core, QuaternionSignAndTime) {
  Quat q(Eigen::AngleAxisd(.4, Vec::UnitY())), other = q;
  other.coeffs() *= -1;
  EXPECT_LT(interpolate(q, other, .3).angularDistance(q), 1e-12);
  Config c;
  EXPECT_TRUE(adjacent(1000000000, 1065000000, c));
  EXPECT_FALSE(adjacent(1, 1, c));
  EXPECT_FALSE(adjacent(1000000000, 1130000000, c));
  EXPECT_EQ(point_stamp(1000000000, .0000000015), 1000000002);
}

TEST(Core, PhysicalRayDeskewPreservesMovingSensorOrigins) {
  temporal::Cloud cloud;
  cloud.points = {temporal::Vec(1, 0, 0), temporal::Vec(1, 0, 0)};
  cloud.offsets = {0., 1.};
  cloud.min_time = 0.; cloud.max_time = 1.;
  temporal::Pose start, end, reference;
  end.p = temporal::Vec(1, 0, 0);
  reference.p = temporal::Vec(1, 0, 0);
  temporal::Points origins, endpoints;
  temporal::deskew_rays(cloud, start, end, reference, 1, origins, endpoints);
  ASSERT_EQ(origins.size(), 2u);
  EXPECT_NEAR(origins[0].x(), -1., 1e-12);
  EXPECT_NEAR(origins[1].x(), 0., 1e-12);
  EXPECT_NEAR(endpoints[0].x(), 0., 1e-12);
  EXPECT_NEAR(endpoints[1].x(), 1., 1e-12);
}
TEST(Core, SelectionAndInvalidConfiguration) {
  std::vector<double> v = {9, 1, 5, 3};
  EXPECT_DOUBLE_EQ(quantile(v, .5), 4);
  EXPECT_DOUBLE_EQ(quantile(v, 0), 1);
  EXPECT_DOUBLE_EQ(quantile(v, 1), 9);
  Config c;
  c.world_bins = 100;
  EXPECT_THROW(c.validate(), std::invalid_argument);
  c.world_bins = 256;
  c.percentile = 2;
  EXPECT_THROW(c.validate(), std::invalid_argument);
}
TEST(Core, BoundaryCoverageAndUnknowns) {
  Config c;
  Reducer r;
  Points p = {Vec(3, 0, 2), Vec(.5, 0, 2), Vec(-3, 0, 0), Vec(0, 0, 0)};
  auto s = r.reduce(p, Pose{}, c, 0, 1);
  EXPECT_EQ(s.states[128], 1);
  EXPECT_EQ(s.states[127], 0);
  auto projection = project({}, Vec::Zero(), c);
  EXPECT_EQ(projection.distances[0], 1);
  EXPECT_EQ(projection.validity[0], 0);
}
