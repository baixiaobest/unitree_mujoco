#include "go2_clock_offset_bridge_cpp/core.hpp"
#include <gtest/gtest.h>
using namespace go2_cloud;
std::vector<Field> fields() {
  return {{"x", 0, 7, 1},
          {"y", 4, 7, 1},
          {"z", 8, 7, 1},
          {"t", 12, 7, 1},
          {"tag", 16, 6, 1}};
}
void put(std::vector<uint8_t> &data, size_t pos, float value,
         bool big = false) {
  std::array<uint8_t, 4> bytes;
  std::memcpy(bytes.data(), &value, 4);
  if (big)
    std::reverse(bytes.begin(), bytes.end());
  std::copy(bytes.begin(), bytes.end(), data.begin() + pos);
}
TEST(Layout, CacheAndInvalidation) {
  Layout l;
  l.update(fields(), 20, false);
  EXPECT_TRUE(l.matches(fields(), 20, false));
  auto next = fields();
  next[3].name = "time";
  EXPECT_FALSE(l.matches(next, 20, false));
  l.update(next, 20, true);
  EXPECT_TRUE(l.big);
  EXPECT_EQ(l.time->name, "time");
  EXPECT_THROW(l.update(fields(), 10, false), std::runtime_error);
  EXPECT_TRUE(l.matches(next, 20, true));
}
TEST(Layout, MissingAndUnsupported) {
  Layout l;
  auto f = fields();
  f[0].datatype = 9;
  EXPECT_THROW(l.update(f, 20, false), std::runtime_error);
  l.update({}, 20, false);
  std::vector<uint8_t> data(20);
  View v(l, data, 1, 1, 20);
  EXPECT_FALSE(scan_duration(v, .065));
  EXPECT_THROW(filter(v, Transform::from_degrees({0, 0, 0})),
               std::runtime_error);
}
TEST(View, ValidateEveryBuffer) {
  Layout l;
  l.update(fields(), 20, false);
  std::vector<uint8_t> data(40);
  EXPECT_THROW(View(l, data, 2, 1, 39), std::runtime_error);
  EXPECT_THROW(View(l, data, 2, 2, 40), std::runtime_error);
  EXPECT_NO_THROW(View(l, data, 2, 1, 0));
}
TEST(Timing, EndianAndUnitInference) {
  for (bool big : {false, true}) {
    Layout l;
    l.update(fields(), 20, big);
    std::vector<uint8_t> data(40);
    put(data, 12, 0, big);
    put(data, 32, 65000, big);
    View v(l, data, 2, 1, 40);
    ASSERT_TRUE(scan_duration(v, .065));
    EXPECT_NEAR(*scan_duration(v, .065), .065, 1e-12);
    EXPECT_FALSE(scan_duration(v, NAN));
    put(data, 32, NAN, big);
    EXPECT_FALSE(scan_duration(v, .065));
  }
}
TEST(Filter, BytePreservationPaddingAndNonfinite) {
  Layout l;
  l.update(fields(), 20, false);
  std::vector<uint8_t> data(96,
                            0xaa); // two rows: 40 payload bytes plus 8 padding
  put(data, 0, 0);
  put(data, 4, 0);
  put(data, 8, 0); // inside with identity transform
  put(data, 20, 2);
  put(data, 24, 0);
  put(data, 28, 0);
  put(data, 48, NAN);
  put(data, 52, 0);
  put(data, 56, 0);
  put(data, 68, 0);
  put(data, 72, 0);
  put(data, 76, 0);
  View v(l, data, 2, 2, 48);
  auto t = Transform::from_degrees({0, 0, 0});
  t.translation = {0, 0, 0};
  auto result = filter(v, t);
  EXPECT_EQ(result.width, 2u);
  EXPECT_EQ(result.removed, 2u);
  ASSERT_EQ(result.data.size(), 40u);
  EXPECT_TRUE(
      std::equal(data.begin() + 20, data.begin() + 40, result.data.begin()));
  EXPECT_TRUE(std::equal(data.begin() + 48, data.begin() + 68,
                         result.data.begin() + 20));
}
TEST(Filter, Float32InclusiveBoundaries) {
  auto t = Transform::from_degrees({0, 0, 0});
  t.translation = {0, 0, 0};
  EXPECT_TRUE(t.removes(.2683f, .4f, .3f));
  EXPECT_TRUE(t.removes(-.4f, -.4f, -.38f));
  EXPECT_FALSE(t.removes(std::nextafter(.2683f, INFINITY), 0, 0));
  EXPECT_FALSE(t.removes(0, 0, INFINITY));
  EXPECT_FALSE(t.removes(NAN, 0, 0));
}
TEST(Filter, EmptyAllAndNoneRemoved) {
  Layout l;
  l.update(fields(), 20, false);
  std::vector<uint8_t> data;
  EXPECT_EQ(
      filter(View(l, data, 0, 0, 0), Transform::from_degrees({0, 0, 0})).width,
      0u);
  data.resize(40);
  auto t = Transform::from_degrees({0, 0, 0});
  t.translation = {0, 0, 0};
  EXPECT_EQ(filter(View(l, data, 2, 1, 40), t).width, 0u);
  put(data, 0, 2);
  put(data, 20, 2);
  EXPECT_EQ(filter(View(l, data, 2, 1, 40), t).data, data);
}
TEST(Filter, RotationUpdateChangesMask) {
  std::vector<uint8_t> data(20);
  put(data, 0, .2);
  put(data, 4, .3);
  Layout l;
  l.update(fields(), 20, false);
  View v(l, data, 1, 1, 20);
  EXPECT_EQ(filter(v, Transform::from_degrees({0, 0, 0})).width, 1u);
  EXPECT_EQ(filter(v, Transform::from_degrees({0, 0, 90})).width, 0u);
}
TEST(Offset, HeaderTimingWindowAndQuantile) {
  Offset o;
  EXPECT_EQ(o.update(1000000000, 2000000000, {}), 2000000000);
  EXPECT_EQ(o.update(1100000000, 2110000000, .01), 2100000000);
  o.window = .25;
  EXPECT_EQ(o.update(2000000000, 4000000000, {}), 4000000000);
  EXPECT_EQ(o.count, 3u);
}
TEST(Offset, ScanEndPreservesScanStart) {
  Offset o;
  EXPECT_EQ(o.update(1000000000, 2065000000, .065), 2000000000);
}
TEST(Filter, AllFloat32BoundaryNeighbors) {
  auto t = Transform::from_degrees({0, 0, 0});
  t.translation = {0, 0, 0};
  for (size_t axis = 0; axis < 3; ++axis) {
    const std::array<float, 3> low{-.4f, -.4f, -.38f}, high{.2683f, .4f, .3f};
    std::array<float, 3> p{};
    p[axis] = low[axis];
    EXPECT_TRUE(t.removes(p[0], p[1], p[2]));
    p[axis] = std::nextafter(low[axis], -INFINITY);
    EXPECT_FALSE(t.removes(p[0], p[1], p[2]));
    p[axis] = high[axis];
    EXPECT_TRUE(t.removes(p[0], p[1], p[2]));
    p[axis] = std::nextafter(high[axis], INFINITY);
    EXPECT_FALSE(t.removes(p[0], p[1], p[2]));
  }
}
TEST(Numbers, AllSupportedTypesAndUnalignedLoads) {
  std::vector<uint8_t> data(16);
  auto check = [&](auto value, uint8_t datatype) {
    std::memcpy(data.data() + 1, &value, sizeof(value));
    EXPECT_DOUBLE_EQ(number(data.data(), Field{"value", 1, datatype, 1}, false),
                     double(value));
  };
  check(int8_t(-3), 1);
  check(uint8_t(253), 2);
  check(int16_t(-234), 3);
  check(uint16_t(65000), 4);
  check(int32_t(-123456), 5);
  check(uint32_t(4000000000), 6);
  check(float(.25), 7);
  check(double(.125), 8);
}
TEST(Timing, MultipleTimeElementsAndPriority) {
  Layout l;
  auto f = fields();
  f[3].count = 2;
  f.push_back({"time", 0, 7, 1});
  l.update(f, 20, false);
  EXPECT_EQ(l.time->name, "t");
  std::vector<uint8_t> data(20);
  put(data, 12, 0);
  put(data, 16, .065f);
  View view(l, data, 1, 1, 20);
  ASSERT_TRUE(scan_duration(view, .065));
  EXPECT_NEAR(*scan_duration(view, .065), .065, 1e-8);
}

// A finite point time can still overflow the int64 nanosecond conversion in
// Offset::update. Reject it so the node can use header-only timing.
TEST(Timing, RejectDurationOutsideNanosecondRange) {
  Layout l;
  l.update(fields(), 20, false);
  std::vector<uint8_t> data(40);
  put(data, 12, 0.f);
  put(data, 32, 1e30f);
  View view(l, data, 2, 1, 40);
  EXPECT_FALSE(scan_duration(view, .065).has_value());
}
TEST(Offset, UnsafeScanTimesFallBackToHeader) {
  for (double duration : {1e30, double(INFINITY), double(NAN), -1., 0x1p63 / 1e9}) {
    Offset o;
    EXPECT_EQ(o.update(1000000000, 2000000000, duration), 2000000000);
    ASSERT_TRUE(o.value);
    EXPECT_DOUBLE_EQ(*o.value, 1.);
  }
  Offset o;
  EXPECT_EQ(o.update(INT64_MAX - 100, INT64_MAX - 50, .065), INT64_MAX - 50);
}
TEST(Offset, ExtremeTimestampArithmeticIsDefined) {
  Offset o;
  EXPECT_GE(o.update(INT64_MIN, INT64_MAX, 1e30), 0);
  o.window = 1e30;
  EXPECT_GE(o.update(INT64_MAX, INT64_MIN, 1e30), 0);
}
TEST(Timing, OversizedFiniteFloat32ReachesSafeFallback) {
  Layout l;
  l.update(fields(), 20, false);
  std::vector<uint8_t> data(40);
  put(data, 12, 0);
  put(data, 32, 1e30f);
  auto duration = scan_duration(View(l, data, 2, 1, 40), .065);
  EXPECT_FALSE(duration);
  Offset o;
  EXPECT_EQ(o.update(1000000000, 2000000000, duration), 2000000000);
}
