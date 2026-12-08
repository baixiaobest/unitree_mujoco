// Unit tests for go2_cbf_control/map_core.hpp. The geometric cases mirror
// go2_dds_ros2_bridge/test/test_cbf_map.py so the port keeps the same
// behaviour as the Python reference.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include "go2_cbf_control/map_core.hpp"

namespace {

using go2_cbf_control::FloorParams;
using go2_cbf_control::FloorResult;
using go2_cbf_control::RecomputeGate;

Eigen::Vector3d point(const double x, const double y, const double z) {
  return Eigen::Vector3d(x, y, z);
}

// 41x41 ground grid spanning [-2, 2]^2, exactly as the Python fixtures build it.
std::vector<Eigen::Vector3d> ground_grid() {
  std::vector<Eigen::Vector3d> points;
  points.reserve(41 * 41);
  for (int ix = 0; ix < 41; ++ix) {
    const double x = -2.0 + 4.0 * static_cast<double>(ix) / 40.0;
    for (int iy = 0; iy < 41; ++iy) {
      const double y = -2.0 + 4.0 * static_cast<double>(iy) / 40.0;
      points.push_back(point(x, y, 0.05 * x - 0.03 * y - 0.3));
    }
  }
  return points;
}

std::string temp_path(const std::string & name) {
  return "/tmp/go2_map_core_" + name + ".pcd";
}

void write_file(const std::string & path, const std::string & contents) {
  std::ofstream stream(path, std::ios::binary);
  ASSERT_TRUE(stream.good());
  stream.write(contents.data(), static_cast<std::streamsize>(contents.size()));
}

TEST(MapCorePcd, BinaryWithExtraField) {
  const std::string path = temp_path("binary");
  std::string contents =
    "VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
    "WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary\n";
  const float records[2][4] = {{1.0f, 2.0f, 3.0f, 4.0f}, {-1.0f, 0.0f, 0.5f, 1.0f}};
  contents.append(reinterpret_cast<const char *>(records), sizeof(records));
  write_file(path, contents);

  const std::vector<Eigen::Vector3d> points = go2_cbf_control::load_pcd_xyz(path);
  ASSERT_EQ(points.size(), 2u);
  EXPECT_DOUBLE_EQ(points[0].x(), 1.0);
  EXPECT_DOUBLE_EQ(points[0].y(), 2.0);
  EXPECT_DOUBLE_EQ(points[0].z(), 3.0);
  EXPECT_DOUBLE_EQ(points[1].z(), 0.5);
  std::remove(path.c_str());
}

TEST(MapCorePcd, Ascii) {
  const std::string path = temp_path("ascii");
  write_file(path,
             "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
             "WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n1 2 3\n-1 0 0.5\n");
  const std::vector<Eigen::Vector3d> points = go2_cbf_control::load_pcd_xyz(path);
  ASSERT_EQ(points.size(), 2u);
  EXPECT_DOUBLE_EQ(points[0].z(), 3.0);
  EXPECT_DOUBLE_EQ(points[1].x(), -1.0);
  std::remove(path.c_str());
}

TEST(MapCorePcd, DenseBinaryMapCanBeDownsampledBeforeLocalProcessing) {
  const std::string path = temp_path("dense_binary");
  // A 12 MiB raw map can contain over a million returns while reducing to
  // just one voxel. The Python loader accepts this valid PCD.
  constexpr std::size_t count = (1u << 20) + 1;
  {
    std::ofstream stream(path, std::ios::binary);
    ASSERT_TRUE(stream.good());
    stream << "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH "
           << count << "\nHEIGHT 1\nPOINTS " << count << "\nDATA binary\n";
    const float xyz[3] = {0.01f, 0.02f, -0.3f};
    for (std::size_t index = 0; index < count; ++index) {
      stream.write(reinterpret_cast<const char *>(xyz), sizeof(xyz));
    }
  }
  // Remove the fixture even when the loader throws.
  try {
    const auto points = go2_cbf_control::load_pcd_xyz(path);
    EXPECT_EQ(points.size(), count);
    EXPECT_EQ(go2_cbf_control::voxel_downsample(points, 0.1).size(), 1u);
  } catch (...) {
    std::remove(path.c_str());
    throw;
  }
  std::remove(path.c_str());
}

TEST(MapCorePcd, RejectsMultiCountField) {
  const std::string path = temp_path("count");
  write_file(path,
             "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 2 1\nPOINTS 1\nDATA ascii\n"
             "1 2 3\n");
  EXPECT_THROW(go2_cbf_control::load_pcd_xyz(path), std::runtime_error);
  std::remove(path.c_str());
}

TEST(MapCorePcd, FileByteLimitIsConfigurableAndInclusive) {
  const std::string path = temp_path("byte_limit");
  for (const std::string mode : {"ascii", "binary"}) {
    std::string contents = "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nPOINTS 1\nDATA " + mode + "\n";
    if (mode == "ascii") {
      contents += "1 2 3\n";
    } else {
      const float xyz[3] = {1, 2, 3};
      contents.append(reinterpret_cast<const char *>(xyz), sizeof(xyz));
    }
    write_file(path, contents);
    EXPECT_THROW(go2_cbf_control::load_pcd_xyz(path, contents.size() - 1), std::runtime_error);
    EXPECT_EQ(go2_cbf_control::load_pcd_xyz(path, contents.size()).size(), 1u);
    EXPECT_THROW(go2_cbf_control::load_pcd_xyz(path, 0), std::runtime_error);
  }
  std::remove(path.c_str());
}

TEST(MapCorePcd, RejectsInvalidBinarySizesBeforeAllocation) {
  const std::string path = temp_path("invalid_size");
  for (const std::string count : {"2", "-1", "9223372036854775807"}) {
    // Two points with only one point's payload is truncated. The huge count
    // overflows count * point_step; neither may trigger a header-sized reserve.
    std::string contents = "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nPOINTS " + count + "\nDATA binary\n";
    const float xyz[3] = {1, 2, 3};
    contents.append(reinterpret_cast<const char *>(xyz), sizeof(xyz));
    write_file(path, contents);
    EXPECT_THROW(go2_cbf_control::load_pcd_xyz(path), std::runtime_error);
  }
  std::remove(path.c_str());
}

TEST(MapCorePcd, DropsNonFiniteRows) {
  const std::string path = temp_path("nan");
  write_file(path,
             "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nPOINTS 2\nDATA ascii\n"
             "1 2 3\nnan 0 0\n");
  const std::vector<Eigen::Vector3d> points = go2_cbf_control::load_pcd_xyz(path);
  ASSERT_EQ(points.size(), 1u);
  std::remove(path.c_str());
}

TEST(MapCoreVoxel, PreservesSeparateHeights) {
  std::vector<Eigen::Vector3d> points{
    point(0.01, 0, 0), point(0.02, 0, 0.01), point(0.01, 0, 0.3)};
  const std::vector<Eigen::Vector3d> result = go2_cbf_control::voxel_downsample(points, 0.1);
  ASSERT_EQ(result.size(), 2u);
  EXPECT_DOUBLE_EQ(result[0].x(), 0.01);
  EXPECT_DOUBLE_EQ(result[1].z(), 0.3);
}

TEST(MapCoreVoxel, RejectsInvalidSize) {
  const std::vector<Eigen::Vector3d> points{point(0, 0, 0)};
  EXPECT_THROW(go2_cbf_control::voxel_downsample(points, 0.0), std::invalid_argument);
  EXPECT_THROW(go2_cbf_control::voxel_downsample(points, -1.0), std::invalid_argument);
}

TEST(MapCoreFloor, RejectsGroundAndFront) {
  std::vector<Eigen::Vector3d> points = ground_grid();
  const Eigen::Vector3d rear(-1.0, 0.0, -0.3 + 0.05 * -1.0 + 0.5);
  const Eigen::Vector3d front(1.0, 0.0, -0.3 + 0.05 + 0.5);
  points.push_back(rear);
  points.push_back(front);

  FloorParams params;
  params.min_support_points = 1;
  const auto result = go2_cbf_control::floor_and_rear_base(points, params);
  ASSERT_TRUE(result.has_value());
  EXPECT_GT(result->support.size(), 100u);
  EXPECT_NEAR(result->plane.x(), 0.05, 0.01);
  EXPECT_NEAR(result->plane.y(), -0.03, 0.01);
  EXPECT_NEAR(result->plane.z(), -0.3, 0.01);
  ASSERT_EQ(result->rear.size(), 1u);
  EXPECT_TRUE(result->rear[0].isApprox(rear, 1e-9));
}

TEST(MapCoreFloor, RearIsMeasuredFromTheLidarOrigin) {
  std::vector<Eigen::Vector3d> points;
  for (int ix = 0; ix < 41; ++ix) {
    const double x = -2.0 + 4.0 * static_cast<double>(ix) / 40.0;
    for (int iy = 0; iy < 41; ++iy) {
      const double y = -2.0 + 4.0 * static_cast<double>(iy) / 40.0;
      points.push_back(point(x, y, -0.3));
    }
  }
  const Eigen::Vector3d side(0.15, 0.5, 0.2);
  points.push_back(side);
  points.push_back(point(0.5, 0.5, 0.2));

  FloorParams params;
  params.min_support_points = 1;
  params.lidar_origin_xy = Eigen::Vector2d(0.3183, 0.00482);
  const auto result = go2_cbf_control::floor_and_rear_base(points, params);
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->rear.size(), 1u);
  EXPECT_TRUE(result->rear[0].isApprox(side, 1e-9));
}

TEST(MapCoreFloor, NoFloorDoesNotMakeObstacles) {
  std::vector<Eigen::Vector3d> wall;
  for (int index = 0; index < 80; ++index) {
    const double t = static_cast<double>(index) / 79.0;
    wall.push_back(point(-1.0, -1.0 + 2.0 * t, t));
  }
  EXPECT_FALSE(go2_cbf_control::floor_and_rear_base(wall, FloorParams()).has_value());
}

TEST(MapCoreFloor, RangeIsMeasuredFromTheLidarOrigin) {
  std::vector<Eigen::Vector3d> points = ground_grid();
  for (Eigen::Vector3d & sample : points) sample.z() = -0.3;
  const Eigen::Vector3d near_point(-2.0, 0.0, 0.2);
  points.push_back(near_point);
  points.push_back(point(-4.0, 0.0, 0.2));

  FloorParams params;
  params.min_support_points = 1;
  params.max_range = 3.0;
  const auto result = go2_cbf_control::floor_and_rear_base(points, params);
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->rear.size(), 1u);
  EXPECT_TRUE(result->rear[0].isApprox(near_point, 1e-9));
}

TEST(MapCoreFloor, TooFewPointsReturnsEmpty) {
  std::vector<Eigen::Vector3d> points;
  for (int index = 0; index < 10; ++index) {
    points.push_back(point(0.1 * index, 0.0, 0.0));
  }
  EXPECT_FALSE(go2_cbf_control::floor_and_rear_base(points, FloorParams()).has_value());
}

TEST(MapCoreSupport, RejectsSparseReturns) {
  std::vector<Eigen::Vector3d> points{
    point(-1.0, 0, 0.3), point(-1.08, 0, 0.32), point(-0.95, 0.05, 0.31),
    point(-2.0, 0, 0.3), point(-2.05, 0, 0.3)};
  std::vector<Eigen::Vector3d> accepted;
  std::vector<Eigen::Vector3d> rejected;
  go2_cbf_control::supported_obstacles(points, 0.2, 3, accepted, rejected);
  EXPECT_EQ(accepted.size(), 3u);
  EXPECT_EQ(rejected.size(), 2u);
  for (std::size_t index = 0; index < accepted.size(); ++index) {
    EXPECT_TRUE(accepted[index].isApprox(points[index], 1e-12));
  }
}

TEST(MapCoreBinning, KeepsNearestPointPerSector) {
  std::vector<Eigen::Vector3d> points;
  // Flat floor so the plane fit is exact, then two returns in the same sector.
  for (int ix = 0; ix < 41; ++ix) {
    for (int iy = 0; iy < 41; ++iy) {
      points.push_back(point(-2.0 + 0.1 * ix, -2.0 + 0.1 * iy, -0.3));
    }
  }
  const Eigen::Vector3d near_hit(-1.0, 0.05, 0.2);
  const Eigen::Vector3d far_hit(-2.5, 0.1, 0.2);
  points.push_back(far_hit);
  points.push_back(near_hit);

  FloorParams params;
  params.min_support_points = 1;
  params.lidar_origin_xy =
    Eigen::Vector2d(go2_cbf_control::kDefaultLidarTfXyz[0], go2_cbf_control::kDefaultLidarTfXyz[1]);
  const auto result = go2_cbf_control::floor_and_rear_base(points, params);
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->rear.size(), 1u);
  EXPECT_TRUE(result->rear[0].isApprox(near_hit, 1e-9));
}

TEST(MapCoreGate, RecomputesOnlyOnMeaningfulMotion) {
  RecomputeGate gate(0.05, 2.0, 1.0);
  const Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  const Eigen::Quaterniond identity = Eigen::Quaterniond::Identity();
  EXPECT_TRUE(gate.should_recompute(origin, identity, 0));
  gate.accept(origin, identity, 0);

  EXPECT_FALSE(gate.should_recompute(point(0.02, 0.0, 0.0), identity, 10'000'000));
  EXPECT_TRUE(gate.should_recompute(point(0.10, 0.0, 0.0), identity, 10'000'000));
  EXPECT_FALSE(gate.should_recompute(origin, identity, 10'000'000));

  const Eigen::Quaterniond turned(Eigen::AngleAxisd(3.0 * go2_cbf_control::kPi / 180.0,
                                                   Eigen::Vector3d::UnitZ()));
  EXPECT_TRUE(gate.should_recompute(origin, turned, 10'000'000));
  EXPECT_FALSE(gate.should_recompute(
    origin, Eigen::Quaterniond(Eigen::AngleAxisd(0.5 * go2_cbf_control::kPi / 180.0,
                                                 Eigen::Vector3d::UnitZ())),
    10'000'000));
  // Safety refresh after the configured period.
  EXPECT_TRUE(gate.should_recompute(origin, identity, 1'500'000'000));
}

TEST(MapIndex, CollectsRadiusNeighbourhood) {
  std::vector<Eigen::Vector3d> points;
  for (int ix = 0; ix < 100; ++ix) {
    for (int iy = 0; iy < 100; ++iy) {
      points.push_back(point(0.1 * ix, 0.1 * iy, 0.0));
    }
  }
  go2_cbf_control::StaticMapIndex index;
  index.build(points, 1.0);
  std::vector<std::size_t> indices;
  index.collect_radius(Eigen::Vector2d(5.0, 5.0), 1.0, indices);
  // Exact count from a brute-force comparison.
  std::size_t expected = 0;
  for (const Eigen::Vector3d & sample : points) {
    if ((sample.head<2>() - Eigen::Vector2d(5.0, 5.0)).norm() <= 1.0) ++expected;
  }
  EXPECT_EQ(indices.size(), expected);
  EXPECT_GT(expected, 200u);
}

TEST(MapCorePerformance, TwelveThousandPointsUnderFiveMilliseconds) {
  // Realistic live load: ~12.4k in-range points out of a 16.7k voxel map.
  std::vector<Eigen::Vector3d> points;
  points.reserve(13000);
  for (int ix = 0; ix < 110; ++ix) {
    for (int iy = 0; iy < 110; ++iy) {
      const double x = -1.1 + 0.02 * ix;
      const double y = -1.1 + 0.02 * iy;
      points.push_back(point(x, y, -0.3 + 0.02 * x));
    }
  }
  for (int index = 0; index < 900; ++index) {
    const double angle = 2.0 * go2_cbf_control::kPi * static_cast<double>(index) / 900.0;
    points.push_back(point(-2.6 * std::cos(angle), -2.6 * std::sin(angle), 0.4));
  }
  FloorParams params;
  params.min_support_points = 1;
  go2_cbf_control::FloorWorkspace workspace;
  FloorResult result;

  double best = 1e9;
  for (int iteration = 0; iteration < 5; ++iteration) {
    const auto start = std::chrono::steady_clock::now();
    const bool ok = go2_cbf_control::floor_and_rear_base(points, params, workspace, result);
    const double elapsed = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();
    ASSERT_TRUE(ok);
    best = std::min(best, elapsed);
  }
  EXPECT_LT(best, 0.005) << "floor_and_rear_base took " << best * 1e3 << " ms";
}

}  // namespace
