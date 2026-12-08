#pragma once
// ROS-independent port of go2_dds_ros2_bridge/cbf_map.py plus the floor/rear
// extraction performed by go2_dds_ros2_bridge/nodes/cbf_map_obstacles_node.py.
// Keep this translation unit free of ROS headers so the parity test can compile
// it with plain g++.
//
// The Python reference is rebuilt from scratch on every 10 Hz tick with
// per-iteration NumPy calls. Here every stage runs in plain C++ over reused
// buffers: the 80-iteration RANSAC costs microseconds instead of ~15 ms of
// NumPy dispatch, the support filter uses a hash grid instead of a fresh
// cKDTree, and the static map is indexed once at load time.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "go2_cbf_control/frames.hpp"

namespace go2_cbf_control {

inline constexpr std::size_t kMapRearBins = 64;
inline constexpr std::size_t kDefaultMaxMapFileBytes = 256u * 1024u * 1024u;

// ---------------------------------------------------------------------------
// PCD reader (load_pcd_xyz)
// ---------------------------------------------------------------------------

namespace detail {

struct PcdField {
  std::string name;
  int size{};
  char type{};
};

struct PcdHeader {
  std::vector<PcdField> fields;
  std::size_t count{};
  std::size_t point_step{};
  std::string data_mode;
  std::size_t data_offset{};
};

inline std::vector<std::string> split_whitespace(const std::string & line) {
  std::vector<std::string> tokens;
  std::size_t index = 0;
  while (index < line.size()) {
    while (index < line.size() &&
           (line[index] == ' ' || line[index] == '\t' || line[index] == '\r' ||
            line[index] == '\n')) {
      ++index;
    }
    const std::size_t start = index;
    while (index < line.size() && line[index] != ' ' && line[index] != '\t' &&
           line[index] != '\r' && line[index] != '\n') {
      ++index;
    }
    if (index > start) tokens.push_back(line.substr(start, index - start));
  }
  return tokens;
}

inline PcdHeader read_pcd_header(std::ifstream & stream) {
  std::vector<std::string> names;
  std::vector<int> sizes;
  std::vector<char> types;
  std::vector<int> counts;
  std::size_t points = 0;
  bool have_points = false;
  std::string data_mode;
  std::string line;
  while (true) {
    if (!std::getline(stream, line)) throw std::runtime_error("PCD has no DATA field");
    const std::vector<std::string> tokens = split_whitespace(line);
    if (tokens.empty() || tokens[0][0] == '#') continue;
    std::string key = tokens[0];
    for (char & character : key) character = static_cast<char>(std::toupper(character));
    if (key == "FIELDS") {
      names.assign(tokens.begin() + 1, tokens.end());
    } else if (key == "SIZE") {
      sizes.clear();
      for (std::size_t index = 1; index < tokens.size(); ++index) {
        sizes.push_back(std::stoi(tokens[index]));
      }
    } else if (key == "TYPE") {
      types.clear();
      for (std::size_t index = 1; index < tokens.size(); ++index) {
        types.push_back(tokens[index].empty() ? ' ' : tokens[index][0]);
      }
    } else if (key == "COUNT") {
      counts.clear();
      for (std::size_t index = 1; index < tokens.size(); ++index) {
        counts.push_back(std::stoi(tokens[index]));
      }
    } else if (key == "POINTS") {
      if (tokens.size() > 1) {
        const auto declared_points = std::stoll(tokens[1]);
        if (declared_points < 0) throw std::runtime_error("Invalid negative PCD POINTS");
        points = static_cast<std::size_t>(declared_points);
        have_points = true;
      }
    } else if (key == "DATA") {
      data_mode = tokens.size() > 1 ? tokens[1] : std::string();
      break;
    }
  }
  if (names.empty() || sizes.size() != names.size() || types.size() != names.size()) {
    throw std::runtime_error("PCD header is missing FIELDS/SIZE/TYPE");
  }
  if (!have_points) throw std::runtime_error("PCD header is missing POINTS");
  if (counts.empty()) counts.assign(names.size(), 1);
  if (counts.size() != names.size()) throw std::runtime_error("PCD COUNT does not match FIELDS");
  PcdHeader header;
  header.count = points;
  header.data_mode = data_mode;
  header.data_offset = static_cast<std::size_t>(stream.tellg());
  std::size_t offset = 0;
  for (std::size_t index = 0; index < names.size(); ++index) {
    if (counts[index] != 1) throw std::runtime_error("PCD fields with COUNT != 1 are unsupported");
    const int size = sizes[index];
    const char type = types[index];
    if (type != 'F' && type != 'I' && type != 'U') {
      throw std::runtime_error("Unsupported PCD field type");
    }
    if (size != 1 && size != 2 && size != 4 && size != 8) {
      throw std::runtime_error("Unsupported PCD field size");
    }
    header.fields.push_back(PcdField{names[index], size, type});
    offset += static_cast<std::size_t>(size);
  }
  header.point_step = offset;
  return header;
}

// Reads one numeric field of the declared PCD type at `offset` and widens it to
// double, matching the numpy structured dtype the Python reference builds.
inline double read_pcd_value(
  const std::vector<uint8_t> & buffer, const std::size_t offset, const PcdField & field) {
  double value = 0.0;
  const uint8_t * address = buffer.data() + offset;
  if (field.type == 'F') {
    if (field.size == 4) {
      float narrowed;
      std::memcpy(&narrowed, address, sizeof(narrowed));
      value = static_cast<double>(narrowed);
    } else if (field.size == 8) {
      std::memcpy(&value, address, sizeof(value));
    } else {
      throw std::runtime_error("Unsupported PCD field size");
    }
    return value;
  }
  switch (field.size) {
    case 1: {
      if (field.type == 'I') {
        int8_t narrowed;
        std::memcpy(&narrowed, address, sizeof(narrowed));
        value = static_cast<double>(narrowed);
      } else {
        uint8_t widened;
        std::memcpy(&widened, address, sizeof(widened));
        value = static_cast<double>(widened);
      }
      break;
    }
    case 2: {
      if (field.type == 'I') {
        int16_t narrowed;
        std::memcpy(&narrowed, address, sizeof(narrowed));
        value = static_cast<double>(narrowed);
      } else {
        uint16_t widened;
        std::memcpy(&widened, address, sizeof(widened));
        value = static_cast<double>(widened);
      }
      break;
    }
    case 4: {
      if (field.type == 'I') {
        int32_t narrowed;
        std::memcpy(&narrowed, address, sizeof(narrowed));
        value = static_cast<double>(narrowed);
      } else {
        uint32_t widened;
        std::memcpy(&widened, address, sizeof(widened));
        value = static_cast<double>(widened);
      }
      break;
    }
    case 8: {
      if (field.type == 'I') {
        int64_t narrowed;
        std::memcpy(&narrowed, address, sizeof(narrowed));
        value = static_cast<double>(narrowed);
      } else {
        uint64_t widened;
        std::memcpy(&widened, address, sizeof(widened));
        value = static_cast<double>(widened);
      }
      break;
    }
    default:
      throw std::runtime_error("Unsupported PCD field size");
  }
  return value;
}

struct VoxelKey {
  int64_t x{};
  int64_t y{};
  int64_t z{};

  bool operator==(const VoxelKey & other) const {
    return x == other.x && y == other.y && z == other.z;
  }
};

struct VoxelHash {
  std::size_t operator()(const VoxelKey & key) const {
    std::size_t seed = 0xcbf29ce484222325ULL;
    const auto mix = [&seed](const int64_t value) {
      seed ^= static_cast<std::size_t>(static_cast<uint64_t>(value));
      seed *= 0x100000001b3ULL;
      seed ^= seed >> 29;
    };
    mix(key.x);
    mix(key.y);
    mix(key.z);
    return seed;
  }
};

inline double quantile_035(const std::vector<double> & values) {
  // Mirrors numpy.quantile(values, 0.35) with the default linear method.
  const std::size_t size = values.size();
  if (size == 0) return 0.0;
  const double position = 0.35 * static_cast<double>(size - 1);
  const std::size_t lower = static_cast<std::size_t>(std::floor(position));
  const std::size_t upper = std::min(size - 1, lower + 1);
  const double fraction = position - static_cast<double>(lower);
  if (lower == upper) return values[lower];
  std::vector<double> scratch(values);
  std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(upper), scratch.end());
  const double high = scratch[upper];
  std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(lower),
                   scratch.begin() + static_cast<std::ptrdiff_t>(upper));
  const double low = scratch[lower];
  return low + (high - low) * fraction;
}

}  // namespace detail

inline std::vector<Eigen::Vector3d> load_pcd_xyz(
  const std::string & path, const std::size_t max_map_file_bytes = kDefaultMaxMapFileBytes) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("Cannot open PCD file: " + path);
  stream.seekg(0, std::ios::end);
  const auto file_end = stream.tellg();
  if (file_end < 0) throw std::runtime_error("Cannot determine PCD file size");
  const auto file_bytes = static_cast<uint64_t>(file_end);
  if (max_map_file_bytes == 0 || file_bytes > max_map_file_bytes) {
    throw std::runtime_error("PCD file exceeds max_map_file_bytes (" +
                             std::to_string(max_map_file_bytes) + "): " + path);
  }
  stream.seekg(0, std::ios::beg);
  const detail::PcdHeader header = detail::read_pcd_header(stream);
  const auto find_field = [&header](const char * name) -> int {
    for (std::size_t index = 0; index < header.fields.size(); ++index) {
      if (header.fields[index].name == name) return static_cast<int>(index);
    }
    return -1;
  };
  std::array<int, 3> columns{find_field("x"), find_field("y"), find_field("z")};
  if (columns[0] < 0 || columns[1] < 0 || columns[2] < 0) {
    throw std::runtime_error("PCD has no x/y/z fields");
  }
  std::array<std::size_t, 3> offsets{};
  std::size_t offset = 0;
  for (std::size_t index = 0; index < header.fields.size(); ++index) {
    if (static_cast<int>(index) == columns[0]) offsets[0] = offset;
    if (static_cast<int>(index) == columns[1]) offsets[1] = offset;
    if (static_cast<int>(index) == columns[2]) offsets[2] = offset;
    offset += static_cast<std::size_t>(header.fields[index].size);
  }

  std::vector<Eigen::Vector3d> points;
  if (header.data_mode == "binary") {
    if (header.point_step == 0 ||
        header.count > std::numeric_limits<std::size_t>::max() / header.point_step) {
      throw std::runtime_error("PCD binary payload size overflows");
    }
    const std::size_t bytes = header.count * header.point_step;
    if (header.data_offset > file_bytes || bytes > file_bytes - header.data_offset) {
      throw std::runtime_error("Truncated PCD binary payload");
    }
    if (bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
      throw std::runtime_error("PCD binary payload exceeds stream read limit");
    }
    points.reserve(header.count);
    std::vector<uint8_t> buffer(bytes);
    stream.read(reinterpret_cast<char *>(buffer.data()), static_cast<std::streamsize>(bytes));
    if (static_cast<std::size_t>(stream.gcount()) != bytes) throw std::runtime_error("Truncated PCD");
    for (std::size_t index = 0; index < header.count; ++index) {
      const std::size_t base = index * header.point_step;
      const Eigen::Vector3d point(
        detail::read_pcd_value(buffer, base + offsets[0], header.fields[columns[0]]),
        detail::read_pcd_value(buffer, base + offsets[1], header.fields[columns[1]]),
        detail::read_pcd_value(buffer, base + offsets[2], header.fields[columns[2]]));
      if (point.allFinite()) points.push_back(point);
    }
  } else if (header.data_mode == "ascii") {
    std::string line;
    std::size_t line_index = 0;
    while (std::getline(stream, line)) {
      ++line_index;
      const std::vector<std::string> tokens = detail::split_whitespace(line);
      if (tokens.empty() || tokens[0][0] == '#') continue;
      const std::size_t width = header.fields.size();
      if (tokens.size() < width) throw std::runtime_error("Truncated PCD");
      // np.loadtxt(..., dtype=np.float32) narrows every column before the
      // x/y/z selection, so mirror the float32 round-trip.
      const auto value_at = [&tokens](const int column) {
        return static_cast<double>(static_cast<float>(std::stod(tokens[static_cast<std::size_t>(column)])));
      };
      const Eigen::Vector3d point(value_at(columns[0]), value_at(columns[1]), value_at(columns[2]));
      if (point.allFinite()) points.push_back(point);
    }
    if (line_index == 0 && header.count != 0) throw std::runtime_error("Truncated PCD");
  } else {
    throw std::runtime_error("Only ASCII and uncompressed binary PCD are supported");
  }
  return points;
}

// ---------------------------------------------------------------------------
// voxel_downsample
// ---------------------------------------------------------------------------

inline std::vector<Eigen::Vector3d> voxel_downsample(
  const std::vector<Eigen::Vector3d> & points, const double size_m) {
  if (!std::isfinite(size_m) || size_m <= 0.0) {
    throw std::invalid_argument("Voxel size must be positive and finite");
  }
  std::vector<Eigen::Vector3d> kept;
  kept.reserve(points.size());
  std::unordered_map<detail::VoxelKey, std::size_t, detail::VoxelHash> seen;
  seen.reserve(points.size() * 2);
  for (const Eigen::Vector3d & point : points) {
    const detail::VoxelKey key{static_cast<int64_t>(std::floor(point.x() / size_m)),
                               static_cast<int64_t>(std::floor(point.y() / size_m)),
                               static_cast<int64_t>(std::floor(point.z() / size_m))};
    if (seen.emplace(key, kept.size()).second) kept.push_back(point);
  }
  return kept;
}

// ---------------------------------------------------------------------------
// supported_obstacles
// ---------------------------------------------------------------------------

// Uniform hash grid counting neighbours within `radius_m`, replacing the
// per-tick cKDTree rebuild + Python-level radius query of the reference.
inline void supported_obstacles(
  const std::vector<Eigen::Vector3d> & points, const double radius_m, const std::size_t min_points,
  std::vector<Eigen::Vector3d> & kept, std::vector<Eigen::Vector3d> & rejected) {
  if (!std::isfinite(radius_m) || radius_m <= 0.0 || min_points < 1) {
    throw std::invalid_argument("Invalid obstacle support settings");
  }
  if (points.empty()) return;
  // Cell size equals the radius, so every point within the radius sits in the
  // 3x3x3 block around the query cell.
  const double cell = radius_m;
  std::unordered_map<detail::VoxelKey, std::vector<uint32_t>, detail::VoxelHash> grid;
  grid.reserve(points.size() * 2);
  std::vector<detail::VoxelKey> keys(points.size());
  for (std::size_t index = 0; index < points.size(); ++index) {
    keys[index] = detail::VoxelKey{static_cast<int64_t>(std::floor(points[index].x() / cell)),
                                   static_cast<int64_t>(std::floor(points[index].y() / cell)),
                                   static_cast<int64_t>(std::floor(points[index].z() / cell))};
    grid[keys[index]].push_back(static_cast<uint32_t>(index));
  }
  const double radius_squared = radius_m * radius_m;
  kept.reserve(points.size());
  rejected.reserve(points.size());
  for (std::size_t index = 0; index < points.size(); ++index) {
    const detail::VoxelKey & key = keys[index];
    std::size_t count = 0;  // The point itself is always within its own radius.
    bool supported = false;
    for (int dx = -1; dx <= 1 && !supported; ++dx) {
      for (int dy = -1; dy <= 1 && !supported; ++dy) {
        for (int dz = -1; dz <= 1 && !supported; ++dz) {
          const auto found = grid.find(detail::VoxelKey{key.x + dx, key.y + dy, key.z + dz});
          if (found == grid.end()) continue;
          for (const uint32_t other : found->second) {
            if (other == index ||
                (points[other] - points[index]).squaredNorm() <= radius_squared) {
              if (++count >= min_points) {
                supported = true;
                break;
              }
            }
          }
        }
      }
    }
    if (supported) {
      kept.push_back(points[index]);
    } else {
      rejected.push_back(points[index]);
    }
  }
}

// ---------------------------------------------------------------------------
// floor_and_rear
// ---------------------------------------------------------------------------

struct FloorParams {
  double floor_radius{2.0};
  double floor_tolerance{0.08};
  double min_obstacle_height{0.12};
  double max_obstacle_height{1.4};
  double max_range{8.0};
  std::size_t bins{kMapRearBins};
  double support_radius_m{0.2};
  std::size_t min_support_points{3};
  Eigen::Vector2d lidar_origin_xy{Eigen::Vector2d::Zero()};
  std::size_t ransac_iterations{80};
  uint64_t ransac_seed{42};
};

struct FloorResult {
  std::vector<Eigen::Vector3d> support;
  std::vector<Eigen::Vector3d> rear;
  Eigen::Vector3d plane{Eigen::Vector3d::Zero()};
  std::vector<Eigen::Vector3d> filtered;
  std::vector<Eigen::Vector3d> rejected;

  void clear() {
    support.clear();
    rear.clear();
    filtered.clear();
    rejected.clear();
    plane.setZero();
  }
};

// Reused scratch storage so a tick performs no allocation after warm-up.
struct FloorWorkspace {
  std::vector<Eigen::Vector3d> local;
  std::vector<Eigen::Vector3d> low;
  std::vector<double> z_scratch;
  std::vector<Eigen::Vector3d> candidates;
  std::vector<int64_t> bin_index;
  std::vector<double> bin_range;
};

namespace detail {

inline bool solve_3x3(const double matrix_in[3][3], const double rhs_in[3], double out[3]) {
  Eigen::Matrix3d matrix;
  matrix << matrix_in[0][0], matrix_in[0][1], matrix_in[0][2],
            matrix_in[1][0], matrix_in[1][1], matrix_in[1][2],
            matrix_in[2][0], matrix_in[2][1], matrix_in[2][2];
  const double determinant = matrix.determinant();
  if (std::abs(determinant) < 1e-4) return false;
  const Eigen::Vector3d rhs(rhs_in[0], rhs_in[1], rhs_in[2]);
  const Eigen::Vector3d solution = matrix.inverse() * rhs;
  out[0] = solution.x();
  out[1] = solution.y();
  out[2] = solution.z();
  return true;
}

}  // namespace detail

// Returns std::nullopt exactly where the Python helper returns None.
inline bool floor_and_rear_base(
  const std::vector<Eigen::Vector3d> & points, const FloorParams & params,
  FloorWorkspace & workspace, FloorResult & result) {
  result.clear();
  if (points.size() < 30) return false;
  if (!params.lidar_origin_xy.allFinite()) {
    throw std::invalid_argument("lidar_origin_xy must be two finite base-frame coordinates");
  }
  const double floor_radius_squared = params.floor_radius * params.floor_radius;

  // Floor-band subset: xy < floor_radius, z in (-1.2, 0.6).
  workspace.local.clear();
  workspace.local.reserve(points.size());
  for (const Eigen::Vector3d & point : points) {
    if (point.head<2>().squaredNorm() < floor_radius_squared && point.z() > -1.2 &&
        point.z() < 0.6) {
      workspace.local.push_back(point);
    }
  }
  if (workspace.local.size() < 30) return false;

  // Low subset: bottom 35% by height.
  workspace.z_scratch.clear();
  workspace.z_scratch.reserve(workspace.local.size());
  for (const Eigen::Vector3d & point : workspace.local) workspace.z_scratch.push_back(point.z());
  const double threshold = detail::quantile_035(workspace.z_scratch);
  workspace.low.clear();
  workspace.low.reserve(workspace.local.size());
  for (const Eigen::Vector3d & point : workspace.local) {
    if (point.z() <= threshold) workspace.low.push_back(point);
  }
  if (workspace.low.size() < 20) return false;

  // RANSAC: plain scalar loops with a fixed-seed portable generator.
  std::mt19937_64 generator(params.ransac_seed);
  const std::size_t low_count = workspace.low.size();
  std::vector<std::size_t> best_inliers;
  Eigen::Vector3d best_plane = Eigen::Vector3d::Zero();
  const double max_slope = std::tan(25.0 * kPi / 180.0);
  std::vector<std::size_t> inliers;
  inliers.reserve(workspace.local.size());
  for (std::size_t iteration = 0; iteration < params.ransac_iterations; ++iteration) {
    std::size_t sample[3];
    sample[0] = static_cast<std::size_t>(generator() % low_count);
    do {
      sample[1] = static_cast<std::size_t>(generator() % low_count);
    } while (sample[1] == sample[0]);
    do {
      sample[2] = static_cast<std::size_t>(generator() % low_count);
    } while (sample[2] == sample[0] || sample[2] == sample[1]);

    const Eigen::Vector3d & p0 = workspace.low[sample[0]];
    const Eigen::Vector3d & p1 = workspace.low[sample[1]];
    const Eigen::Vector3d & p2 = workspace.low[sample[2]];
    double matrix[3][3] = {
      {p0.x(), p0.y(), 1.0},
      {p1.x(), p1.y(), 1.0},
      {p2.x(), p2.y(), 1.0}};
    double rhs[3] = {p0.z(), p1.z(), p2.z()};
    double plane[3];
    if (!detail::solve_3x3(matrix, rhs, plane)) continue;
    if (std::hypot(plane[0], plane[1]) > max_slope) continue;

    inliers.clear();
    for (std::size_t index = 0; index < workspace.local.size(); ++index) {
      const Eigen::Vector3d & point = workspace.local[index];
      const double residual =
        std::abs(point.z() - (plane[0] * point.x() + plane[1] * point.y() + plane[2]));
      if (residual < params.floor_tolerance) inliers.push_back(index);
    }
    if (inliers.size() > best_inliers.size()) {
      best_inliers.assign(inliers.begin(), inliers.end());
      best_plane = Eigen::Vector3d(plane[0], plane[1], plane[2]);
    }
  }
  if (best_inliers.size() < 20) return false;

  // Least-squares refit on the inliers (normal equations + pivoted QR).
  {
    Eigen::Matrix3d normal = Eigen::Matrix3d::Zero();
    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
    for (const std::size_t index : best_inliers) {
      const Eigen::Vector3d & point = workspace.local[index];
      const Eigen::Vector3d row(point.x(), point.y(), 1.0);
      normal.noalias() += row * row.transpose();
      rhs.noalias() += row * point.z();
    }
    const Eigen::Vector3d plane = normal.colPivHouseholderQr().solve(rhs);
    if (!plane.allFinite()) return false;
    if (std::hypot(plane.x(), plane.y()) > max_slope) return false;
    best_plane = plane;
  }

  result.support.reserve(best_inliers.size());
  for (const std::size_t index : best_inliers) result.support.push_back(workspace.local[index]);

  // Obstacle band, rear of the LiDAR, within max_range.
  workspace.candidates.clear();
  workspace.candidates.reserve(points.size());
  workspace.bin_index.clear();
  workspace.bin_range.clear();
  for (const Eigen::Vector3d & point : points) {
    const double height = point.z() - (best_plane.x() * point.x() + best_plane.y() * point.y() +
                                       best_plane.z());
    const Eigen::Vector2d lidar_xy = point.head<2>() - params.lidar_origin_xy;
    const double range = lidar_xy.norm();
    if (lidar_xy.x() < 0.0 && range <= params.max_range && height >= params.min_obstacle_height &&
        height <= params.max_obstacle_height) {
      workspace.candidates.push_back(point);
    }
  }
  supported_obstacles(workspace.candidates, params.support_radius_m, params.min_support_points,
                      result.filtered, result.rejected);

  // One nearest point per rear sector.
  const std::size_t bins = std::max<std::size_t>(1, params.bins);
  workspace.bin_index.assign(result.filtered.size(), -1);
  workspace.bin_range.assign(bins, std::numeric_limits<double>::infinity());
  std::vector<Eigen::Vector3d> chosen(bins);
  std::vector<uint8_t> occupied(bins, 0);
  for (std::size_t index = 0; index < result.filtered.size(); ++index) {
    const Eigen::Vector2d rear_xy = result.filtered[index].head<2>() - params.lidar_origin_xy;
    const double range = rear_xy.norm();
    const double scaled = (std::atan2(rear_xy.y(), -rear_xy.x()) / kPi + 0.5) *
                          static_cast<double>(bins);
    const int64_t bin = std::min<int64_t>(
      static_cast<int64_t>(scaled), static_cast<int64_t>(bins) - 1);
    const std::size_t slot = static_cast<std::size_t>(std::max<int64_t>(0, bin));
    if (!occupied[slot] || range < workspace.bin_range[slot]) {
      occupied[slot] = 1;
      workspace.bin_range[slot] = range;
      chosen[slot] = result.filtered[index];
    }
  }
  result.rear.reserve(bins);
  for (std::size_t slot = 0; slot < bins; ++slot) {
    if (occupied[slot]) result.rear.push_back(chosen[slot]);
  }
  result.plane = best_plane;
  return true;
}

// Convenience wrapper for tests and the parity harness.
inline std::optional<FloorResult> floor_and_rear_base(
  const std::vector<Eigen::Vector3d> & points, const FloorParams & params) {
  FloorWorkspace workspace;
  FloorResult result;
  if (!floor_and_rear_base(points, params, workspace, result)) return std::nullopt;
  return result;
}

// ---------------------------------------------------------------------------
// Static map index
// ---------------------------------------------------------------------------

// Dense 2D grid over the preloaded voxel map. Indices refer to the vector
// passed to build().
class StaticMapIndex {
 public:
  void build(const std::vector<Eigen::Vector3d> & points, const double cell_m) {
    points_ = &points;
    cell_ = cell_m > 1e-3 ? cell_m : 1e-3;
    if (points.empty()) {
      nx_ = 0;
      ny_ = 0;
      cells_.clear();
      return;
    }
    min_x_ = std::numeric_limits<double>::infinity();
    min_y_ = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    for (const Eigen::Vector3d & point : points) {
      min_x_ = std::min(min_x_, point.x());
      min_y_ = std::min(min_y_, point.y());
      max_x = std::max(max_x, point.x());
      max_y = std::max(max_y, point.y());
    }
    nx_ = static_cast<int>(std::floor((max_x - min_x_) / cell_)) + 1;
    ny_ = static_cast<int>(std::floor((max_y - min_y_) / cell_)) + 1;
    cells_.assign(static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_), {});
    for (std::size_t index = 0; index < points.size(); ++index) {
      const int x = static_cast<int>(std::floor((points[index].x() - min_x_) / cell_));
      const int y = static_cast<int>(std::floor((points[index].y() - min_y_) / cell_));
      cells_[static_cast<std::size_t>(y) * static_cast<std::size_t>(nx_) +
             static_cast<std::size_t>(x)]
        .push_back(static_cast<uint32_t>(index));
    }
  }

  void collect_radius(
    const Eigen::Vector2d & center, const double radius, std::vector<std::size_t> & out) const {
    out.clear();
    if (cells_.empty()) return;
    const double radius_squared = radius * radius;
    const int x0 = std::max(0, static_cast<int>(std::floor((center.x() - radius - min_x_) / cell_)));
    const int x1 = std::min(nx_ - 1, static_cast<int>(std::floor((center.x() + radius - min_x_) / cell_)));
    const int y0 = std::max(0, static_cast<int>(std::floor((center.y() - radius - min_y_) / cell_)));
    const int y1 = std::min(ny_ - 1, static_cast<int>(std::floor((center.y() + radius - min_y_) / cell_)));
    for (int y = y0; y <= y1; ++y) {
      for (int x = x0; x <= x1; ++x) {
        for (const uint32_t index :
             cells_[static_cast<std::size_t>(y) * static_cast<std::size_t>(nx_) +
                    static_cast<std::size_t>(x)]) {
          const Eigen::Vector3d & point = (*points_)[index];
          const double dx = point.x() - center.x();
          const double dy = point.y() - center.y();
          if (dx * dx + dy * dy <= radius_squared) out.push_back(index);
        }
      }
    }
  }

  bool empty() const { return cells_.empty(); }

 private:
  const std::vector<Eigen::Vector3d> * points_{nullptr};
  double cell_{1.0};
  double min_x_{0.0};
  double min_y_{0.0};
  int nx_{0};
  int ny_{0};
  std::vector<std::vector<uint32_t>> cells_;
};

// ---------------------------------------------------------------------------
// Recompute gate
// ---------------------------------------------------------------------------

// True when the pose moved enough (or enough time passed) to justify running
// the floor/rear pipeline again. Publishing is decoupled from this: the caller
// still refreshes header stamps every tick from the cached result.
class RecomputeGate {
 public:
  RecomputeGate() = default;
  RecomputeGate(const double translation_m, const double rotation_deg, const double period_s)
  : translation_m_(translation_m), rotation_deg_(rotation_deg), period_s_(period_s) {}

  bool should_recompute(
    const Eigen::Vector3d & position, const Eigen::Quaterniond & orientation,
    const int64_t now_ns) const {
    if (!has_reference_) return true;
    if ((position - position_).norm() > translation_m_) return true;
    const double dot = std::abs(orientation.normalized().dot(orientation_.normalized()));
    const double angle_deg = 2.0 * std::acos(std::min(1.0, dot)) * 180.0 / kPi;
    if (angle_deg > rotation_deg_) return true;
    return static_cast<double>(now_ns - stamp_ns_) * 1e-9 > period_s_;
  }

  void accept(
    const Eigen::Vector3d & position, const Eigen::Quaterniond & orientation,
    const int64_t now_ns) {
    position_ = position;
    orientation_ = orientation;
    stamp_ns_ = now_ns;
    has_reference_ = true;
  }

  void reset() { has_reference_ = false; }
  bool has_reference() const { return has_reference_; }
  const Eigen::Vector3d & position() const { return position_; }
  const Eigen::Quaterniond & orientation() const { return orientation_; }
  int64_t stamp_ns() const { return stamp_ns_; }

 private:
  double translation_m_{0.05};
  double rotation_deg_{2.0};
  double period_s_{1.0};
  bool has_reference_{false};
  Eigen::Vector3d position_{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond orientation_{Eigen::Quaterniond::Identity()};
  int64_t stamp_ns_{0};
};

}  // namespace go2_cbf_control
