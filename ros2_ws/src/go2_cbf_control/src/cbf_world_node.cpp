// Native replacement for go2_dds_ros2_bridge/nodes/cbf_world_node.py.
// Prepares atomic CBF snapshots without blocking the control/QP thread.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <builtin_interfaces/msg/time.hpp>
#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <tf2/exceptions.h>
#include <tf2/time.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <go2_dds_ros2_bridge_msgs/msg/cbf_control_snapshot.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_memory_snapshot.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_scan3_d.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_ray_scan.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_world_scan.hpp>

#include "go2_cbf_control/world_core.hpp"
#include "go2_cbf_control/obstacle_memory.hpp"

namespace go2_cbf_control {

using CbfControlSnapshot = go2_dds_ros2_bridge_msgs::msg::CbfControlSnapshot;
using CbfScan3D = go2_dds_ros2_bridge_msgs::msg::CbfScan3D;
using CbfWorldScan = go2_dds_ros2_bridge_msgs::msg::CbfWorldScan;

namespace {

constexpr std::size_t kHistoryCapacity = 2048;
constexpr std::size_t kPendingCapacity = 16;
constexpr std::size_t kScanCapacity = 16;
constexpr int64_t kMapFreshnessNs = 200'000'000;
constexpr int64_t kFutureToleranceNs = 1'000'000;

int64_t stamp_ns(const builtin_interfaces::msg::Time & stamp) {
  return rclcpp::Time(stamp).nanoseconds();
}

builtin_interfaces::msg::Time to_stamp(const int64_t nanoseconds) {
  builtin_interfaces::msg::Time stamp;
  stamp.sec = static_cast<int32_t>(nanoseconds / 1'000'000'000LL);
  stamp.nanosec = static_cast<uint32_t>(nanoseconds % 1'000'000'000LL);
  return stamp;
}

}  // namespace

// Fixed-capacity ring of preallocated world scans: no allocation or string
// churn on the 100 Hz path once the ring has warmed up.
class ScanRing {
 public:
  explicit ScanRing(const std::size_t capacity) : slots_(capacity) {}

  CbfWorldScan & push() {
    if (size_ == slots_.size()) {
      head_ = (head_ + 1) % slots_.size();
      --size_;
    }
    CbfWorldScan & slot = slots_[(head_ + size_) % slots_.size()];
    ++size_;
    return slot;
  }

  std::size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }

  CbfWorldScan & at(const std::size_t index) {
    return slots_[(head_ + index) % slots_.size()];
  }
  const CbfWorldScan & at(const std::size_t index) const {
    return slots_[(head_ + index) % slots_.size()];
  }
  CbfWorldScan & back() { return at(size_ - 1); }
  const CbfWorldScan & back() const { return at(size_ - 1); }
  void clear() {
    head_ = 0;
    size_ = 0;
  }

 private:
  std::vector<CbfWorldScan> slots_;
  std::size_t head_{0};
  std::size_t size_{0};
};

class CbfWorldNode final : public rclcpp::Node {
 public:
  CbfWorldNode()
  : rclcpp::Node("cbf_world_state"),
    scans_(kScanCapacity),
    tf_buffer_(this->get_clock(), tf2::durationFromSec(10.0)) {
    max_state_age_s_ = declare_parameter("max_state_age_s", 0.1);
    max_interpolation_gap_s_ = declare_parameter("max_interpolation_gap_s", 0.1);
    scan_timeout_s_ = declare_parameter("scan_timeout_s", 0.5);
    global_frame_ = declare_parameter("global_frame", std::string("camera_init_correct"));
    map_enabled_ = declare_parameter("map_rear_obstacles", false);
    memory_enabled_ = declare_parameter("obstacle_memory_enabled", false);
    if (memory_enabled_) {
      const double resolution = declare_parameter("memory_resolution_m", 0.1);
      if (!std::isfinite(resolution) || resolution <= 0 || resolution > 1.0) {
        throw std::invalid_argument("memory_resolution_m must be in (0, 1]");
      }
      memory_resolution_ = resolution;
      memory_radius_ = declare_parameter("memory_radius_m", 2.0);
      memory_timeout_ = declare_parameter("memory_timeout_s", 3.0);
      const int capacity = declare_parameter("memory_capacity", 100);
      const int clear_scans = declare_parameter("memory_clear_scans", 3);
      if (capacity < 1 || capacity > 1000) throw std::invalid_argument("memory_capacity must be between 1 and 1000");
      if (clear_scans < 1 || clear_scans > 100) throw std::invalid_argument("memory_clear_scans must be between 1 and 100");
      memory_ = std::make_unique<ObstacleMemory>(resolution, memory_radius_, memory_timeout_, capacity, clear_scans);
    }
    publish_on_change_ = declare_parameter("publish_on_change", true);
    validate_parameters();

    tf_listener_ = std::make_unique<tf2_ros::TransformListener>(tf_buffer_);
    static_broadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(this);

    if (map_enabled_) {
      map_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        "/cbf/map_rear_obstacles", 10,
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr message) { map_callback(message); });
    }
    if (map_enabled_ || memory_enabled_) {
      pose_reset_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
        "/initialpose", 10,
        [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr) { invalidate(); });
      icp_reset_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
        "/icp_result", 10,
        [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr) { invalidate(); });
    }

    pose_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/Odometry", rclcpp::SensorDataQoS(),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr message) { pose_callback(message); });
    velocity_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      "/estimated_velocity", rclcpp::SensorDataQoS(),
      [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr message) { velocity_callback(message); });
    if (memory_enabled_) {
      ray_scan_sub_ = create_subscription<go2_dds_ros2_bridge_msgs::msg::CbfRayScan>(
        "/cbf/scan_rays", rclcpp::SensorDataQoS(),
        [this](go2_dds_ros2_bridge_msgs::msg::CbfRayScan::ConstSharedPtr message) {
          if (message->origins_xyz.size() != message->endpoints_xyz.size() ||
              message->origins_xyz.size() % 3 != 0 || message->origins_xyz.size() > 6200 ||
              !std::isfinite(message->capture_fov_deg) || message->capture_fov_deg <= 0 || message->capture_fov_deg >= 360) return;
          auto scan = CbfScan3D::ConstSharedPtr(message, &message->scan);
          scan_callback(scan, message);
        });
    } else {
      scan_sub_ = create_subscription<CbfScan3D>(
        "/cbf/scan_xyz", rclcpp::SensorDataQoS(),
        [this](CbfScan3D::ConstSharedPtr message) { scan_callback(message); });
    }

    world_pub_ = create_publisher<CbfWorldScan>("/cbf/world_scan", 10);
    snapshot_pub_ = create_publisher<CbfControlSnapshot>("/cbf/snapshot", 1);
    if (memory_enabled_) {
      memory_pub_ = create_publisher<go2_dds_ros2_bridge_msgs::msg::CbfMemorySnapshot>(
        "/cbf/memory_snapshot", rclcpp::QoS(1).best_effort());
      memory_debug_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        "/cbf/debug_memory", rclcpp::QoS(1).best_effort());
      memory_debug_timer_ = create_wall_timer(std::chrono::milliseconds(100), [this]() {
        publish_memory_debug();
      });
    }
    reset_service_ = create_service<std_srvs::srv::Trigger>(
      "/cbf/reset_world",
      [this](
        const std::shared_ptr<std_srvs::srv::Trigger::Request>,
        std::shared_ptr<std_srvs::srv::Trigger::Response> response) { reset_callback(response); });

    last_now_ = now_ns();
    started_ = last_now_;
    timer_ = rclcpp::create_timer(
      this, this->get_clock(), rclcpp::Duration::from_seconds(0.01),
      [this]() { tick(); });
  }

 private:
  void publish_memory_debug() {
    if (memory_debug_pub_->get_subscription_count() == 0) return;
    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header.frame_id = "cbf_world";
    cloud.header.stamp = now();
    cloud.height = 1;
    const auto & points = memory_->points();
    cloud.width = static_cast<uint32_t>(points.size());
    cloud.is_bigendian = false;
    cloud.is_dense = true;
    cloud.point_step = 3 * sizeof(float);
    cloud.row_step = cloud.width * cloud.point_step;
    for (const auto & name : {"x", "y", "z"}) {
      sensor_msgs::msg::PointField field;
      field.name = name;
      field.offset = static_cast<uint32_t>(cloud.fields.size() * sizeof(float));
      field.datatype = sensor_msgs::msg::PointField::FLOAT32;
      field.count = 1;
      cloud.fields.push_back(field);
    }
    cloud.data.resize(cloud.row_step);
    for (std::size_t i = 0; i < points.size(); ++i) {
      const auto & cell = points[i];
      const float xyz[] = {
        static_cast<float>((static_cast<double>(cell.cell_x) + 0.5) * memory_resolution_),
        static_cast<float>((static_cast<double>(cell.cell_y) + 0.5) * memory_resolution_),
        static_cast<float>(cell.z)};
      std::memcpy(cloud.data.data() + i * cloud.point_step, xyz, sizeof(xyz));
    }
    memory_debug_pub_->publish(cloud);
  }

  struct Reference {
    Eigen::Matrix3d rotation{Eigen::Matrix3d::Identity()};
    Eigen::Vector3d translation{Eigen::Vector3d::Zero()};
    Eigen::Vector3d body_base_offset{Eigen::Vector3d::Zero()};
  };

  struct MapRear {
    int64_t stamp_ns{};
    std::vector<Eigen::Vector2d> points;
  };

  struct PublishKey {
    std::string session;
    std::string reason;
    bool valid{};
    int64_t stamp_ns{};
    double x{}, y{}, yaw{}, vx{}, vy{}, gap{};
    int64_t scan_stamp_ns{};
    uint32_t scan_sequence{};
    int64_t map_stamp_ns{};
    bool map_merged{};

    bool operator==(const PublishKey & other) const {
      return valid == other.valid && stamp_ns == other.stamp_ns && x == other.x && y == other.y &&
             yaw == other.yaw && vx == other.vx && vy == other.vy && gap == other.gap &&
             scan_stamp_ns == other.scan_stamp_ns && scan_sequence == other.scan_sequence &&
             map_stamp_ns == other.map_stamp_ns && map_merged == other.map_merged &&
             session == other.session &&
             reason == other.reason;
    }
  };

  void validate_parameters() const {
    const double values[] = {max_state_age_s_, max_interpolation_gap_s_, scan_timeout_s_};
    for (const double value : values) {
      if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument("CBF world time limits must be finite and positive.");
      }
    }
    if (global_frame_.empty()) {
      throw std::invalid_argument("global_frame must not be empty.");
    }
  }

  int64_t now_ns() const { return this->now().nanoseconds(); }

  static std::string new_session() {
    static thread_local std::mt19937_64 generator(std::random_device{}());
    static constexpr char kHex[] = "0123456789abcdef";
    std::string session(32, '0');
    for (std::size_t block = 0; block < 2; ++block) {
      const std::uint64_t value = generator();
      for (std::size_t digit = 0; digit < 16; ++digit) {
        session[block * 16 + digit] = kHex[(value >> (4 * (15 - digit))) & 0xFU];
      }
    }
    return session;
  }

  void invalidate() {
    poses_.clear();
    velocities_.clear();
    pending_.clear();
    scans_.clear();
    if (memory_) memory_->clear();
    memory_scans_.clear();
    reference_.reset();
    has_map_rear_ = false;
    map_rear_.points.clear();
    session_ = new_session();
    started_ = now_ns();
  }

  int64_t history_limit_ns(const double seconds) const {
    return static_cast<int64_t>(seconds * 1e9);
  }

  template <typename Sample>
  void append_sample(std::deque<Sample> & history, const Sample & sample) {
    if (sample.stamp_ns < started_ || sample.stamp_ns > now_ns() + kFutureToleranceNs) return;
    if (!history.empty() && sample.stamp_ns <= history.back().stamp_ns) return;
    history.push_back(sample);
    while (history.size() > kHistoryCapacity) history.pop_front();
  }

  void pose_callback(const nav_msgs::msg::Odometry::ConstSharedPtr & message) {
    if (message->header.frame_id != "camera_init" || message->child_frame_id != "body") return;
    const auto & position = message->pose.pose.position;
    const auto & orientation = message->pose.pose.orientation;
    const double norm = std::sqrt(
      orientation.x * orientation.x + orientation.y * orientation.y +
      orientation.z * orientation.z + orientation.w * orientation.w);
    if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z) ||
        !std::isfinite(orientation.x) || !std::isfinite(orientation.y) ||
        !std::isfinite(orientation.z) || !std::isfinite(orientation.w) || norm <= 1e-9) {
      return;
    }
    PoseSample sample;
    sample.stamp_ns = stamp_ns(message->header.stamp);
    sample.position = Eigen::Vector3d(position.x, position.y, position.z);
    sample.orientation = Eigen::Quaterniond(orientation.w, orientation.x, orientation.y, orientation.z);
    append_sample(poses_, sample);
  }

  void velocity_callback(const geometry_msgs::msg::TwistStamped::ConstSharedPtr & message) {
    if (message->header.frame_id != "base_link") return;
    const auto & linear = message->twist.linear;
    if (!std::isfinite(linear.x) || !std::isfinite(linear.y) || !std::isfinite(linear.z)) return;
    VelocitySample sample;
    sample.stamp_ns = stamp_ns(message->header.stamp);
    sample.velocity = Eigen::Vector3d(linear.x, linear.y, linear.z);
    append_sample(velocities_, sample);
  }

  void scan_callback(const CbfScan3D::ConstSharedPtr & message,
                     go2_dds_ros2_bridge_msgs::msg::CbfRayScan::ConstSharedPtr rays = {}) {
    const int64_t stamp = stamp_ns(message->header.stamp);
    if (message->header.frame_id != "base_link" || stamp < started_ ||
        stamp_ns(message->scan_start) > stamp) {
      return;
    }
    if (!pending_.empty() && stamp <= stamp_ns(pending_.back().scan->header.stamp)) return;
    if (!scans_.empty() && stamp <= stamp_ns(scans_.back().header.stamp)) return;
    pending_.push_back({message, std::move(rays)});
    while (pending_.size() > kPendingCapacity) pending_.pop_front();
  }

  void map_callback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr & message) {
    if (message->header.frame_id != global_frame_ || message->point_step != 12) return;
    if (message->fields.size() != 3) return;
    static constexpr const char * kNames[3] = {"x", "y", "z"};
    for (std::size_t index = 0; index < 3; ++index) {
      if (message->fields[index].name != kNames[index] ||
          message->fields[index].offset != static_cast<uint32_t>(4 * index) ||
          message->fields[index].datatype != sensor_msgs::msg::PointField::FLOAT32) {
        return;
      }
    }
    if (message->data.size() % 12 != 0) return;
    const int64_t stamp = stamp_ns(message->header.stamp);
    if (stamp < started_) return;
    const std::size_t count = message->data.size() / 12;
    // Validate the whole cloud before touching the cached map, so a malformed
    // message cannot leave a partially rebuilt obstacle set behind.
    for (std::size_t index = 0; index < count; ++index) {
      float xyz[3];
      std::memcpy(xyz, message->data.data() + index * 12, sizeof(xyz));
      if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) return;
    }
    map_rear_.points.clear();
    map_rear_.points.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      float xyz[3];
      std::memcpy(xyz, message->data.data() + index * 12, sizeof(xyz));
      map_rear_.points.emplace_back(xyz[0], xyz[1]);
    }
    map_rear_.stamp_ns = stamp;
    has_map_rear_ = true;
  }

  void reset_callback(std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
    invalidate();
    blocked_ = false;
    response->success = true;
    response->message = "Caches cleared; waiting for fresh state and leveling transform.";
  }

  void initialize_reference() {
    const bool use_pose_stamp = map_enabled_ && !poses_.empty();
    const tf2::TimePoint lookup_time = use_pose_stamp
      ? tf2::TimePoint(std::chrono::nanoseconds(poses_.back().stamp_ns))
      : tf2::TimePointZero;
    const geometry_msgs::msg::TransformStamped correction =
      tf_buffer_.lookupTransform(global_frame_, "camera_init", lookup_time);
    const geometry_msgs::msg::TransformStamped offset =
      tf_buffer_.lookupTransform("body", "base_link", tf2::TimePointZero);

    const auto & t = correction.transform.translation;
    const auto & q = correction.transform.rotation;
    Reference reference;
    reference.rotation = rotation_matrix_from_quaternion_xyzw(q.x, q.y, q.z, q.w);
    reference.translation = Eigen::Vector3d(t.x, t.y, t.z);

    const auto & oq = offset.transform.rotation;
    const Eigen::Matrix3d body_base_rotation =
      rotation_matrix_from_quaternion_xyzw(oq.x, oq.y, oq.z, oq.w);
    if ((body_base_rotation - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() > 1e-8) {
      throw std::runtime_error("unsupported_body_base_rotation");
    }
    const auto & b = offset.transform.translation;
    reference.body_base_offset = Eigen::Vector3d(b.x, b.y, b.z);
    reference_ = reference;

    geometry_msgs::msg::TransformStamped transform;
    transform.header.stamp = this->now();
    transform.header.frame_id = "camera_init";
    transform.child_frame_id = "cbf_world";
    const Eigen::Vector3d inverse_translation = -reference.rotation.transpose() * reference.translation;
    const Eigen::Quaterniond inverse_rotation(reference.rotation.transpose());
    transform.transform.translation.x = inverse_translation.x();
    transform.transform.translation.y = inverse_translation.y();
    transform.transform.translation.z = inverse_translation.z();
    transform.transform.rotation.x = inverse_rotation.x();
    transform.transform.rotation.y = inverse_rotation.y();
    transform.transform.rotation.z = inverse_rotation.z();
    transform.transform.rotation.w = inverse_rotation.w();
    static_broadcaster_->sendTransform(transform);
  }

  bool should_merge_map(const int64_t now) const {
    return map_enabled_ && has_map_rear_ && !map_rear_.points.empty() &&
           now - map_rear_.stamp_ns <= kMapFreshnessNs &&
           map_rear_.stamp_ns <= now + kFutureToleranceNs;
  }

  void merge_map(CbfWorldScan & scan, const Eigen::Vector2d & robot_xy, const double yaw) {
    merge_map_rear(
      scan.static_points_xy_m, scan.static_hits, map_rear_.points, robot_xy, yaw,
      scan.static_points_xy_m, scan.static_hits);
  }

  void fill_world_scan(
    CbfWorldScan & world, const CbfScan3D & raw, const Eigen::Vector3d & position,
    const Eigen::Matrix3d & rotation, const Reference & reference,
    const Eigen::Matrix3d & world_body_rotation) {
    world.header = raw.header;
    world.header.frame_id = "cbf_world";
    world.scan_start = raw.scan_start;
    world.sequence = raw.sequence;
    if (world.session_id != session_) world.session_id = session_;
    world.capture_yaw = std::atan2(world_body_rotation(1, 0), world_body_rotation(0, 0));

    const Eigen::Map<const Eigen::Matrix<double, 128, 3, Eigen::RowMajor>> front(raw.points_xyz_m.data());
    const auto front_world = world_points<128>(
      front, position, rotation, reference.rotation, reference.translation, reference.body_base_offset);
    for (std::size_t index = 0; index < 128; ++index) {
      world.points_xy_m[2 * index] = front_world(index, 0);
      world.points_xy_m[2 * index + 1] = front_world(index, 1);
    }
    world.hits = raw.hits;

    const Eigen::Map<const Eigen::Matrix<double, 64, 3, Eigen::RowMajor>> rear(
      raw.static_points_xyz_m.data());
    const auto rear_world = world_points<64>(
      rear, position, rotation, reference.rotation, reference.translation, reference.body_base_offset);
    for (std::size_t index = 0; index < 64; ++index) {
      world.static_points_xy_m[2 * index] = rear_world(index, 0);
      world.static_points_xy_m[2 * index + 1] = rear_world(index, 1);
    }
    world.static_hits = raw.static_hits;

    const Eigen::Map<const Eigen::Matrix<double, 256, 3, Eigen::RowMajor>> capture(
      raw.capture_points_xyz_m.data());
    const auto capture_world = world_points<256>(
      capture, position, rotation, reference.rotation, reference.translation,
      reference.body_base_offset);
    for (std::size_t index = 0; index < 256; ++index) {
      world.capture_points_xy_m[2 * index] = capture_world(index, 0);
      world.capture_points_xy_m[2 * index + 1] = capture_world(index, 1);
    }
    world.ray_states = raw.ray_states;
  }

  void tick() {
    const int64_t now = now_ns();
    snapshot_.header.frame_id = "cbf_world";
    snapshot_.header.stamp = to_stamp(now);
    if (snapshot_.session_id != session_) snapshot_.session_id = session_;
    snapshot_.valid = false;
    map_merged_ = false;

    std::string reason;
    try {
      if (now < last_now_) {
        invalidate();
        blocked_ = true;
      }
      if (blocked_) throw std::runtime_error("world_reset_required");
      if (!reference_) {
        if (map_enabled_ && poses_.empty()) throw std::runtime_error("state_unavailable");
        initialize_reference();
      }
      const Reference reference = *reference_;
      map_merged_ = should_merge_map(now);
      const int64_t gap_ns = history_limit_ns(max_interpolation_gap_s_);
      const int64_t age_ns = history_limit_ns(max_state_age_s_);
      const int64_t scan_age_ns = history_limit_ns(scan_timeout_s_);

      while (!pending_.empty()) {
        const CbfScan3D::ConstSharedPtr raw = pending_.front().scan;
        const auto rays = pending_.front().rays;
        const int64_t stamp = stamp_ns(raw->header.stamp);
        if (now - stamp_ns(raw->scan_start) > scan_age_ns ||
            (!poses_.empty() && stamp < poses_.front().stamp_ns)) {
          pending_.pop_front();
          continue;
        }
        Eigen::Vector3d position;
        Eigen::Matrix3d rotation;
        double pose_gap_s = 0.0;
        if (!pose_at(poses_, stamp, gap_ns, position, rotation, pose_gap_s, reason)) {
          break;  // bounded queue retries when the next pose arrives
        }
        pending_.pop_front();
        CbfWorldScan & world = scans_.push();
        const Eigen::Matrix3d world_body_rotation = reference.rotation * rotation;
        fill_world_scan(world, *raw, position, rotation, reference, world_body_rotation);
        if (memory_) {
          const Eigen::Vector3d capture_position = reference.rotation * position + reference.translation +
            world_body_rotation * reference.body_base_offset;
          const double stamp_s = static_cast<double>(stamp) * 1e-9;
          memory_->prune(stamp_s, capture_position.x(), capture_position.y());
          memory_->begin_scan();
          if (rays) {
            const Eigen::Matrix3d transform = reference.rotation * rotation;
            const Eigen::Vector3d shift = reference.rotation * position + reference.translation +
              transform * reference.body_base_offset;
            for (std::size_t i = 0; i < rays->origins_xyz.size(); i += 3) {
              const Eigen::Vector3d origin = transform * Eigen::Vector3d(
                rays->origins_xyz[i], rays->origins_xyz[i + 1], rays->origins_xyz[i + 2]) + shift;
              const Eigen::Vector3d end = transform * Eigen::Vector3d(
                rays->endpoints_xyz[i], rays->endpoints_xyz[i + 1], rays->endpoints_xyz[i + 2]) + shift;
              memory_->observe_free_ray(origin.x(), origin.y(), origin.z(), end.x(), end.y(), end.z());
            }
          }
          // Reduced hits are synthetic bin representatives. Store an actual
          // physical endpoint close to each accepted hit, never the synthetic
          // endpoint itself. A missing physical sample leaves the bin empty.
          if (rays) {
            std::array<double, 128> best;
            std::array<Eigen::Vector3d, 128> actual;
            best.fill(std::numeric_limits<double>::infinity());
            for (std::size_t i = 0; i < rays->endpoints_xyz.size(); i += 3) {
              const Eigen::Vector3d p(rays->endpoints_xyz[i], rays->endpoints_xyz[i + 1], rays->endpoints_xyz[i + 2]);
              if (!p.allFinite() || p.x() <= 0 || p.head<2>().norm() > memory_radius_ + 0.2) continue;
              const double angle = std::atan2(p.y(), p.x());
              const double fov = rays->capture_fov_deg * M_PI / 180.0;
              if (angle < -fov / 2 || angle > fov / 2) continue;
              const int bin = std::clamp(static_cast<int>((angle / fov + 0.5) * 128), 0, 127);
              if (raw->hits[bin] != 1) continue;
              const Eigen::Vector3d reduced(raw->points_xyz_m[bin * 3], raw->points_xyz_m[bin * 3 + 1], raw->points_xyz_m[bin * 3 + 2]);
              const double error = (p - reduced).norm();
              if (error < best[bin] && error <= 0.15) { best[bin] = error; actual[bin] = p; }
            }
            for (std::size_t i = 0; i < 128; ++i) {
              if (!std::isfinite(best[i])) continue;
              const Eigen::Vector3d p = reference.rotation * position + reference.translation +
                world_body_rotation * (actual[i] + reference.body_base_offset);
              memory_->observe(p.x(), p.y(), p.z(), stamp_s, capture_position.x(), capture_position.y());
            }
          }
          memory_->end_scan();
          memory_scans_.push_back({world.sequence, stamp, memory_->points(), memory_->cap_hits(), memory_->evictions(),
                                   memory_->cleared(), memory_->expired(), memory_->out_of_range()});
          while (memory_scans_.size() > kScanCapacity) memory_scans_.pop_front();
        }
        if (world_pub_->get_subscription_count() > 0) {
          merged_scan_ = world;
          const Eigen::Vector3d capture_position =
            reference.rotation * position + reference.translation +
            world_body_rotation * reference.body_base_offset;
          if (map_merged_) {
            merge_map(merged_scan_,
              Eigen::Vector2d(capture_position.x(), capture_position.y()), world.capture_yaw);
          }
          world_pub_->publish(merged_scan_);
        }
      }

      std::size_t velocity_begin = 0;
      std::size_t velocity_end = 0;
      if (!poses_.empty()) {
        const int64_t lower = poses_.front().stamp_ns;
        const int64_t upper = poses_.back().stamp_ns;
        velocity_begin = static_cast<std::size_t>(
          std::lower_bound(
            velocities_.begin(), velocities_.end(), lower,
            [](const VelocitySample & sample, const int64_t value) {
              return sample.stamp_ns < value;
            }) - velocities_.begin());
        velocity_end = static_cast<std::size_t>(
          std::upper_bound(
            velocities_.begin(), velocities_.end(), upper,
            [](const int64_t value, const VelocitySample & sample) {
              return value < sample.stamp_ns;
            }) - velocities_.begin());
      }

      AlignedState state;
      if (!aligned_state(
            poses_, velocities_, velocity_begin, velocity_end, reference.rotation,
            reference.translation, reference.body_base_offset, now, age_ns, gap_ns,
            state, reason)) {
        throw std::runtime_error(reason);
      }

      std::optional<std::size_t> eligible;
      for (std::size_t index = scans_.size(); index-- > 0;) {
        const CbfWorldScan & candidate = scans_.at(index);
        if (stamp_ns(candidate.header.stamp) <= state.stamp_ns &&
            now - stamp_ns(candidate.scan_start) <= scan_age_ns) {
          eligible = index;
          break;
        }
      }
      if (!eligible) throw std::runtime_error("eligible_scan_unavailable");

      snapshot_.header.stamp = to_stamp(state.stamp_ns);
      snapshot_.robot_xy_m[0] = state.position.x();
      snapshot_.robot_xy_m[1] = state.position.y();
      snapshot_.robot_yaw = state.yaw;
      snapshot_.velocity_xy_mps[0] = state.velocity.x();
      snapshot_.velocity_xy_mps[1] = state.velocity.y();
      snapshot_.interpolation_gap_s = state.gap_s;
      snapshot_.scan = scans_.at(*eligible);
      if (map_merged_) {
        merge_map(snapshot_.scan,
          Eigen::Vector2d(state.position.x(), state.position.y()), state.yaw);
      }
      snapshot_.valid = true;
      snapshot_.reason = "aligned_measured_state";
    } catch (const std::exception & error) {
      reason = error.what();
      snapshot_.valid = false;
      snapshot_.robot_xy_m[0] = 0.0;
      snapshot_.robot_xy_m[1] = 0.0;
      snapshot_.robot_yaw = 0.0;
      snapshot_.velocity_xy_mps[0] = 0.0;
      snapshot_.velocity_xy_mps[1] = 0.0;
      snapshot_.interpolation_gap_s = 0.0;
      snapshot_.scan = CbfWorldScan{};
      if (memory_) { memory_->clear(); memory_scans_.clear(); }
    }

    last_now_ = now;
    if (snapshot_.session_id != session_) snapshot_.session_id = session_;
    if (!snapshot_.valid) snapshot_.reason = reason;
    publish_if_changed();
  }

  void publish_if_changed() {
    PublishKey key;
    key.session = snapshot_.session_id;
    key.reason = snapshot_.reason;
    key.valid = snapshot_.valid;
    // An invalid snapshot carries the tick time, which changes every period;
    // ignoring it lets a persistent fault publish once instead of at 100 Hz.
    key.stamp_ns = snapshot_.valid ? stamp_ns(snapshot_.header.stamp) : 0;
    key.x = snapshot_.robot_xy_m[0];
    key.y = snapshot_.robot_xy_m[1];
    key.yaw = snapshot_.robot_yaw;
    key.vx = snapshot_.velocity_xy_mps[0];
    key.vy = snapshot_.velocity_xy_mps[1];
    key.gap = snapshot_.interpolation_gap_s;
    key.scan_stamp_ns = stamp_ns(snapshot_.scan.header.stamp);
    key.scan_sequence = snapshot_.scan.sequence;
    key.map_stamp_ns = has_map_rear_ ? map_rear_.stamp_ns : 0;
    key.map_merged = map_merged_;
    if (!publish_on_change_ || !has_published_ || !(key == last_published_)) {
      snapshot_pub_->publish(snapshot_);
      if (memory_pub_) {
        go2_dds_ros2_bridge_msgs::msg::CbfMemorySnapshot output;
        output.state = snapshot_;
        output.max_age_s = memory_timeout_;
        output.cell_size_m = memory_resolution_;
        if (snapshot_.valid) {
          const auto capture = std::find_if(memory_scans_.begin(), memory_scans_.end(), [&](const auto & item) {
            return item.sequence == snapshot_.scan.sequence && item.stamp == stamp_ns(snapshot_.scan.header.stamp);
          });
          if (capture == memory_scans_.end()) {
            output.state.valid = false;
            output.state.reason = "memory_snapshot_unavailable";
          } else {
            const double state_s = stamp_ns(snapshot_.header.stamp) * 1e-9;
            for (const auto & p : capture->points) {
              if (p.observed_at > state_s || state_s - p.observed_at > memory_timeout_ ||
                  std::hypot(p.x - snapshot_.robot_xy_m[0], p.y - snapshot_.robot_xy_m[1]) > memory_radius_) continue;
              output.x.push_back(p.x); output.y.push_back(p.y); output.z.push_back(p.z);
              output.observed_at.push_back(p.observed_at);
            }
            output.capacity_hits = capture->capacity_hits;
            output.evictions = capture->evictions;
            output.cleared = capture->cleared;
            output.expired = capture->expired;
            output.out_of_range = capture->out_of_range;
          }
        }
        memory_pub_->publish(output);
      }
      last_published_ = std::move(key);
      has_published_ = true;
    }
  }

  double max_state_age_s_{};
  double max_interpolation_gap_s_{};
  double scan_timeout_s_{};
  std::string global_frame_;
  bool map_enabled_{};
  bool memory_enabled_{};
  double memory_radius_{2.0}, memory_timeout_{3.0}, memory_resolution_{0.1};
  struct MemoryCapture {
    uint32_t sequence;
    int64_t stamp;
    std::vector<MemoryPoint> points;
    uint64_t capacity_hits, evictions;
    uint64_t cleared, expired, out_of_range;
  };
  std::unique_ptr<ObstacleMemory> memory_;
  std::deque<MemoryCapture> memory_scans_;
  bool publish_on_change_{};

  std::deque<PoseSample> poses_;
  std::deque<VelocitySample> velocities_;
  struct PendingScan {
    CbfScan3D::ConstSharedPtr scan;
    go2_dds_ros2_bridge_msgs::msg::CbfRayScan::ConstSharedPtr rays;
  };
  std::deque<PendingScan> pending_;
  ScanRing scans_;
  std::optional<Reference> reference_;
  MapRear map_rear_;
  bool has_map_rear_{};
  bool map_merged_{};
  bool blocked_{};
  std::string session_{new_session()};
  int64_t started_{};
  int64_t last_now_{};

  CbfControlSnapshot snapshot_;
  CbfWorldScan merged_scan_;
  PublishKey last_published_;
  bool has_published_{};

  tf2_ros::Buffer tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_broadcaster_;

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr map_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_reset_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr icp_reset_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr pose_sub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr velocity_sub_;
  rclcpp::Subscription<CbfScan3D>::SharedPtr scan_sub_;
  rclcpp::Subscription<go2_dds_ros2_bridge_msgs::msg::CbfRayScan>::SharedPtr ray_scan_sub_;
  rclcpp::Publisher<CbfWorldScan>::SharedPtr world_pub_;
  rclcpp::Publisher<CbfControlSnapshot>::SharedPtr snapshot_pub_;
  rclcpp::Publisher<go2_dds_ros2_bridge_msgs::msg::CbfMemorySnapshot>::SharedPtr memory_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr memory_debug_pub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_service_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::TimerBase::SharedPtr memory_debug_timer_;
};

}  // namespace go2_cbf_control

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  try {
    auto node = std::make_shared<go2_cbf_control::CbfWorldNode>();
    rclcpp::spin(node);
    node.reset();
  } catch (const std::exception & error) {
    std::fprintf(stderr, "cbf_world_state_cpp failed: %s\n", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
