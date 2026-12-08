// Native replacement for go2_dds_ros2_bridge/nodes/cbf_map_obstacles_node.py.
//
// The Python node re-derives the floor plane and the rear obstacle set from the
// whole local map on every 10 Hz tick with per-iteration NumPy calls, and it
// builds ~545 RViz marker points that nobody subscribes to. Here the geometry
// runs in plain C++ over reused buffers and only when the robot actually moved;
// publishing stays decoupled so /cbf/map_rear_obstacles keeps a fresh header
// stamp (cbf_world_state requires it to be younger than 200 ms) even while the
// robot stands still.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <builtin_interfaces/msg/time.hpp>
#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <tf2/exceptions.h>
#include <tf2/time.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "go2_cbf_control/map_core.hpp"

namespace go2_cbf_control {

namespace {

int64_t stamp_ns(const builtin_interfaces::msg::Time & stamp) {
  return rclcpp::Time(stamp).nanoseconds();
}

builtin_interfaces::msg::Time to_stamp(const int64_t nanoseconds) {
  builtin_interfaces::msg::Time stamp;
  stamp.sec = static_cast<int32_t>(nanoseconds / 1'000'000'000LL);
  stamp.nanosec = static_cast<uint32_t>(nanoseconds % 1'000'000'000LL);
  return stamp;
}

constexpr double kIcpAlignmentToleranceM = 1.0;
constexpr std::size_t kMarkerSupportPoints = 500;
constexpr double kMapFrameLookupCacheSeconds = 5.0;

}  // namespace

class CbfMapNode final : public rclcpp::Node {
 public:
  CbfMapNode()
  : rclcpp::Node("cbf_map_obstacles"),
    tf_buffer_(this->get_clock(), tf2::durationFromSec(kMapFrameLookupCacheSeconds)) {
    const std::string map_path = declare_parameter("map_path", std::string());
    const int64_t max_map_file_bytes = declare_parameter<int64_t>(
      "max_map_file_bytes", static_cast<int64_t>(kDefaultMaxMapFileBytes));
    if (max_map_file_bytes <= 0) {
      throw std::invalid_argument("max_map_file_bytes must be positive");
    }
    map_obstacle_range_m_ = declare_parameter("map_obstacle_range_m", 3.0);
    map_voxel_m_ = declare_parameter("map_voxel_m", 0.1);
    min_obstacle_height_m_ = declare_parameter("min_obstacle_height_m", 0.12);
    max_obstacle_height_m_ = declare_parameter("max_obstacle_height_m", 1.4);
    floor_tolerance_m_ = declare_parameter("floor_tolerance_m", 0.08);
    support_radius_m_ = declare_parameter("support_radius_m", 0.2);
    min_support_points_ = declare_parameter("min_support_points", 3);
    max_pose_age_s_ = declare_parameter("max_pose_age_s", 0.2);
    map_grid_cell_m_ = declare_parameter("map_grid_cell_m", 1.0);
    recompute_translation_m_ = declare_parameter("recompute_translation_m", 0.05);
    recompute_rotation_deg_ = declare_parameter("recompute_rotation_deg", 2.0);
    max_recompute_period_s_ = declare_parameter("max_recompute_period_s", 1.0);
    debug_publish_rate_hz_ = declare_parameter("debug_publish_rate_hz", 5.0);
    publish_floor_markers_ = declare_parameter("publish_floor_markers", true);
    ransac_iterations_ = declare_parameter("ransac_iterations", 80);
    ransac_seed_ = declare_parameter("ransac_seed", 42);
    if (ransac_iterations_ < 1) {
      throw std::invalid_argument("ransac_iterations must be at least one.");
    }
    validate_parameters();

    map_points_ = voxel_downsample(
      load_pcd_xyz(map_path, static_cast<std::size_t>(max_map_file_bytes)), map_voxel_m_);
    if (map_points_.empty()) {
      throw std::invalid_argument("CBF map has no finite XYZ points");
    }
    map_index_.build(map_points_, map_grid_cell_m_);
    gate_ = RecomputeGate(recompute_translation_m_, recompute_rotation_deg_, max_recompute_period_s_);
    base_points_.reserve(map_points_.size());
    query_indices_.reserve(map_points_.size());

    tf_listener_ = std::make_unique<tf2_ros::TransformListener>(tf_buffer_);

    rear_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/cbf/map_rear_obstacles", 10);
    filtered_pub_ =
      create_publisher<sensor_msgs::msg::PointCloud2>("/cbf/map_filtered_obstacles", 10);
    rejected_pub_ =
      create_publisher<sensor_msgs::msg::PointCloud2>("/cbf/map_rejected_obstacles", 10);
    floor_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/cbf/map_floor", 10);

    pose_reset_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/initialpose", 10,
      [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr) { on_pose_reset(); });
    icp_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/icp_result", 10, [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr message) {
        on_icp(message);
      });
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/Odometry", 10,
      [this](nav_msgs::msg::Odometry::ConstSharedPtr message) { on_odometry(message); });

    timer_ = rclcpp::create_timer(
      this, this->get_clock(), rclcpp::Duration::from_seconds(0.1), [this]() { tick(); });
  }

 private:
  void validate_parameters() const {
    const double positive[] = {map_obstacle_range_m_, map_voxel_m_,           floor_tolerance_m_,
                               support_radius_m_,   max_pose_age_s_,         map_grid_cell_m_,
                               max_recompute_period_s_};
    for (const double value : positive) {
      if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument("CBF map obstacle limits must be finite and positive.");
      }
    }
    const double non_negative[] = {recompute_translation_m_, recompute_rotation_deg_,
                                   debug_publish_rate_hz_};
    for (const double value : non_negative) {
      if (!std::isfinite(value) || value < 0.0) {
        throw std::invalid_argument("CBF map obstacle thresholds must be finite and non-negative.");
      }
    }
    if (!std::isfinite(min_obstacle_height_m_) || !std::isfinite(max_obstacle_height_m_) ||
        min_obstacle_height_m_ < 0.0 || max_obstacle_height_m_ <= min_obstacle_height_m_) {
      throw std::invalid_argument("Invalid map obstacle height band or floor tolerance");
    }
    if (min_support_points_ < 1) {
      throw std::invalid_argument("CBF map obstacle support settings must be positive.");
    }
  }

  void on_pose_reset() {
    has_icp_ = false;
    has_icp_position_ = false;
    clear();
  }

  void on_icp(const geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr & message) {
    if (message->header.frame_id != "map") return;
    icp_stamp_ns_ = now_ns();
    has_icp_ = true;
    const auto & position = message->pose.pose.position;
    icp_position_ = Eigen::Vector3d(position.x, position.y, position.z);
    has_icp_position_ = true;
    aligned_ = false;
    clear();
  }

  void on_odometry(const nav_msgs::msg::Odometry::ConstSharedPtr & message) {
    if (!has_icp_ || message->header.frame_id != "camera_init" ||
        message->child_frame_id != "body") {
      return;
    }
    const int64_t stamp = stamp_ns(message->header.stamp);
    if (stamp > icp_stamp_ns_) {
      odom_stamp_ns_ = stamp;
      has_odom_ = true;
      active_ = true;
    }
  }

  int64_t now_ns() { return this->get_clock()->now().nanoseconds(); }

  // Publishes the empty/rejected state the Python node emits when localization
  // is stale or reset.
  void clear() {
    active_ = false;
    has_odom_ = false;
    has_result_ = false;
    has_floor_ = false;
    gate_.reset();
    const int64_t stamp = now_ns();
    publish_cloud(rear_pub_, nullptr, stamp);
    publish_cloud(filtered_pub_, nullptr, stamp);
    publish_cloud(rejected_pub_, nullptr, stamp);
    publish_delete_all();
  }

  void publish_delete_all() {
    visualization_msgs::msg::Marker marker;
    marker.action = visualization_msgs::msg::Marker::DELETEALL;
    floor_message_.markers.assign(1, marker);
    if (floor_pub_->get_subscription_count() > 0) floor_pub_->publish(floor_message_);
  }

  // `points` is null for the empty cloud. `cached` selects whether the points
  // are already in the map frame (cached result) or in the base frame.
  void publish_cloud(
    const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr & publisher,
    const std::vector<Eigen::Vector3d> * base_points, const int64_t stamp) {
    if (publisher->get_subscription_count() == 0) return;
    const std::size_t count = base_points ? base_points->size() : 0;
    scratch_xyz_.resize(count * 3);
    for (std::size_t index = 0; index < count; ++index) {
      const Eigen::Vector3d world =
        cached_rotation_ * (*base_points)[index] + cached_translation_;
      scratch_xyz_[3 * index] = static_cast<float>(world.x());
      scratch_xyz_[3 * index + 1] = static_cast<float>(world.y());
      scratch_xyz_[3 * index + 2] = static_cast<float>(world.z());
    }
    fill_cloud_message(cloud_message_, scratch_xyz_, count, stamp);
    publisher->publish(cloud_message_);
  }

  void fill_cloud_message(
    sensor_msgs::msg::PointCloud2 & message, const std::vector<float> & xyz,
    const std::size_t count, const int64_t stamp) {
    message.header.frame_id = "map";
    message.header.stamp = to_stamp(stamp);
    message.height = 1;
    message.width = static_cast<uint32_t>(count);
    message.is_dense = true;
    message.is_bigendian = false;
    message.point_step = 12;
    message.row_step = message.width * 12;
    message.fields.resize(3);
    static constexpr const char * kNames[3] = {"x", "y", "z"};
    for (std::size_t index = 0; index < 3; ++index) {
      message.fields[index].name = kNames[index];
      message.fields[index].offset = static_cast<uint32_t>(4 * index);
      message.fields[index].datatype = sensor_msgs::msg::PointField::FLOAT32;
      message.fields[index].count = 1;
    }
    message.data.resize(count * 12);
    if (count != 0) {
      std::memcpy(message.data.data(), xyz.data(), count * 12);
    }
  }

  void publish_floor(const int64_t stamp) {
    if (!publish_floor_markers_ || floor_pub_->get_subscription_count() == 0) return;
    floor_message_.markers.resize(2);
    visualization_msgs::msg::Marker & line = floor_message_.markers[0];
    visualization_msgs::msg::Marker & support = floor_message_.markers[1];

    line.header.frame_id = "map";
    line.header.stamp = to_stamp(stamp);
    line.ns = "local_floor";
    line.id = 0;
    line.type = visualization_msgs::msg::Marker::LINE_LIST;
    line.action = visualization_msgs::msg::Marker::ADD;
    line.scale.x = 0.025;
    line.scale.y = 0.0;
    line.scale.z = 0.0;
    line.color.r = 0.1;
    line.color.g = 0.9;
    line.color.b = 0.2;
    line.color.a = 0.9;
    line.pose.orientation.w = 1.0;
    line.lifetime.sec = 0;
    line.lifetime.nanosec = 0;
    line.points.clear();
    line.points.resize(4 * 9);
    std::size_t cursor = 0;
    const auto append = [this, &line, &cursor](const double x, const double y) {
      const Eigen::Vector3d local(
        x, y, result_.plane.x() * x + result_.plane.y() * y + result_.plane.z());
      const Eigen::Vector3d world = cached_rotation_ * local + cached_translation_;
      geometry_msgs::msg::Point & point = line.points[cursor++];
      point.x = world.x();
      point.y = world.y();
      point.z = world.z();
    };
    for (std::size_t index = 0; index < 9; ++index) {
      const double v = -2.0 + 4.0 * static_cast<double>(index) / 8.0;
      append(-2.0, v);
      append(2.0, v);
      append(v, -2.0);
      append(v, 2.0);
    }

    support.header = line.header;
    support.ns = "floor_support";
    support.id = 1;
    support.type = visualization_msgs::msg::Marker::POINTS;
    support.action = visualization_msgs::msg::Marker::ADD;
    support.pose.orientation.w = 1.0;
    support.scale.x = 0.035;
    support.scale.y = 0.035;
    support.color.r = 0.1;
    support.color.g = 0.5;
    support.color.b = 1.0;
    support.color.a = 0.9;
    support.lifetime = line.lifetime;
    const std::size_t total = result_.support.size();
    const std::size_t stride = std::max<std::size_t>(1, total / kMarkerSupportPoints);
    const std::size_t visible = total == 0 ? 0 : (total + stride - 1) / stride;
    support.points.resize(visible);
    cursor = 0;
    for (std::size_t index = 0; index < total; index += stride) {
      const Eigen::Vector3d world = cached_rotation_ * result_.support[index] + cached_translation_;
      geometry_msgs::msg::Point & point = support.points[cursor++];
      point.x = world.x();
      point.y = world.y();
      point.z = world.z();
    }
    support.points.resize(cursor);
    floor_pub_->publish(floor_message_);
  }

  void recompute(
    const Eigen::Vector3d & translation, const Eigen::Matrix3d & rotation,
    const Eigen::Quaterniond & orientation, const int64_t stamp) {
    map_index_.collect_radius(
      Eigen::Vector2d(translation.x(), translation.y()), map_obstacle_range_m_ + 1.0,
      query_indices_);
    base_points_.clear();
    base_points_.reserve(query_indices_.size());
    const Eigen::Matrix3d inverse = rotation.transpose();
    for (const std::size_t index : query_indices_) {
      base_points_.push_back(inverse * (map_points_[index] - translation));
    }

    FloorParams params;
    params.max_range = map_obstacle_range_m_;
    params.min_obstacle_height = min_obstacle_height_m_;
    params.max_obstacle_height = max_obstacle_height_m_;
    params.floor_tolerance = floor_tolerance_m_;
    params.support_radius_m = support_radius_m_;
    params.min_support_points = min_support_points_;
    params.lidar_origin_xy = Eigen::Vector2d(kDefaultLidarTfXyz[0], kDefaultLidarTfXyz[1]);
    params.ransac_iterations = static_cast<std::size_t>(ransac_iterations_);
    params.ransac_seed = ransac_seed_;
    has_floor_ = floor_and_rear_base(base_points_, params, workspace_, result_);
    // A failed fit retries next tick instead of waiting for the safety period,
    // matching the Python node's per-tick retry. Failures cost ~1 ms.
    has_result_ = has_floor_;
    cached_rotation_ = rotation;
    cached_translation_ = translation;
    if (has_floor_) gate_.accept(translation, orientation, stamp);
    last_recompute_ns_ = now_ns();
  }

  void publish_result(const int64_t stamp) {
    if (!has_floor_) {
      publish_cloud(rear_pub_, nullptr, stamp);
      publish_cloud(filtered_pub_, nullptr, stamp);
      publish_cloud(rejected_pub_, nullptr, stamp);
      publish_delete_all();
      return;
    }
    // Freshness contract: the world-state node drops map obstacles whose stamp
    // is older than 200 ms, so the rear cloud is refreshed every tick from the
    // cached geometry.
    publish_cloud(rear_pub_, &result_.rear, stamp);
    const double debug_period_s =
      debug_publish_rate_hz_ > 0.0 ? 1.0 / debug_publish_rate_hz_ : 0.0;
    if (debug_period_s <= 0.0 ||
        static_cast<double>(stamp - last_debug_publish_ns_) * 1e-9 >= debug_period_s) {
      publish_cloud(filtered_pub_, &result_.filtered, stamp);
      publish_cloud(rejected_pub_, &result_.rejected, stamp);
      last_debug_publish_ns_ = stamp;
    }
    publish_floor(stamp);
  }

  void tick() {
    const int64_t now = now_ns();
    if (!active_ || !has_odom_) return;
    if (static_cast<double>(now - odom_stamp_ns_) * 1e-9 > max_pose_age_s_) {
      clear();
      return;
    }
    geometry_msgs::msg::TransformStamped transform;
    try {
      transform = tf_buffer_.lookupTransform(
        "map", "base_link", tf2::TimePoint(std::chrono::nanoseconds(odom_stamp_ns_)));
    } catch (const tf2::TransformException &) {
      // Odometry may arrive before TF at the same timestamp; retry next tick.
      return;
    }
    const auto & t = transform.transform.translation;
    const auto & q = transform.transform.rotation;
    const Eigen::Vector3d translation(t.x, t.y, t.z);
    const Eigen::Quaterniond orientation(q.w, q.x, q.y, q.z);
    const Eigen::Matrix3d rotation = rotation_matrix_from_quaternion_xyzw(q.x, q.y, q.z, q.w);

    if (!aligned_) {
      if (!has_icp_position_) return;
      try {
        const geometry_msgs::msg::TransformStamped body = tf_buffer_.lookupTransform(
          "map", "body", tf2::TimePoint(std::chrono::nanoseconds(odom_stamp_ns_)));
        const auto & bt = body.transform.translation;
        if ((Eigen::Vector3d(bt.x, bt.y, bt.z) - icp_position_).norm() > kIcpAlignmentToleranceM) {
          return;
        }
      } catch (const tf2::TransformException &) {
        return;
      }
      aligned_ = true;
    }

    if (!has_result_ || gate_.should_recompute(translation, orientation, now)) {
      recompute(translation, rotation, orientation, odom_stamp_ns_);
    }
    publish_result(now);
  }

  // parameters
  double map_obstacle_range_m_{3.0};
  double map_voxel_m_{0.1};
  double min_obstacle_height_m_{0.12};
  double max_obstacle_height_m_{1.4};
  double floor_tolerance_m_{0.08};
  double support_radius_m_{0.2};
  int min_support_points_{3};
  double max_pose_age_s_{0.2};
  double map_grid_cell_m_{1.0};
  double recompute_translation_m_{0.05};
  double recompute_rotation_deg_{2.0};
  double max_recompute_period_s_{1.0};
  double debug_publish_rate_hz_{5.0};
  bool publish_floor_markers_{true};
  int ransac_iterations_{80};
  uint64_t ransac_seed_{42};

  // state
  bool active_{false};
  bool has_odom_{false};
  bool has_icp_{false};
  bool has_icp_position_{false};
  bool aligned_{false};
  bool has_result_{false};
  bool has_floor_{false};
  int64_t icp_stamp_ns_{0};
  int64_t odom_stamp_ns_{0};
  int64_t last_recompute_ns_{0};
  int64_t last_debug_publish_ns_{0};
  Eigen::Vector3d icp_position_{Eigen::Vector3d::Zero()};

  // map and caches
  std::vector<Eigen::Vector3d> map_points_;
  StaticMapIndex map_index_;
  RecomputeGate gate_;
  std::vector<std::size_t> query_indices_;
  std::vector<Eigen::Vector3d> base_points_;
  FloorWorkspace workspace_;
  FloorResult result_;
  Eigen::Matrix3d cached_rotation_{Eigen::Matrix3d::Identity()};
  Eigen::Vector3d cached_translation_{Eigen::Vector3d::Zero()};

  // message scratch (reused, no per-tick allocation after warm-up)
  std::vector<float> scratch_xyz_;
  sensor_msgs::msg::PointCloud2 cloud_message_;
  visualization_msgs::msg::MarkerArray floor_message_;

  tf2_ros::Buffer tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr rear_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr filtered_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr rejected_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr floor_pub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_reset_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr icp_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace go2_cbf_control

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  try {
    auto node = std::make_shared<go2_cbf_control::CbfMapNode>();
    rclcpp::spin(node);
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("cbf_map_obstacles"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
