#include "core.hpp"
#include "decode.hpp"
#include "profile.hpp"
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_scan.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_scan3_d.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_ray_scan.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/temporal_lidar_observation.hpp>
#include <map>
#include <rclcpp/create_timer.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <set>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

namespace temporal {
using Observation = go2_dds_ros2_bridge_msgs::msg::TemporalLidarObservation;
using Scan2D = go2_dds_ros2_bridge_msgs::msg::CbfScan;
using Scan3D = go2_dds_ros2_bridge_msgs::msg::CbfScan3D;
using PointCloud = sensor_msgs::msg::PointCloud2;
using Pair = std::pair<int64_t, int64_t>;
inline int64_t ns(const builtin_interfaces::msg::Time &t) {
  return int64_t(t.sec) * 1000000000 + t.nanosec;
}
inline Pose pose(const geometry_msgs::msg::TransformStamped &t) {
  auto &p = t.transform.translation;
  auto &q = t.transform.rotation;
  Pose out;
  out.p = Vec(p.x, p.y, p.z);
  out.q = Quat(q.w, q.x, q.y, q.z);
  if (!out.p.allFinite() || !out.q.coeffs().allFinite() || out.q.norm() < 1e-12)
    throw std::invalid_argument("Invalid TF pose");
  out.q.normalize();
  return out;
}
class TemporalLidar : public rclcpp::Node {
  template <class T> T param(const std::string &name, T value) {
    return declare_parameter<T>(name, value);
  }
  struct Pending {
    PointCloud::ConstSharedPtr message;
    int64_t stamp, received;
    std::optional<Cloud> decoded;
    std::string error;
  };
  using Sample = std::pair<int64_t, Vec>;
  Config config_;
  Decoder decoder_;
  Reducer reducer_;
  Profile profile_;
  std::string input_, output_, cbf_topic_, map_, base_, time_field_,
      debug_prefix_;
  double policy_hz_, processing_hz_, wait_, prediction_max_, tf_tolerance_,
      scale_, age_max_;
  int max_pending_;
  bool prediction_, debug_, freeze_, frozen_ = false, used_prediction_ = false;
  bool memory_enabled_ = false;
  tf2_ros::Buffer buffer_;
  tf2_ros::TransformListener listener_;
  std::deque<Pending> pending_;
  std::deque<Scan> history_;
  std::deque<Sample> velocity_, gyro_;
  std::set<Pair> published_;
  std::map<Pair, Scan> exact_;
  std::map<int64_t, Pose> predicted_;
  uint64_t prediction_count_ = 0, comparison_count_ = 0;
  double horizon_ = 0, position_error_ = 0, angle_error_ = 0;
  std::string rejection_ = "disabled";
  int64_t last_cbf_ = -1, last_warning_ = 0, last_gap_ = 0;
  uint32_t sequence_ = 0;
  Points work_;
  Observation frozen_message_;
  rclcpp::Subscription<PointCloud>::SharedPtr cloud_sub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr
      velocity_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr gyro_sub_;
  rclcpp::Publisher<Observation>::SharedPtr observation_pub_;
  rclcpp::Publisher<Scan2D>::SharedPtr cbf_pub_;
  rclcpp::Publisher<Scan3D>::SharedPtr xyz_pub_;
  rclcpp::Publisher<go2_dds_ros2_bridge_msgs::msg::CbfRayScan>::SharedPtr ray_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
      diagnostics_pub_;
  std::array<rclcpp::Publisher<PointCloud>::SharedPtr, 4> debug_frames_;
  rclcpp::Publisher<PointCloud>::SharedPtr debug_invalid_, debug_all_,
      debug_full_;
  rclcpp::TimerBase::SharedPtr process_timer_, observation_timer_,
      diagnostic_timer_;

public:
  TemporalLidar()
      : Node("temporal_lidar"), buffer_(get_clock()),
        listener_(buffer_, this, false) {
    input_ = param<std::string>("input_topic", "/utlidar/time_corrected/cloud");
    memory_enabled_ = param("obstacle_memory_enabled", false);
    output_ = param<std::string>("output_topic", "/temporal_lidar/observation");
    cbf_topic_ = param<std::string>("cbf_scan_topic", "/cbf/scan");
    map_ = param<std::string>("map_frame", "camera_init_correct");
    base_ = param<std::string>("base_frame", "base_link");
    config_.period = param("raw_cloud_period_s", .065);
    config_.tolerance = param("intercloud_tolerance_s", .025);
    policy_hz_ = param("policy_hz", 12.5);
    processing_hz_ = param("processing_hz", 100.);
    wait_ = param("tf_wait_s", .25);
    prediction_ = param("pose_prediction", false);
    prediction_max_ = param("pose_prediction_max_s", .2);
    tf_tolerance_ = param("tf_timestamp_tolerance_s", .000050);
    max_pending_ = param("max_pending_clouds", 16);
    config_.min_z = param("min_z_m", -.25);
    config_.static_min_z = param("static_min_z_m", -.25);
    config_.max_z = param("max_z_m", 1.4);
    config_.max_range = param("max_range_m", 20.);
    age_max_ = param("scan_age_max_s", .25);
    debug_ = param("debug_enabled", true);
    debug_prefix_ =
        param<std::string>("debug_topic_prefix", "/temporal_lidar/debug");
    while (!debug_prefix_.empty() && debug_prefix_.back() == '/')
      debug_prefix_.pop_back();
    freeze_ = param("freeze_observation", false);
    time_field_ = param<std::string>("point_time_field", "time");
    scale_ = param("point_time_scale_s", 1.);
    config_.rays = param("capture_rays", 256);
    config_.fov = param("capture_fov_deg", 180.);
    config_.min_hits = param("min_points_per_capture_ray", 1);
    config_.percentile = param("capture_return_percentile", .1);
    config_.coverage_min = param("coverage_min_range_m", 2.);
    config_.min_coverage = param("min_points_per_coverage_ray", 1);
    config_.world_bins = param("world_bins", 256);
    config_.validate();
    if (config_.rays != 256)
      throw std::invalid_argument(
          "Fixed CbfScan3D interface requires capture_rays=256");
    if (!(policy_hz_ > 0 && processing_hz_ > 0 && wait_ >= 0 &&
          prediction_max_ >= 0 && tf_tolerance_ >= 0 &&
          std::isfinite(tf_tolerance_) && tf_tolerance_ < 1 && scale_ > 0 &&
          std::isfinite(scale_) && age_max_ > 0) ||
        max_pending_ < 2)
      throw std::invalid_argument(
          "Invalid temporal lidar timing/queue configuration");
    auto cloud_qos = rclcpp::QoS(10).reliable();
    auto output_qos = rclcpp::QoS(1).best_effort();
    observation_pub_ = create_publisher<Observation>(output_, output_qos);
    cbf_pub_ = create_publisher<Scan2D>(cbf_topic_, output_qos);
    xyz_pub_ = create_publisher<Scan3D>("/cbf/scan_xyz", output_qos);
    if (memory_enabled_)
      ray_pub_ = create_publisher<go2_dds_ros2_bridge_msgs::msg::CbfRayScan>("/cbf/scan_rays", output_qos);
    diagnostics_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
        "/temporal_lidar/cbf_prediction_status", 10);
    cloud_sub_ = create_subscription<PointCloud>(
        input_, cloud_qos, [this](PointCloud::ConstSharedPtr msg) {
          if (frozen_)
            return;
          int64_t stamp = ns(msg->header.stamp);
          if (!stamp) {
            warn("Dropping cloud without header timestamp");
            return;
          }
          profile_.count("clouds");
          profile_.count("input_points", uint64_t(msg->width) * msg->height);
          if (pending_.size() >= size_t(max_pending_)) {
            pending_.pop_front();
            profile_.count("queue_drops");
            warn("Pending cloud queue full; dropping oldest", true);
          }
          pending_.push_back(
              {msg, stamp, now().nanoseconds(), std::nullopt, {}});
        });
    if (prediction_) {
      velocity_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
          "/estimated_velocity", cloud_qos,
          [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr msg) {
            if (msg->header.frame_id != base_) {
              rejection_ = "velocity_frame_mismatch";
              return;
            }
            auto &v = msg->twist.linear;
            sample(velocity_, ns(msg->header.stamp), Vec(v.x, v.y, v.z), 256);
          });
      gyro_sub_ = create_subscription<sensor_msgs::msg::Imu>(
          "/imu/data_fastlio", cloud_qos,
          [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) {
            if (msg->header.frame_id != "body") {
              rejection_ = "gyro_frame_mismatch";
              return;
            }
            auto &v = msg->angular_velocity;
            sample(gyro_, ns(msg->header.stamp), Vec(v.x, v.y, v.z), 1024);
          });
    }
    if (debug_) {
      for (int i = 0; i < 4; ++i)
        debug_frames_[i] = create_publisher<PointCloud>(
            debug_prefix_ + "/frame_" + std::to_string(i) + "_bins",
            output_qos);
      debug_invalid_ = create_publisher<PointCloud>(
          debug_prefix_ + "/frame_0_bins_with_invalid", output_qos);
      debug_all_ =
          create_publisher<PointCloud>(debug_prefix_ + "/all_bins", output_qos);
      debug_full_ = create_publisher<PointCloud>(
          debug_prefix_ + "/full_360_bins", output_qos);
    }
    auto timer = [this](double hz, auto callback) {
      return rclcpp::create_timer(
          get_node_base_interface(), get_node_timers_interface(), get_clock(),
          rclcpp::Duration::from_seconds(1 / hz), std::move(callback));
    };
    process_timer_ = timer(processing_hz_, [this] { process(); });
    observation_timer_ = timer(policy_hz_, [this] { observation(); });
    diagnostic_timer_ = timer(1., [this] {
      diagnostics();
      auto report = profile_.report();
      if (!report.empty())
        RCLCPP_INFO(get_logger(), "%s", report.c_str());
    });
    RCLCPP_INFO(get_logger(),
                "Native temporal lidar: %s -> %s; %d capture rays, %.1fHz "
                "observation, %.1fHz TF retry",
                input_.c_str(), output_.c_str(), config_.rays, policy_hz_,
                processing_hz_);
  }

private:
  void warn(const std::string &message, bool gap = false) {
    auto current = now().nanoseconds();
    auto &last = gap ? last_gap_ : last_warning_;
    if (last && current - last < 1000000000)
      return;
    last = current;
    RCLCPP_WARN(get_logger(), "%s", message.c_str());
  }
  rclcpp::Time time(int64_t stamp) const {
    return rclcpp::Time(stamp, get_clock()->get_clock_type());
  }
  static void sample(std::deque<Sample> &samples, int64_t stamp, const Vec &v,
                     size_t cap) {
    if (stamp > 0 && v.allFinite()) {
      samples.emplace_back(stamp, v);
      if (samples.size() > cap)
        samples.pop_front();
    }
  }
  static Vec newest(const std::deque<Sample> &samples, int64_t stamp,
                    int64_t age) {
    for (auto it = samples.rbegin(); it != samples.rend(); ++it)
      if (it->first <= stamp) {
        if (stamp - it->first <= age)
          return it->second;
        break;
      }
    throw std::invalid_argument("motion_sample_stale_or_missing");
  }
  geometry_msgs::msg::TransformStamped raw_lookup(const std::string &target,
                                                  const std::string &source,
                                                  int64_t stamp) {
    // BufferCore performs an immediate lookup without the timed Buffer
    // overload's dedicated-thread check (which floods stdout on ROS Foxy).
    return buffer_.tf2::BufferCore::lookupTransform(
        target, source, tf2::TimePoint(std::chrono::nanoseconds(stamp)));
  }
  std::optional<Pose> predict(const std::string &source, int64_t stamp) {
    try {
      auto anchor = raw_lookup(map_, base_, 0);
      int64_t delta = stamp - ns(anchor.header.stamp);
      if (delta <= 0 || delta > int64_t(prediction_max_ * 1e9))
        throw std::invalid_argument(
            "prediction_horizon_exceeded_or_not_future");
      double dt = delta * 1e-9;
      Vec v = newest(velocity_, stamp, 50000000),
          w = pose(raw_lookup(base_, "body", 0)).q *
              newest(gyro_, stamp, 30000000);
      Pose result = pose(anchor);
      double angle = w.norm() * dt;
      Quat midpoint = Quat::Identity(), rotation = Quat::Identity();
      if (angle > 0) {
        midpoint = Quat(Eigen::AngleAxisd(angle / 2, w.normalized()));
        rotation = Quat(Eigen::AngleAxisd(angle, w.normalized()));
      }
      result.p += result.q * (midpoint * v) * dt;
      result.q = (result.q * rotation).normalized();
      if (!predicted_.count(stamp)) {
        if (predicted_.size() >= 1024)
          predicted_.erase(predicted_.begin());
        predicted_.emplace(stamp, result);
      }
      if (source != base_) {
        Pose fixed = pose(raw_lookup(base_, source, 0));
        result.p += result.q * fixed.p;
        result.q = (result.q * fixed.q).normalized();
      }
      horizon_ = std::max(horizon_, dt);
      used_prediction_ = true;
      rejection_ = "none";
      return result;
    } catch (const std::exception &e) {
      rejection_ = e.what();
      return std::nullopt;
    }
  }
  std::optional<Pose> lookup(const std::string &source, int64_t stamp,
                             bool allow) {
    if (source == map_)
      return Pose{};
    try {
      return pose(raw_lookup(map_, source, stamp));
    } catch (const std::exception &exact) {
      int64_t tolerance = std::llround(tf_tolerance_ * 1e9);
      if (tolerance <= 0 || stamp <= tolerance) {
        warn(std::string("Missing timestamped transform: ") + exact.what());
        return std::nullopt;
      }
      try {
        return pose(raw_lookup(map_, source, stamp - tolerance));
      } catch (const std::exception &fallback) {
        if (allow) {
          auto predicted = predict(source, stamp);
          if (predicted)
            return predicted;
        }
        warn(std::string("Missing timestamped transform ") + map_ + " <- " +
             source + ": " + fallback.what());
        return std::nullopt;
      }
    }
  }
  const Cloud &decode(Pending &pending) {
    if (!pending.error.empty())
      throw std::invalid_argument(pending.error);
    if (!pending.decoded) {
      Profile::Scope stage(profile_, "decode");
      try {
        pending.decoded =
            decoder_.decode(*pending.message, time_field_, scale_, map_);
        profile_.count("decoded_clouds");
      } catch (const std::invalid_argument &e) {
        pending.error = e.what();
        throw;
      }
    }
    return *pending.decoded;
  }
  std::optional<Scan> complete(const Cloud &a, const Cloud &b, bool allow) {
    used_prediction_ = false;
    std::array<std::optional<Pose>, 5> transforms;
    {
      Profile::Scope stage(profile_, "tf_checks");
      transforms = {
          lookup(base_, b.end, allow), lookup(a.frame, a.start, allow),
          lookup(a.frame, a.end, allow), lookup(b.frame, b.start, allow),
          lookup(b.frame, b.end, allow)};
      if (std::any_of(transforms.begin(), transforms.end(),
                      [](const auto &t) { return !t; })) {
        profile_.count("tf_retries");
        return std::nullopt;
      }
    }
    {
      Profile::Scope stage(profile_, "deskew");
      work_.clear();
      work_.reserve(a.points.size() + b.points.size());
      deskew(a, *transforms[1], *transforms[2], *transforms[0], work_);
      deskew(b, *transforms[3], *transforms[4], *transforms[0], work_);
    }
    Profile::Scope stage(profile_, "reduction");
    auto scan = reducer_.reduce(work_, *transforms[0], config_,
                                std::min(a.start, b.start), b.end);
    // Only the sensor frame identifies the physical emission origin. Other
    // cloud frames remain useful for obstacle hits, but cannot prove free space.
    if (memory_enabled_ && !used_prediction_ && a.frame == "utlidar_lidar" && b.frame == "utlidar_lidar") {
      constexpr std::size_t kMaxPhysicalRays = 2048;
      const std::size_t stride = std::max<std::size_t>(1, (a.points.size() + b.points.size() + kMaxPhysicalRays - 1) / kMaxPhysicalRays);
      deskew_rays(a, *transforms[1], *transforms[2], *transforms[0], stride, scan.ray_origins, scan.ray_endpoints);
      deskew_rays(b, *transforms[3], *transforms[4], *transforms[0], stride, scan.ray_origins, scan.ray_endpoints);
    } else if (memory_enabled_) {
      // A transformed cloud still provides physical endpoints, but its frame
      // origin may not be the emitter or its pose may have been predicted.
      // Never use those origins as free-space evidence.
      constexpr std::size_t kMaxPhysicalReturns = 2048;
      const std::size_t stride = std::max<std::size_t>(1, (work_.size() + kMaxPhysicalReturns - 1) / kMaxPhysicalReturns);
      for (std::size_t i = 0; i < work_.size(); i += stride) {
        scan.ray_origins.push_back(Vec::Constant(std::numeric_limits<double>::quiet_NaN()));
        scan.ray_endpoints.push_back(work_[i]);
      }
    }
    return scan;
  }
  bool claim(Pair key) { return published_.insert(key).second; }
  void cleanup() {
    std::set<Pair> active;
    for (size_t i = 0; i + 1 < pending_.size(); ++i)
      active.emplace(pending_[i].stamp, pending_[i + 1].stamp);
    for (auto it = published_.begin(); it != published_.end();)
      if (!active.count(*it))
        it = published_.erase(it);
      else
        ++it;
    for (auto it = exact_.begin(); it != exact_.end();)
      if (!active.count(it->first))
        it = exact_.erase(it);
      else
        ++it;
  }
  void process() {
    if (frozen_) {
      pending_.clear();
      exact_.clear();
      return;
    }
    if (prediction_) {
      for (size_t i = 0; i + 1 < pending_.size();) {
        auto &a = pending_[i];
        auto &b = pending_[i + 1];
        if (!adjacent(a.stamp, b.stamp, config_)) {
          ++i;
          continue;
        }
        i += 2;
        Pair key{a.stamp, b.stamp};
        if (published_.count(key))
          continue;
        try {
          const auto &ca = decode(a);
          const auto &cb = decode(b);
          used_prediction_ = false;
          horizon_ = 0;
          auto scan = complete(ca, cb, true);
          if (scan && claim(key)) {
            if (!used_prediction_)
              exact_[key] = *scan;
            if (publish_cbf(*scan) && used_prediction_) {
              ++prediction_count_;
              profile_.count("predicted_pairs");
            }
          }
        } catch (const std::invalid_argument &e) {
          rejection_ = e.what();
        }
      }
    }
    if (pending_.size() < 2) {
      cleanup();
      return;
    }
    auto &a = pending_[0];
    auto &b = pending_[1];
    Pair key{a.stamp, b.stamp};
    if (!adjacent(a.stamp, b.stamp, config_)) {
      pending_.pop_front();
      profile_.count("pair_gaps");
      warn("Cloud interval outside pairing tolerance; keeping newer cloud",
           true);
      cleanup();
      return;
    }
    std::optional<Scan> scan;
    try {
      const auto &ca = decode(a);
      const auto &cb = decode(b);
      auto found = exact_.find(key);
      if (found != exact_.end()) {
        scan = std::move(found->second);
        exact_.erase(found);
      } else
        scan = complete(ca, cb, prediction_);
    } catch (const std::invalid_argument &e) {
      pending_.pop_front();
      pending_.pop_front();
      profile_.count("malformed_pairs");
      warn(std::string("Dropping malformed pair: ") + e.what(), true);
      cleanup();
      return;
    }
    if (!scan) {
      if ((now().nanoseconds() - b.received) * 1e-9 <= wait_)
        return;
      pending_.pop_front();
      pending_.pop_front();
      profile_.count("tf_drops");
      warn("Dropping pair after waiting for deskew transforms", true);
      cleanup();
      return;
    }
    pending_.pop_front();
    pending_.pop_front();
    if (claim(key))
      publish_cbf(*scan);
    history_.push_front(std::move(*scan));
    if (history_.size() > 4)
      history_.pop_back();
    profile_.count("completed_pairs");
    cleanup();
  }
  bool publish_cbf(const Scan &scan) {
    if (scan.stamp <= last_cbf_)
      return false;
    Profile::Scope stage(profile_, "cbf_output");
    Cbf reduced = cbf(scan, config_);
    Scan2D out;
    Scan3D xyz;
    out.header.stamp = time(scan.stamp);
    out.header.frame_id = base_;
    out.scan_start = time(scan.start);
    out.sequence = sequence_++;
    out.hits = reduced.hits;
    out.static_hits = reduced.rear_hits;
    xyz.header = out.header;
    xyz.scan_start = out.scan_start;
    xyz.sequence = out.sequence;
    xyz.hits = reduced.hits;
    xyz.static_hits = reduced.rear_xyz_hits;
    for (int i = 0; i < 128; ++i) {
      for (int j = 0; j < 2; ++j)
        out.points_xy_m[i * 2 + j] = reduced.front[i][j];
      for (int j = 0; j < 3; ++j)
        xyz.points_xyz_m[i * 3 + j] = reduced.front[i][j];
    }
    for (int i = 0; i < 64; ++i) {
      for (int j = 0; j < 2; ++j)
        out.static_points_xy_m[i * 2 + j] = reduced.rear_xy[i][j];
      for (int j = 0; j < 3; ++j)
        xyz.static_points_xyz_m[i * 3 + j] = reduced.rear[i][j];
    }
    // ROS message fixes the capture array at 256 rays, like the Python
    // assignment.
    if (scan.base.size() != 256)
      throw std::invalid_argument("CBF scan_xyz requires 256 capture rays");
    for (int i = 0; i < 256; ++i) {
      for (int j = 0; j < 3; ++j)
        xyz.capture_points_xyz_m[i * 3 + j] = scan.base[i][j];
      xyz.ray_states[i] = scan.states[i];
    }
    cbf_pub_->publish(out);
    xyz_pub_->publish(xyz);
    if (ray_pub_) {
      go2_dds_ros2_bridge_msgs::msg::CbfRayScan rays;
      rays.scan = xyz;
      rays.capture_fov_deg = config_.fov;
      rays.origins_xyz.reserve(scan.ray_origins.size() * 3);
      rays.endpoints_xyz.reserve(scan.ray_endpoints.size() * 3);
      for (std::size_t i = 0; i < scan.ray_origins.size(); ++i) {
        for (int axis = 0; axis < 3; ++axis) {
          rays.origins_xyz.push_back(static_cast<float>(scan.ray_origins[i][axis]));
          rays.endpoints_xyz.push_back(static_cast<float>(scan.ray_endpoints[i][axis]));
        }
      }
      ray_pub_->publish(rays);
    }
    last_cbf_ = scan.stamp;
    return true;
  }
  static bool subscribed(const rclcpp::Publisher<PointCloud>::SharedPtr &pub) {
    return pub && pub->get_subscription_count() +
                          pub->get_intra_process_subscription_count() >
                      0;
  }
  struct DebugPoint {
    float x, y, z;
    uint32_t rgb;
    uint8_t frame;
    uint8_t padding[3]{};
  };
  static_assert(sizeof(DebugPoint) == 20, "Debug point layout");
  static constexpr std::array<uint32_t, 4> colors_ = {0xFF3333, 0x33CCFF,
                                                      0x66FF66, 0xCC66FF};
  DebugPoint debug_point(const Projection &p, int frame, int bin, double yaw,
                         bool invalid = false) {
    double angle = (bin + .5) / 256 * 2 * pi - pi - yaw,
           r = p.distances[frame * 256 + bin] * config_.max_range;
    return {float(r * std::cos(angle)),
            float(r * std::sin(angle)),
            0,
            invalid ? 0x808080 : colors_[frame],
            uint8_t(frame),
            {0, 0, 0}};
  }
  void debug_publish(const rclcpp::Publisher<PointCloud>::SharedPtr &pub,
                     const std::vector<DebugPoint> &points,
                     const builtin_interfaces::msg::Time &stamp) {
    PointCloud cloud;
    cloud.header.stamp = stamp;
    cloud.header.frame_id = base_;
    cloud.height = 1;
    cloud.width = points.size();
    cloud.point_step = 20;
    cloud.row_step = cloud.width * 20;
    cloud.is_dense = true;
    const std::array<std::string, 5> names = {"x", "y", "z", "rgb",
                                              "frame_index"};
    const std::array<uint8_t, 5> types = {7, 7, 7, 6, 2};
    for (int i = 0; i < 5; ++i) {
      sensor_msgs::msg::PointField field;
      field.name = names[i];
      field.offset = i * 4;
      field.datatype = types[i];
      field.count = 1;
      cloud.fields.push_back(field);
    }
    cloud.data.resize(points.size() * 20);
    if (!points.empty())
      std::memcpy(cloud.data.data(), points.data(), cloud.data.size());
    pub->publish(cloud);
    profile_.count("debug_clouds");
  }
  void debug(const Projection &p, double yaw,
             const builtin_interfaces::msg::Time &stamp) {
    if (!debug_)
      return;
    bool all = subscribed(debug_all_), full = subscribed(debug_full_);
    std::vector<DebugPoint> combined, full_points, points;
    Profile::Scope stage(profile_, "debug_output");
    for (int frame = 0; frame < 4; ++frame) {
      if (all || subscribed(debug_frames_[frame])) {
        points.clear();
        for (int col = 0; col < 128; ++col) {
          int bin = front_index(yaw, col);
          if (p.validity[frame * 256 + bin])
            points.push_back(debug_point(p, frame, bin, yaw));
        }
        if (subscribed(debug_frames_[frame]))
          debug_publish(debug_frames_[frame], points, stamp);
        if (all)
          combined.insert(combined.end(), points.begin(), points.end());
      }
      if (full)
        for (int bin = 0; bin < 256; ++bin)
          if (p.validity[frame * 256 + bin])
            full_points.push_back(debug_point(p, frame, bin, yaw));
    }
    if (all)
      debug_publish(debug_all_, combined, stamp);
    if (full)
      debug_publish(debug_full_, full_points, stamp);
    if (subscribed(debug_invalid_)) {
      points.clear();
      for (int col = 0; col < 128; ++col) {
        int bin = front_index(yaw, col);
        points.push_back(debug_point(p, 0, bin, yaw, !p.validity[bin]));
      }
      debug_publish(debug_invalid_, points, stamp);
    }
  }
  void observation() {
    auto current = now();
    if (frozen_) {
      frozen_message_.header.stamp = current;
      frozen_message_.scan_stamp = current;
      observation_pub_->publish(frozen_message_);
      return;
    }
    if (history_.empty())
      return;
    geometry_msgs::msg::TransformStamped transform;
    try {
      transform = raw_lookup(map_, base_, 0);
    } catch (const std::exception &e) {
      warn(std::string("Missing latest base pose: ") + e.what());
      return;
    }
    Pose current_pose = pose(transform);
    auto rotation = current_pose.q.toRotationMatrix();
    double yaw = std::atan2(rotation(1, 0), rotation(0, 0));
    Projection projection;
    {
      Profile::Scope stage(profile_, "history_projection");
      projection = project(history_, current_pose.p, config_);
    }
    Observation out;
    out.header.stamp = current;
    out.header.frame_id = base_;
    out.scan_stamp = time(history_.front().stamp);
    out.normalized_scan_age = std::clamp(
        (current.nanoseconds() - history_.front().stamp) * 1e-9 / age_max_, 0.,
        1.);
    for (int frame = 0; frame < 4; ++frame)
      for (int col = 0; col < 128; ++col) {
        int idx = frame * 256 + front_index(yaw, col);
        out.distances[frame * 128 + col] = projection.distances[idx];
        out.validity[frame * 128 + col] = projection.validity[idx];
      }
    if (freeze_ && history_.size() >= 4) {
      frozen_ = true;
      frozen_message_ = out;
      pending_.clear();
      RCLCPP_WARN(get_logger(), "Frozen temporal lidar after four scans; "
                                "restart to resume live observations");
    }
    observation_pub_->publish(out);
    debug(projection, yaw, transform.header.stamp);
  }
  void diagnostics() {
    for (auto it = predicted_.begin(); it != predicted_.end();) {
      try {
        Pose actual = pose(raw_lookup(map_, base_, it->first));
        position_error_ = (actual.p - it->second.p).norm();
        angle_error_ = actual.q.angularDistance(it->second.q) * 180 / pi;
        ++comparison_count_;
        it = predicted_.erase(it);
      } catch (const std::exception &) {
        if (now().nanoseconds() - it->first > 2000000000)
          it = predicted_.erase(it);
        else
          ++it;
      }
    }
    diagnostic_msgs::msg::DiagnosticArray msg;
    msg.header.stamp = now();
    diagnostic_msgs::msg::DiagnosticStatus status;
    status.name = "temporal_lidar_pose_prediction";
    status.hardware_id = "go2";
    status.message = rejection_;
    auto add = [&](std::string key, std::string value) {
      diagnostic_msgs::msg::KeyValue kv;
      kv.key = key;
      kv.value = value;
      status.values.push_back(kv);
    };
    add("enabled", prediction_ ? "True" : "False");
    add("predicted_scan_count", std::to_string(prediction_count_));
    add("last_horizon_s", std::to_string(horizon_));
    add("last_rejection", rejection_);
    add("comparison_count", std::to_string(comparison_count_));
    add("last_position_error_m", std::to_string(position_error_));
    add("last_angle_error_deg", std::to_string(angle_error_));
    msg.status.push_back(status);
    diagnostics_pub_->publish(msg);
  }
};
} // namespace temporal
int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<temporal::TemporalLidar>());
  } catch (const std::exception &e) {
    RCLCPP_FATAL(rclcpp::get_logger("temporal_lidar"), "%s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
