#include "LearnedMotion.h"
#include "go2_imu_bridge_cpp/config.hpp"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <dds/dds.h>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <iostream>
#include <list>
#include <mutex>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sstream>
#include <thread>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

namespace go2_imu {
using LowState = unitree_go::msg::dds_::LowState_;
using Motion = go2_msgs_LearnedMotion;
using Steady = std::chrono::steady_clock;
static double elapsed(Steady::time_point t) {
  return std::chrono::duration<double>(Steady::now() - t).count();
}
class Profiler {
  struct Sample {
    size_t n = 0;
    double total = 0, max = 0;
  };
  bool enabled_ = std::getenv("GO2_IMU_PROFILE") &&
                  std::string(std::getenv("GO2_IMU_PROFILE")) == "1";
  std::map<std::string, Sample> samples_;
  Steady::time_point start_ = Steady::now();

public:
  bool enabled() const { return enabled_; }
  void record(const char *name, Steady::time_point start) {
    if (!enabled_)
      return;
    double t = elapsed(start);
    auto &s = samples_[name];
    ++s.n;
    s.total += t;
    s.max = std::max(s.max, t);
  }
  void report(rclcpp::Logger logger) {
    if (!enabled_ || elapsed(start_) < 5)
      return;
    double dt = elapsed(start_);
    std::ostringstream out;
    out << "IMU_PROFILE backend=cpp window=" << dt << "s";
    for (auto &item : samples_) {
      auto &s = item.second;
      out << " | " << item.first << ": " << s.n / dt
          << "Hz avg=" << 1000 * s.total / s.n << "ms max=" << 1000 * s.max
          << "ms";
    }
    RCLCPP_INFO(logger, "%s", out.str().c_str());
    samples_.clear();
    start_ = Steady::now();
  }
};
class Bridge : public rclcpp::Node {
  Config config_;
  TickClock clock_;
  MotionIntegrator integrator_;
  Profiler profiler_;
  std::mutex mutex_;
  std::atomic<bool> running_{false};
  std::thread motion_thread_;
  unitree::robot::ChannelSubscriberPtr<LowState> lowstate_;
  dds_entity_t participant_ = 0, reader_ = 0;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_, raw_, monitor_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joints_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr velocity_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_;
  std::optional<int64_t> joint_stamp_;
  std::optional<Steady::time_point> monitor_stamp_;
  std::map<uint32_t, int64_t> recent_;
  std::deque<uint32_t> order_;
  struct Pending {
    Motion motion;
    int64_t receive;
  };
  std::map<uint32_t, std::vector<Pending>> pending_;
  static builtin_interfaces::msg::Time stamp(int64_t ns) {
    return rclcpp::Time(ns);
  }
  static void vector(geometry_msgs::msg::Vector3 &out, const Vec &in) {
    out.x = in[0];
    out.y = in[1];
    out.z = in[2];
  }
  static void covariance(std::array<double, 9> &out, double v) {
    out.fill(0);
    out[0] = out[4] = out[8] = v;
  }

public:
  explicit Bridge(Config config)
      : Node("go2_imu_bridge"), config_(std::move(config)) {
    imu_ = create_publisher<sensor_msgs::msg::Imu>(config_.ros_topic, 10);
    if (!config_.raw_topic.empty())
      raw_ = create_publisher<sensor_msgs::msg::Imu>(config_.raw_topic, 10);
    if (!config_.monitor.empty())
      monitor_ = create_publisher<sensor_msgs::msg::Imu>(config_.monitor, 10);
    if (!config_.joints.empty())
      joints_ =
          create_publisher<sensor_msgs::msg::JointState>(config_.joints, 10);
    velocity_ = create_publisher<geometry_msgs::msg::TwistStamped>(
        "/estimated_velocity", 10);
    odom_ = create_publisher<nav_msgs::msg::Odometry>("/odom", 10);
  }
  void start() {
    // The SDK creates/configures the raw DDS domain before the C API
    // participant joins it.
    unitree::robot::ChannelFactory::Instance()->Init(config_.domain,
                                                     config_.interface);
    participant_ = dds_create_participant(config_.domain, nullptr, nullptr);
    check(participant_);
    auto topic = dds_create_topic(participant_, &go2_msgs_LearnedMotion_desc,
                                  "rt/learned_motion", nullptr, nullptr);
    check(topic);
    auto qos = dds_create_qos();
    dds_qset_reliability(qos, DDS_RELIABILITY_RELIABLE, DDS_SECS(1));
    dds_qset_history(qos, DDS_HISTORY_KEEP_LAST, 10);
    reader_ = dds_create_reader(participant_, topic, qos, nullptr);
    dds_delete_qos(qos);
    check(reader_);
    lowstate_ = std::make_shared<unitree::robot::ChannelSubscriber<LowState>>(
        config_.topic);
    lowstate_->InitChannel(
        [this](const void *data) {
          try {
            on_lowstate(*static_cast<const LowState *>(data));
          } catch (const std::exception &error) {
            if (rclcpp::ok()) {
              RCLCPP_FATAL(get_logger(), "LowState callback failed: %s",
                           error.what());
              rclcpp::shutdown();
            }
          }
        },
        10);
    running_ = true;
    motion_thread_ = std::thread([this] {
      try {
        motion_loop();
      } catch (const std::exception &error) {
        RCLCPP_FATAL(get_logger(), "Motion DDS reader failed: %s",
                     error.what());
        rclcpp::shutdown();
      }
    });
    RCLCPP_INFO(get_logger(),
                "IMU backend=cpp DDS domain=%d interface=%s topic=%s frame=%s "
                "calibration=%s",
                config_.domain, config_.interface.c_str(),
                config_.ros_topic.c_str(), config_.frame.c_str(),
                config_.calibrated ? "enabled" : "disabled");
  }
  ~Bridge() override {
    running_ = false;
    if (motion_thread_.joinable())
      motion_thread_.join();
    if (lowstate_)
      lowstate_->CloseChannel();
    if (participant_ > 0)
      dds_delete(participant_);
  }

private:
  static void check(dds_entity_t result) {
    if (result < 0)
      throw std::runtime_error(std::string("DDS: ") + dds_strretcode(-result));
  }
  void motion_loop() {
    auto condition = dds_create_readcondition(reader_, DDS_ANY_STATE);
    auto waitset = dds_create_waitset(participant_);
    if (condition < 0 || waitset < 0) {
      RCLCPP_FATAL(get_logger(), "Cannot create motion waitset");
      rclcpp::shutdown();
      return;
    }
    check(dds_waitset_attach(waitset, condition, 1));
    while (running_ && rclcpp::ok()) {
      dds_attach_t triggered;
      auto n = dds_waitset_wait(waitset, &triggered, 1, DDS_MSECS(20));
      check(n);
      if (!n)
        continue;
      void *data[16] = {};
      dds_sample_info_t info[16];
      auto count = dds_take(reader_, data, info, 16, 16);
      check(count);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        for (int i = 0; i < count; ++i)
          if (info[i].valid_data) {
            const auto &m = *static_cast<Motion *>(data[i]);
            auto it = recent_.find(m.tick);
            if (it != recent_.end())
              publish_motion(m, it->second);
            else
              pending_[m.tick].push_back({m, now().nanoseconds()});
          }
      }
      if (count)
        dds_return_loan(reader_, data, count);
    }
    dds_delete(waitset);
    dds_delete(condition);
  }
  void on_lowstate(const LowState &m) {
    auto started = profiler_.enabled() ? Steady::now() : Steady::time_point{};
    std::lock_guard<std::mutex> lock(mutex_);
    if (!rclcpp::ok())
      return;
    profiler_.record("lowstate_lock_wait", started);
    auto t = profiler_.enabled() ? Steady::now() : Steady::time_point{};
    const auto receive = now().nanoseconds();
    const auto ns = clock_.stamp(m.tick(), receive);
    if (clock_.producer_reset) {
      recent_.clear();
      order_.clear();
      pending_.clear();
      integrator_.reset_time();
      RCLCPP_WARN(
          get_logger(),
          "LowState.tick moved backwards; re-anchoring the IMU clock map.");
    }
    profiler_.record("timestamp", t);
    if (!recent_.count(m.tick()))
      order_.push_back(m.tick());
    recent_[m.tick()] = ns;
    if (order_.size() > 1024) {
      recent_.erase(order_.front());
      order_.pop_front();
    }
    auto waiting = pending_.find(m.tick());
    if (waiting != pending_.end()) {
      for (auto &p : waiting->second)
        publish_motion(p.motion, ns);
      pending_.erase(waiting);
    }
    for (auto it = pending_.begin(); it != pending_.end();)
      if (receive - it->second.back().receive > 200000000)
        it = pending_.erase(it);
      else
        ++it;
    if (joints_ && (!joint_stamp_ || ns - *joint_stamp_ >= 33333333 ||
                    ns < *joint_stamp_)) {
      t = profiler_.enabled() ? Steady::now() : Steady::time_point{};
      publish_joints(m, ns);
      profiler_.record("joint_publish", t);
    }
    t = profiler_.enabled() ? Steady::now() : Steady::time_point{};
    const auto &state = m.imu_state();
    Quat q{};
    Vec gyro{}, acc{};
    for (size_t i = 0; i < 4; ++i)
      q[i] = state.quaternion()[i];
    for (size_t i = 0; i < 3; ++i) {
      gyro[i] = state.gyroscope()[i];
      acc[i] = state.accelerometer()[i];
    }
    auto normalized = normalize(q);
    if (normalized && finite(gyro) && finite(acc)) {
      sensor_msgs::msg::Imu out;
      out.header.stamp = stamp(ns);
      out.header.frame_id = config_.frame;
      auto nq = *normalized;
      out.orientation.w = nq[0];
      out.orientation.x = nq[1];
      out.orientation.y = nq[2];
      out.orientation.z = nq[3];
      vector(out.angular_velocity, gyro);
      vector(out.linear_acceleration, acc);
      covariance(out.orientation_covariance, config_.orientation_variance);
      covariance(out.angular_velocity_covariance, config_.angular_variance);
      covariance(out.linear_acceleration_covariance,
                 config_.acceleration_variance);
      if (raw_)
        raw_->publish(out);
      if (config_.calibrated) {
        vector(out.angular_velocity,
               calibrate(gyro, config_.gyro_bias, config_.gyro_scale));
        vector(out.linear_acceleration,
               calibrate(acc, config_.acc_bias, config_.acc_scale));
        for (size_t i = 0; i < 3; ++i) {
          out.angular_velocity_covariance[4 * i] *=
              config_.gyro_scale[i] * config_.gyro_scale[i];
          out.linear_acceleration_covariance[4 * i] *=
              config_.acc_scale[i] * config_.acc_scale[i];
        }
      }
      profiler_.record("imu_convert", t);
      t = profiler_.enabled() ? Steady::now() : Steady::time_point{};
      imu_->publish(out);
      profiler_.record("imu_publish", t);
      if (monitor_ && (!monitor_stamp_ ||
                       elapsed(*monitor_stamp_) >= 1. / config_.monitor_rate)) {
        monitor_->publish(out);
        monitor_stamp_ = Steady::now();
      }
    }
    profiler_.record("lowstate_total", started);
    profiler_.report(get_logger());
  }
  void publish_joints(const LowState &m, int64_t ns) {
    sensor_msgs::msg::JointState out;
    out.header.stamp = stamp(ns);
    const std::array<std::string, 4> legs{"FR", "FL", "RR", "RL"};
    const std::array<std::string, 3> parts{"hip", "thigh", "calf"};
    bool vel = true, effort = true;
    for (size_t i = 0; i < 12; ++i) {
      const auto &motor = m.motor_state()[i];
      if (!std::isfinite(motor.q()))
        return;
      out.name.push_back(legs[i / 3] + "_" + parts[i % 3] + "_joint");
      out.position.push_back(motor.q());
      out.velocity.push_back(motor.dq());
      out.effort.push_back(motor.tau_est());
      vel &= std::isfinite(motor.dq());
      effort &= std::isfinite(motor.tau_est());
    }
    if (!vel)
      out.velocity.clear();
    if (!effort)
      out.effort.clear();
    joints_->publish(out);
    joint_stamp_ = ns;
  }
  void publish_motion(const Motion &m, int64_t ns) {
    auto t = profiler_.enabled() ? Steady::now() : Steady::time_point{};
    Vec linear{m.linear_x, m.linear_y, m.linear_z},
        angular{m.angular_x, m.angular_y, m.angular_z};
    if (!integrator_.update(ns, m.sequence, linear, angular))
      return;
    geometry_msgs::msg::TwistStamped v;
    v.header.stamp = stamp(ns);
    v.header.frame_id = "base_link";
    vector(v.twist.linear, linear);
    vector(v.twist.angular, angular);
    velocity_->publish(v);
    nav_msgs::msg::Odometry o;
    o.header.stamp = v.header.stamp;
    o.header.frame_id = "odom";
    o.child_frame_id = "base_link";
    auto p = integrator_.position;
    auto q = integrator_.orientation;
    o.pose.pose.position.x = p[0];
    o.pose.pose.position.y = p[1];
    o.pose.pose.position.z = p[2];
    o.pose.pose.orientation.w = q[0];
    o.pose.pose.orientation.x = q[1];
    o.pose.pose.orientation.y = q[2];
    o.pose.pose.orientation.z = q[3];
    o.twist.twist = v.twist;
    odom_->publish(o);
    profiler_.record("motion_publish", t);
  }
};
} // namespace go2_imu
int main(int argc, char **argv) {
  try {
    const char *rmw = std::getenv("RMW_IMPLEMENTATION");
    if (rmw && std::string(rmw) == "rmw_cyclonedds_cpp") {
      throw std::runtime_error(
          "Use RMW_IMPLEMENTATION=rmw_fastrtps_cpp for this backend; the "
          "Unitree SDK bundles a separate CycloneDDS ABI");
    }
    auto args = rclcpp::init_and_remove_ros_arguments(argc, argv);
    auto config = go2_imu::parse_config(args);
    auto node = std::make_shared<go2_imu::Bridge>(config);
    node->start();
    rclcpp::spin(node);
    node.reset();
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "IMU bridge: " << e.what() << std::endl;
    if (rclcpp::ok())
      rclcpp::shutdown();
    return 1;
  }
}
