#include "policy_loader.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/temporal_lidar_observation.hpp>
#include <memory>
#include <rclcpp/create_timer.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/bool.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <vector>
using namespace std::chrono_literals;
using Twist = geometry_msgs::msg::TwistStamped;
using Pose = geometry_msgs::msg::PoseStamped;
using Imu = sensor_msgs::msg::Imu;
using Lidar = go2_dds_ros2_bridge_msgs::msg::TemporalLidarObservation;

// Policy input: pose (4), linear velocity (3), angular velocity (3),
// previous action (3), scan age (1), distances, and validity values.
namespace observation {
constexpr int kLinearVelocity = 4;
constexpr int kAngularVelocity = 7;
constexpr int kPreviousAction = 10;
constexpr int kScanAge = 13;
constexpr int kDistances = 14;
constexpr int kActionSize = 3;
} // namespace observation

class Navigation : public rclcpp::Node {
  std::string body_, map_, mode_;
  double hz_, timeout_, tf_age_, goal_z_, reach_dist_, reach_angle_,
      region_dist_, max_speed_;
  std::array<double, 3> scale_{};
  int count_;
  std::vector<float> obs_;
  std::array<double, 3> goal_{};
  double goal_yaw_{};
  bool goal_valid_{false}, velocity_valid_{false}, imu_valid_{false},
      lidar_valid_{false}, reached_{false};
  rclcpp::Time scan_stamp_{0, 0, RCL_ROS_TIME};
  std::unique_ptr<tf2_ros::Buffer> tf_;
  std::shared_ptr<tf2_ros::TransformListener> listener_;
  std::unique_ptr<PolicyLoader> policy_;
  rclcpp::Subscription<Pose>::SharedPtr goal_sub_;
  rclcpp::Subscription<Twist>::SharedPtr velocity_sub_;
  rclcpp::Subscription<Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<Lidar>::SharedPtr lidar_sub_;
  rclcpp::Publisher<Twist>::SharedPtr policy_pub_, cmd_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr region_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
  bool profile_;
  uint64_t steps_{0};
  double total_ms_{0}, inference_ms_{0}, max_ms_{0};
  std::chrono::steady_clock::time_point report_{
      std::chrono::steady_clock::now()};
  template <class Q> static double yaw(const Q &q) {
    return std::atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z));
  }
  void publish(double x, double y, double z) {
    Twist m;
    m.header.stamp = now();
    m.header.frame_id = body_;
    m.twist.linear.x = x;
    m.twist.linear.y = y;
    m.twist.angular.z = z;
    policy_pub_->publish(m);
    if (cmd_pub_)
      cmd_pub_->publish(m);
  }
  void region(bool active) {
    std_msgs::msg::Bool m;
    m.data = active;
    region_pub_->publish(m);
  }
  void step() {
    const auto started = std::chrono::steady_clock::now();
    if (reached_) {
      publish(0, 0, 0);
      return;
    }
    if (!goal_valid_ || !velocity_valid_ || !imu_valid_ || !lidar_valid_) {
      if (mode_ == "cbf")
        publish(0, 0, 0);
      return;
    }
    if ((now() - scan_stamp_).seconds() > timeout_) {
      publish(0, 0, 0);
      return;
    }
    geometry_msgs::msg::TransformStamped t;
    try {
      t = tf_->lookupTransform(map_, body_, tf2::TimePointZero);
    } catch (const tf2::TransformException &e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "TF unavailable: %s", e.what());
      if (mode_ == "cbf")
        publish(0, 0, 0);
      return;
    }
    rclcpp::Time stamp(t.header.stamp, get_clock()->get_clock_type());
    if (stamp.nanoseconds() != 0 &&
        std::max(0.0, (now() - stamp).seconds()) > tf_age_) {
      if (mode_ == "cbf")
        publish(0, 0, 0);
      return;
    }
    const double robot_yaw = yaw(t.transform.rotation);
    const double dx = goal_[0] - t.transform.translation.x;
    const double dy = goal_[1] - t.transform.translation.y;
    const double cos_yaw = std::cos(robot_yaw);
    const double sin_yaw = std::sin(robot_yaw);
    double heading = std::fmod(goal_yaw_ - robot_yaw + M_PI, 2 * M_PI);
    if (heading < 0)
      heading += 2 * M_PI;
    heading -= M_PI;
    obs_[0] = cos_yaw * dx + sin_yaw * dy;
    obs_[1] = -sin_yaw * dx + cos_yaw * dy;
    obs_[2] = goal_z_ - t.transform.translation.z;
    obs_[3] = heading;
    double distance = std::hypot(obs_[0], obs_[1]);
    if (distance <= reach_dist_ && std::abs(obs_[3]) <= reach_angle_) {
      reached_ = true;
      std::fill(obs_.begin() + observation::kPreviousAction,
                obs_.begin() + observation::kPreviousAction +
                    observation::kActionSize,
                0);
      region(true);
      publish(0, 0, 0);
      RCLCPP_INFO(get_logger(), "Goal reached");
      return;
    }
    region(distance <= region_dist_);
    float action[3]{};
    auto inference_start = std::chrono::steady_clock::now();
    try {
      policy_->step(obs_.data(), obs_.size(), action);
    } catch (const std::exception &e) {
      RCLCPP_ERROR(get_logger(), "Inference failed: %s", e.what());
      publish(0, 0, 0);
      return;
    }
    const auto inference_end = std::chrono::steady_clock::now();
    if (!std::isfinite(action[0]) || !std::isfinite(action[1]) ||
        !std::isfinite(action[2])) {
      RCLCPP_ERROR(get_logger(), "Non-finite policy output");
      publish(0, 0, 0);
      return;
    }
    std::copy(action, action + 3, obs_.begin() + observation::kPreviousAction);
    double x = action[0] * scale_[0];
    double y = action[1] * scale_[1];
    const double speed = std::hypot(x, y);
    if (speed > max_speed_) {
      x *= max_speed_ / speed;
      y *= max_speed_ / speed;
    }
    publish(x, y, action[2] * scale_[2]);
    if (profile_) {
      auto end = std::chrono::steady_clock::now();
      double ms =
          std::chrono::duration<double, std::milli>(end - started).count();
      total_ms_ += ms;
      max_ms_ = std::max(max_ms_, ms);
      inference_ms_ += std::chrono::duration<double, std::milli>(
                           inference_end - inference_start)
                           .count();
      ++steps_;
      if (end - report_ >= 5s) {
        RCLCPP_INFO(get_logger(),
                    "NAV_PROFILE steps=%lu step_avg=%.3fms step_max=%.3fms "
                    "inference_avg=%.3fms",
                    (unsigned long)steps_, total_ms_ / steps_, max_ms_,
                    inference_ms_ / steps_);
        report_ = end;
        steps_ = 0;
        total_ms_ = inference_ms_ = max_ms_ = 0;
      }
    }
  }

public:
  Navigation() : Node("navigation") {
    auto path = declare_parameter<std::string>("policy_path", "");
    auto env = std::getenv("GO2_NAVIGATION_MODEL_PATH");
    if (env && *env)
      path = env;
    auto goal_topic =
        declare_parameter<std::string>("goal_topic", "/goal_pose");
    auto vel_topic =
        declare_parameter<std::string>("velocity_topic", "/estimated_velocity");
    auto imu_topic =
        declare_parameter<std::string>("imu_topic", "/imu/data_fastlio");
    auto lidar_topic = declare_parameter<std::string>(
        "temporal_lidar_topic", "/temporal_lidar/observation");
    auto cmd_topic = declare_parameter<std::string>("cmd_topic", "/cmd_vel");
    auto policy_topic =
        declare_parameter<std::string>("policy_vel_topic", "/policy_vel");
    auto region_topic = declare_parameter<std::string>(
        "goal_region_topic", "/navigation/in_goal_region");
    mode_ = declare_parameter<std::string>("command_mode", "direct");
    map_ = declare_parameter<std::string>("map_frame", "camera_init_correct");
    body_ = declare_parameter<std::string>("body_frame", "base_link");
    hz_ = declare_parameter<double>("policy_hz", 12.5);
    declare_parameter<double>("lidar_max_distance", 20.0);
    const int horizon = declare_parameter<int>("temporal_lidar_horizon", 4);
    const int bins = declare_parameter<int>("temporal_lidar_fov_bins", 128);
    count_ = horizon * bins;
    timeout_ = declare_parameter<double>("temporal_lidar_timeout_sec", 0.5);
    scale_ = {declare_parameter<double>("cmd_scale_vx", 1),
              declare_parameter<double>("cmd_scale_vy", 1),
              declare_parameter<double>("cmd_scale_wz", 1)};
    max_speed_ = declare_parameter<double>("max_planar_speed_mps", 1.5);
    goal_z_ = declare_parameter<double>("goal_z", 0.35);
    tf_age_ = declare_parameter<double>("max_tf_age_sec", 1);
    reach_dist_ = declare_parameter<double>("goal_reached_distance", 0.1);
    reach_angle_ = declare_parameter<double>("goal_reached_angle", 0.2);
    region_dist_ = declare_parameter<double>("goal_region_distance", 0.6);
    auto device = declare_parameter<std::string>("device", "cuda");
    int threads = declare_parameter<int>("torch_threads", 0);
    profile_ = declare_parameter<bool>("profile", false);
    if (path.empty() || hz_ <= 0 || timeout_ <= 0 || max_speed_ <= 0 ||
        !std::isfinite(max_speed_) || count_ != 512 ||
        (mode_ != "direct" && mode_ != "cbf") ||
        (mode_ == "cbf" && body_ != "base_link"))
      throw std::runtime_error("Invalid navigation configuration");
    obs_.resize(observation::kDistances + 2 * count_);
    policy_ =
        std::make_unique<PolicyLoader>(path, device, threads, obs_.size());
    tf_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_);
    goal_sub_ = create_subscription<Pose>(
        goal_topic, 10, [this](Pose::ConstSharedPtr m) {
          goal_ = {m->pose.position.x, m->pose.position.y, m->pose.position.z};
          goal_yaw_ = yaw(m->pose.orientation);
          reached_ = false;
          goal_valid_ = true;
          std::fill(obs_.begin() + observation::kPreviousAction,
                    obs_.begin() + observation::kPreviousAction +
                        observation::kActionSize,
                    0);
        });
    velocity_sub_ = create_subscription<Twist>(
        vel_topic, 10, [this](Twist::ConstSharedPtr m) {
          obs_[observation::kLinearVelocity + 0] = m->twist.linear.x;
          obs_[observation::kLinearVelocity + 1] = m->twist.linear.y;
          obs_[observation::kLinearVelocity + 2] = m->twist.linear.z;
          velocity_valid_ = true;
        });
    imu_sub_ =
        create_subscription<Imu>(imu_topic, 10, [this](Imu::ConstSharedPtr m) {
          obs_[observation::kAngularVelocity + 0] = m->angular_velocity.x;
          obs_[observation::kAngularVelocity + 1] = m->angular_velocity.y;
          obs_[observation::kAngularVelocity + 2] = m->angular_velocity.z;
          imu_valid_ = true;
        });
    lidar_sub_ = create_subscription<Lidar>(
        lidar_topic, rclcpp::QoS(1).best_effort(),
        [this](Lidar::ConstSharedPtr m) {
          obs_[observation::kScanAge] =
              std::clamp(m->normalized_scan_age, 0.0f, 1.0f);
          for (int i = 0; i < count_; ++i) {
            obs_[observation::kDistances + i] =
                std::clamp(m->distances[i], 0.0f, 1.0f);
            obs_[observation::kDistances + count_ + i] =
                m->validity[i] > 0 ? 1.0f : 0.0f;
          }
          scan_stamp_ =
              rclcpp::Time(m->scan_stamp, get_clock()->get_clock_type());
          lidar_valid_ = true;
        });
    policy_pub_ = create_publisher<Twist>(policy_topic, 10);
    if (mode_ == "direct")
      cmd_pub_ = create_publisher<Twist>(cmd_topic, 10);
    region_pub_ = create_publisher<std_msgs::msg::Bool>(region_topic, 10);
    timer_ = rclcpp::create_timer(
        get_node_base_interface(), get_node_timers_interface(), get_clock(),
        rclcpp::Duration::from_seconds(1 / hz_), [this]() { step(); });
    RCLCPP_INFO(get_logger(), "C++ navigation loaded %s on %s at %.1f Hz",
                path.c_str(), device.c_str(), hz_);
  }
};
int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<Navigation>());
  } catch (const std::exception &e) {
    fprintf(stderr, "navigation: %s\n", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
