// Native fan-in for the web monitor.
//
// go2_status_web used to subscribe in Python to nine telemetry topics at their
// native rates (joint states ~29 Hz, IMU ~19 Hz, /cmd_vel 50 Hz, two diagnostic
// arrays, ...). On the Jetson that fan-in alone cost ~35% of a core: rclpy pays
// a deserialisation and an executor wakeup per message, and the cost tracked the
// message stream rather than the payload size. This node does the same fan-in in
// C++, keeps the latest value per key, and republishes one aggregate at 10 Hz so
// the Python adapter needs a single subscription.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include <builtin_interfaces/msg/time.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/u_int8.hpp>

#include <go2_dds_ros2_bridge_msgs/msg/monitor_diagnostic.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/monitor_status.hpp>

namespace {

using MonitorDiagnostic = go2_dds_ros2_bridge_msgs::msg::MonitorDiagnostic;
using MonitorStatus = go2_dds_ros2_bridge_msgs::msg::MonitorStatus;

constexpr double kDefaultRateHz = 10.0;
constexpr double kMinRateHz = 1.0;
constexpr double kMaxRateHz = 50.0;
constexpr std::size_t kDiagnosticReserve = 16;

builtin_interfaces::msg::Time to_stamp(const rclcpp::Time & time) {
  const int64_t nanoseconds = time.nanoseconds();
  builtin_interfaces::msg::Time stamp;
  stamp.sec = static_cast<int32_t>(nanoseconds / 1'000'000'000LL);
  stamp.nanosec = static_cast<uint32_t>(nanoseconds % 1'000'000'000LL);
  return stamp;
}

// GO2_MONITOR_TELEMETRY_HZ configured the Python adapter's flush rate; keep it
// working as the default for the aggregate rate.
double env_rate_hz() {
  const char * value = std::getenv("GO2_MONITOR_TELEMETRY_HZ");
  if (value == nullptr || *value == '\0') return 0.0;
  try {
    const double rate = std::stod(value);
    return std::isfinite(rate) ? rate : 0.0;
  } catch (const std::exception &) {
    return 0.0;
  }
}

template <typename Message>
struct Slot {
  std::optional<Message> value;
  builtin_interfaces::msg::Time received_at;
};

struct DiagnosticEntry {
  diagnostic_msgs::msg::DiagnosticStatus status;
  builtin_interfaces::msg::Time received_at;
};

// Merged by component name: an entry keeps its last value until the same name is
// published again, so a component that stops publishing ages out on its own
// without disturbing the others.
struct DiagnosticSlot {
  std::unordered_map<std::string, DiagnosticEntry> entries;
  builtin_interfaces::msg::Time received_at;
};

}  // namespace

class MonitorAggregator final : public rclcpp::Node {
 public:
  MonitorAggregator()
  : rclcpp::Node("monitor_aggregator") {
    const double env_rate = env_rate_hz();
    rate_hz_ = declare_parameter("aggregate_rate_hz", env_rate > 0.0 ? env_rate : kDefaultRateHz);
    if (!std::isfinite(rate_hz_) || rate_hz_ < kMinRateHz || rate_hz_ > kMaxRateHz) {
      throw std::invalid_argument("aggregate_rate_hz must be between 1 and 50");
    }

    publisher_ = create_publisher<MonitorStatus>("/go2/monitor/status", rclcpp::QoS(1));
    message_.diagnostics.reserve(kDiagnosticReserve);
    message_.cbf_status.reserve(kDiagnosticReserve);

    const rclcpp::QoS qos(1);
    posture_sub_ = create_subscription<std_msgs::msg::UInt8>(
      "/go2/posture", qos,
      [this](std_msgs::msg::UInt8::ConstSharedPtr message) {
        posture_.value = *message;
        posture_.received_at = to_stamp(receipt_clock_.now());
      });
    mode_sub_ = create_subscription<std_msgs::msg::UInt8>(
      "/go2/locomotion_mode", qos,
      [this](std_msgs::msg::UInt8::ConstSharedPtr message) {
        mode_.value = *message;
        mode_.received_at = to_stamp(receipt_clock_.now());
      });
    joints_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", qos,
      [this](sensor_msgs::msg::JointState::ConstSharedPtr message) {
        joints_.value = *message;
        joints_.received_at = to_stamp(receipt_clock_.now());
      });
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      "/go2/monitor/imu", qos,
      [this](sensor_msgs::msg::Imu::ConstSharedPtr message) {
        imu_.value = *message;
        imu_.received_at = to_stamp(receipt_clock_.now());
      });
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/odom", qos,
      [this](nav_msgs::msg::Odometry::ConstSharedPtr message) {
        odom_.value = *message;
        odom_.received_at = to_stamp(receipt_clock_.now());
      });
    active_command_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      "/go2/active_cmd_vel", qos,
      [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr message) {
        active_command_.value = *message;
        active_command_.received_at = to_stamp(receipt_clock_.now());
      });
    navigation_command_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      "/cmd_vel", qos,
      [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr message) {
        navigation_command_.value = *message;
        navigation_command_.received_at = to_stamp(receipt_clock_.now());
      });
    diagnostics_sub_ = create_subscription<diagnostic_msgs::msg::DiagnosticArray>(
      "/diagnostics", qos,
      [this](diagnostic_msgs::msg::DiagnosticArray::ConstSharedPtr message) {
        merge_diagnostics(diagnostics_, message);
      });
    cbf_status_sub_ = create_subscription<diagnostic_msgs::msg::DiagnosticArray>(
      "/cbf/status", qos,
      [this](diagnostic_msgs::msg::DiagnosticArray::ConstSharedPtr message) {
        merge_diagnostics(cbf_status_, message);
      });

    timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(1.0 / rate_hz_)),
      [this]() { publish_aggregate(); });
  }

 private:
  // Diagnostics from several publishers share one topic; keep one entry per
  // component name and remember when each arrived.
  void merge_diagnostics(
    DiagnosticSlot & slot,
    const diagnostic_msgs::msg::DiagnosticArray::ConstSharedPtr & message) {
    const builtin_interfaces::msg::Time received = to_stamp(receipt_clock_.now());
    for (const diagnostic_msgs::msg::DiagnosticStatus & status : message->status) {
      slot.entries[status.name] = DiagnosticEntry{status, received};
    }
    slot.received_at = received;
  }

  void append_diagnostics(
    std::vector<MonitorDiagnostic> & out, const DiagnosticSlot & slot) {
    out.clear();
    for (const auto & entry : slot.entries) {
      MonitorDiagnostic diagnostic;
      diagnostic.status = entry.second.status;
      diagnostic.received_at = entry.second.received_at;
      out.push_back(std::move(diagnostic));
    }
  }

  void publish_aggregate() {
    if (publisher_->get_subscription_count() == 0) return;
    message_.stamp = to_stamp(receipt_clock_.now());

    if (posture_.value) {
      message_.posture = posture_.value->data;
      message_.posture_stamp = posture_.received_at;
    }
    if (mode_.value) {
      message_.mode = mode_.value->data;
      message_.mode_stamp = mode_.received_at;
    }
    if (joints_.value) {
      message_.joints = *joints_.value;
      message_.joints_stamp = joints_.received_at;
    }
    if (imu_.value) {
      message_.imu = *imu_.value;
      message_.imu_stamp = imu_.received_at;
    }
    if (odom_.value) {
      message_.odom = *odom_.value;
      message_.odom_stamp = odom_.received_at;
    }
    if (active_command_.value) {
      message_.active_command = *active_command_.value;
      message_.active_command_stamp = active_command_.received_at;
    }
    if (navigation_command_.value) {
      message_.navigation_command = *navigation_command_.value;
      message_.navigation_command_stamp = navigation_command_.received_at;
    }

    append_diagnostics(message_.diagnostics, diagnostics_);
    message_.diagnostics_stamp = diagnostics_.received_at;
    append_diagnostics(message_.cbf_status, cbf_status_);
    message_.cbf_status_stamp = cbf_status_.received_at;

    publisher_->publish(message_);
  }

  // JSON consumers compare these receipt stamps with Unix wall time, even
  // when ROS time is simulated or paused. Heartbeats also run on wall time.
  rclcpp::Clock receipt_clock_{RCL_SYSTEM_TIME};
  double rate_hz_{kDefaultRateHz};

  Slot<std_msgs::msg::UInt8> posture_;
  Slot<std_msgs::msg::UInt8> mode_;
  Slot<sensor_msgs::msg::JointState> joints_;
  Slot<sensor_msgs::msg::Imu> imu_;
  Slot<nav_msgs::msg::Odometry> odom_;
  Slot<geometry_msgs::msg::TwistStamped> active_command_;
  Slot<geometry_msgs::msg::TwistStamped> navigation_command_;
  DiagnosticSlot diagnostics_;
  DiagnosticSlot cbf_status_;

  MonitorStatus message_;
  rclcpp::Publisher<MonitorStatus>::SharedPtr publisher_;
  rclcpp::Subscription<std_msgs::msg::UInt8>::SharedPtr posture_sub_;
  rclcpp::Subscription<std_msgs::msg::UInt8>::SharedPtr mode_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joints_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr active_command_sub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr navigation_command_sub_;
  rclcpp::Subscription<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_sub_;
  rclcpp::Subscription<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr cbf_status_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<MonitorAggregator>());
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("monitor_aggregator"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
