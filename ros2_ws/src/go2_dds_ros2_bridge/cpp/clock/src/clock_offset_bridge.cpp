#include "go2_clock_offset_bridge_cpp/core.hpp"
#include <chrono>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <iostream>
#include <map>
#include <mutex>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float64.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <unitree/idl/ros2/PointCloud2_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

namespace go2_cloud {
struct Config {
  std::string topic = "rt/utlidar/cloud", offset = "/go2_clock_offset_sec",
              output = "/utlidar/time_corrected/cloud",
              debug = "/utlidar/time_corrected/cloud_unfiltered", interface;
  int domain = 0;
  double hz = 20, window = 5, quantile = .05;
  bool tf = true, filter = true;
};
Config parse(const std::vector<std::string> &args) {
  std::map<std::string, std::string> opts;
  const std::vector<std::string> known = {"--dds-topic",
                                          "--ros-topic",
                                          "--output-topic",
                                          "--unfiltered-output-topic",
                                          "--dds-domain-id",
                                          "--dds-interface",
                                          "--run-mode",
                                          "--simulation-dds-domain-id",
                                          "--hardware-dds-domain-id",
                                          "--simulation-dds-interface",
                                          "--hardware-dds-interface",
                                          "--publish-hz",
                                          "--filter-alpha",
                                          "--offset-window-sec",
                                          "--offset-quantile"};
  Config c;
  for (size_t i = 1; i < args.size(); ++i) {
    auto key = args[i];
    if (key == "--publish-tf")
      c.tf = true;
    else if (key == "--no-publish-tf")
      c.tf = false;
    else if (key == "--filter-front-legs")
      c.filter = true;
    else if (key == "--no-filter-front-legs")
      c.filter = false;
    else {
      if (std::find(known.begin(), known.end(), key) == known.end() ||
          i + 1 >= args.size())
        throw std::runtime_error("Unknown/incomplete option: " + key);
      opts[key] = args[++i];
    }
  }
  auto get = [&](const std::string &key, const std::string &fallback) {
    auto it = opts.find(key);
    return it == opts.end() ? fallback : it->second;
  };
  auto mode = get("--run-mode", "hardware");
  if (mode != "hardware" && mode != "simulation")
    throw std::runtime_error("Invalid run mode");
  auto prefix = "--" + mode + "-dds-";
  c.domain =
      std::stoi(get("--dds-domain-id", get(prefix + "domain-id",
                                           mode == "simulation" ? "1" : "0")));
  c.interface =
      get("--dds-interface", get(prefix + "interface",
                                 mode == "simulation" ? "wlo1" : "enp108s0"));
  c.topic = get("--dds-topic", c.topic);
  c.offset = get("--ros-topic", c.offset);
  c.output = get("--output-topic", c.output);
  c.debug = get("--unfiltered-output-topic", c.debug);
  c.hz = std::stod(get("--publish-hz", "20"));
  c.window = std::stod(get("--offset-window-sec", "5"));
  c.quantile = std::stod(get("--offset-quantile", ".05"));
  if (!std::isfinite(c.hz) || !std::isfinite(c.window) ||
      !std::isfinite(c.quantile))
    throw std::runtime_error("Rates and offset settings must be finite");
  c.hz = std::max(c.hz, 1.);
  c.window = std::max(c.window, .25);
  c.quantile = std::clamp(c.quantile, 0., .5);
  return c;
}
// Foxy allows type changes without a descriptor flag; newer ROS versions
// require it.
template <class Descriptor>
auto allow_dynamic(Descriptor &d, int)
    -> decltype(d.dynamic_typing = true, void()) {
  d.dynamic_typing = true;
}
template <class Descriptor> void allow_dynamic(Descriptor &, long) {}
using Cloud = sensor_msgs::msg::PointCloud2;
using DdsCloud = sensor_msgs::msg::dds_::PointCloud2_;
class Bridge : public rclcpp::Node {
  Config config_;
  Layout layout_;
  bool layout_valid_ = false;
  std::vector<sensor_msgs::msg::PointField> fields_;
  Offset offset_;
  std::optional<int64_t> previous_remote_;
  bool dirty_ = false, warned_frame_ = false;
  size_t log_count_ = 0;
  std::mutex state_mutex_, transform_mutex_, cloud_mutex_;
  std::array<double, 3> rpy_{-167.502, -8.016, -60.411};
  Transform transform_ = Transform::from_degrees(rpy_);
  rclcpp::Publisher<Cloud>::SharedPtr output_, debug_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr offset_pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> broadcaster_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr
      parameter_callback_;
  unitree::robot::ChannelSubscriberPtr<DdsCloud> subscriber_;
  static builtin_interfaces::msg::Time stamp(int64_t ns) {
    builtin_interfaces::msg::Time t;
    t.sec = int32_t(ns / 1000000000);
    t.nanosec = uint32_t(ns % 1000000000);
    return t;
  }
  static bool interested(const rclcpp::Publisher<Cloud>::SharedPtr &p) {
    return p && (p->get_subscription_count() +
                     p->get_intra_process_subscription_count() >
                 0);
  }

public:
  explicit Bridge(Config c)
      : Node("go2_clock_offset_bridge"), config_(std::move(c)) {
    offset_.window = config_.window;
    offset_.quantile = config_.quantile;
    offset_pub_ = create_publisher<std_msgs::msg::Float64>(config_.offset, 10);
    output_ =
        create_publisher<Cloud>(config_.output, rclcpp::QoS(10).reliable());
    if (!config_.debug.empty())
      debug_ =
          create_publisher<Cloud>(config_.debug, rclcpp::QoS(10).reliable());
    if (config_.tf)
      broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    const std::array<std::string, 3> names{"lidar_roll_deg", "lidar_pitch_deg",
                                           "lidar_yaw_deg"};
    // Dynamic typing preserves the Python interface accepting integers or
    // doubles.
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    allow_dynamic(descriptor, 0);
    for (size_t i = 0; i < 3; ++i) {
      declare_parameter(names[i], rpy_[i], descriptor);
      auto p = get_parameter(names[i]);
      rpy_[i] = numeric_parameter(p);
    }
    transform_ = Transform::from_degrees(rpy_);
    parameter_callback_ = add_on_set_parameters_callback(
        [this, names](const std::vector<rclcpp::Parameter> &params) {
          rcl_interfaces::msg::SetParametersResult result;
          result.successful = true;
          std::unique_lock<std::mutex> lock(transform_mutex_);
          auto next = rpy_;
          try {
            for (auto &p : params) {
              auto it = std::find(names.begin(), names.end(), p.get_name());
              if (it != names.end())
                next[size_t(it - names.begin())] = numeric_parameter(p);
            }
          } catch (const std::exception &error) {
            result.successful = false;
            result.reason = error.what();
            return result;
          }
          if (next != rpy_) {
            rpy_ = next;
            transform_ = Transform::from_degrees(next);
            lock.unlock();
            publish_tf(now());
          }
          return result;
        });
    timer_ = create_wall_timer(
        std::chrono::duration<double>(1. / config_.hz), [this] {
          std::optional<double> value;
          {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (dirty_ && offset_.value) {
              value = offset_.value;
              dirty_ = false;
            }
          }
          if (value) {
            std_msgs::msg::Float64 msg;
            msg.data = *value;
            offset_pub_->publish(msg);
          }
        });
    publish_tf(now());
  }
  void start() {
    unitree::robot::ChannelFactory::Instance()->Init(config_.domain,
                                                     config_.interface);
    subscriber_ = std::make_shared<unitree::robot::ChannelSubscriber<DdsCloud>>(
        config_.topic);
    subscriber_->InitChannel(
        [this](const void *data) {
          try {
            on_cloud(*static_cast<const DdsCloud *>(data));
          } catch (const std::exception &e) {
            if (rclcpp::ok())
              RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000,
                                    "Cloud callback failed: %s", e.what());
          }
        },
        10);
    RCLCPP_INFO(
        get_logger(),
        "clock_offset_bridge backend=cpp DDS domain=%d interface=%s; corrected "
        "clouds=%s; float32 filter; subscriber gating enabled",
        config_.domain, config_.interface.c_str(), config_.output.c_str());
  }
  ~Bridge() override {
    if (subscriber_)
      subscriber_->CloseChannel();
  }

private:
  static double numeric_parameter(const rclcpp::Parameter &p) {
    double v;
    if (p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER)
      v = double(p.as_int());
    else if (p.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE)
      v = p.as_double();
    else
      throw std::runtime_error(p.get_name() + " must be numeric");
    if (!std::isfinite(v))
      throw std::runtime_error(p.get_name() + " must be finite");
    return v;
  }
  void publish_tf(const rclcpp::Time &time) {
    if (!broadcaster_)
      return;
    std::array<double, 3> rpy;
    {
      std::lock_guard<std::mutex> lock(transform_mutex_);
      rpy = rpy_;
    }
    geometry_msgs::msg::TransformStamped t;
    t.header.stamp = time;
    t.header.frame_id = "base_link";
    t.child_frame_id = "utlidar_lidar";
    t.transform.translation.x = .3183;
    t.transform.translation.y = .00482;
    t.transform.translation.z = -.1;
    constexpr double half = 3.14159265358979323846 / 360.;
    double cr = std::cos(rpy[0] * half), sr = std::sin(rpy[0] * half),
           cp = std::cos(rpy[1] * half), sp = std::sin(rpy[1] * half),
           cy = std::cos(rpy[2] * half), sy = std::sin(rpy[2] * half);
    auto &q = t.transform.rotation;
    q.x = sr * cp * cy - cr * sp * sy;
    q.y = cr * sp * cy + sr * cp * sy;
    q.z = cr * cp * sy - sr * sp * cy;
    q.w = cr * cp * cy + sr * sp * sy;
    broadcaster_->sendTransform(t);
  }
  Cloud metadata(const DdsCloud &m, int64_t ns) const {
    Cloud out;
    out.header.stamp = stamp(ns);
    out.header.frame_id = m.header().frame_id();
    out.fields = fields_;
    out.height = m.height();
    out.width = m.width();
    out.point_step = m.point_step();
    out.row_step = m.row_step();
    out.is_bigendian = m.is_bigendian();
    out.is_dense = m.is_dense();
    return out;
  }
  void on_cloud(const DdsCloud &m) {
    // Serialize DDS callbacks without blocking the ROS executor.
    std::lock_guard<std::mutex> lock(cloud_mutex_);
    if (!rclcpp::ok())
      return;
    if (!warned_frame_ && m.header().frame_id() != "utlidar_lidar") {
      warned_frame_ = true;
      RCLCPP_WARN(get_logger(), "Unexpected cloud frame: %s",
                  m.header().frame_id().c_str());
    }
    int64_t remote = int64_t(m.header().stamp().sec()) * 1000000000 +
                     m.header().stamp().nanosec();
    if (remote <= 0 || m.header().stamp().sec() < 0)
      return;
    int64_t receive = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::system_clock::now().time_since_epoch())
                          .count();
    double interval = previous_remote_
                          ? (remote - *previous_remote_) * 1e-9
                          : std::numeric_limits<double>::quiet_NaN();
    previous_remote_ = remote;
    bool changed = fields_.size() != m.fields().size();
    for (size_t i = 0; i < m.fields().size(); ++i) {
      auto &f = m.fields()[i];
      if (!changed) {
        auto &old = fields_[i];
        changed = old.name != f.name() || old.offset != f.offset() ||
                  old.datatype != f.datatype() || old.count != f.count();
      }
    }
    if (changed) {
      fields_.clear();
      for (auto &f : m.fields()) {
        sensor_msgs::msg::PointField field;
        field.name = f.name();
        field.offset = f.offset();
        field.datatype = f.datatype();
        field.count = f.count();
        fields_.push_back(field);
      }
    }
    std::optional<View> view;
    std::optional<double> duration;
    std::string failure;
    try {
      if (changed || !layout_valid_ || layout_.step != m.point_step() ||
          layout_.big != m.is_bigendian()) {
        layout_valid_ = false;
        std::vector<Field> incoming;
        incoming.reserve(m.fields().size());
        for (const auto &f : m.fields())
          incoming.push_back({f.name(), f.offset(), f.datatype(), f.count()});
        layout_.update(incoming, m.point_step(), m.is_bigendian());
        layout_valid_ = true;
      }
      view.emplace(layout_, m.data(), m.width(), m.height(), m.row_step());
      duration = scan_duration(*view, interval);
    } catch (const std::exception &error) {
      failure = error.what();
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "Could not decode cloud timing/filter layout; using "
                           "header-only timing: %s",
                           error.what());
    }
    int64_t corrected;
    double filtered_offset;
    size_t sample_count;
    {
      std::lock_guard<std::mutex> guard(state_mutex_);
      corrected = offset_.update(remote, receive, duration);
      dirty_ = true;
      filtered_offset = *offset_.value;
      sample_count = offset_.count;
    }
    if (log_count_ < 3 && sample_count % 30 == 0) {
      ++log_count_;
      RCLCPP_INFO(get_logger(),
                  "Filtered GO2 clock offset: %.6f s after %zu samples",
                  filtered_offset, sample_count);
    }
    Transform transform;
    {
      std::lock_guard<std::mutex> guard(transform_mutex_);
      transform = transform_;
    }
    publish_tf(rclcpp::Time(corrected));
    if (interested(debug_)) {
      auto out = metadata(m, corrected);
      out.data = m.data();
      debug_->publish(std::move(out));
    }
    if (!interested(output_))
      return;
    auto out = metadata(m, corrected);
    if (config_.filter) {
      try {
        if (!view)
          throw std::runtime_error(failure);
        auto filtered = filter(*view, transform);
        out.height = 1;
        out.width = filtered.width;
        out.row_step = out.width * out.point_step;
        out.data = std::move(filtered.data);
      } catch (const std::exception &error) {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 2000,
            "Front-leg filtering failed; publishing unfiltered cloud: %s",
            error.what());
        out.data = m.data();
      }
    } else
      out.data = m.data();
    output_->publish(std::move(out));
  }
};
} // namespace go2_cloud
int main(int argc, char **argv) {
  try {
    auto args = rclcpp::init_and_remove_ros_arguments(argc, argv);
    auto bridge = std::make_shared<go2_cloud::Bridge>(go2_cloud::parse(args));
    bridge->start();
    rclcpp::spin(bridge);
    bridge.reset();
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "clock_offset_bridge: " << e.what() << std::endl;
    if (rclcpp::ok())
      rclcpp::shutdown();
    return 1;
  }
}
