#pragma once
#include "core.hpp"
#include <map>
#include <stdexcept>
#include <string>
#include <yaml-cpp/yaml.h>
namespace go2_imu {
struct Config {
  std::string topic = "rt/lowstate", ros_topic = "/imu/data_raw", raw_topic,
              frame = "imu_link", joints, monitor = "/go2/monitor/imu",
              interface;
  int domain = 0;
  double monitor_rate = 20;
  double orientation_variance = .05, angular_variance = .02,
         acceleration_variance = .1;
  bool calibrated = false;
  Vec acc_bias{}, gyro_bias{}, acc_scale{1, 1, 1}, gyro_scale{1, 1, 1};
};
inline Config parse_config(const std::vector<std::string> &args) {
  std::map<std::string, std::string> options;
  const std::vector<std::string> keys = {"--run-mode",
                                         "--dds-topic",
                                         "--ros-topic",
                                         "--raw-ros-topic",
                                         "--frame-id",
                                         "--joint-states-topic",
                                         "--monitor-imu-topic",
                                         "--monitor-imu-rate",
                                         "--dds-domain-id",
                                         "--dds-interface",
                                         "--simulation-dds-domain-id",
                                         "--hardware-dds-domain-id",
                                         "--simulation-dds-interface",
                                         "--hardware-dds-interface",
                                         "--config-file"};
  for (size_t i = 1; i < args.size(); i += 2) {
    if (std::find(keys.begin(), keys.end(), args[i]) == keys.end() ||
        i + 1 == args.size())
      throw std::runtime_error("Unknown or incomplete option: " + args[i]);
    options[args[i]] = args[i + 1];
  }
  auto get = [&](const std::string &key, const std::string &fallback) {
    auto i = options.find(key);
    return i == options.end() ? fallback : i->second;
  };
  Config c;
  auto mode = get("--run-mode", "hardware");
  if (mode != "simulation" && mode != "hardware")
    throw std::runtime_error("Invalid run mode");
  auto prefix = "--" + mode + "-dds-";
  c.domain =
      std::stoi(get("--dds-domain-id", get(prefix + "domain-id",
                                           mode == "simulation" ? "1" : "0")));
  c.interface =
      get("--dds-interface", get(prefix + "interface",
                                 mode == "simulation" ? "wlo1" : "enp108s0"));
  c.topic = get("--dds-topic", c.topic);
  c.ros_topic = get("--ros-topic", c.ros_topic);
  c.raw_topic = get("--raw-ros-topic", "");
  c.frame = get("--frame-id", c.frame);
  c.joints = get("--joint-states-topic", "");
  c.monitor = get("--monitor-imu-topic", c.monitor);
  c.monitor_rate = std::stod(get("--monitor-imu-rate", "20"));
  if (!std::isfinite(c.monitor_rate) || c.monitor_rate <= 0)
    throw std::runtime_error("Monitor rate must be finite and positive");
  if ((!c.raw_topic.empty() && c.raw_topic == c.ros_topic) ||
      (!c.monitor.empty() &&
       (c.monitor == c.ros_topic || c.monitor == c.raw_topic)))
    throw std::runtime_error("IMU topics must be distinct");
  auto path = get("--config-file", "");
  if (path.empty())
    throw std::runtime_error(
        "Pass --config-file (shared launches supply it automatically)");
  auto yaml = YAML::LoadFile(path);
  if (yaml && !yaml.IsNull()) {
    auto section = yaml["variances"] ? yaml["variances"] : yaml;
    if (!section.IsMap())
      throw std::runtime_error("Variances must be a mapping");
    for (auto item : section) {
      auto name = item.first.as<std::string>();
      double v = item.second.as<double>();
      if (!std::isfinite(v) || v < 0)
        throw std::runtime_error("Invalid variance: " + name);
      if (name == "orientation" || name == "orientation_variance")
        c.orientation_variance = v;
      else if (name == "angular_velocity" ||
               name == "angular_velocity_variance")
        c.angular_variance = v;
      else if (name == "linear_acceleration" ||
               name == "linear_acceleration_variance")
        c.acceleration_variance = v;
      else
        throw std::runtime_error("Unsupported variance: " + name);
    }
  }
  if (yaml && yaml["calibration"]) {
    auto cal = yaml["calibration"];
    if (!cal.IsMap() || cal["frame_id"].as<std::string>() != "body" ||
        c.frame != "body")
      throw std::runtime_error("Calibration requires frame body");
    auto vec = [](const YAML::Node &n, bool positive) {
      if (!n.IsSequence() || n.size() != 3)
        throw std::runtime_error("Calibration vector must have three numbers");
      Vec v{};
      for (size_t i = 0; i < 3; ++i) {
        v[i] = n[i].as<double>();
        if (!std::isfinite(v[i]) || (positive && v[i] <= 0))
          throw std::runtime_error("Invalid calibration vector");
      }
      return v;
    };
    c.acc_bias = vec(cal["accelerometer"]["bias_m_s2"], false);
    c.acc_scale = vec(cal["accelerometer"]["scale"], true);
    c.gyro_bias = vec(cal["gyroscope"]["bias_rad_s"], false);
    c.gyro_scale = vec(cal["gyroscope"]["scale"], true);
    c.calibrated = true;
  }
  return c;
}
} // namespace go2_imu
