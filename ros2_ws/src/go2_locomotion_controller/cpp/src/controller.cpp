#include "core.hpp"
#include "motion_publisher.hpp"
#include "output.hpp"
#include "packet.hpp"
#include "policy.h"
#ifdef GO2_CONTROL_FAKE_TRANSPORT
#include "fake_transport.hpp"
#else
#include "transport.hpp"
#endif
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <filesystem>
#include <fstream>
#include <future>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <go2_dds_ros2_bridge_msgs/srv/set_locomotion_mode.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/learned_motion.hpp>
#include <map>
#include <mutex>
#include <numeric>
#include <rclcpp/rclcpp.hpp>
#include <sched.h>
#include <sensor_msgs/msg/joy.hpp>
#include <sstream>
#include <std_msgs/msg/u_int8.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <thread>
namespace gc = go2_control;
using Clock = std::chrono::steady_clock;
static double now_s() {
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}
using Packet = unitree_go::msg::dds_::LowCmd_;
using Trigger = std_srvs::srv::Trigger;
using SetMode = go2_dds_ros2_bridge_msgs::srv::SetLocomotionMode;
struct Result {
  bool success;
  std::string message;
};
struct Request {
  std::string name;
  std::promise<Result> result;
  std::atomic<bool> cancelled{false};
};
struct Status {
  std::string state = "starting", fault;
  int posture = 0, mode = 0;
  bool testing = false, emergency = false, joy = false, recovery = false;
  double age = -1, rate = 0, max_work = 0, max_interval = 0, inference_ms = 0;
  uint64_t overruns = 0;
  gc::Vec command{};
  gc::Vec linear{}, angular{};
  uint32_t tick = 0;
  bool motion = false;
  int angular_source = 1;
  uint64_t motion_sequence = 0;
  gc::Frame observation{};
  gc::Joints action{};
};
class Controller : public rclcpp::Node {
  std::mutex input_mutex_, request_mutex_, status_mutex_, send_mutex_;
  std::array<float, 4> axes_{};
  double joy_at_ = -1;
  gc::Vec nav_{};
  double nav_at_ = -1;
  std::shared_ptr<Request> pending_;
  Status status_;
  gc::Output output_;
  std::atomic<bool> stop_{false}, ready_{false}, transport_ready_{false};
  std::atomic<bool> &emergency_ = output_.emergency;
  std::thread worker_;
  std::string model_, device_, interface_, affinity_, log_dir_;
  int domain_;
  double rate_, kp_, kd_;
  bool logging_, profile_;
  std::atomic<bool> testing_{false};
  bool rollover_ = false, standing_ = false, laid_ = true, initialized_ = false,
       recovery_ = false;
  int posture_ = 0;
  std::string phase_ = "starting";
  gc::Joints last_action_{}, previous_{};
  bool have_previous_ = false, handoff_pending_ = false;
  gc::Commands commands_;
  void *policy_ = nullptr;
  std::unique_ptr<gc::History> history_;
  int horizon_ = 0;
  char error_[2048]{};
  std::unique_ptr<gc::Transport> transport_;
  rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joy_sub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr nav_sub_;
  rclcpp::Publisher<go2_dds_ros2_bridge_msgs::msg::LearnedMotion>::SharedPtr motion_pub_;
  std::vector<rclcpp::Service<Trigger>::SharedPtr> services_;
  rclcpp::Service<SetMode>::SharedPtr mode_service_;
  rclcpp::CallbackGroup::SharedPtr service_group_;
  rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr posture_pub_, mode_pub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr command_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
      diagnostics_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::unique_ptr<gc::MotionPublisher> motion_;
  std::ofstream log_;
  std::vector<double> work_samples_, cpu_samples_;
  double profile_at_ = 0, last_motor_at_ = 0, max_motor_interval_ = 0;
  std::map<std::string, std::vector<double>> stages_;
  uint64_t logged_sequence_ = 0;
  double logged_at_ = 0;
  void stage(const char *name, double &start) {
    if (profile_) {
      double t = now_s();
      stages_[name].push_back(t - start);
      start = t;
    }
  }
  gc::State snapshot() {
    return transport_ready_ ? transport_->state() : gc::State{};
  }
  gc::State transport_state() { return transport_->state(); }
  void apply_affinity() {
    if (affinity_.empty())
      return;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::istringstream in(affinity_);
    std::string part;
    while (std::getline(in, part, ',')) {
      auto dash = part.find('-');
      int a = std::stoi(part.substr(0, dash)),
          b = dash == std::string::npos ? a : std::stoi(part.substr(dash + 1));
      if (a < 0 || b < a || b >= CPU_SETSIZE)
        throw std::runtime_error("invalid cpu_affinity");
      for (int c = a; c <= b; ++c)
        CPU_SET(c, &mask);
    }
    for (auto &e : std::filesystem::directory_iterator("/proc/self/task"))
      if (sched_setaffinity(std::stoi(e.path().filename()), sizeof(mask),
                            &mask) &&
          errno != ESRCH)
        throw std::runtime_error("cannot apply cpu_affinity");
  }
  void send(gc::Joints q, float kp, float kd, bool remember = true) {
    std::lock_guard<std::mutex> l(send_mutex_);
    if (!output_.write(q, kp, kd, testing_, [this](const Packet &p) {
          return transport_->write(p);
        }))
      throw std::runtime_error("motor DDS write failed");
    if (remember && !emergency_) {
      previous_ = gc::clamp(q);
      have_previous_ = true;
    }
    if (profile_) {
      double t = now_s();
      if (last_motor_at_ > 0)
        max_motor_interval_ = std::max(max_motor_interval_, t - last_motor_at_);
      last_motor_at_ = t;
    }
  }
  void damping() { send({}, 0, 1); }
  bool safety(const gc::State &s) {
    if (emergency_)
      rollover_ = true;
    if (!rollover_ && gc::tipped(s)) {
      rollover_ = true;
      standing_ = laid_ = initialized_ = false;
      RCLCPP_ERROR(get_logger(), "Rollover damping latched");
    }
    if (rollover_) {
      initialized_ = false;
      phase_ = "damping";
      damping();
      return true;
    }
    return false;
  }
  void init_transport() {
    transport_ = std::make_unique<gc::Transport>(domain_, interface_);
  }

  void load_policy() {
    policy_ = go2_policy_create(model_.c_str(), device_.c_str(), error_,
                                sizeof(error_));
    if (!policy_)
      throw std::runtime_error(error_);
    horizon_ = go2_policy_horizon(policy_);
    history_ = std::make_unique<gc::History>(horizon_);
    std::vector<float> zero(horizon_ * 48);
    gc::Joints a;
    float v[6];
    int n;
    phase_ = "warming_up";
    update_status();
    for (int i = 0; i < 10 && !stop_; ++i)
      if (!go2_policy_step(policy_, zero.data(), a.data(), v, &n, error_,
                           sizeof(error_)))
        throw std::runtime_error(error_);
  }
  void update_status() {
    auto s = snapshot();
    std::lock_guard<std::mutex> l(status_mutex_);
    status_.state = phase_;
    status_.posture = posture_;
    status_.mode = commands_.mode;
    status_.testing = testing_;
    status_.recovery = recovery_;
    status_.emergency = emergency_;
    status_.age = s.received < 0 ? -1 : now_s() - s.received;
    status_.command = commands_.value;
  }
  bool transition(bool up) {
    if (up && standing_) {
      initialized_ = true;
      return true;
    }
    if (!up && laid_) {
      initialized_ = false;
      return true;
    }
    auto start = snapshot().q;
    // Posture is unknown as soon as any motion begins, including the hold
    // phase.
    standing_ = laid_ = initialized_ = false;
    handoff_pending_ = false;
    recovery_ = true;
    if (motion_)
      motion_->clear();
    posture_ = up ? 2 : 3;
    phase_ = up ? "stand_up" : "lay_down";
    update_status();
    try {
      for (int i = 0; i < 1500; ++i) {
        if (stop_ || emergency_ || !gc::fresh(snapshot(), now_s()))
          throw std::runtime_error(
              "posture interrupted: stopping, emergency or stale LowState");
        send(gc::trajectory(start, up, float(i) / 1499), 40, 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      if (up) {
        posture_ = 4;
        update_status();
        double until = now_s() + 2;
        while (now_s() < until) {
          if (stop_ || emergency_ || !gc::fresh(snapshot(), now_s()))
            throw std::runtime_error("stand hold interrupted");
          send(gc::stand[2], 40, 1);
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
      }
      standing_ = up;
      laid_ = !up;
      initialized_ = up;
      recovery_ = false;
      posture_ = up ? 1 : 0;
      handoff_pending_ = up && !rollover_;
      phase_ = "running";
      update_status();
      return true;
    } catch (...) {
      standing_ = laid_ = initialized_ = false;
      handoff_pending_ = false;
      recovery_ = true;
      posture_ = 255; // Unknown physical posture after interrupted motion.
      phase_ = "recovery_required";
      update_status();
      try {
        damping();
      } catch (const std::exception &e) {
        RCLCPP_ERROR(get_logger(), "Recovery damping failed: %s", e.what());
      }
      throw;
    }
  }
  void process_request() {
    std::shared_ptr<Request> r;
    {
      std::lock_guard<std::mutex> l(request_mutex_);
      r.swap(pending_);
    }
    if (!r)
      return;
    if (r->cancelled) {
      r->result.set_value({false, "request cancelled"});
      return;
    }
    Result result{false, ""};
    try {
      auto s = snapshot();
      if (emergency_)
        throw std::runtime_error(
            "Emergency damping latched; restart controller to recover");
      if (r->name == "mode_controller" || r->name == "mode_navigation") {
        std::lock_guard<std::mutex> lock(input_mutex_);
        int mode = r->name == "mode_navigation" ? 1 : 0;
        bool ok = commands_.set_mode(mode, now_s(), nav_at_);
        result = {ok, ok ? "mode changed" : "navigation command is stale"};
      } else if (r->name == "test_enable" || r->name == "test_disable") {
        bool enable = r->name == "test_enable";
        if (enable)
          gc::check_test_entry(s, now_s(), rollover_, laid_, standing_);
        // Disabling an already-disabled test must not stop a walking policy.
        if (enable || testing_) {
          testing_ = enable;
          initialized_ = false;
        }
        result = {true, enable ? "Inference test enabled; motor output disabled"
                               : "Inference test disabled; laid-down idle"};
      } else {
        if (testing_)
          throw std::runtime_error(
              "Posture commands are blocked during inference testing");
        if (!gc::fresh(s, now_s()))
          throw std::runtime_error("LowState is stale");
        bool override = r->name == "lay_down_override";
        if (!gc::stationary(s) && !override) {
          result = {false,
                    r->name == "stand_up"
                        ? "stationary check failed"
                        : "MOVING_CONFIRMATION_REQUIRED: Robot is moving. "
                          "Confirm lay-down override to proceed."};
        } else
          result = {transition(r->name == "stand_up"), "completed"};
      }
    } catch (const std::exception &e) {
      result.message = e.what();
    }
    r->result.set_value(result);
    phase_ = emergency_ || rollover_ ? "damping"
             : recovery_             ? "recovery_required"
                                     : "running";
    update_status();
  }
  void policy_step(const gc::State &s) {
    double stage_start = profile_ ? now_s() : 0;
    {
      std::lock_guard<std::mutex> l(input_mutex_);
      bool fresh = joy_at_ >= 0 && now_s() - joy_at_ <= .25;
      commands_.update(now_s(), axes_, fresh, nav_, nav_at_);
    }
    stage("command_update", stage_start);
    auto frame = gc::observation(s, last_action_,
                                 testing_ ? gc::Vec{} : commands_.value);
    auto input = history_->append(frame);
    stage("observations", stage_start);
    gc::Joints action;
    float velocity[6]{};
    int count = 0;
    // Hold only the stand-to-first-policy transition, with a strict 2s expiry.
    std::atomic<bool> hold_stop{false};
    std::thread holder;
    std::string hold_error;
    double handoff_start = now_s();
    if (handoff_pending_ && !testing_) {
      holder = std::thread([&] {
        try {
          while (!hold_stop) {
            if (now_s() - handoff_start > 2)
              throw std::runtime_error("first policy output timed out");
            if (!gc::fresh(snapshot(), now_s()))
              throw std::runtime_error("LowState stale during stand handoff");
            send(gc::stand[2], 40, 1, false);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
          }
        } catch (const std::exception &e) {
          hold_error = e.what();
        }
      });
    }
    double inference_start = profile_ ? now_s() : 0;
    int ok = go2_policy_step(policy_, input, action.data(), velocity, &count,
                             error_, sizeof(error_));
    stage("inference_roundtrip", stage_start);
    hold_stop = true;
    if (holder.joinable())
      holder.join();
    if (handoff_pending_) {
      handoff_pending_ = false;
      if (!hold_error.empty())
        throw std::runtime_error(hold_error);
      if (now_s() - handoff_start > 2)
        throw std::runtime_error("first policy output timed out");
    }
    if (!ok)
      throw std::runtime_error(error_);
    if (!testing_ && safety(snapshot()))
      return;
    send(gc::targets(action), kp_, kd_);
    stage("motor_packet", stage_start);
    last_action_ = action;
    {
      std::lock_guard<std::mutex> l(status_mutex_);
      if (profile_)
        status_.inference_ms = (now_s() - inference_start) * 1000;
      status_.linear = {velocity[0], velocity[1], velocity[2]};
      status_.angular =
          count == 6 ? gc::Vec{velocity[3], velocity[4], velocity[5]} : s.gyro;
      status_.angular_source = count == 6 ? 0 : 1;
      status_.tick = s.tick;
      status_.motion = !testing_;
      ++status_.motion_sequence;
      if (logging_) {
        status_.observation = frame;
        status_.action = action;
      }
    }
    if (!testing_ && motion_) {
      gc::MotionSample sample{
          s.tick,
          0,
          {velocity[0], velocity[1], velocity[2]},
          count == 6 ? gc::Vec{velocity[3], velocity[4], velocity[5]} : s.gyro,
          count == 6 ? 0 : 1};
      {
        std::lock_guard<std::mutex> l(status_mutex_);
        sample.sequence = status_.motion_sequence;
      }
      motion_->submit(sample);
    }
  }
  static double cpu_time() {
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
  }
  void report() {
    if (!profile_ || now_s() - profile_at_ < 5)
      return;
    auto stats = [](std::vector<double> v, bool ratio = false) {
      std::sort(v.begin(), v.end());
      std::ostringstream o;
      if (v.empty())
        return std::string("n=0");
      double scale = ratio ? 1 : 1000;
      const char *unit = ratio ? "" : "ms";
      auto quantile = [&](double p) {
        return v[std::min(v.size() - 1, size_t(p * (v.size() - 1)))] * scale;
      };
      o << "n=" << v.size()
        << " avg=" << std::accumulate(v.begin(), v.end(), 0.) / v.size() * scale
        << unit << " p5=" << quantile(.05) << unit << " p50=" << quantile(.5)
        << unit << " p95=" << quantile(.95) << unit
        << " max=" << v.back() * scale << unit;
      return o.str();
    };
    RCLCPP_INFO(get_logger(),
                "CONTROL_PROFILE backend=cpp controller_work: %s | thread_cpu: "
                "%s | max_motor_interval=%.3fms",
                stats(work_samples_).c_str(), stats(cpu_samples_).c_str(),
                max_motor_interval_ * 1000);
    for (auto &item : stages_)
      RCLCPP_INFO(get_logger(), "CONTROL_PROFILE backend=cpp %s: %s",
                  item.first.c_str(),
                  stats(item.second,
                        item.first.find("cpu_wall_ratio") != std::string::npos)
                      .c_str());
    stages_.clear();
    work_samples_.clear();
    cpu_samples_.clear();
    max_motor_interval_ = 0;
    profile_at_ = now_s();
  }
  void run() {
    try {
      apply_affinity();
      init_transport();
      transport_ready_ = true;
      motion_ = std::make_unique<gc::MotionPublisher>(
          [this](const gc::MotionSample &m) {
            if (!ready_ || testing_ || emergency_)
              return;
            try {
              go2_dds_ros2_bridge_msgs::msg::LearnedMotion out;
              out.tick = m.tick;
              out.sequence = m.sequence;
              out.linear_x = m.linear[0];
              out.linear_y = m.linear[1];
              out.linear_z = m.linear[2];
              out.angular_x = m.angular[0];
              out.angular_y = m.angular[1];
              out.angular_z = m.angular[2];
              out.angular_velocity_source = m.angular_source;
              motion_pub_->publish(out);
            } catch (const std::exception &e) {
              RCLCPP_WARN(get_logger(), "Motion telemetry failed: %s",
                          e.what());
            }
          });
      load_policy();
      if (stop_)
        return;
      transport_->release_mode(stop_);
      apply_affinity();
      double until = now_s() + 5;
      while (!stop_ && !gc::fresh(transport_state(), now_s()) &&
             now_s() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      if (stop_)
        return;
      if (!gc::fresh(transport_state(), now_s()))
        throw std::runtime_error("no fresh LowState within 5 seconds");
      if (logging_) {
        std::filesystem::create_directories(log_dir_);
        log_.open(log_dir_ + "/native_control_" +
                  std::to_string(std::time(nullptr)) + ".csv");
        if (!log_)
          throw std::runtime_error("cannot open native control log");
      }
      phase_ = "running";
      ready_ = true;
      update_status();
      double period = 1 / rate_, gap = -1, window = now_s(),
             previous_start = -1, max_work = 0, max_interval = 0;
      uint64_t steps = 0, overruns = 0;
      profile_at_ = now_s();
      while (!stop_) {
        double begin = now_s(), cpu = profile_ ? cpu_time() : 0;
        process_request();
        auto s = snapshot();
        if (emergency_) {
          testing_ = false;
          initialized_ = false;
        }
        if (testing_) {
          phase_ = "inference_test";
          if (!gc::fresh(s, now_s()) || !laid_ || standing_ || gc::tipped(s))
            throw std::runtime_error("Inference test stopped: laid-down state "
                                     "or fresh telemetry lost");
          policy_step(s);
        } else if (safety(s)) {
        } else if (recovery_) {
          phase_ = "recovery_required";
          damping();
        } else if (!gc::fresh(s, now_s())) {
          if (gap < 0)
            gap = now_s();
          if (now_s() - gap > 1)
            throw std::runtime_error(
                "LowState unavailable for more than 1 second");
          if (initialized_ && have_previous_)
            send(previous_, kp_, kd_);
        } else {
          gap = -1;
          phase_ = "running";
          if (initialized_)
            policy_step(s);
        }
        update_status();
        double work = now_s() - begin;
        max_work = std::max(max_work, work);
        if (previous_start >= 0)
          max_interval = std::max(max_interval, begin - previous_start);
        previous_start = begin;
        ++steps;
        overruns += work > period;
        if (profile_) {
          work_samples_.push_back(work);
          double used_cpu = cpu_time() - cpu;
          cpu_samples_.push_back(used_cpu);
          std::string group = work > period ? "overrun" : "non_overrun";
          stages_[group + "/wall"].push_back(work);
          stages_[group + "/cpu"].push_back(used_cpu);
          stages_[group + "/cpu_wall_ratio"].push_back(
              std::min(1., used_cpu / std::max(work, 1e-9)));
          std::lock_guard<std::mutex> l(send_mutex_);
          report();
        }
        if (now_s() - window >= 1) {
          std::lock_guard<std::mutex> l(status_mutex_);
          status_.rate = steps / (now_s() - window);
          status_.max_work = max_work * 1000;
          status_.max_interval = max_interval * 1000;
          status_.overruns = overruns;
          window = now_s();
          steps = 0;
          max_work = max_interval = 0;
        }
        // Absolute deadline for this cycle; never replay missed policy ticks.
        std::this_thread::sleep_until(
            Clock::time_point(std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(begin + period))));
      }
      if (standing_ && !emergency_ && !rollover_ &&
          gc::fresh(snapshot(), now_s())) {
        stop_ = false;
        transition(false);
        stop_ = true;
      }
    } catch (const std::exception &e) {
      ready_ = false;
      phase_ = "fault";
      {
        std::lock_guard<std::mutex> l(status_mutex_);
        status_.fault = e.what();
        status_.state = "fault";
      }
      RCLCPP_ERROR(get_logger(), "Controller stopped: %s", e.what());
    }
    ready_ = false;
    std::shared_ptr<Request> r;
    {
      std::lock_guard<std::mutex> l(request_mutex_);
      r.swap(pending_);
    }
    if (r)
      r->result.set_value({false, "controller stopped"});
  }
  void service(const std::string &name,
               const std::shared_ptr<Trigger::Response> &out) {
    if (name == "emergency_damping") {
      if (!transport_ready_) {
        out->message = "Controller not initialized";
        return;
      }
      try {
        output_.latch();
        damping();
        out->success = true;
        out->message =
            "Emergency damping latched; restart controller to recover";
      } catch (const std::exception &e) {
        out->message = e.what();
      }
      return;
    }
    if (!ready_) {
      out->message = "Controller initializing or stopped";
      return;
    }
    if (emergency_) {
      out->message = "Emergency damping latched; restart controller to recover";
      return;
    }
    {
      std::lock_guard<std::mutex> l(status_mutex_);
      if (status_.state == "stand_up" || status_.state == "lay_down") {
        out->message = "posture transition in progress";
        return;
      }
    }
    auto r = std::make_shared<Request>();
    r->name = name;
    auto future = r->result.get_future();
    {
      std::lock_guard<std::mutex> l(request_mutex_);
      if (pending_) {
        out->message = "posture transition already pending";
        return;
      }
      pending_ = r;
    }
    const bool mode_request = name == "mode_navigation" || name == "mode_controller";
    if (future.wait_for(std::chrono::seconds(mode_request ? 2 : 90)) !=
        std::future_status::ready) {
      r->cancelled = true;
      out->message = mode_request ? "mode response timed out; check reported mode"
                                  : "posture response timed out; check /go2/posture";
      return;
    }
    auto result = future.get();
    out->success = result.success;
    out->message = result.message;
  }
  void publish() {
    Status s;
    {
      std::lock_guard<std::mutex> l(status_mutex_);
      s = status_;
    }
    bool joy;
    {
      std::lock_guard<std::mutex> l(input_mutex_);
      joy = joy_at_ >= 0 && now_s() - joy_at_ <= .25;
    }
    auto state = snapshot();
    double age = state.received < 0 ? -1 : now_s() - state.received;
    std_msgs::msg::UInt8 p;
    p.data = s.posture;
    posture_pub_->publish(p);
    p.data = s.mode;
    mode_pub_->publish(p);
    geometry_msgs::msg::TwistStamped cmd;
    cmd.header.stamp = get_clock()->now();
    cmd.header.frame_id = "base_link";
    cmd.twist.linear.x = s.command[0];
    cmd.twist.linear.y = s.command[1];
    cmd.twist.angular.z = s.command[2];
    command_pub_->publish(cmd);
    if (logging_ && ready_ && s.motion_sequence != logged_sequence_ &&
        now_s() - logged_at_ >= .1) {
      log_ << now_s() << ',' << s.tick;
      for (float v : s.observation)
        log_ << ',' << v;
      for (float v : s.action)
        log_ << ',' << v;
      log_ << '\n';
      logged_sequence_ = s.motion_sequence;
      logged_at_ = now_s();
    }
    diagnostic_msgs::msg::DiagnosticStatus d;
    d.name = "go2_locomotion_controller";
    d.hardware_id = "go2";
    d.level = !s.fault.empty() ? 2
              : (s.state == "running" || s.state == "inference_test") &&
                      gc::fresh(state, now_s())
                  ? 0
                  : 1;
    d.message = s.fault.empty() ? s.state : s.fault;
    auto add = [&](const std::string &k, const std::string &v) {
      diagnostic_msgs::msg::KeyValue kv;
      kv.key = k;
      kv.value = v;
      d.values.push_back(kv);
    };
    auto boolean = [](bool v) { return v ? "True" : "False"; };
    add("backend", "cpp");
    add("posture_recovery_required", boolean(s.recovery));
    add("inference_test", boolean(s.testing));
    add("emergency_damping", boolean(emergency_));
    add("low_state_fresh", boolean(gc::fresh(state, now_s())));
    add("low_state_age_ms", age < 0 ? "unknown" : std::to_string(age * 1000));
    add("control_rate_hz", std::to_string(s.rate));
    add("control_target_rate_hz", std::to_string(rate_));
    add("input_source", "ros_joy");
    add("browser_joy_fresh", boolean(joy));
    add("manual_input_active", boolean(joy));
    if (profile_) {
      add("inference_ms", std::to_string(s.inference_ms));
      add("step_overruns", std::to_string(s.overruns));
      add("control_max_step_ms", std::to_string(s.max_work));
      add("control_max_interval_ms", std::to_string(s.max_interval));
    }
    diagnostic_msgs::msg::DiagnosticArray a;
    a.header.stamp = get_clock()->now();
    a.status.push_back(d);
    diagnostics_->publish(a);
  }

public:
  Controller() : Node("go2_locomotion_controller") {
    auto mode = declare_parameter<std::string>("run_mode", "hardware"),
         policy_mode =
             declare_parameter<std::string>("policy_mode", "velocity_control");
    if (mode != "hardware" || policy_mode != "velocity_control")
      throw std::runtime_error(
          "C++ backend supports hardware velocity_control only");
    model_ = declare_parameter<std::string>("model_path", "");
    device_ = declare_parameter<std::string>("device", "cuda");
    interface_ = declare_parameter<std::string>("dds_interface", "eth0");
    domain_ = declare_parameter<int>("dds_domain_id", 0);
    rate_ = declare_parameter<double>("rate", 50);
    kp_ = declare_parameter<double>("kp", 30);
    kd_ = declare_parameter<double>("kd", .5);
    affinity_ = declare_parameter<std::string>("cpu_affinity", "");
    logging_ = declare_parameter<bool>("logging", false);
    log_dir_ = declare_parameter<std::string>("log_dir", "logs");
    declare_parameter<std::string>("sim_scene_path", "");
    if (!std::filesystem::is_regular_file(model_) || !std::isfinite(rate_) ||
        rate_ <= 0 || !std::isfinite(kp_) || kp_ < 0 || !std::isfinite(kd_) ||
        kd_ < 0)
      throw std::runtime_error("invalid model, rate or gains");
    profile_ = std::getenv("GO2_CONTROL_PROFILE") &&
               std::string(std::getenv("GO2_CONTROL_PROFILE")) == "1";
    motion_pub_ = create_publisher<go2_dds_ros2_bridge_msgs::msg::LearnedMotion>("/go2/learned_motion", 10);
    nav_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
        "/cmd_vel", rclcpp::QoS(1), [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr msg) {
          gc::Vec v{float(msg->twist.linear.x), float(msg->twist.linear.y), float(msg->twist.angular.z)};
          for (float value : v)
            if (!std::isfinite(value))
              return;
          std::lock_guard<std::mutex> lock(input_mutex_);
          nav_ = v;
          nav_at_ = now_s();
        });
    joy_sub_ = create_subscription<sensor_msgs::msg::Joy>(
        "/go2/teleop/joy", 10, [this](sensor_msgs::msg::Joy::SharedPtr m) {
          if (m->axes.size() != 4 ||
              m->buttons.size() < 6)
            return;
          for (float v : m->axes)
            if (!std::isfinite(v) || std::abs(v) > 1)
              return;
          std::lock_guard<std::mutex> l(input_mutex_);
          std::copy_n(m->axes.begin(), 4, axes_.begin());
          joy_at_ = now_s();
        });
    service_group_ =
        create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    for (auto name :
         {"stand_up", "lay_down", "lay_down_override", "emergency_damping",
          "inference_test_enable", "inference_test_disable"}) {
      std::string internal = name;
      if (internal == "inference_test_enable")
        internal = "test_enable";
      if (internal == "inference_test_disable")
        internal = "test_disable";
      services_.push_back(create_service<Trigger>(
          std::string("/go2/") + name,
          [this, internal](const std::shared_ptr<Trigger::Request>,
                           std::shared_ptr<Trigger::Response> out) {
            service(internal, out);
          },
          rmw_qos_profile_services_default, service_group_));
    }
    mode_service_ = create_service<SetMode>(
        "/go2/set_locomotion_mode",
        [this](const std::shared_ptr<SetMode::Request> req,
               std::shared_ptr<SetMode::Response> out) {
          if (req->mode > SetMode::Request::NAVIGATION) {
            out->message = "unknown locomotion mode";
            return;
          }
          auto result = std::make_shared<Trigger::Response>();
          service(req->mode == SetMode::Request::NAVIGATION ? "mode_navigation"
                                                            : "mode_controller", result);
          out->success = result->success;
          out->message = result->message;
        }, rmw_qos_profile_services_default, service_group_);
    posture_pub_ = create_publisher<std_msgs::msg::UInt8>("/go2/posture", 10);
    mode_pub_ =
        create_publisher<std_msgs::msg::UInt8>("/go2/locomotion_mode", 10);
    command_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(
        "/go2/active_cmd_vel", 10);
    diagnostics_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
        "/diagnostics", 10);
    timer_ =
        create_wall_timer(std::chrono::milliseconds(50), [this] { publish(); });
    worker_ = std::thread([this] { run(); });
  }
  ~Controller() {
    stop_ = true;
    if (worker_.joinable())
      worker_.join();
    motion_.reset();
    transport_.reset();
    go2_policy_destroy(policy_);
  }
};
int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  try {
    auto node = std::make_shared<Controller>();
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(),
                                                      3);
    executor.add_node(node);
    executor.spin();
    executor.remove_node(node);
    node.reset();
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
