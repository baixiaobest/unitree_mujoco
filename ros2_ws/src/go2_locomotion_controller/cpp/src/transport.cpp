#include "transport.hpp"
#include "LearnedMotion.h"
#include <chrono>
#include <dds/dds.h>
#include <mutex>
#include <thread>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/idl/go2/UwbSwitch_.hpp>
#include <unitree/idl/go2/WirelessController_.hpp>
#include <unitree/idl/ros2/TwistStamped_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
namespace go2_control {
using Low = unitree_go::msg::dds_::LowState_;
using Sport = unitree_go::msg::dds_::SportModeState_;
using Switch = unitree_go::msg::dds_::UwbSwitch_;
using Wireless = unitree_go::msg::dds_::WirelessController_;
using Twist = geometry_msgs::msg::dds_::TwistStamped_;
static double now_s() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
struct Transport::Impl {
  std::mutex mutex;
  State state;
  unitree::robot::ChannelSubscriberPtr<Low> low;
  unitree::robot::ChannelSubscriberPtr<Sport> sport;
  unitree::robot::ChannelSubscriberPtr<Twist> nav;
  unitree::robot::ChannelSubscriberPtr<Wireless> remote;
  unitree::robot::ChannelPublisherPtr<Packet> motor;
  unitree::robot::ChannelPublisherPtr<Switch> mode, posture;
  unitree::robot::ChannelPublisherPtr<Twist> debug;
  dds_entity_t participant = 0, writer = 0;
  ~Impl() {
    low.reset();
    sport.reset();
    nav.reset();
    remote.reset();
    if (participant > 0)
      dds_delete(participant);
  }
};
Transport::Transport(int domain, const std::string &interface,
                     std::function<void(Vec)> navigation,
                     std::function<void(bool)> posture_callback)
    : impl_(std::make_unique<Impl>()) {
  auto &s = *impl_;
  unitree::robot::ChannelFactory::Instance()->Init(domain, interface);
  s.motor =
      std::make_shared<unitree::robot::ChannelPublisher<Packet>>("rt/lowcmd");
  s.motor->InitChannel();
  s.low =
      std::make_shared<unitree::robot::ChannelSubscriber<Low>>("rt/lowstate");
  s.low->InitChannel(
      [this](const void *p) {
        auto &m = *static_cast<const Low *>(p);
        auto &s = *impl_;
        std::lock_guard<std::mutex> l(s.mutex);
        for (int i = 0; i < 12; ++i) {
          s.state.q[i] = m.motor_state()[i].q();
          s.state.dq[i] = m.motor_state()[i].dq();
        }
        s.state.quat = m.imu_state().quaternion();
        s.state.gyro = m.imu_state().gyroscope();
        s.state.accel = m.imu_state().accelerometer();
        s.state.tick = m.tick();
        s.state.received = now_s();
      },
      1);
  s.sport = std::make_shared<unitree::robot::ChannelSubscriber<Sport>>(
      "rt/sportmodestate");
  s.sport->InitChannel(
      [this](const void *p) {
        std::lock_guard<std::mutex> l(impl_->mutex);
        impl_->state.velocity = static_cast<const Sport *>(p)->velocity();
      },
      1);
  s.nav =
      std::make_shared<unitree::robot::ChannelSubscriber<Twist>>("rt/cmd_vel");
  s.nav->InitChannel(
      [navigation](const void *p) {
        auto &t = static_cast<const Twist *>(p)->twist();
        Vec v{float(t.linear().x()), float(t.linear().y()),
              float(t.angular().z())};
        for (float x : v)
          if (!std::isfinite(x))
            return;
        navigation(v);
      },
      1);
  s.remote = std::make_shared<unitree::robot::ChannelSubscriber<Wireless>>(
      "rt/status_monitor_command");
  s.remote->InitChannel(
      [posture_callback](const void *p) {
        auto k = static_cast<const Wireless *>(p)->keys();
        bool up = k & (1 << 8), down = k & (1 << 9);
        if (up != down)
          posture_callback(up);
      },
      1);
  s.mode = std::make_shared<unitree::robot::ChannelPublisher<Switch>>(
      "rt/locomotion_mode");
  s.mode->InitChannel();
  s.posture = std::make_shared<unitree::robot::ChannelPublisher<Switch>>(
      "rt/robot_posture");
  s.posture->InitChannel();
  s.debug = std::make_shared<unitree::robot::ChannelPublisher<Twist>>(
      "rt/controller_command_debug");
  s.debug->InitChannel();
  s.participant = dds_create_participant(domain, nullptr, nullptr);
  if (s.participant < 0)
    throw std::runtime_error("motion DDS participant failed");
  auto topic = dds_create_topic(s.participant, &go2_msgs_LearnedMotion_desc,
                                "rt/learned_motion", nullptr, nullptr);
  auto qos = dds_create_qos();
  dds_qset_reliability(qos, DDS_RELIABILITY_RELIABLE, DDS_MSECS(20));
  dds_qset_history(qos, DDS_HISTORY_KEEP_LAST, 1);
  s.writer = dds_create_writer(s.participant, topic, qos, nullptr);
  dds_delete_qos(qos);
  if (s.writer < 0)
    throw std::runtime_error("motion DDS writer failed");
}
Transport::~Transport() = default;
State Transport::state() {
  std::lock_guard<std::mutex> l(impl_->mutex);
  return impl_->state;
}
bool Transport::write(const Packet &p) { return impl_->motor->Write(p); }
void Transport::release_mode(const std::atomic<bool> &stop) {
  unitree::robot::b2::MotionSwitcherClient c;
  c.SetTimeout(5.f);
  c.Init();
  std::string form, name;
  while (!stop) {
    if (c.CheckMode(form, name) != 0)
      throw std::runtime_error("MotionSwitcher CheckMode failed");
    if (name.empty())
      return;
    if (c.ReleaseMode() != 0)
      throw std::runtime_error("MotionSwitcher ReleaseMode failed");
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
}
void Transport::publish(int mode, int posture, const Vec &command) {
  Switch m;
  m.enabled() = mode;
  impl_->mode->Write(m);
  m.enabled() = posture;
  impl_->posture->Write(m);
  Twist t;
  t.twist().linear().x() = command[0];
  t.twist().linear().y() = command[1];
  t.twist().angular().z() = command[2];
  impl_->debug->Write(t);
}
bool Transport::motion(uint32_t tick, uint64_t sequence, const Vec &linear,
                       const Vec &angular, int source) {
  go2_msgs_LearnedMotion m{};
  m.tick = tick;
  m.sequence = sequence;
  m.linear_x = linear[0];
  m.linear_y = linear[1];
  m.linear_z = linear[2];
  m.angular_x = angular[0];
  m.angular_y = angular[1];
  m.angular_z = angular[2];
  m.angular_velocity_source = source;
  return dds_write(impl_->writer, &m) >= 0;
}
} // namespace go2_control
