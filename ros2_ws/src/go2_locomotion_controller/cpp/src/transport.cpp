#include "transport.hpp"
#include <chrono>
#include <mutex>
#include <thread>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
namespace go2_control {
using Low = unitree_go::msg::dds_::LowState_;
using Sport = unitree_go::msg::dds_::SportModeState_;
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
  unitree::robot::ChannelPublisherPtr<Packet> motor;
  ~Impl() {
    low.reset();
    sport.reset();
  }
};
Transport::Transport(int domain, const std::string &interface)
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
} // namespace go2_control
