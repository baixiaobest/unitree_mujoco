#include "output.hpp"
#include <future>
#include <gtest/gtest.h>
using namespace go2_control;
TEST(Output, InferenceSuppressionAndEmergencyPriority) {
  Output out;
  int writes = 0;
  Packet last;
  auto sink = [&](const Packet &p) {
    ++writes;
    last = p;
    return true;
  };
  Joints q = stand[2];
  EXPECT_TRUE(out.write(q, 30, .5, true, sink));
  EXPECT_EQ(writes, 0);
  EXPECT_TRUE(out.write(q, 30, .5, false, sink));
  EXPECT_EQ(writes, 1);
  EXPECT_FLOAT_EQ(last.motor_cmd()[0].kp(), 30);
  out.latch();
  EXPECT_TRUE(out.write(q, 40, 1, true, sink));
  EXPECT_EQ(writes, 2);
  for (int i = 0; i < 12; ++i) {
    EXPECT_FLOAT_EQ(last.motor_cmd()[i].kp(), 0);
    EXPECT_FLOAT_EQ(last.motor_cmd()[i].kd(), 1);
    EXPECT_FLOAT_EQ(last.motor_cmd()[i].q(), 0);
  }
}
TEST(Output, TransportFailure) {
  Output out;
  EXPECT_FALSE(
      out.write(stand[2], 30, .5, false, [](const Packet &) { return false; }));
}
TEST(Output, EmergencyWaitsForEarlierWrite) {
  Output out;
  std::promise<void> entered, release;
  auto released = release.get_future();
  auto writer = std::async(std::launch::async, [&] {
    out.write(stand[2], 30, .5, false, [&](const Packet &) {
      entered.set_value();
      released.wait();
      return true;
    });
  });
  entered.get_future().wait();
  auto latch = std::async(std::launch::async, [&] { out.latch(); });
  EXPECT_EQ(latch.wait_for(std::chrono::milliseconds(10)),
            std::future_status::timeout);
  release.set_value();
  writer.get();
  latch.get();
  out.write(stand[2], 30, .5, false, [](const Packet &p) {
    EXPECT_EQ(p.motor_cmd()[0].kp(), 0);
    return true;
  });
}
TEST(Safety, InferenceEligibility) {
  State s;
  s.received = 1;
  EXPECT_NO_THROW(check_test_entry(s, 1.1, false, true, false));
  EXPECT_THROW(check_test_entry(s, 1.3, false, true, false),
               std::runtime_error);
  EXPECT_THROW(check_test_entry(s, 1.1, true, true, false), std::runtime_error);
  EXPECT_THROW(check_test_entry(s, 1.1, false, false, false),
               std::runtime_error);
  EXPECT_THROW(check_test_entry(s, 1.1, false, true, true), std::runtime_error);
}

#include "motion_publisher.hpp"
#include <condition_variable>
TEST(MotionPublisher, NotifiedDeliveryPreservesPolicySamples) {
  std::mutex mutex;
  std::condition_variable condition;
  std::vector<uint64_t> sequences;
  MotionPublisher worker([&](const MotionSample &m) {
    std::lock_guard<std::mutex> lock(mutex);
    sequences.push_back(m.sequence);
    condition.notify_one();
  });
  for (uint64_t i = 1; i <= 20; ++i) {
    worker.submit({uint32_t(i), i, {1, 2, 3}, {4, 5, 6}, 1});
    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::milliseconds(40),
                                   [&] { return sequences.size() == i; }));
  }
  worker.close();
  for (size_t i = 0; i < sequences.size(); ++i)
    EXPECT_EQ(sequences[i], i + 1);
}
TEST(MotionPublisher, BackpressureDoesNotBlockControlAndDiscardsStaleSamples) {
  std::promise<void> entered, release, fresh_delivered;
  auto released = release.get_future();
  std::vector<uint64_t> delivered;
  MotionPublisher worker([&](const MotionSample &m) {
    delivered.push_back(m.sequence);
    if (m.sequence == 1001)
      fresh_delivered.set_value();
    if (m.sequence == 1) {
      entered.set_value();
      released.wait();
    }
  });
  worker.submit({1, 1, {}, {}, 1});
  entered.get_future().wait();
  auto producer = std::async(std::launch::async, [&] {
    for (uint64_t i = 2; i <= 100; ++i)
      worker.submit({uint32_t(i), i, {}, {}, 1});
  });
  EXPECT_EQ(producer.wait_for(std::chrono::milliseconds(40)),
            std::future_status::ready);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  release.set_value();
  producer.get();
  worker.submit({1001, 1001, {}, {}, 1});
  EXPECT_EQ(fresh_delivered.get_future().wait_for(std::chrono::seconds(1)),
            std::future_status::ready);
  worker.close();
  EXPECT_EQ(delivered, (std::vector<uint64_t>{1, 1001}));
}
TEST(MotionPublisher, CloseDropsPendingAndWaitsForInFlightWrite) {
  std::promise<void> entered, release;
  auto released = release.get_future();
  int delivered = 0;
  MotionPublisher worker([&](const MotionSample &) {
    ++delivered;
    entered.set_value();
    released.wait();
  });
  worker.submit({1, 1, {}, {}, 1});
  entered.get_future().wait();
  worker.submit({2, 2, {}, {}, 1});
  auto closing = std::async(std::launch::async, [&] { worker.close(); });
  EXPECT_EQ(closing.wait_for(std::chrono::milliseconds(10)),
            std::future_status::timeout);
  release.set_value();
  closing.get();
  EXPECT_EQ(delivered, 1);
}
