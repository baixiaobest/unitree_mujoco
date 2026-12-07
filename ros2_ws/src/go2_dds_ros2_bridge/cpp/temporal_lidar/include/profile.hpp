#pragma once
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>
#include <sstream>
#include <vector>
namespace temporal {
class Profile {
public:
  using Clock = std::chrono::steady_clock;
  bool enabled = []() {
    const char *s = std::getenv("GO2_TEMPORAL_LIDAR_PROFILE");
    return s && std::string(s) == "1";
  }();
  std::map<std::string, uint64_t> counters;
  void count(const char *name, uint64_t n = 1) {
    if (enabled)
      counters[name] += n;
  }
  struct Scope {
    Profile &owner;
    const char *name;
    Clock::time_point start;
    Scope(Profile &p, const char *n) : owner(p), name(n) {
      if (p.enabled)
        start = Clock::now();
    }
    ~Scope() {
      if (owner.enabled)
        owner.add(name, std::chrono::duration<double, std::milli>(Clock::now() -
                                                                  start)
                            .count());
    }
  };
  std::string report() {
    if (!enabled || Clock::now() - last_ < std::chrono::seconds(5))
      return {};
    double seconds =
        std::chrono::duration<double>(Clock::now() - last_).count();
    last_ = Clock::now();
    std::ostringstream out;
    out << "TEMPORAL_LIDAR_PROFILE window=" << seconds << "s";
    for (auto &item : stages_) {
      auto &s = item.second;
      if (!s.n)
        continue;
      std::sort(s.samples.begin(), s.samples.end());
      out << " | " << item.first << ": n=" << s.n << " avg=" << s.total / s.n
          << "ms p95="
          << s.samples[std::min(s.samples.size() - 1,
                                size_t(.95 * s.samples.size()))]
          << "ms max=" << s.maximum << "ms";
    }
    for (auto &item : counters)
      out << " | " << item.first << "=" << item.second;
    stages_.clear();
    counters.clear();
    return out.str();
  }

private:
  struct Stats {
    uint64_t n = 0;
    double total = 0, maximum = 0;
    std::vector<double> samples;
  };
  std::map<std::string, Stats> stages_;
  Clock::time_point last_ = Clock::now();
  void add(const char *name, double ms) {
    auto &s = stages_[name];
    ++s.n;
    s.total += ms;
    s.maximum = std::max(s.maximum, ms);
    if (s.samples.size() < 2048)
      s.samples.push_back(ms);
    else
      s.samples[(s.n - 1) % 2048] = ms;
  }
};
} // namespace temporal
