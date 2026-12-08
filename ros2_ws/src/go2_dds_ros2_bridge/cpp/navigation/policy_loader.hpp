#pragma once
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
class PolicyLoader {
  void *library_;
  void *policy_;
  using Create = void *(*)(const char *, const char *, int, int, char *, int);
  using Step = int (*)(void *, const float *, int, float *, char *, int);
  using Destroy = void (*)(void *);
  Step step_;
  Destroy destroy_;
  template <typename T> T symbol(const char *name) {
    auto p = dlsym(library_, name);
    if (!p)
      throw std::runtime_error(dlerror());
    return reinterpret_cast<T>(p);
  }

public:
  PolicyLoader(const std::string &path, const std::string &device, int threads,
               int size) {
    auto lib = std::filesystem::read_symlink("/proc/self/exe").parent_path() /
               "libgo2_navigation_policy.so";
    library_ = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
    if (!library_)
      throw std::runtime_error(dlerror());
    auto create = symbol<Create>("nav_policy_create");
    step_ = symbol<Step>("nav_policy_step");
    destroy_ = symbol<Destroy>("nav_policy_destroy");
    char error[1024]{};
    policy_ = create(path.c_str(), device.c_str(), threads, size, error,
                     sizeof(error));
    if (!policy_)
      throw std::runtime_error(error);
  }
  ~PolicyLoader() { destroy_(policy_); }
  void step(const float *input, int size, float *out) {
    char error[1024]{};
    if (step_(policy_, input, size, out, error, sizeof(error)))
      throw std::runtime_error(error);
  }
};
