#include "policy.h"
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <string>
namespace {
// Keep LibTorch and its private C++ symbols local. RTLD_DEEPBIND prevents
// libstdc++ template interposition across ROS (new ABI) and pip Torch (old
// ABI). The loaded library intentionally lives until process exit: Torch owns
// globals and worker threads which must not outlive their shared library.
struct Api {
  void *library;
  decltype(&go2_policy_create) create;
  decltype(&go2_policy_horizon) horizon;
  decltype(&go2_policy_step) step;
  decltype(&go2_policy_destroy) destroy;
  template <class T> T symbol(const char *name) {
    auto p = dlsym(library, name);
    if (!p)
      throw std::runtime_error(dlerror());
    return reinterpret_cast<T>(p);
  }
  Api() {
    auto path = std::filesystem::read_symlink("/proc/self/exe").parent_path() /
                "libgo2_policy.so";
    library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
    if (!library)
      throw std::runtime_error(dlerror());
    create = symbol<decltype(create)>("go2_policy_create");
    horizon = symbol<decltype(horizon)>("go2_policy_horizon");
    step = symbol<decltype(step)>("go2_policy_step");
    destroy = symbol<decltype(destroy)>("go2_policy_destroy");
  }
};
Api &api() {
  static Api value;
  return value;
}
} // namespace
extern "C" void *go2_policy_create(const char *p, const char *d, char *e,
                                   int n) {
  try {
    return api().create(p, d, e, n);
  } catch (const std::exception &x) {
    if (n > 0)
      std::snprintf(e, n, "%s", x.what());
    return nullptr;
  }
}
extern "C" int go2_policy_horizon(void *p) { return api().horizon(p); }
extern "C" int go2_policy_step(void *p, const float *h, float *a, float *v,
                               int *c, char *e, int n) {
  return api().step(p, h, a, v, c, e, n);
}
extern "C" void go2_policy_destroy(void *p) {
  if (p)
    api().destroy(p);
}
