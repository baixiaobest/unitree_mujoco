#include "policy.h"
#include <cstdio>
#include <memory>
#include <torch/script.h>
struct Policy {
  torch::Device device;
  torch::jit::Module model;
  int horizon;
  torch::Tensor input, device_input;
  Policy(const char *path, const char *dev)
      : device(dev), model(torch::jit::load(path, device)) {
    model.eval();
    horizon = int(model.attr("horizon").toInt());
    if (horizon <= 0 || horizon > 10000)
      throw std::runtime_error("invalid horizon");
    if (!model.find_method("estimate_velocity"))
      throw std::runtime_error("velocity policy requires estimate_velocity");
    input = torch::empty(
        {1, horizon, 48},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    device_input =
        device.is_cpu()
            ? input
            : torch::empty_like(input, input.options().device(device));
  }
};
static void failure(char *out, int n, const std::exception &e) {
  if (n > 0)
    std::snprintf(out, n, "%s", e.what());
}
extern "C" void *go2_policy_create(const char *p, const char *d, char *e,
                                   int n) {
  try {
    return new Policy(p, d);
  } catch (const std::exception &x) {
    failure(e, n, x);
    return nullptr;
  }
}
extern "C" int go2_policy_horizon(void *p) {
  return static_cast<Policy *>(p)->horizon;
}
extern "C" int go2_policy_step(void *p, const float *h, float *a, float *v,
                               int *count, char *e, int n) {
  try {
    torch::NoGradGuard guard;
    auto &s = *static_cast<Policy *>(p);
    std::copy(h, h + s.horizon * 48, s.input.data_ptr<float>());
    if (!s.device.is_cpu())
      s.device_input.copy_(s.input);
    auto &in = s.device_input;
    auto vel =
        s.model.get_method("estimate_velocity")({in}).toTensor().reshape({-1});
    auto act = s.model.forward({in}).toTensor().reshape({-1});
    if (act.numel() != 12 || (vel.numel() != 3 && vel.numel() != 6))
      throw std::runtime_error("unexpected policy output shape");
    auto packed = torch::cat({act, vel}).to(torch::kCPU).contiguous();
    if (!torch::isfinite(packed).all().item<bool>())
      throw std::runtime_error("nonfinite policy output");
    std::copy_n(packed.data_ptr<float>(), 12, a);
    *count = int(vel.numel());
    std::copy_n(packed.data_ptr<float>() + 12, *count, v);
    return 1;
  } catch (const std::exception &x) {
    failure(e, n, x);
    return 0;
  }
}
extern "C" void go2_policy_destroy(void *p) { delete static_cast<Policy *>(p); }
