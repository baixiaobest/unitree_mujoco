#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <torch/script.h>
#include <torch/torch.h>
struct Policy {
  torch::Device device;
  torch::jit::Module model;
  torch::Tensor input;
  Policy(const char *path, const char *dev, int threads, int size)
      : device(dev), model(torch::jit::load(path, device)),
        input(torch::empty({1, size},
                           torch::TensorOptions().dtype(torch::kFloat32))) {
    if (threads > 0)
      torch::set_num_threads(threads);
    model.eval();
  }
};
extern "C" void *nav_policy_create(const char *path, const char *device,
                                   int threads, int size, char *err, int cap) {
  try {
    return new Policy(path, device, threads, size);
  } catch (const std::exception &e) {
    std::snprintf(err, cap, "%s", e.what());
    return nullptr;
  }
}
extern "C" int nav_policy_step(void *p, const float *data, int size, float *out,
                               char *err, int cap) {
  try {
    auto &policy = *static_cast<Policy *>(p);
    std::memcpy(policy.input.data_ptr<float>(), data, size * sizeof(float));
    torch::NoGradGuard guard;
    auto result = policy.model.forward({policy.input.to(policy.device)})
                      .toTensor()
                      .to(torch::kCPU)
                      .contiguous()
                      .view({-1});
    if (result.numel() != 3 || result.scalar_type() != torch::kFloat32)
      throw std::runtime_error(
          "policy output must contain three float32 values");
    std::memcpy(out, result.data_ptr<float>(), 3 * sizeof(float));
    return 0;
  } catch (const std::exception &e) {
    std::snprintf(err, cap, "%s", e.what());
    return -1;
  }
}
extern "C" void nav_policy_destroy(void *p) { delete static_cast<Policy *>(p); }
