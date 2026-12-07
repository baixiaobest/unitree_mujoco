#pragma once
// C ABI isolates LibTorch's libstdc++ ABI from ROS and Unitree SDK.
#ifdef __cplusplus
extern "C" {
#endif
void *go2_policy_create(const char *path, const char *device, char *error,
                        int capacity);
int go2_policy_horizon(void *policy);
int go2_policy_step(void *policy, const float *history, float *action,
                    float *velocity, int *velocity_count, char *error,
                    int capacity);
void go2_policy_destroy(void *policy);
#ifdef __cplusplus
}
#endif
